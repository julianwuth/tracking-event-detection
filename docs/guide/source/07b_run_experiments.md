# MODULE src/tracking_events/run_experiments.py

This is the second part of the module, from line 562 to the end: the code that turns cached
model predictions into the numbers in `results/*.json` (counts per match half, bootstrap
intervals, paired model differences, the error analysis and the learning-curve report), followed
by the stage functions and the command line. The first part (configuration, data loading, the
guarded fit, the leave-one-match-out and learning-curve runners, the JSON helpers and the two
functions that count per match half) is explained before this one.

## SETUP

**Words used in every entry below**

- A *candidate* is one row of the dataset: a moment where the ball's movement changes abruptly
  while a player is close. It has a true class (`label`: 0 `no_event`, 1 `pass`, 2 `shot`,
  3 `other`) and, for each model, a predicted class (`pred`).
- A *match half* is one period of one match, identified by `(match_id, period_id)`. The full
  run has 7 matches, so 14 halves.
- *Leave-one-match-out* (LOMO): a model is trained on all matches but one and predicts the one
  left out. That held-out match is called a *fold*. Each fold's predictions are cached in a
  parquet file; nothing in this part of the module fits a real model.
- *Candidate level* scores compare `pred` with `label` row by row. *End to end* scores compare
  predicted events with the labelled events of the event feed: an event counts as found (`tp`)
  if a candidate predicted as its class lies within the tolerance (0.5 s), a predicted event
  without a labelled one is a false alarm (`fp`), a labelled event nobody predicted is a miss
  (`fn`).
- *F1* of a class is `2*tp / (2*tp + fp + fn)`, a number between 0 and 1. *Macro F1* is the
  plain mean of the per-class F1 values, so the rare class `shot` weighs as much as `pass`.

The imports:

```python run
import json
import logging
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from tracking_events import evaluate
from tracking_events import run_experiments as rx
from tracking_events.features import FEATURE_NAMES
from tracking_events.schema import CLASS_NAMES, EVENT_CLASSES, KEY_COLUMNS

np.set_printoptions(precision=3, suppress=True, linewidth=100)
pd.set_option("display.width", 110, "display.max_columns", 30)
```

**A toy data set you can check by hand.** Two matches, two halves each, six candidates per half,
one every 10 s. The true classes and the predictions of two pretend models are typed in as digit
strings (one digit per candidate, one group per half). `show_toy()` prints them. Every labelled
candidate has an event 0.2 s later in the event feed, and each match has one extra pass at
300 s that no candidate is near, so it can never be found.

```python run
HALVES = [("M1", 1), ("M1", 2), ("M2", 1), ("M2", 2)]
TRUE = "011203 110130 012110 101301"       # 0 no_event, 1 pass, 2 shot, 3 other
XGB = "011003 110110 012110 111101"        # predictions of the pretend model "xgboost"
TAB = "011201 010100 011110 101300"        # predictions of the pretend model "tabpfn"


def show_toy():
    print("half      " + " ".join(f"{m}/{p}  " for m, p in HALVES))
    for name, digits in (("true", TRUE), ("xgboost", XGB), ("tabpfn", TAB)):
        print(f"{name:<10}{digits}")


def toy_data():
    """The 24 candidates (keys, label, 33 feature columns) and the labelled events around them."""
    rows = [(m, p, 6 * h + i, 10.0 * (i + 1), int(c))
            for h, ((m, p), digits) in enumerate(zip(HALVES, TRUE.split()))
            for i, c in enumerate(digits)]
    table = pd.DataFrame(rows, columns=[*KEY_COLUMNS, "label"])
    for f in FEATURE_NAMES:
        table[f] = 0.0
    table["ball_z"] = [0.1, 0.2, 0.3, 2.5, 0.2, 0.1] * 4        # ball height in metres
    table["ball_speed_after"] = 4.0 + 5.0 * table["label"]      # m/s
    ev = table.loc[table["label"] > 0, ["match_id", "period_id", "t"]].copy()
    ev["t"] += 0.2
    ev["label_name"] = [CLASS_NAMES[c] for c in table.loc[table["label"] > 0, "label"]]
    lost = pd.DataFrame({"match_id": ["M1", "M2"], "period_id": 1, "t": 300.0, "label_name": "pass"})
    events = pd.concat([ev, lost], ignore_index=True)
    return rx.VariantData("synced", table, events, ("toy.parquet", "toy_events.parquet"), 0.5)


def toy_result(data, name, digits):
    """The ModelResult of a pretend model whose predictions are the digit string."""
    preds = data.table[[*KEY_COLUMNS, "label"]].copy()
    preds["pred"] = [int(c) for c in digits.replace(" ", "")]
    preds["pred_name"] = [CLASS_NAMES[c] for c in preds["pred"]]
    for j, c in enumerate(CLASS_NAMES):
        preds[f"proba_{c}"] = np.where(preds["pred"] == j, 0.7, 0.1)
    preds["fit_seconds"] = 1.5
    outcomes = evaluate.match_events_to_predictions(data.events, preds, data.tolerance_s)
    return rx.ModelResult(name, f"toy-{name}", preds, outcomes, ["M1", "M2"], [], {})
```

**A miniature experiment for the functions that read the cache.** `mini_experiment()` creates a
temporary workspace with a synthetic dataset (4 matches, 2 halves each, 20 candidates per half)
and fills its prediction cache through the module's own runners, with a stand-in model in place
of the real ones. The stand-in is a real but tiny classifier: it learns the mean of one feature
per class and predicts the class with the nearest mean. Each model name adds a different amount
of noise, so the "models" disagree. Fitting takes milliseconds.

```python run
MATCHES = ("M1", "M2", "M3", "M4")


def write_mini_dataset(data_dir, variant="synced"):
    rng = np.random.default_rng(0)
    tables, events = [], []
    for m in MATCHES:
        label = rng.choice(4, size=40, p=[0.45, 0.35, 0.08, 0.12])
        keys = pd.DataFrame({"match_id": m, "period_id": np.repeat([1, 2], 20),
                             "frame_idx": np.arange(40) * 75,
                             "t": np.tile(np.arange(20) * 3.0 + 1.0, 2), "label": label})
        feats = pd.DataFrame(rng.normal(size=(40, len(FEATURE_NAMES))), columns=list(FEATURE_NAMES))
        feats["ball_speed_after"] = 10.0 * label + rng.normal(scale=4.0, size=40)  # the useful one
        tables.append(pd.concat([keys, feats], axis=1))
        ev = keys.loc[label > 0, ["match_id", "period_id", "t"]].assign(
            label_name=[CLASS_NAMES[c] for c in label[label > 0]])
        ev["t"] += 0.1                                  # the event feed is 0.1 s late
        ev.loc[len(keys)] = [m, 1, 500.0, "pass"]       # one pass per match without a candidate
        events.append(ev)
    data_dir.mkdir(parents=True, exist_ok=True)
    table_file, events_file = rx.DATASET_FILES[variant]
    pd.concat(tables, ignore_index=True).to_parquet(data_dir / table_file, index=False)
    pd.concat(events, ignore_index=True).to_parquet(data_dir / events_file, index=False)


class StandIn:
    """Nearest class mean on `ball_speed_after` plus model-specific noise."""
    NOISE = {"rules": 6.0, "xgboost": 2.0, "tabpfn": 0.0, "tabpfn_full": -1.0}

    def __init__(self, name, seed=0, *, tabpfn_max_context=3000):
        self.name, self.cache_name, self.info = name, f"standin-{name}", {}

    def _x(self, X):
        return (X["ball_speed_after"] + self.NOISE[self.name] * X["ball_z"]).to_numpy()

    def fit(self, X, y):
        x = self._x(X)
        self.means = np.array([x[y == c].mean() if (y == c).any() else np.inf for c in range(4)])
        self.info = {"class_means": self.means.round(1).tolist()}
        return self

    def predict_proba(self, X):
        pred = np.abs(self._x(X)[:, None] - self.means[None, :]).argmin(axis=1)
        proba = np.full((len(X), 4), 0.1)
        proba[np.arange(len(X)), pred] = 0.7
        return proba


def mini_config():
    """A Config whose data, cache, results and log all live in a new temporary directory."""
    root = Path(tempfile.mkdtemp())
    rx.mdl.make_model = StandIn              # from now on every model the module builds is a StandIn
    write_mini_dataset(root / "data")
    return rx.Config(data_dir=root / "data", results_dir=root / "results", cache_dir=root / "cache",
                     log_path=root / "logs" / "experiments.log", repeats=2,
                     row_sizes=(30, 60, None), match_sizes=(1, 2, 3), n_boot=200)


def mini_experiment(models=("rules", "xgboost", "tabpfn"), curves=()):
    """mini_config() plus cached LOMO predictions of `models` and the learning curves in `curves`."""
    cfg = mini_config()
    data = rx.load_variant(cfg, "synced")
    if models:
        rx.run_lomo(cfg, data, models, "lomo")
    for curve in curves:
        rx.run_curve(cfg, data, curve, ("rules", "xgboost", "tabpfn"), f"curve_{curve}")
    return cfg
```

**Seeing the log.** The stage functions report progress through the module's logger `rx.LOG`.
`show_log(cfg)` attaches a handler that prints each message, with the temporary directory
written as `<tmp>` and durations as `<t>` so the output does not change from run to run.
`show_log(cfg, only=...)` prints only the messages that contain one of the given strings. Long
messages are wrapped, with the continuation indented.

```python run
import re
import textwrap


class PrintHandler(logging.Handler):
    def __init__(self, root, only=None):
        super().__init__()
        self.root, self.only = str(root), only

    def emit(self, record):
        msg = record.getMessage().replace(self.root, "<tmp>")
        if self.only and not any(o in msg for o in self.only):
            return
        msg = re.sub(r"\d+\.\d+ ?(s|min)\b", r"<t>\1", msg)
        print(textwrap.fill(f"{record.levelname} {msg}", 106, subsequent_indent="    "))


def show_log(cfg, only=None):
    """Print rx.LOG messages from now on; paths under cfg's temporary root become <tmp>."""
    for h in list(rx.LOG.handlers):
        rx.LOG.removeHandler(h)
    rx.LOG.addHandler(PrintHandler(cfg.data_dir.parent, only))
    rx.LOG.setLevel(logging.INFO)
    rx.LOG.propagate = False
```

## ENTRY _Counts
line: 562
kind: class

A table of event counts per match half, stored in the compact form that makes the bootstrap
fast. The *bootstrap* estimates how much a score depends on which matches happened to be
recorded: it draws match halves at random with replacement, recomputes the score on the drawn
halves, and repeats this 1,000 times. Recomputing a score from 16,000 prediction rows 1,000
times would be slow. `_Counts` avoids that: every half is reduced once to a row of integer
counts, and a resample is then scored by adding up a few rows.

**Input** `units`: one row per match half with the columns `match_id`, `period_id` and any
number of count columns. Such tables come from `_confusion_units` (candidate level, 16 columns
`c0`..`c15`) and `_outcome_units` (end to end, 9 columns such as `pass|tp`).

| Attribute | Content |
| --- | --- |
| `cols` | names of the count columns |
| `mat` | integer matrix, one row per half, one column per count column |
| `idx` | column name → column position in `mat` |
| `frame` | a DataFrame with the single column `_g` = 0, 1, 2, …: the row of `mat` each half owns. This is what `evaluate.bootstrap_ci` resamples |

`len(counts)` is the number of halves, and `counts.total(frame)` adds up the rows of `mat`
that `frame["_g"]` lists.

```python run
show_toy()
data = toy_data()
xgb = toy_result(data, "xgboost", XGB)
units = rx._outcome_units(xgb.outcomes, "")       # end-to-end counts of the pretend xgboost
print()
print(units.to_string(index=False))
```

Half M1/1 reads: 2 passes found and 1 missed (the pass at 300 s), the shot missed, the `other`
event found. Now the compact form, the total over all halves, and the total over one bootstrap
resample in which half 0 was drawn twice and half 1 not at all:

```python run
counts = rx._Counts(units)
print("number of halves :", len(counts))
print("frame['_g']      :", counts.frame["_g"].to_numpy())
print("columns          :", " ".join(counts.cols))
print("halves 0 1 2 3   :", counts.total(counts.frame))

resample = counts.frame.iloc[[0, 0, 3, 2]].reset_index(drop=True)
print("halves 0 0 3 2   :", counts.total(resample))
```

The first total says that over the whole toy set 11 passes were found, 3 pass predictions were
false alarms and 2 passes were missed. The second total is what a metric function sees in one
bootstrap replicate.

**Used by:** `_model_block` and `_paired_block` create the objects; `_cand_metric`,
`_e2e_metric` and `_multi_ci` read them.

## ENTRY _Counts.__init__
line: 571
kind: method

Splits the per-half table into the pieces listed above. The two key columns (`match_id`,
`period_id`) are dropped: after this point a half is only known by its row number, which is
all the bootstrap needs. `_last` starts as `None`; it is the one-entry cache of `total`.

```python run
units = pd.DataFrame({"match_id": ["M1", "M1", "M2"], "period_id": [1, 2, 1],
                      "pass|tp": [20, 25, 18], "pass|fp": [3, 2, 5], "pass|fn": [4, 1, 6]})
print(units.to_string(index=False))

counts = rx._Counts(units)
print("\ncols :", counts.cols)
print("idx  :", counts.idx)
print("mat  :")
print(counts.mat)
print("frame['_g'] :", counts.frame["_g"].tolist(), "  _last :", counts._last)
```

**Used by:** `_model_block` (`_Counts(_confusion_units(...))`, `_Counts(_outcome_units(...))`)
and `_paired_block` (on the merged tables of two models).

## ENTRY _Counts.__len__
line: 578
kind: method

The number of match halves in the table. The callers use it to skip the bootstrap when there is
nothing to resample: a model whose folds contain no labelled event and no predicted event has
an empty end-to-end table.

```python run
units = pd.DataFrame({"match_id": ["M1", "M1", "M2"], "period_id": [1, 2, 1],
                      "pass|tp": [20, 25, 18], "pass|fp": [3, 2, 5], "pass|fn": [4, 1, 6]})
print("three halves  :", len(rx._Counts(units)))

no_outcomes = rx._outcome_units(pd.DataFrame(), "")       # no events and no predictions at all
print("empty table   :", len(rx._Counts(no_outcomes)))
```

**Used by:** `_model_block` (`if len(eu):`) and `_paired_block` (`if len(units) == 0:`).

## ENTRY _Counts.total
line: 581
kind: method

Adds up the count rows of the halves listed in `frame["_g"]` and returns one total per count
column. A half that appears twice in `frame` is counted twice, which is exactly what a bootstrap
resample means.

The result for the last frame seen is kept in `_last`. During the bootstrap several metric
functions (macro F1, pass F1, shot F1, …) are evaluated on the same resampled frame one after
the other, and only the first of them pays for the sum. "Same frame" is tested with `is`
(the very same object), so an equal copy is recomputed.

```python run
units = pd.DataFrame({"match_id": ["M1", "M1", "M2"], "period_id": [1, 2, 1],
                      "pass|tp": [20, 25, 18], "pass|fp": [3, 2, 5], "pass|fn": [4, 1, 6]})
counts = rx._Counts(units)
frame = counts.frame.iloc[[2, 2, 0]].reset_index(drop=True)      # half 2 twice, then half 0

first = counts.total(frame)
print("rows picked    :", frame["_g"].tolist())
print("total tp fp fn :", first, " = 18+18+20, 5+5+3, 6+6+4")
print("same frame again gives the stored array :", counts.total(frame) is first)
copy = frame.copy()
print("an equal copy is summed again           :", counts.total(copy) is not first, counts.total(copy))
```

**Used by:** the functions returned by `_cand_metric` and `_e2e_metric`.

**Watch out:** the cache does not notice if a frame is changed in place after its first use.
The bootstrap never does that: `evaluate.bootstrap_ci` builds a new frame for every replicate.

## ENTRY _cand_metric
line: 593
kind: function

Builds a *metric function* for the bootstrap: a function that takes a frame of resampled match
halves and returns one candidate-level F1 value. With `cls=None` the value is macro F1 over the
four classes; with a class name (`"pass"`) it is the F1 of that class.

**Inputs**

- `counts`: a `_Counts` object made from `_confusion_units`. Its columns are `<prefix>c0` to
  `<prefix>c15`; column `c<4*i + j>` holds how many candidates of true class `i` were predicted
  as class `j` in that half. So `c5` (i = 1, j = 1) counts passes predicted as passes and `c8`
  (i = 2, j = 0) counts shots predicted as `no_event`.
- `prefix`: `""` for one model. `"a|"` or `"b|"` when the table holds two models side by side
  (see `_paired_block`).
- `cls`: `None` or one of `no_event`, `pass`, `shot`, `other`.

**Returns** a function `fn(frame) -> float`; what it computes is described under
`_cand_metric.fn`. The positions of the 16 columns are looked up once here, so each later call
only sums and divides.

```python run
show_toy()
data = toy_data()
xgb = toy_result(data, "xgboost", XGB)
units = rx._confusion_units(xgb.preds, "")
print()
print(units.to_string(index=False))
```

In half M1/1 the pretend xgboost got 2 `no_event` rows right (`c0`), 2 passes right (`c5`),
called the shot `no_event` (`c8`) and got the `other` right (`c15`).

```python run
cu = rx._Counts(units)
macro = rx._cand_metric(cu, "", None)
f1_pass = rx._cand_metric(cu, "", "pass")
print(f"all four halves : macro F1 {macro(cu.frame):.4f}   pass F1 {f1_pass(cu.frame):.4f}")

ref = evaluate.classification_metrics(xgb.preds["label"], xgb.preds["pred"])
print(f"from the 24 rows: macro F1 {ref['macro_f1']:.4f}   pass F1 {ref['per_class']['pass']['f1']:.4f}")

resample = cu.frame.iloc[[0, 0, 3, 2]].reset_index(drop=True)
print(f"halves 0 0 3 2  : macro F1 {macro(resample):.4f}   pass F1 {f1_pass(resample):.4f}")
```

On all halves the metric function reproduces what `evaluate.classification_metrics` computes
from the 24 prediction rows. On the resample (half 0 twice, half 1 left out) the scores change:
this spread over many resamples becomes the confidence interval.

**Used by:** `_model_block` (macro and each of the four classes) and `_paired_block` (macro and
`pass`, once per model).

## ENTRY _cand_metric.fn
line: 596
kind: nested

The metric function that `_cand_metric` returns. For one frame of (resampled) halves it does
this:

1. `counts.total(frame)` sums the 16 confusion counts over the halves in the frame; the result
   is reshaped to a 4 x 4 matrix `conf`, where `conf[i, j]` is the number of candidates of true
   class `i` predicted as `j`.
2. For each class `i`: `tp = conf[i, i]`, `fp` = rest of column `i` (predicted `i`, was something
   else), `fn` = rest of row `i` (was `i`, predicted something else). `evaluate._prf` turns the
   three numbers into precision, recall and F1, with 0 for an empty denominator.
3. It returns the mean of the four F1 values, or the F1 of the requested class.

The block below repeats these steps outside the closure, on all four halves of the toy set.

```python run
data = toy_data()
xgb = toy_result(data, "xgboost", XGB)
cu = rx._Counts(rx._confusion_units(xgb.preds, ""))
pos = [cu.idx[f"c{c}"] for c in range(16)]

# a copy of the body of fn, with prints
conf = cu.total(cu.frame)[pos].reshape(4, 4)
print("conf (rows: true class, columns: predicted class)")
print(conf)
f1s = []
for i, name in enumerate(CLASS_NAMES):
    tp = conf[i, i]
    fp = conf[:, i].sum() - tp
    fn = conf[i, :].sum() - tp
    f1s.append(evaluate._prf(tp, fp, fn)[2])
    print(f"{name:<9} tp {tp:>2}  fp {fp}  fn {fn}  F1 = {2 * tp}/{2 * tp + fp + fn} = {f1s[-1]:.4f}")
print(f"macro F1 = mean of the four = {np.mean(f1s):.4f}")
print("fn says:", round(rx._cand_metric(cu, "", None)(cu.frame), 4))
```

Pass has 11 hits and no miss, but three other candidates were called a pass (one `no_event`,
two `other`), so its F1 is 22/25. The two rare classes pull the macro value down to 0.73.

**Used by:** `evaluate.bootstrap_ci`, which calls it once on the original halves and once per
replicate (through `_multi_ci.primary`), and directly by `_paired_block` for the two models'
own values.

## ENTRY _e2e_metric
line: 607
kind: function

Builds a metric function for the bootstrap that returns an *end-to-end* F1: how well the
labelled events of the event feed were found, counting events that never became a candidate as
misses. With `cls=None` the value is macro F1 over the three event classes `pass`, `shot`,
`other`; with a class name it is the F1 of that class. (`no_event` has no end-to-end score:
there is no list of "non-events" to find.)

**Inputs**

- `counts`: a `_Counts` object made from `_outcome_units`. Its columns are
  `<prefix><class>|tp`, `<prefix><class>|fp`, `<prefix><class>|fn` for the three event classes.
- `prefix`: `""` for one model, `"a|"` / `"b|"` in a two-model table.
- `cls`: `None`, `"pass"`, `"shot"` or `"other"`.

**Returns** `fn(frame) -> float`, see `_e2e_metric.fn`.

```python run
show_toy()
data = toy_data()
xgb = toy_result(data, "xgboost", XGB)
units = rx._outcome_units(xgb.outcomes, "")
print()
print(units.to_string(index=False))

eu = rx._Counts(units)
fns = {name: rx._e2e_metric(eu, "", cls)
       for name, cls in (("macro", None), ("pass", "pass"), ("shot", "shot"), ("other", "other"))}
resample = eu.frame.iloc[[0, 0, 3, 2]].reset_index(drop=True)
print()
print("all four halves :", {n: round(f(eu.frame), 4) for n, f in fns.items()})
print("halves 0 0 3 2  :", {n: round(f(resample), 4) for n, f in fns.items()})
```

Over all halves the pass counts are tp 11, fp 3, fn 2, so pass F1 = 22/27 = 0.8148. Macro F1 is
the mean of 0.8148, 0.6667 and 0.5. In the resample the one found shot (half 2) appears once and
the missed shot (half 0) twice, so shot F1 drops to 2/4.

**Used by:** `_model_block` (macro and each event class) and `_paired_block` (macro and `pass`,
once per model).

## ENTRY _e2e_metric.fn
line: 611
kind: nested

The metric function that `_e2e_metric` returns. It sums the per-half counts of the halves in
the frame (`counts.total(frame)`), picks the `tp`, `fp`, `fn` totals of each requested class,
turns each triple into an F1 with `evaluate._prf`, and returns the mean. For a single class the
"mean" is over one value.

The block repeats the steps for the pretend xgboost on all four toy halves.

```python run
data = toy_data()
xgb = toy_result(data, "xgboost", XGB)
eu = rx._Counts(rx._outcome_units(xgb.outcomes, ""))

# a copy of the body of fn, with prints
tot = eu.total(eu.frame)
f1s = []
for c in EVENT_CLASSES:
    tp, fp, fn = (tot[eu.idx[f"{c}|{o}"]] for o in ("tp", "fp", "fn"))
    f1s.append(evaluate._prf(tp, fp, fn)[2])
    print(f"{c:<6} tp {tp:>2}  fp {fp}  fn {fn}  F1 = {2 * tp}/{2 * tp + fp + fn} = {f1s[-1]:.4f}")
print(f"macro F1 = {np.mean(f1s):.4f}")
print("fn says :", round(rx._e2e_metric(eu, "", None)(eu.frame), 4))
```

Compare with the candidate level (`_cand_metric.fn`), where pass F1 was 22/25: end to end the
two passes without a candidate add two misses, so the same predictions score 22/27.

**Used by:** `evaluate.bootstrap_ci` (through `_multi_ci.primary`) and `_paired_block`.

## ENTRY _diff
line: 618
kind: function

Combines two metric functions into one that returns their difference, `a(frame) - b(frame)`.
Both are evaluated on the same frame. This is what makes a model comparison *paired*: in every
bootstrap replicate both models are scored on the same resampled match halves, so a half that is
hard for every model lowers both scores and mostly cancels in the difference.

```python run
show_toy()
data = toy_data()
xgb, tab = toy_result(data, "xgboost", XGB), toy_result(data, "tabpfn", TAB)
both = rx._Counts(rx._merge_units(rx._outcome_units(tab.outcomes, "a|"),
                                  rx._outcome_units(xgb.outcomes, "b|")))
f_tab = rx._e2e_metric(both, "a|", "pass")
f_xgb = rx._e2e_metric(both, "b|", "pass")
d = rx._diff(f_tab, f_xgb)

resample = both.frame.iloc[[0, 0, 3, 2]].reset_index(drop=True)
print()
for label, frame in (("all four halves", both.frame), ("halves 0 0 3 2", resample)):
    print(f"{label:<16} tabpfn {f_tab(frame):.4f}  xgboost {f_xgb(frame):.4f}"
          f"  difference {d(frame):+.4f}")
```

The pretend tabpfn finds 9 of the 13 passes with 2 false alarms (F1 18/24 = 0.75), the pretend
xgboost 11 with 3 false alarms (22/27). On the resample both scores move, and the difference
moves less than either score.

**Used by:** `_paired_block`, which bootstraps the difference with `_multi_ci`.

## ENTRY _multi_ci
line: 622
kind: function

Computes bootstrap confidence intervals for several metrics in one pass. For each metric it
returns the value on the real data (`point`) and a 95 % interval (`ci95`): the range that holds
the middle 95 % of the values obtained by scoring 1,000 random resamples of the match halves.
Halves are resampled as whole units because candidates within one half are not independent of
each other (same teams, same weather, same tracking quality).

**Inputs**

- `counts`: a `_Counts` object; its `frame` is what gets resampled.
- `fns`: metric name → metric function (from `_cand_metric`, `_e2e_metric` or `_diff`).
- `cfg`: only `cfg.n_boot` is used (1,000 in the full run). The seed is the module constant
  `BOOT_SEED = 0` and the interval level comes from `ALPHA = 0.05`.

**Returns** a dict: metric name → `{"point", "ci95": [lo, hi], "n_halves", "n_failed"}`.
`n_failed` counts replicates where the metric was NaN (they are left out of the percentiles; the
metric functions of this module never return NaN).

**How it works.**

1. It wraps all metric functions in one function, `primary` (see `_multi_ci.primary`), that
   evaluates every metric on a frame, stores the values and returns the first.
2. It hands `primary` to `evaluate.bootstrap_ci` with `group_cols=("_g",)`. That function calls
   it once on the original frame and then once per replicate, each time on a frame of `n` halves
   drawn with replacement from the `n` halves.
3. The stored values form a table with `1 + n_boot` rows. Row 0 holds the point values. From the
   other rows it takes, per metric, the 2.5th and 97.5th percentile.
4. It asserts that the first metric's point and interval equal what `bootstrap_ci` itself
   returned.

Doing all metrics in one pass has two effects: the resamples are drawn once, and every metric
sees the same resamples.

The first block replays the first five replicates by hand, with the same random generator
`bootstrap_ci` uses, for the end-to-end scores of the pretend xgboost.

```python run
show_toy()
data = toy_data()
xgb = toy_result(data, "xgboost", XGB)
eu = rx._Counts(rx._outcome_units(xgb.outcomes, ""))
fns = {"macro": rx._e2e_metric(eu, "", None), "pass": rx._e2e_metric(eu, "", "pass"),
       "shot": rx._e2e_metric(eu, "", "shot")}

print()
print("point        halves [0 1 2 3]", {n: round(f(eu.frame), 3) for n, f in fns.items()})
rng = np.random.default_rng(rx.BOOT_SEED)
for b in range(5):
    draw = rng.integers(0, 4, size=4)                      # 4 halves drawn from 4, with replacement
    frame = eu.frame.iloc[draw].reset_index(drop=True)
    print(f"replicate {b}  halves {draw}", {n: round(f(frame), 3) for n, f in fns.items()})
```

The two shots sit in halves 0 (missed) and 2 (found). A replicate without half 2 has shot F1 = 0,
one without half 0 has shot F1 = 1. Now the real call with 1,000 replicates:

```python run
out = rx._multi_ci(eu, fns, rx.Config(n_boot=1000))
for name, r in out.items():
    print(f"{name:<6} point {r['point']:.4f}  ci95 [{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}]"
          f"  n_halves {r['n_halves']}  n_failed {r['n_failed']}")

print()
for name, f in fns.items():                                # one bootstrap per metric gives the same
    r = evaluate.bootstrap_ci(eu.frame, f, group_cols=("_g",), n_boot=1000, seed=rx.BOOT_SEED)
    print(f"{name:<6} separate bootstrap_ci call: [{r['lo']:.4f}, {r['hi']:.4f}]")
```

With only four halves and two shots the shot interval covers everything from 0 to 1, and the
macro interval is wide as well. Pass, with 13 events spread over all halves, is much tighter.
The full run has 14 halves and thousands of events, and its intervals are a few hundredths
wide. Three separate `bootstrap_ci` calls give the same intervals because each starts from the
same seed; `_multi_ci` gets them from one set of draws.

**Used by:** `_model_block` (candidate level and end to end, one call each) and `_paired_block`
(on differences).

**Watch out:** the checks in step 4 are `assert` statements, so they vanish under `python -O`.

## ENTRY _multi_ci.primary
line: 634
kind: nested

The function `_multi_ci` passes to `evaluate.bootstrap_ci` as "the metric". `bootstrap_ci` can
bootstrap one number per call. `primary` satisfies that interface and smuggles the other metrics
along: on every frame it evaluates all metric functions, appends the list of values to `record`
(a list in the enclosing function) and returns only the first value. After the bootstrap,
`record` has one row for the original data followed by one row per replicate.

The block uses a copy of the function with 6 replicates so the whole record fits on screen.

```python run
data = toy_data()
xgb = toy_result(data, "xgboost", XGB)
eu = rx._Counts(rx._outcome_units(xgb.outcomes, ""))
fns = {"macro": rx._e2e_metric(eu, "", None), "pass": rx._e2e_metric(eu, "", "pass"),
       "shot": rx._e2e_metric(eu, "", "shot")}
names = list(fns)
record = []


def primary(frame):                      # copy of the nested function
    values = [fns[n](frame) for n in names]
    record.append(values)
    return values[0]


res = evaluate.bootstrap_ci(eu.frame, primary, group_cols=("_g",), n_boot=6, seed=rx.BOOT_SEED)
print("columns:", names)
print(np.array(record))
print("bootstrap_ci saw only the first column:")
print({k: round(v, 4) for k, v in res.items()})
```

Row 0 is the point estimate (macro 0.6605, pass 0.8148, shot 0.6667); rows 1 to 6 are the six
replicates. `_multi_ci` takes the percentiles of each column from row 1 on.

**Used by:** `_multi_ci` only.

## ENTRY _merge_units
line: 659
kind: function

Puts the per-half count tables of two models side by side, so that one bootstrap draw of halves
scores both. The two tables are joined on `(match_id, period_id)` with an outer join: a half
that only one table has is kept, and its missing counts become 0. All count columns come back
as integers.

The two inputs must use different column prefixes (`"a|"` and `"b|"`), otherwise the column
names would clash.

```python run
a = pd.DataFrame({"match_id": ["M1", "M1"], "period_id": [1, 2],
                  "a|pass|tp": [5, 7], "a|pass|fp": [1, 0]})
b = pd.DataFrame({"match_id": ["M1", "M2"], "period_id": [2, 1],
                  "b|pass|tp": [6, 4], "b|pass|fp": [2, 3]})
print(a.to_string(index=False), "\n")
print(b.to_string(index=False), "\n")
print(rx._merge_units(a, b).to_string(index=False))
```

Half M1/2 is in both tables. M1/1 is only in `a` and M2/1 only in `b`; their missing counts are
filled with 0. In practice both models are compared on the same folds, so the halves normally
agree. A half can still be missing on one side of an end-to-end table when it has no labelled
event and only one model predicted an event there.

**Used by:** `_paired_block` (once for the confusion counts, once for the end-to-end counts).


## ENTRY ModelResult
line: 667
kind: class

Everything the report needs about one model on one label variant, collected from the cache in
one place: its pooled leave-one-match-out predictions, which labelled events those predictions
found or missed, and which folds exist. A plain dataclass without methods.

| Field | Content |
| --- | --- |
| `name` | model name as the report uses it: `rules`, `xgboost`, `tabpfn`, `tabpfn_full` |
| `cache_name` | the model's file-name stem in the cache, e.g. `xgboost-g…-s0` (here `standin-xgboost`) |
| `preds` | one row per candidate of the finished folds: keys, `label`, `fold`, `proba_<class>`, `pred`, `pred_name`, `fit_seconds` |
| `outcomes` | `evaluate.match_events_to_predictions` output: one row per labelled event (`tp` / `fn`) and per unmatched predicted event (`fp`) |
| `folds_done` | held-out matches with a valid cached fold, in table order |
| `folds_missing` | the other matches of the table |
| `infos` | match → what the model chose when trained without that match (rule thresholds, XGBoost settings) |

```python run
data = toy_data()
res = toy_result(data, "xgboost", XGB)          # SETUP builds a ModelResult by hand
print(res.name, res.cache_name, res.folds_done, res.folds_missing, res.infos)
cols = ["match_id", "period_id", "t", "label", "pred", "pred_name", "proba_pass", "fit_seconds"]
print(res.preds[cols].head(3).to_string(index=False))
print(res.outcomes.head(3).to_string(index=False))
```

**Used by:** `_model_result` creates it; `_model_block`, `_paired_block`, `_error_report` and
`_run_config` read it; `_lomo_report` returns them per variant and model.

## ENTRY _model_result
line: 677
kind: function

Reads one model's cached leave-one-match-out predictions for one label variant and builds its
`ModelResult`. It never fits anything. Returns `None` when no valid fold is cached. A cached
fold is *valid* when its file exists and its rows and fingerprint (a hash of the keys, labels
and features) still match the current dataset; folds left over from an older dataset are
ignored.

**How it works.**

1. `_valid_cached_folds` lists the valid folds; none means `None`.
2. `load_lomo_predictions` loads their predictions in dataset order.
3. `folds_done` = matches of the table (in table order) that have a valid fold.
4. The labelled events are restricted to those matches and matched to the predicted events
   with the variant's tolerance (0.5 s for `synced`, 1.0 s for `rawclock`). Events of matches
   without predictions are left out, so a partial model is not punished for folds it has not run.
5. For each finished fold it reads `<cache_name>__<match>.info.json` and keeps the model's
   `info` if the file parses and carries the current fingerprint.

The example fills a miniature cache for `xgboost` (stand-in model, see SETUP) and then deletes
the fold of match `M3`.

```python run
cfg = mini_experiment(models=("xgboost",))
data = rx.load_variant(cfg, "synced")
cache = cfg.cache_dir / "lomo_synced"
print("cached:", sorted(p.stem for p in cache.glob("*.parquet")))
(cache / "standin-xgboost__M3.parquet").unlink()

res = rx._model_result(cfg, data, "xgboost")
print("folds_done   :", res.folds_done, " folds_missing:", res.folds_missing)
print("preds        :", len(res.preds), "rows of", len(data.table),
      "; matches", res.preds["match_id"].unique().tolist())
print("events used  :", len(res.outcomes.query("outcome != 'fp'")), "of", len(data.events))
print("infos['M1']  :", res.infos["M1"])
print("tabpfn       :", rx._model_result(cfg, data, "tabpfn"))
```

The model has 3 of 4 folds, so its predictions cover 120 of the 160 rows and only the events of
`M1`, `M2`, `M4` are scored. `infos` holds what the stand-in learned (its four class means).
`tabpfn` has nothing cached and gives `None`.

**Used by:** `_lomo_report`, once per planned model and variant.

## ENTRY _model_block
line: 704
kind: function

Turns one `ModelResult` into the JSON block `lomo_metrics.json` holds per model: candidate-level
and end-to-end scores with bootstrap intervals, the confusion matrix, per-fold scores and the
total fit time. This is where the headline numbers of the README come from.

**How it works.**

1. Candidate level: `evaluate.classification_metrics` on all pooled rows gives precision,
   recall, F1 and support per class, accuracy and the 4 x 4 confusion matrix.
2. End to end: `evaluate.metrics_from_outcomes` on the outcomes gives `tp`, `fp`, `fn` and F1
   per event class.
3. Both are reduced to per-half counts (`_confusion_units`, `_outcome_units`) and bootstrapped
   with `_multi_ci`: macro F1 plus every class, `cfg.n_boot` replicates. Assertions check that
   the bootstrap's point values equal the values of steps 1 and 2.
4. Each class block gets its `f1_ci95`; the end-to-end intervals stay `None` if there are no
   outcomes at all.
5. Per fold (held-out match): candidate macro F1, end-to-end macro F1, rows, labelled events
   (`tp` + `fn`) and the fit time stored in the predictions.

| Key | Content |
| --- | --- |
| `cache_name`, `complete`, `n_folds_done`, `folds_done`, `folds_missing` | which folds exist |
| `candidate` | `macro_f1`, `macro_f1_ci95`, `accuracy`, `n`, `per_class`, `confusion`, `confusion_note` |
| `end_to_end` | `tolerance_s`, `macro_f1`, `macro_f1_ci95`, `n_events`, `per_class` (with `tp`/`fp`/`fn`) |
| `per_fold` | match → the five numbers of step 5 |
| `fit_seconds_total` | sum of the per-fold fit times |

On the toy set (pretend xgboost, 200 bootstrap replicates):

```python run
show_toy()
data = toy_data()
block = rx._model_block(rx.Config(n_boot=200), data, toy_result(data, "xgboost", XGB))
j = rx._jsonable(block)                       # rounded to 4 decimals, as written to the file
print({k: j[k] for k in ("cache_name", "complete", "folds_done", "fit_seconds_total")})
c = j["candidate"]
print("candidate  macro_f1", c["macro_f1"], c["macro_f1_ci95"], " accuracy", c["accuracy"], " n", c["n"])
print("           pass    ", c["per_class"]["pass"])
print("           confusion", c["confusion"])
e = j["end_to_end"]
print("end_to_end macro_f1", e["macro_f1"], e["macro_f1_ci95"], " n_events", e["n_events"])
print("           shot    ", {k: e["per_class"]["shot"][k] for k in ("tp", "fp", "fn", "f1", "f1_ci95")})
for m, f in j["per_fold"].items():
    print("per_fold", m, str(f).replace("'", "").replace("_macro_f1", ""))
```

The candidate numbers repeat those worked out by hand under `_cand_metric.fn` (macro 0.73,
pass F1 22/25 = 0.88); end to end the macro F1 is 0.6605 as under `_e2e_metric.fn`. With only
four halves and two shots the shot interval spans 0 to 1. `n_events` is 18: 16 labelled
candidates plus the two passes at 300 s. Fold `M1` holds 9 of them.

The same block of the real run, `tabpfn` on the synced labels (from `results/lomo_metrics.json`):

```python run
real = json.loads(Path("results/lomo_metrics.json").read_text())["variants"]["synced"]["models"]["tabpfn"]
print("complete", real["complete"], " folds", real["n_folds_done"], " fit_seconds_total", real["fit_seconds_total"])
print("candidate  macro_f1", real["candidate"]["macro_f1"], real["candidate"]["macro_f1_ci95"],
      " n", real["candidate"]["n"])
print("end_to_end macro_f1", real["end_to_end"]["macro_f1"], real["end_to_end"]["macro_f1_ci95"],
      " n_events", real["end_to_end"]["n_events"])
for c in EVENT_CLASSES:
    b = real["end_to_end"]["per_class"][c]
    print(f"  {c:<6} tp {b['tp']:>5}  fp {b['fp']:>4}  fn {b['fn']:>5}  f1 {b['f1']}  ci95 {b['f1_ci95']}")
```

With 14 halves and 9,316 events the intervals are a few hundredths wide. End to end, `other` is
almost never found (86 of 3,083).

**Used by:** `_lomo_report`, once per model and variant with cached folds.

**Watch out:** the per-fold `fit_seconds` is read from the first prediction row of the fold;
every row of a fold carries the same value, so this is the fold's fit time.

## ENTRY _paired_block
line: 774
kind: function

Compares two models directly: model `a` minus model `b`, with a bootstrap interval for the
difference. Two separate intervals overlap even when one model is better on almost every match
half; a *paired* interval scores both models on the same resampled halves, so the variation
that comes from the halves themselves cancels (see `_diff`). If the interval excludes 0, the
difference is larger than what the choice of matches explains.

**How it works.**

1. `common` = folds both models have. Predictions and outcomes of both are restricted to them.
2. The per-half counts of `a` (prefix `a|`) and `b` (prefix `b|`) are joined into one table
   per level (`_merge_units`), so one draw of halves scores both.
3. For each level (`candidate`, `end_to_end`) and each metric (macro F1, pass F1) it builds the
   two metric functions and bootstraps their difference with `_multi_ci`.
4. Each entry holds both models' values on all halves, the `difference`, its `ci95` and
   `n_halves`. A level without any half (no events at all) gets `None`.

```python run
show_toy()
data = toy_data()
tab, xgb = toy_result(data, "tabpfn", TAB), toy_result(data, "xgboost", XGB)
out = rx._jsonable(rx._paired_block(rx.Config(n_boot=1000), tab, xgb))
print()
print(out["comparison"], out["folds"])
for k in ("candidate_macro_f1", "candidate_pass_f1", "end_to_end_macro_f1", "end_to_end_pass_f1"):
    r = out[k]
    print(f"{k:<20} tabpfn {r['tabpfn']:.4f}  xgboost {r['xgboost']:.4f}  difference {r['difference']:+.4f}"
          f"  ci95 {r['ci95']}  n_halves {r['n_halves']}")
```

End to end, the pretend tabpfn loses on passes by 0.75 - 0.8148 = -0.065. Its interval, from
four halves, still reaches 0. The real run's pair (from `results/lomo_metrics.json`), 14 halves:

```python run
real = json.loads(Path("results/lomo_metrics.json").read_text())["variants"]["synced"]["paired"]
for pair in ("tabpfn_minus_xgboost", "tabpfn_full_minus_tabpfn"):
    for k in ("candidate_macro_f1", "end_to_end_macro_f1"):
        r = real[pair][k]
        print(f"{pair:<25} {k:<20} difference {r['difference']:+.4f}  ci95 {r['ci95']}")
```

Every interval contains 0: on these seven matches TabPFN and XGBoost score the same within the
precision the data allow.

**Used by:** `_lomo_report`, for each pair in `PAIRED_LOMO` (`tabpfn`−`xgboost`,
`tabpfn_full`−`tabpfn`, `tabpfn_full`−`xgboost`) whose two models both have cached folds.

## ENTRY _dataset_block
line: 805
kind: function

A summary of the data one label variant is scored on, written at the top of each variant in
`lomo_metrics.json` so a reader can see what the scores refer to: files, row and match counts,
candidates per class, labelled events per class and the matching tolerance.

```python run
show_toy()
for k, v in rx._dataset_block(toy_data()).items():
    print(f"{k:<17}", v)
```

The toy set has 24 candidates (8 `no_event`, 11 `pass`, 2 `shot`, 3 `other`) and 18 labelled
events: one per labelled candidate plus the two unreachable passes. The real file:

```python run
real = json.loads(Path("results/lomo_metrics.json").read_text())["variants"]["synced"]["dataset"]
for k, v in real.items():
    print(f"{k:<15}", str(v).replace("'", "").replace(" ", ""))
```

**Used by:** `_lomo_report`, once per variant whose files exist.

## ENTRY _lomo_report
line: 827
kind: function

Builds the whole content of `results/lomo_metrics.json` from the cache, and also returns the
`ModelResult` objects so that the error analysis and the run configuration can reuse them
without reading the cache again.

**Inputs** `datas`: variant → `VariantData`, or `None` when that variant's files are missing.
`missing`: a list the function appends to; each entry is a short note on something the full plan
expects but the cache does not have yet (`report` copies the list into every result file).

**Returns** `(payload, results)`: the JSON payload, and `results[variant][model]` → `ModelResult`.

**How it works.**

1. The header: a long `description` of the file, the class names, the bootstrap settings
   (`n_boot`, `seed` = `BOOT_SEED`, unit = match half) and `smoke`.
2. For each variant (`synced`, `rawclock`): a missing variant adds
   `lomo/<variant>: dataset files missing` and is skipped. Otherwise `_dataset_block`, then for
   each model in `PLANNED_LOMO[variant]` (`synced`: rules, xgboost, tabpfn, tabpfn_full;
   `rawclock`: the first three) `_model_result` and `_model_block`. A model without folds is
   left out and noted; a model with some folds is reported and its missing folds are noted.
3. For each pair in `PAIRED_LOMO` whose two models are present: `_paired_block`.

The miniature experiment below has three models cached, no `tabpfn_full` and no `rawclock` files.

```python run
cfg = mini_experiment(models=("rules", "xgboost", "tabpfn"))
datas = {v: rx.load_variant(cfg, v) for v in rx.VARIANTS}
print("datas:", {v: d is not None for v, d in datas.items()})
missing = []
payload, results = rx._lomo_report(cfg, datas, missing)

print("missing  :", missing)
print("keys     :", list(payload))
print("bootstrap:", {k: v for k, v in payload["bootstrap"].items() if k != "unit"})
syn = payload["variants"]["synced"]
print("synced   :", list(syn), "; paired:", list(syn["paired"]))
for name, b in syn["models"].items():
    print(f"  {name:<8} candidate macro F1 {b['candidate']['macro_f1']:.3f} {np.round(b['candidate']['macro_f1_ci95'], 3)}"
          f"  end to end {b['end_to_end']['macro_f1']:.3f}")
print("results  :", {v: list(r) for v, r in results.items()})
```

Of the three planned pairs only `tabpfn_minus_xgboost` is possible. The stand-in `tabpfn` reads
the useful feature without noise and scores best, `rules` has the most noise and scores worst.
The committed file of the real run has every model, pair and variant, and `missing` is empty:

```python run
real = json.loads(Path("results/lomo_metrics.json").read_text())
print("missing:", real["missing"], " smoke:", real["smoke"], " n_boot:", real["bootstrap"]["n_boot"])
for v, vb in real["variants"].items():
    print(v, "models:", list(vb["models"]))
    print(v, "paired:", list(vb["paired"]))
```

**Used by:** `report`.

## ENTRY _curve_report
line: 877
kind: function

Builds the content of `results/learning_curve.json`. A *learning curve* trains a model on more
and more data and scores it on one held-out match each time: by number of training rows (curve
`rows`, sizes such as 100, 300, …, `None` = all rows of the six training matches) or by number of
training matches (curve `matches`, 1 to 6). Each (model, curve, repeat, size) is one *point*; a
*repeat* draws a different held-out match and training subset. The points are cached in JSON
lines files by `run_curve`; this function only reads them.

**How it works**, per variant with data:

1. For each curve and each of `rules`, `xgboost`, `tabpfn`: read the model's cached points
   (`_cached_curve_rows`, which keeps only points of the current dataset and seed) and keep the
   *planned* ones (`_planned_curve_rows`: repeat below `cfg.repeats`, size in the configured
   sizes). Points left out are counted in `repeats_cached_beyond_planned`. For `synced`, a
   model with fewer points than `repeats x sizes` is noted in `missing`.
2. Each kept point becomes a row: the columns of `evaluate.LEARNING_CURVE_COLUMNS`, `model` set to
   the plain name (the cache name moves to `model_cache_name`) and `size`.
3. `summary`: mean, standard deviation (ddof 1) and count of macro F1 per model, curve and size
   (`evaluate.summarise_learning_curve`).
4. `summary_common_repeats`: the same, restricted to the repeats all models have
   (`_common_repeat_summary`).
5. `paired_tabpfn_minus_xgboost`: per curve and size, the difference of the two models' macro
   F1 on identical splits (same repeat and size), its mean and standard deviation, and in how
   many repeats TabPFN was better (`n_tabpfn_wins`) or equal (`n_ties`).

A variant without any cached point is left out of `variants`.

The example caches the `matches` curve (sizes 1, 2, 3 training matches, 2 repeats) of the three
stand-in models, but not the `rows` curve.

```python run
cfg = mini_experiment(models=(), curves=("matches",))
datas = {v: rx.load_variant(cfg, v) for v in rx.VARIANTS}
missing = []
out = rx._curve_report(cfg, datas, missing)
print("missing:", *missing, sep="\n  ")
print("sizes:", out["sizes"], " repeats_planned:", out["repeats_planned"],
      " beyond:", out["repeats_cached_beyond_planned"])
v = out["variants"]["synced"]
print("models:", v["models"])
print("rows:", len(v["rows"]))
row = v["rows"][0]
print("first row:", {k: row[k] for k in ("model", "curve", "repeat", "size", "test_match")})
print("          ", {"n_train_rows": row["n_train_rows"], "macro_f1": round(row["macro_f1"], 3)})
print("\nsummary")
print(pd.DataFrame(v["summary"]).round(3).to_string(index=False))
print("\npaired_tabpfn_minus_xgboost")
print(pd.DataFrame(v["paired_tabpfn_minus_xgboost"]).round(3).to_string(index=False))
```

Each model has 2 repeats x 3 sizes = 6 points, 18 rows in all; the `rows` curve is reported as
missing for all three models. Reporting with `repeats=1` drops the second repeat and counts the
dropped points:

```python run
cfg = mini_experiment(models=(), curves=("matches",))
datas = {v: rx.load_variant(cfg, v) for v in rx.VARIANTS}
out = rx._curve_report(replace(cfg, repeats=1), datas, [])
print("rows:", len(out["variants"]["synced"]["rows"]), " beyond:", out["repeats_cached_beyond_planned"])
```

The real file has 10 repeats of every point:

```python run
real = json.loads(Path("results/learning_curve.json").read_text())
print("repeats_planned", real["repeats_planned"], " sizes", real["sizes"], " missing", real["missing"])
s = pd.DataFrame(real["variants"]["synced"]["summary"])
print(s.loc[s["curve"] == "rows", ["model", "size", "n_train_rows_mean", "macro_f1_mean",
                                   "macro_f1_std", "n"]].to_string(index=False))
```

**Used by:** `report`.

## ENTRY _planned_curve_rows
line: 966
kind: function

Filters cached learning-curve points to those the current configuration asks for: repeat number
below `cfg.repeats` and size among the configured sizes of that curve (`cfg.row_sizes` or
`cfg.match_sizes`). The cache can hold more, for example after an earlier run with more repeats
or other sizes; the report then shows exactly the planned set. The size of a row is
`n_train_rows_requested` for curve `rows` (`None` = all rows) and `n_train_matches` for
curve `matches`.

```python run
cfg = rx.Config(repeats=2, row_sizes=(100, None))
rows = [{"repeat": r, "n_train_rows_requested": s, "n_train_matches": 6}
        for r, s in [(0, 100), (0, None), (0, 300), (1, 100), (1, None), (2, 100)]]
for r in rows:
    print(r)
print("kept:")
for r in rx._planned_curve_rows(cfg, rows, "rows"):
    print(r)
```

Size 300 is not configured and repeat 2 is not below 2, so those two rows are dropped.

**Used by:** `_curve_report`.

## ENTRY _common_repeat_summary
line: 974
kind: function

Summarises the learning-curve points (mean, standard deviation, count of macro F1) using only
the repeats that every model of a curve has finished for that size. During a partial run one
model may have 3 repeats of a point and another only 2; comparing their means would compare
different held-out matches. Here each model is averaged over the same repeats.

**Input** `df`: the report's curve rows (columns of `evaluate.LEARNING_CURVE_COLUMNS` plus
`size`). **Returns** a list of records like `summary` (`model`, `curve`, `size`,
`n_train_rows_mean`, `macro_f1_mean`, `macro_f1_std`, `n`) with one more key, `repeats`: the
repeats used.

**How it works.** For each curve, the models present are those with any row in it. For each size
the common repeats are the intersection of the repeat sets of those models. Rows outside the
common repeats are dropped, the rest go through `evaluate.summarise_learning_curve`. A size where
some model has no repeat at all has an empty intersection and disappears from the summary.

```python run
def point(model, repeat, size, f1):
    rec = dict.fromkeys(evaluate.LEARNING_CURVE_COLUMNS)
    rec.update(model=model, curve="matches", seed=0, repeat=repeat, n_train_matches=size,
               n_train_rows=2000 * size, macro_f1=f1, size=size)
    return rec


df = pd.DataFrame([point("rules", 0, 1, 0.50), point("rules", 1, 1, 0.60), point("rules", 2, 1, 0.70),
                   point("rules", 0, 2, 0.55), point("rules", 1, 2, 0.65),
                   point("tabpfn", 0, 1, 0.58), point("tabpfn", 1, 1, 0.62),
                   point("tabpfn", 0, 2, 0.66),
                   point("rules", 0, 3, 0.60)])
print(df[["model", "size", "repeat", "macro_f1"]].to_string(index=False))
cols = ["model", "size", "macro_f1_mean", "n"]
print("\nsummary over each model's own repeats")
print(evaluate.summarise_learning_curve(df[list(evaluate.LEARNING_CURVE_COLUMNS)])[cols].to_string(index=False))
print("\n_common_repeat_summary")
print(pd.DataFrame(rx._common_repeat_summary(df))[[*cols, "repeats"]].to_string(index=False))
```

For size 1, `rules` has repeats 0, 1, 2 and `tabpfn` 0, 1, so the common summary averages `rules`
over 0.50 and 0.60 only (0.55 instead of 0.60). Size 2 keeps repeat 0. Size 3 only exists for
`rules`, so it has no common repeat and is left out.

**Used by:** `_curve_report` (key `summary_common_repeats`).

## ENTRY _error_report
line: 1003
kind: function

Builds `results/error_analysis.json`: where XGBoost and TabPFN disagree on the synced
leave-one-match-out predictions. Every candidate of the folds both models have falls into one of
four groups: `both_right`, `only_xgboost_right`, `only_tabpfn_right`, `both_wrong`. The report
counts the groups (overall and per true class), lists the most frequent disagreements, shows
which features distinguish the rows one model gets right and the other wrong, and draws example
rows.

**How it works.**

1. Without synced data or without both models' predictions it notes the gap in `missing` and
   returns `{"available": False}` with the description.
2. The two prediction tables are joined on the keys (`match_id`, `period_id`, `frame_idx`, `t`)
   and restricted to the common folds; the features are joined from the dataset table.
3. Two boolean arrays, "xgboost right" and "tabpfn right", give the four groups.
4. `table_2x2`: group sizes over all rows; `table_2x2_by_true_class`: the same within each true
   class (via the nested `table2x2`).
5. `top_disagreement_triples`: the 15 most frequent (true, xgboost, tabpfn) class triples among
   rows where the two predictions differ.
6. `feature_shift`, for the two "only one right" groups: per feature
   `(group mean - overall mean) / overall std`, a *standardised difference* (how many standard
   deviations the group sits away from all rows). The 8 largest in absolute value (`TOP_FEATURES`)
   are kept; features with zero spread give NaN and sort last.
7. `examples`: up to 10 rows per group (`N_EXAMPLES`), drawn with seed `cfg.seed`, with both
   models' predicted classes and probabilities.

On the toy set (two pretend models, see SETUP):

```python run
show_toy()
data = toy_data()
results = {"synced": {"xgboost": toy_result(data, "xgboost", XGB),
                      "tabpfn": toy_result(data, "tabpfn", TAB)}}
out = rx._jsonable(rx._error_report(rx.Config(), {"synced": data}, results, []))
print()
print({k: out[k] for k in ("available", "folds", "n_rows", "agreement_rate")})
print("accuracy:", out["accuracy"])
print("table_2x2:", out["table_2x2"])
for c, t in out["table_2x2_by_true_class"].items():
    print(f"  {c:<9}", t)
print("top_disagreement_triples:")
for t in out["top_disagreement_triples"]:
    print("  ", t)
```

Reading the digit strings column by column: the models disagree on 8 of 24 candidates. In M1/1
the shot is right for tabpfn only and the closing `other` for xgboost only. In M1/2 the first
pass is right for xgboost only, and the `other` is wrong for both (xgboost says pass, tabpfn
`no_event`): that is the single `both_wrong` row. The other parts of the report:

```python run
data = toy_data()
results = {"synced": {"xgboost": toy_result(data, "xgboost", XGB),
                      "tabpfn": toy_result(data, "tabpfn", TAB)}}
out = rx._jsonable(rx._error_report(rx.Config(), {"synced": data}, results, []))
for g, shifts in out["feature_shift"].items():
    print(g)
    for s in shifts[:3]:
        print(f"   {s['feature']:<18} group_mean {s['group_mean']:>7}  overall_mean {s['overall_mean']:>4}"
              f"  overall_std {s['overall_std']:>6}  std_diff {s['std_diff']}")
print("examples per group:", {g: len(e) for g, e in out["examples"].items()})
ex = out["examples"]["only_tabpfn_right"][0]
print("one example:", {k: ex[k] for k in ("match_id", "period_id", "t", "true")})
print("            ", {k: ex[k] for k in ("xgboost_pred", "tabpfn_pred")})
print("            ", {k: ex[k] for k in ("xgboost_proba", "tabpfn_proba")})

missing = []
alone = rx._error_report(rx.Config(), {"synced": data}, {"synced": {"xgboost": results["synced"]["xgboost"]}},
                         missing)
print("\nwithout tabpfn:", list(alone), alone["available"])
print("missing:", missing)
```

In the toy table only `ball_z` and `ball_speed_after` vary; every other feature is constant, has
a standardised difference of NaN (written as `None`) and sorts last. Two of the three rows only
tabpfn gets right sit at the fourth position of a half, where the toy ball is 2.5 m high, so
`ball_z` tops that list at 1.35 standard deviations above the mean. Without tabpfn predictions
the report is only the description and `available: False`. The real file:

```python run
real = json.loads(Path("results/error_analysis.json").read_text())
print({k: real[k] for k in ("n_rows", "agreement_rate", "accuracy")})
print("table_2x2:", real["table_2x2"])
for t in real["top_disagreement_triples"][:4]:
    print("  ", t)
for s in real["feature_shift"]["only_tabpfn_right"][:3]:
    print("  only_tabpfn_right", s["feature"], "std_diff", s["std_diff"])
```

The two models agree on 95 % of the 16,261 candidates; the most frequent disagreement is a
`no_event` that XGBoost calls `other`.

**Used by:** `report`.

## ENTRY _error_report.table2x2
line: 1042
kind: nested

Counts how many rows of each of the four agreement groups fall inside a boolean mask. With a mask
of all `True` this is the overall 2 x 2 table (xgboost right or wrong against tabpfn right or
wrong); with `y == i` it is the table for true class `i`. The four counts always add up to the
number of rows in the mask.

```python run
y = np.array([0, 1, 1, 2, 3, 1])
xgb_right = np.array([True, True, False, True, False, True])
tab_right = np.array([True, False, True, False, False, True])
groups = {"both_right": xgb_right & tab_right, "only_xgboost_right": xgb_right & ~tab_right,
          "only_tabpfn_right": ~xgb_right & tab_right, "both_wrong": ~xgb_right & ~tab_right}


def table2x2(mask):                          # copy of the nested function
    return {g: int((m & mask).sum()) for g, m in groups.items()}


print("all rows :", table2x2(np.ones(len(y), dtype=bool)))
print("true pass:", table2x2(y == 1))
```

The three passes are rows 1, 2 and 5: one right for both, one only for xgboost, one only for
tabpfn.

**Used by:** `_error_report` (`table_2x2` and `table_2x2_by_true_class`).

## ENTRY _versions
line: 1107
kind: function

The Python version and the installed versions of the packages that can change the results
(`numpy`, `pandas`, `scikit-learn`, `xgboost`, `tabpfn`, `torch`, `scipy`), read from the package
metadata. A package that is not installed is reported as `"not installed"`.

```python run
for k, v in rx._versions().items():
    print(f"{k:<13} {v}")
```

**Used by:** `_run_config` (key `versions`).

## ENTRY _stage_times_path
line: 1117
kind: function

Where the wall-clock time of each stage is kept: `stage_times.json` in the cache directory
(`results/cache/stage_times.json` in the full run). It sits next to the cached predictions
because, like them, it survives between runs.

```python run
print(rx._stage_times_path(rx.Config()))
print(rx._stage_times_path(rx.Config(cache_dir=Path("results/cache_smoke"))))
```

**Used by:** `_read_stage_times`, `_record_stage_time`.

## ENTRY _read_stage_times
line: 1121
kind: function

Reads `stage_times.json` and returns its content as a dict (stage → record, see
`_record_stage_time`). A missing or unreadable file gives `{}`, so a report never fails over
the timing file.

```python run
cfg = rx.Config(cache_dir=Path(tempfile.mkdtemp()))
path = rx._stage_times_path(cfg)
print("no file    :", rx._read_stage_times(cfg))
path.write_text('{"lomo": {"runs": 1, "total_seco')
print("broken file:", rx._read_stage_times(cfg))
path.write_text('{"lomo": {"runs": 1, "total_seconds": 1475.1}}')
print("good file  :", rx._read_stage_times(cfg))
```

**Used by:** `_record_stage_time` and `_run_config` (key `stage_wall_seconds`).

## ENTRY _record_stage_time
line: 1131
kind: function

Adds one finished run of a stage to `stage_times.json`. Each stage keeps the number of runs, the
total seconds over all runs, the seconds of the last run and when it finished (UTC). Since every
stage is restartable, a stage interrupted and resumed shows up as two runs whose total is the
real cost. The file is created with its directory if needed.

```python run
cfg = rx.Config(cache_dir=Path(tempfile.mkdtemp()) / "cache")
rx._record_stage_time(cfg, "lomo", 1200.0)
rx._record_stage_time(cfg, "lomo", 275.5)
rx._record_stage_time(cfg, "rawclock", 848.2)
for stage, rec in rx._read_stage_times(cfg).items():
    print(stage, {k: v for k, v in rec.items() if k != "last_finished"},
          " last_finished has", len(rec["last_finished"]), "characters")
```

The real `results/run_config.json` shows the curve stages were run twice:

```python run
times = json.loads(Path("results/run_config.json").read_text())["stage_wall_seconds"]
for stage, rec in times.items():
    print(f"{stage:<14} runs {rec['runs']}  total {rec['total_seconds'] / 60:6.1f} min"
          f"  last run {rec['last_run_seconds'] / 60:6.1f} min")
```

**Used by:** `run_stage`, after a stage that had its data (the `report` stage is not timed).

## ENTRY _run_config
line: 1144
kind: function

Builds `results/run_config.json`: everything needed to reproduce or audit the run. Package
versions, the cache name of each model, the feature list, the TabPFN and XGBoost settings, the
rule baseline's rules and grid, what each model chose on each fold, all seeds, the learning-curve
plan, the matching tolerances, the dataset files, the bootstrap settings and the recorded stage
times.

**Inputs** `results`: the `ModelResult` objects from `_lomo_report`. Only their `infos`
(what the model chose per held-out match) are used, collected into `chosen_per_fold`
(variant → model → match → info). Models without infos are left out.

Most values are constants of the `models` module copied in, so the file describes the code
that produced the numbers. `generated_at` is the current UTC time.

```python run
cfg = mini_experiment(models=("rules", "xgboost"))
data = rx.load_variant(cfg, "synced")
results = {"synced": {n: rx._model_result(cfg, data, n) for n in ("rules", "xgboost")}}
rx._record_stage_time(cfg, "lomo", 0.5)

out = rx._run_config(cfg, results)
print(textwrap.fill("keys: " + ", ".join(out), 100, subsequent_indent="      "))
print("models         :", list(out["models"].values()))
print("chosen_per_fold:", {v: {m: list(i) for m, i in d.items()} for v, d in out["chosen_per_fold"].items()})
print("  xgboost / M1 :", out["chosen_per_fold"]["synced"]["xgboost"]["M1"])
print("seeds          :", out["seeds"])
print("learning_curve :", out["learning_curve"])
print("bootstrap      :", out["bootstrap"])
print("stage_wall_seconds:", {s: r["runs"] for s, r in out["stage_wall_seconds"].items()}, "(runs)")
```

With the stand-in models `chosen_per_fold` holds the class means each learned. In the real file
it holds what XGBoost picked by cross-validation on each training set:

```python run
real = json.loads(Path("results/run_config.json").read_text())
print(textwrap.fill("selection: " + real["xgboost"]["selection"], 100))
for m, info in real["chosen_per_fold"]["synced"]["xgboost"].items():
    c = info["config"]
    print(f"  without {m}: max_depth {c['max_depth']}  learning_rate {c['learning_rate']:<4}"
          f"  n_estimators {c['n_estimators']}  cv {info['cv_scores']}")
print("tabpfn:", {k: real["tabpfn"][k] for k in ("package", "model_version", "context_cap", "device")})
```

**Used by:** `report`.

## ENTRY report
line: 1196
kind: function

The `report` stage: reads everything that is cached and writes the four result files. It never
fits a model, so it can run at any time, even while another process is still filling the cache,
and reports whatever is there.

**How it works.**

1. Load both label variants (`None` where the files are missing).
2. `_lomo_report`, `_curve_report`, `_error_report`, `_run_config`, all appending to one
   `missing` list.
3. Copy `missing` into each of the four payloads.
4. Write `lomo_metrics.json`, `learning_curve.json`, `error_analysis.json`, `run_config.json`
   to `cfg.results_dir` (`_write_json`: floats rounded to 4 decimals, NaN written as `null`,
   written to a temporary file and renamed so a reader never sees half a file).
5. Log a summary line and each missing item.

**Returns** `{"missing": [...]}`.

```python run
cfg = mini_experiment(models=("rules", "xgboost", "tabpfn"), curves=("matches",))
show_log(cfg)
out = rx.report(cfg)
print("\nreturned: {'missing': [")
for m in out["missing"]:
    print("    ", repr(m))
print("]}")
for p in sorted(cfg.results_dir.iterdir()):
    d = json.loads(p.read_text())
    print(f"{p.name:<20} {len(d):>2} top-level keys, the last is {list(d)[-1]!r} with {len(d['missing'])} items")
```

The miniature cache lacks `tabpfn_full`, the `rawclock` variant and the `rows` curve, and every
one of these gaps is listed. In the committed result files of the full run the list is empty
(`"missing": []` in each).

**Used by:** `run_stage` (at the end of every stage, and as the `report` stage itself).

## ENTRY _need
line: 1226
kind: function

Loads the data a stage needs. If the files of that label variant are missing, it logs a warning
naming the files and returns `None`, and the stage is skipped instead of failing. This matters
for `rawclock`: its files are produced by a separate step and may not exist yet.

```python run
cfg = mini_config()                      # writes only the synced files
show_log(cfg)
print("synced  :", type(rx._need(cfg, "synced", "lomo")).__name__)
print("rawclock:", rx._need(cfg, "rawclock", "rawclock"))
```

**Used by:** `run_stage`.

## ENTRY run_stage
line: 1234
kind: function

Runs one stage of the experiment and then the report. The stages:

| Stage | What it runs |
| --- | --- |
| `lomo` | leave-one-match-out of the selected core models (`cfg.models` ∩ rules, xgboost, tabpfn) on `cfg.variant` |
| `curve_rows`, `curve_matches` | the learning curve by training rows or by training matches, same models |
| `rawclock` | leave-one-match-out on the `rawclock` label variant |
| `tabpfn_full` | leave-one-match-out of TabPFN without the 3,000-row context cap, on `cfg.variant` |
| `report` | only `report`; not timed |

Any other name raises `ValueError`. A stage whose data is missing (see `_need`) is skipped,
not timed, and still followed by a report. A stage that ran records its wall time with
`_record_stage_time`. Since all predictions are cached per fold and per curve point, running a
stage again only fits what is missing.

The example runs the `lomo` stage with the `rules` stand-in only, then runs it again.

```python run
cfg = replace(mini_config(), models=("rules",))
show_log(cfg, only=("] start", "LOMO synced", "fit ", "done", "wrote"))
rx.run_stage(cfg, "lomo")
print("--- again")
rx.run_stage(cfg, "lomo")
print("\nstage_times:", {s: r["runs"] for s, r in rx._read_stage_times(cfg).items()}, "(runs)")
try:
    rx.run_stage(cfg, "lmo")
except ValueError as e:
    print(textwrap.fill(f"ValueError: {e}", 100))
```

The first call fits four folds (one per held-out match); the second finds all four cached and
fits nothing, but still counts as a run. Each call ends with a report that lists the other
models as missing.

**Used by:** `run`; called directly in the tests.

## ENTRY run
line: 1271
kind: function

Runs one stage, or with `stage="all"` every stage except `report` in the order of `STAGES`:
`lomo`, `curve_rows`, `curve_matches`, `rawclock`, `tabpfn_full`. The separate `report` stage is
left out of `all` because each stage already ends with a report.

```python run
cfg = replace(mini_config(), models=("rules",), n_boot=50)
show_log(cfg, only=("run:", "] start", "skipping"))
rx.run(cfg, "all")
print("\nstage_times:", list(rx._read_stage_times(cfg)))
print("written    :", sorted(p.name for p in cfg.results_dir.iterdir()))
```

`rawclock` is skipped because the miniature data has no rawclock files, so it gets no stage time.

**Used by:** `main`.

## ENTRY setup_logging
line: 1279
kind: function

Sends the module's log messages (logger `tracking_events.run_experiments`) to two places: a file,
appended to, and standard error, both as `date time LEVEL message`. Existing handlers are
removed and closed first, so calling it twice does not print every line twice. The log level is
set to INFO.

```python run
import contextlib
import io

log_path = Path(tempfile.mkdtemp()) / "logs" / "experiments.log"
stderr = io.StringIO()
with contextlib.redirect_stderr(stderr):
    rx.setup_logging(log_path)
    rx.setup_logging(log_path)                  # second call replaces the handlers
    rx.LOG.info("[lomo] start (smoke=False)")
print("handlers:", [type(h).__name__ for h in rx.LOG.handlers])
print("file    :", log_path.read_text().strip()[20:], " (date and time cut off)")
print("stderr  :", stderr.getvalue().strip()[20:])
```

**Used by:** `main`; the tests call it directly.

## ENTRY parse_args
line: 1294
kind: function

Reads the command line into a `Config` and a stage name. The options:

| Option | Default | Meaning |
| --- | --- | --- |
| `--stage` | `all` | one of `STAGES` or `all` |
| `--models` | `rules,xgboost,tabpfn` | comma-separated subset of the three core models |
| `--repeats` | 10 | learning-curve repeats, at least 1 |
| `--variant` | `synced` | label variant for `lomo`, the curves and `tabpfn_full` |
| `--smoke` | off | tiny plumbing test of every stage (`smoke_config`) |
| `--data-dir` | `data` | where the dataset files are |
| `--results-dir`, `--cache-dir`, `--log` | `results`, `results/cache`, `logs/experiments.log` | with `--smoke`: `results/smoke`, `results/cache_smoke`, `logs/experiments_smoke.log` |

An unknown model or `--repeats 0` stops with a usage message (argparse exits with status 2).

```python run
import contextlib
import io

for argv in ([], ["--smoke", "--stage", "report"], ["--models", "tabpfn", "--repeats", "3"]):
    cfg, stage = rx.parse_args(argv)
    print(" ".join(argv) or "(no arguments)", "->", "stage", stage, "| models", cfg.models,
          "| repeats", cfg.repeats, "| smoke", cfg.smoke)
    print("    ", cfg.results_dir, cfg.cache_dir, cfg.log_path, "| row_sizes", cfg.row_sizes)

err = io.StringIO()
with contextlib.redirect_stderr(err):
    try:
        rx.parse_args(["--models", "rules,lightgbm"])
    except SystemExit as e:
        print("exit status", e.code, ":", err.getvalue().strip().splitlines()[-1].split(": ", 1)[1])
```

With `--smoke` the directories change and `smoke_config` shrinks the plan: 2 repeats and row
sizes 50 and 150.

**Used by:** `main`.

## ENTRY main
line: 1328
kind: function

The command-line entry point, `python -m tracking_events.run_experiments` (`make experiments`
runs it with `--stage all`). It parses the arguments, sets up logging to the log file and
standard error, logs the configuration, runs the requested stage(s) with `run`, logs the total
time and returns 0.

The full run takes hours (the committed stage times add up to about 4.2 hours), so the example
runs only the `lomo` stage with the `rules` stand-in on the miniature data, with every directory
in a temporary location, and prints the log file without its timestamps and without the
missing-item lines.

```python run
import contextlib
import io

cfg = mini_config()                                  # miniature data in a temporary directory
root = cfg.data_dir.parent
with contextlib.redirect_stderr(io.StringIO()):
    rc = rx.main(["--stage", "lomo", "--models", "rules", "--data-dir", str(root / "data"),
                  "--results-dir", str(root / "res"), "--cache-dir", str(root / "cache"),
                  "--log", str(root / "logs" / "x.log")])
print("return code:", rc)
for line in (root / "logs" / "x.log").read_text().splitlines():
    msg = re.sub(r"\d+\.\d+ ?(s|min)\b", r"<t>\1", line[20:].replace(str(root), "<tmp>"))
    if "missing:" not in msg or "wrote" in msg:
        print(textwrap.fill(msg, 106, subsequent_indent="    "))
```

**Used by:** the command line (`if __name__ == "__main__"`), `make experiments`, and
`tests/test_run_experiments.py::test_main_logs_to_file`.
