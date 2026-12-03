# MODULE src/tracking_events/run_experiments.py

This module is the experiment driver. It loads the modelling tables, runs the three models
(`rules`, `xgboost`, `tabpfn`) on them, caches every prediction and writes the JSON files from
which all numbers in the README are generated. The models come from `models.make_model(name)`
(objects with `fit` and `predict_proba`). Splitting, scoring and the bootstrap are the *harness*
in `evaluate.py`. The runner adds the order of work, the cache checks, the logging and the report.

Two terms are used everywhere. *Leave-one-match-out* (LOMO): for each match in turn, train on all
other matches and predict that one. A *label variant* is one way of attaching the event labels to
the candidates: `synced` (event times moved onto the touch in the tracking, 0.5 s tolerance) or
`rawclock` (one clock offset per half only, 1.0 s tolerance).

| Stage (`--stage`) | What it does |
| --- | --- |
| `lomo` | LOMO predictions of the three models, variant `synced` (`run_lomo`) |
| `curve_rows` | learning curve over 100, 300, 1000, 3000 and all training rows (`run_curve`) |
| `curve_matches` | learning curve over 1 to 6 training matches (`run_curve`) |
| `rawclock` | LOMO on the `rawclock` labels; skipped with a warning if its files are missing |
| `tabpfn_full` | LOMO of TabPFN without its 3,000-row context cap |
| `report` | turns whatever is cached into the result files; never fits a model |

`--stage all` runs the first five in this order. Every stage ends with `report`.

**Caching and restarts.** Each finished LOMO fold is one parquet file, each finished learning-curve
point one line of a JSON-lines file. A cached item is reused only if it was computed on exactly the
current table (a content *fingerprint* is stored with it) and by the same model configuration (the
model's *cache name*). A restarted run fits only what is missing.

**Files.** Read from `data/`: `dataset.parquet`, `events_labelled.parquet` and their `_rawclock`
twins. Written under `results/cache/`: `lomo_<variant>/<cache_name>__<match>.parquet` and
`.info.json`, `curve_<rows|matches>_<variant>.jsonl`, `stage_times.json`. Written to `results/`:
`lomo_metrics.json`, `learning_curve.json`, `error_analysis.json`, `run_config.json`.

**How it is driven.** `make experiments` runs `scripts/run_full.sh`. The script calls
`python -m tracking_events.run_experiments --stage <stage>` once per stage: `lomo`, both curves
with `--repeats 3`, `rawclock`, `tabpfn_full`, both curves again with `--repeats 10` (only repeats
3 to 9 are fitted), and a final `report`. This order gives a complete result with 3 repeats
early. The full run took about 4.3 hours on 4 CPU cores.

**Call order.** `main` → `parse_args` (builds a `Config`) → `run` → `run_stage` → `load_variant`,
then `run_lomo` or `run_curve` (both fit through a `GuardedFitPredict`) → `report`.

**Constants.** `CORE_MODELS` (the three model names), `COST_RANK` (models from cheap to
expensive), `TOLERANCES` (seconds per variant), `ROW_SIZES` and `MATCH_SIZES` (curve sizes,
`None` = all rows), `K = 4` classes (`no_event`, `pass`, `shot`, `other`) and
`HALF = ["match_id", "period_id"]`, one half of one match. Never run the module with
`python -O`: its leakage guards are `assert` statements.

## SETUP

A real stage takes minutes to hours, so the examples run on a toy dataset with a stand-in model,
in temporary directories. Three pieces are defined once here and used by every example below.

Imports and print settings:

```python run
import json
import logging
import tempfile
import textwrap
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pandas as pd

from tracking_events import evaluate
from tracking_events import run_experiments as rx
from tracking_events.features import FEATURE_NAMES
from tracking_events.schema import CLASS_NAMES, EVENT_CLASSES, KEY_COLUMNS

np.set_printoptions(precision=2, suppress=True, linewidth=100)
pd.set_option("display.width", 108, "display.max_columns", 20)
```

`toy_dataset()` builds a candidate table with 3 matches of 12 candidates each (6 per half) and the
table of labelled events, with the same columns as the real files. The feature
`ball_speed_after` is about 10 m/s times the class number, so a model can learn something from it.
All other features are noise. `toy_config()` writes both tables into a new temporary directory
and returns a `Config` that reads and writes only there.

```python run
def toy_dataset(seed=0):
    rng = np.random.default_rng(seed)
    label = np.array([0, 1, 1, 0, 2, 3, 0, 1, 0, 1, 3, 1])  # 0 no_event, 1 pass, 2 shot, 3 other
    tables, events = [], []
    for m in ("M1", "M2", "M3"):
        df = pd.DataFrame(rng.normal(size=(12, len(FEATURE_NAMES))), columns=list(FEATURE_NAMES))
        df["ball_speed_after"] = 10.0 * label + rng.normal(scale=4.0, size=12)
        df.insert(0, "match_id", m)
        df.insert(1, "period_id", [1] * 6 + [2] * 6)        # two halves of 6 candidates
        df.insert(2, "frame_idx", np.arange(12) * 75)       # one candidate every 3 s (25 fps)
        df.insert(3, "t", np.tile(np.arange(6) * 3.0, 2))   # seconds since the start of the half
        df["label"] = label
        df["label_name"] = np.array(CLASS_NAMES, dtype=object)[label]
        df["cand_accel"] = 99.0                             # detector diagnostic, not a feature
        tables.append(df)
        ev = df.loc[label > 0, ["match_id", "period_id", "t", "label_name"]].copy()
        ev["t"] += 0.1                                      # each event 0.1 s after its candidate
        events.append(ev)
        events.append(pd.DataFrame([[m, 2, 40.0, "pass"]], columns=ev.columns))  # no candidate
    return pd.concat(tables, ignore_index=True), pd.concat(events, ignore_index=True)


def toy_config(rawclock=False, **changes):
    root = Path(tempfile.mkdtemp())
    table, events = toy_dataset()
    (root / "data").mkdir()
    table.to_parquet(root / "data" / "dataset.parquet", index=False)
    events.to_parquet(root / "data" / "events_labelled.parquet", index=False)
    if rawclock:                                            # same candidates, some labels removed
        raw = table.copy()
        raw.loc[::5, "label"] = 0
        raw.to_parquet(root / "data" / "dataset_rawclock.parquet", index=False)
        events.to_parquet(root / "data" / "events_labelled_rawclock.parquet", index=False)
    cfg = rx.Config(data_dir=root / "data", results_dir=root / "results", cache_dir=root / "cache",
                    log_path=root / "logs" / "experiments.log", repeats=2,
                    row_sizes=(8, 16, None), match_sizes=(1, 2), n_boot=50)
    return replace(cfg, **changes)
```

`StandInModel` replaces the real models. It learns the mean `ball_speed_after` of each class and
predicts the class whose mean is nearest. A small shift per model name makes the "models"
disagree. The runner gets its models from `models.make_model`, so that name is pointed at the
stand-in; from here on every fit in the examples takes microseconds. `print_log()` makes the
runner's log lines appear in the example output (lines longer than 100 characters are wrapped).

```python run
class StandInModel:
    SHIFT = {"rules": 0.0, "xgboost": 2.0, "tabpfn": -2.0, "tabpfn_full": -1.0}  # m/s

    def __init__(self, name, seed=0, *, tabpfn_max_context=3000):
        self.name, self.info = name, {}
        self.cache_name = f"standin-{name}-s{seed}"

    def fit(self, X, y):
        speed = X["ball_speed_after"].to_numpy()
        self.means = {int(c): float(speed[y == c].mean()) for c in np.unique(y)}
        self.info = {"n_train": len(X), "mean_speed_per_class": self.means}
        return self

    def predict_proba(self, X):
        speed = X["ball_speed_after"].to_numpy() + self.SHIFT[self.name]
        classes, centres = np.array(list(self.means)), np.array(list(self.means.values()))
        pred = classes[np.abs(speed[:, None] - centres).argmin(axis=1)]
        return np.eye(4)[pred] * 0.8 + 0.05  # 0.85 for the predicted class, 0.05 for the others


real_make_model = rx.mdl.make_model
rx.mdl.make_model = StandInModel


class _PrintHandler(logging.Handler):
    def emit(self, record):
        print(textwrap.fill(record.getMessage(), 100, subsequent_indent="        "))


def print_log():
    rx.LOG.addHandler(_PrintHandler())
    rx.LOG.setLevel(logging.INFO)
```

## ENTRY Config
line: 125
kind: class

All settings of one run in a single object: where to read and write, which models to fit, how
many learning-curve repeats, and the sizes and seeds. Every function of the runner takes a
`Config` as its first argument, so a test or an example can redirect a whole run by changing
paths here. It is *frozen*: a field cannot be changed after creation, and `dataclasses.replace`
makes a modified copy.

| Field | Default | Meaning |
| --- | --- | --- |
| `data_dir` | `data` | Directory with the dataset parquet files |
| `results_dir` | `results` | Where `report` writes the four result JSON files |
| `cache_dir` | `results/cache` | Cached fold predictions, learning-curve points and stage times |
| `log_path` | `logs/experiments.log` | Log file opened by `main` |
| `models` | `("rules", "xgboost", "tabpfn")` | Models the fitting stages run (the `tabpfn_full` stage ignores it) |
| `variant` | `"synced"` | Label variant used by the `lomo`, curve and `tabpfn_full` stages |
| `repeats` | 10 | Learning-curve repeats; each repeat holds out one match |
| `seed` | 0 | Seed of the models, the learning-curve draws and the smoke subset |
| `row_sizes` | `(100, 300, 1000, 3000, None)` | Training-row counts of the `rows` curve; `None` = all rows |
| `match_sizes` | `(1, 2, 3, 4, 5, 6)` | Numbers of training matches of the `matches` curve |
| `tabpfn_cap` | 3000 | Most training rows `tabpfn` is given; larger training sets are subsampled |
| `n_boot` | 1000 | Bootstrap resamples behind each confidence interval of the report |
| `smoke` | `False` | `True` = tiny plumbing test, see `smoke_config` |
| `smoke_matches` | 3 | Smoke mode: number of matches kept |
| `smoke_rows_per_match` | 300 | Smoke mode: candidate rows kept per match |

```python run
cfg = rx.Config()
for f in fields(cfg):
    print(f"{f.name:21} {getattr(cfg, f.name)!r}")
```

```python run
quick = replace(cfg, models=("rules",), repeats=3)
print("modified copy:", quick.models, quick.repeats, "| original:", cfg.models, cfg.repeats)

try:
    cfg.repeats = 3
except Exception as e:
    print("changing a field fails:", type(e).__name__)
```

**Used by:** `parse_args` builds one from the command line; every other function of the module
receives it. `visualize.load_clip_inputs` builds one to read cached predictions.

## ENTRY smoke_config
line: 145
kind: function

Turns a configuration into its *smoke* version: a run so small that all stages finish in a few
minutes, used to test the plumbing before the hours-long real run (`--smoke` on the command
line). It returns a copy with `smoke=True`, at most 2 repeats, row sizes (50, 150), match sizes
(1, 2) and a TabPFN context cap of 200 rows. The reduction of the data itself (3 matches, 300
rows each) happens later, in `load_variant`, which checks `cfg.smoke`.

```python run
full = rx.Config()
smoke = rx.smoke_config(full)
print(f"{'field':12} {'full run':32} smoke run")
for f in fields(full):
    a, b = getattr(full, f.name), getattr(smoke, f.name)
    if a != b:
        print(f"{f.name:12} {a!s:32} {b}")

print("paths unchanged:", smoke.results_dir, "|", smoke.cache_dir)
print("repeats=1 stays 1:", rx.smoke_config(replace(full, repeats=1)).repeats)
```

The paths are the same as before. The separate smoke directories (`results/smoke`,
`results/cache_smoke`) are chosen by `parse_args`, so a smoke run started from the command line
cannot overwrite real results.

**Used by:** `parse_args` when `--smoke` is given; `tests/test_run_experiments.py`.

**Watch out:** the match sizes come from the module constant `SMOKE_MATCHES` (3), giving (1, 2).
Changing `cfg.smoke_matches` does not change them.

## ENTRY cache_name
line: 157
kind: function

Returns the name under which a model's results are stored in the cache. The name is made by the
model itself (`models.make_model(name, ...).cache_name`) and encodes everything that changes its
predictions: the model, its library or weights version, a hash of its tuning grid, the TabPFN
context cap and the seed. The harness finds cached results by this name only, so two runs with
different seeds or caps never read each other's files. No model is fitted; the object is built
only to ask for its name.

SETUP replaced `make_model` by a stand-in. This example puts the real one back to show the real
names (building the TabPFN model object imports the library, which takes a few seconds).

```python run
rx.mdl.make_model = real_make_model

cfg = rx.Config()
for name in ("rules", "xgboost", "tabpfn", "tabpfn_full"):
    print(f"{name:12} -> {rx.cache_name(cfg, name)}")

print("smoke run    ->", rx.cache_name(rx.smoke_config(cfg), "tabpfn"))
print("seed 7       ->", rx.cache_name(replace(cfg, seed=7), "xgboost"))
```

Reading `tabpfn-10.3.0-tabpfn-v3.5-20260909-cap3000-s0` from left to right: package version,
weights file, context cap of 3,000 rows, seed 0. `tabpfn_full` has `capnone` whatever the
configured cap is. The smoke run's cap of 200 gives a different name, and so does another seed.

In all other examples the stand-in model answers, with names such as `standin-rules-s0`:

```python run
rx.mdl.make_model = StandInModel
print(rx.cache_name(toy_config(), "rules"), "|", rx.cache_name(toy_config(), "tabpfn_full"))
```

**Used by:** `_valid_cached_folds`, `run_lomo`, `_cached_curve_rows`, `run_curve`, and in the
report `_model_result`, `_curve_report` and `_run_config`.

**Watch out:** the name does not change when the model's code changes. After editing model code
the cache has to be deleted (`make clean`).

## ENTRY VariantData
line: 167
kind: class

The data of one label variant, bundled so that it can be passed around as one argument. A plain
dataclass without methods, created by `load_variant`.

| Field | Content |
| --- | --- |
| `variant` | `"synced"` or `"rawclock"` |
| `table` | The modelling table: one row per candidate (a moment where the ball may have been touched), with the 4 key columns, `label` (0 to 3) and the 33 feature columns, index 0..n-1 |
| `events` | The labelled events of the table's matches: `match_id`, `period_id`, `t` (seconds since the start of the half), `label_name` (`pass`, `shot` or `other`). Needed for the end-to-end score, where also events without any candidate count as misses |
| `files` | The two file paths the data came from |
| `tolerance_s` | How far apart, in seconds, an event and a predicted candidate may be to count as the same moment (0.5 for `synced`, 1.0 for `rawclock`) |

```python run
data = rx.load_variant(toy_config(), "synced")
print("variant    :", data.variant)
print("table      :", data.table.shape, "rows x columns")
print("events     :", data.events.shape)
print("files      :", [Path(f).name for f in data.files])
print("tolerance_s:", data.tolerance_s)
print()
print(data.table.iloc[:4, :7].round(2).to_string(index=False))
print()
print(data.events.head(4).to_string(index=False))
```

The table shows the keys, the label and the first two of 33 features. The events are the same
moments 0.1 s later, as built by `toy_dataset`.

**Used by:** `run_lomo`, `run_curve`, `load_lomo_predictions` and all report helpers.

## ENTRY model_columns
line: 175
kind: function

Lists the columns the runner keeps from a dataset file, in order: the 4 key columns that identify
a candidate (`match_id`, `period_id`, `frame_idx`, `t`), the `label`, and the 33 features of
`features.FEATURE_NAMES`. Everything else in the file (label names, event ids, the detector's
`cand_*` diagnostics) is dropped at loading time, so it cannot reach a model by accident.

```python run
cols = rx.model_columns()
print(len(cols), "columns")
print("keys    :", cols[:4])
print("label   :", cols[4])
print("features:", cols[5:8], "...")
print("          ...", cols[-2:], f"({len(cols) - 5} in total)")
```

**Used by:** `load_variant`.

## ENTRY _smoke_rows
line: 179
kind: function

Chooses the rows of the smoke subset and returns their keys. It takes the first
`cfg.smoke_matches` matches in alphabetical order and from each one `cfg.smoke_rows_per_match`
rows, drawn *stratified*: every class keeps roughly its share of the rows and at least one row, so
that the rare class `shot` cannot vanish from a tiny sample. The draw is done by
`models.stratified_subsample` with `cfg.seed`, so it is the same every time.

**Returns** a table with only the 4 key columns. `load_variant` uses it as a filter.

```python run
table, _ = toy_dataset()
cfg = replace(rx.Config(), smoke_matches=2, smoke_rows_per_match=6)

m1 = table[table["match_id"] == "M1"]
print("labels of M1 (12 rows)       :", m1["label"].tolist())
pos = rx.mdl.stratified_subsample(m1["label"].to_numpy(), 6, cfg.seed)
print("positions drawn for M1       :", pos)
print("their labels                 :", m1["label"].to_numpy()[pos].tolist())

keys = rx._smoke_rows(table, cfg)
print()
print(keys.to_string(index=False))
```

M1 has 4, 5, 1 and 2 rows of the classes 0 to 3. Half of that is 2, 2.5, 0.5 and 1; the shot
class is lifted to its minimum of one row and the pass class gets 2, which gives 6 rows.
M3 is not in the result because only the first two matches are kept.

**Used by:** `load_variant` in smoke mode.

## ENTRY load_variant
line: 192
kind: function

Reads the two files of one label variant from `cfg.data_dir` and returns them as a `VariantData`,
or `None` if either file does not exist. This is the only place where the runner reads the
dataset.

**How it works.**

1. Look up the file names in `DATASET_FILES` (`dataset.parquet` and `events_labelled.parquet`
   for `synced`, the same with `_rawclock` for `rawclock`). If one is missing, return `None`.
2. Read the candidate table. If a column of `model_columns()` is missing, raise `ValueError`.
   Keep exactly those columns, reset the index and make `label` an integer.
3. In smoke mode, keep only the rows chosen by `_smoke_rows`. The rows are always chosen on the
   `synced` table, also when `rawclock` is loaded, so both variants contain the same candidates.
4. Read the events, keep the classes `pass`, `shot`, `other` and only the matches present in the
   table, and keep the columns `match_id`, `period_id`, `t`, `label_name`.
5. Attach the tolerance of the variant from `TOLERANCES`.

```python run
cfg = toy_config()
raw_file = pd.read_parquet(cfg.data_dir / "dataset.parquet")
data = rx.load_variant(cfg, "synced")

print("columns in the file:", raw_file.shape[1])
print("columns kept       :", data.table.shape[1])
print("dropped            :", sorted(set(raw_file.columns) - set(data.table.columns)))
print("rows per match     :", data.table.groupby("match_id").size().to_dict())
print("events per class   :", data.events["label_name"].value_counts().to_dict())
print("tolerance          :", data.tolerance_s, "s")
print("rawclock variant   :", rx.load_variant(cfg, "rawclock"), "(its files were not written)")
```

Smoke mode, with both variants on disk. In the toy `rawclock` table every fifth label was set to
0, so the two variants differ in labels while the candidates are the same:

```python run
cfg = toy_config(rawclock=True, smoke=True, smoke_matches=2, smoke_rows_per_match=6)
syn = rx.load_variant(cfg, "synced")
raw = rx.load_variant(cfg, "rawclock")

print("synced   rows per match:", syn.table.groupby("match_id").size().to_dict())
print("rawclock rows per match:", raw.table.groupby("match_id").size().to_dict())
keys = list(KEY_COLUMNS)
print("same candidates in both:", syn.table[keys].equals(raw.table[keys]))
print("M1 frames  :", syn.table["frame_idx"].tolist()[:6])
print("M1 synced  :", syn.table["label"].tolist()[:6])
print("M1 rawclock:", raw.table["label"].tolist()[:6])
print("events only from       :", sorted(set(syn.events["match_id"])), "->", len(syn.events), "events")
print("tolerances             :", syn.tolerance_s, "s and", raw.tolerance_s, "s")
```

The six frames are those picked by `_smoke_rows` on the `synced` labels. One of them, frame 375,
is among the rows that were relabelled in the `rawclock` toy table: its 3 (`other`) became 0.

A file without one of the needed columns is rejected:

```python run
cfg = toy_config()
raw_file.drop(columns="goal_dist").to_parquet(cfg.data_dir / "dataset.parquet", index=False)
try:
    rx.load_variant(cfg, "synced")
except ValueError as e:
    print("ValueError:", str(e).split("/")[-1])
```

**Used by:** `report`, `_need` (which every fitting stage calls first), `load_lomo_predictions`
and `visualize.load_clip_inputs`.

## ENTRY _frame_digest
line: 231
kind: function

Computes a short identifier of the content of a table: 40 hexadecimal characters (SHA-1) that
depend on every value and on the order of the rows and columns, and on nothing else. The index
labels and the column names do not matter.

It exists because of how the harness calls a model. During LOMO the harness hands the model only
feature tables (`X_train`, `y_train`, `X_test`), without saying which match is being held out. The
runner wants to log that match and write a file about it. So `run_lomo` computes the digest of
each match's feature rows beforehand, and the wrapper around the model computes the digest of the
`X_test` it receives and looks the match up.

```python run
table, _ = toy_dataset()
feats = list(FEATURE_NAMES)
X1 = table.loc[table["match_id"] == "M1", feats]
X2 = table.loc[table["match_id"] == "M2", feats]

print("M1                      :", rx._frame_digest(X1))
print("M2                      :", rx._frame_digest(X2))

renumbered = X1.set_axis(range(100, 112))
print("M1, other index labels  :", rx._frame_digest(renumbered) == rx._frame_digest(X1))

changed = X1.copy()
changed.iloc[0, 0] += 1e-9
print("M1, one value + 1e-9    :", rx._frame_digest(changed) == rx._frame_digest(X1))
print("M1, rows reversed       :", rx._frame_digest(X1.iloc[::-1]) == rx._frame_digest(X1))
```

**How it works.** `pd.util.hash_pandas_object` gives one 64-bit number per row; SHA-1 over those
numbers in row order gives the digest.

**Used by:** `run_lomo` (builds the table digest → match id) and `GuardedFitPredict.__call__`
(looks up the digest of the test rows).

## ENTRY GuardedFitPredict
line: 236
kind: class

The object through which every model fit of the runner goes. The harness in `evaluate.py` does
not know about models. It asks for a *fit-predict function*: a callable that takes
`(X_train, y_train, X_test)` and returns one row of 4 class probabilities per test row. A
`GuardedFitPredict` is such a callable for one model name. Each call builds a fresh model,
fits it on the training rows and predicts the test rows, and around that it does three things:

- **Guard.** It asserts that the model sees exactly the 33 feature columns. A key column, the
  label or a detector diagnostic (`cand_*`) in the input would be leakage or a bug.
- **Log.** It writes one log line per fit and, for TabPFN, an estimate of the time left.
- **Record.** During LOMO it finds out which match is held out and writes what the model chose
  on that fold (rule thresholds, XGBoost configuration) to a small JSON file.

The example passes one to the harness's `lomo_predict` for the toy table. Three matches mean
three folds, so the harness calls it three times.

```python run
print_log()
cfg = toy_config()
table = rx.load_variant(cfg, "synced").table

guard = rx.GuardedFitPredict(cfg, "xgboost", "demo", pending=3)
preds = evaluate.lomo_predict(table, FEATURE_NAMES, guard)

print()
print("fits done:", guard.n_fits, "| timings kept:", len(guard.seconds))
print(preds[["match_id", "label", "proba_no_event", "proba_pass", "pred_name"]].head(4))
```

The three lines at the top are the log. Each fold trains on 24 rows (two matches) and predicts 12.

**Used by:** `run_lomo` (one per model, with fold lookup and info directory) and `run_curve` (one
per model, without them); `tests/test_run_experiments.py`.

## ENTRY GuardedFitPredict.__init__
line: 247
kind: method

Stores what the wrapper needs and sets its counters to zero. Nothing is computed.

| Argument | Meaning |
| --- | --- |
| `cfg` | The run configuration; `cfg.seed` and `cfg.tabpfn_cap` are passed to `make_model` |
| `name` | Model name: `rules`, `xgboost`, `tabpfn` or `tabpfn_full` |
| `stage` | Stage name, used only as the `[stage]` prefix of the log lines |
| `pending` | How many fits the caller expects in this stage (cached work already subtracted). Used for the `fit 2/7` counter and the time estimate |
| `fold_lookup` | Optional dict from `_frame_digest` of a match's feature rows to the match id. With it, the held-out match of a LOMO fold can be recognised |
| `info_dir` | Optional directory for the per-fold `.info.json` files |
| `fingerprint` | The content fingerprint of the table, copied into each info file so that the report can tell whether the file belongs to the current data |

Two attributes are filled during the calls: `n_fits` (number of fits so far) and `seconds` (wall
time of each fit plus prediction).

```python run
guard = rx.GuardedFitPredict(rx.Config(), "tabpfn", "lomo", pending=7)
for attr in ("name", "stage", "pending", "fold_lookup", "info_dir", "fingerprint", "n_fits", "seconds"):
    print(f"{attr:12} {getattr(guard, attr)!r}")
```

**Used by:** `run_lomo` and `run_curve`.

## ENTRY GuardedFitPredict.__call__
line: 267
kind: method

One guarded fit: checks the inputs, fits a fresh model on `X_train` / `y_train`, predicts
`X_test`, logs the fit and returns the probabilities. This is the function the harness calls once
per LOMO fold and once per learning-curve point.

**Returns** an array of shape (rows of `X_test`, 4): the probability of `no_event`, `pass`, `shot`,
`other` for each test row.

**How it works.**

1. For `X_train` and `X_test`: assert that the columns are exactly `FEATURE_NAMES`, in that order.
   A second assert rejects any `cand_*`, key or label column by name. After the first check it
   could only fire if such a name were added to `FEATURE_NAMES` itself.
2. Build a new model with `models.make_model(name, cfg.seed, tabpfn_max_context=cfg.tabpfn_cap)`.
3. Time `model.fit(X_train, y_train)` plus `model.predict_proba(X_test)`.
4. Increase `n_fits`, append the time to `seconds`.
5. If a `fold_lookup` was given, look up the digest of `X_test` to get the held-out match.
6. Log one line. For model names starting with `tabpfn` the line ends with an estimate:
   mean seconds per fit so far × fits left.
7. If the fold is known and `info_dir` is set, write `<cache_name>__<fold>.info.json` there
   (to a `.tmp` file first, then renamed, so a crash cannot leave half a file).

The example plays one LOMO fold by hand: M1 is held out, M2 and M3 are the training data.

```python run
print_log()
cfg = toy_config()
table = rx.load_variant(cfg, "synced").table
feats = list(FEATURE_NAMES)
train, test = table[table["match_id"] != "M1"], table[table["match_id"] == "M1"]

lookup = {rx._frame_digest(table.loc[table["match_id"] == m, feats]): m for m in ("M1", "M2", "M3")}
info_dir = cfg.cache_dir / "lomo_synced"
info_dir.mkdir(parents=True)
guard = rx.GuardedFitPredict(cfg, "tabpfn", "lomo", pending=3, fold_lookup=lookup,
                             info_dir=info_dir, fingerprint="demo-fingerprint")

proba = guard(train[feats], train["label"].to_numpy(), test[feats].reset_index(drop=True))

print("returned shape:", proba.shape)
print("true labels   :", test["label"].tolist())
print("predicted     :", proba.argmax(axis=1).tolist())
print(proba[:3])
```

The first two output lines are the log line: fit 1 of 3, fold M1 recognised from the test rows,
and a time estimate for the 2 fits left (0.0 min because the stand-in is instant). The stand-in
gets 8 of the 12 candidates right. The info file that
was written (the wall time is left out here because it differs from run to run):

```python run
print("files:", [p.name for p in info_dir.iterdir()])
record = json.loads((info_dir / "standin-tabpfn-s0__M1.info.json").read_text())
record.pop("fit_seconds")
print(json.dumps(record, indent=1))
```

`info` is whatever the model stored in its `info` attribute during `fit`. For the stand-in that is
the mean ball speed per class. The guard refuses inputs with the wrong columns before any fit:

```python run
full, _ = toy_dataset()          # the raw toy table still has all columns
good, y = full[feats], full["label"].to_numpy()
bad_inputs = {
    "detector diagnostic added": full[[*feats, "cand_accel"]],
    "key column added": full[["match_id", *feats]],
    "label added": full[[*feats, "label"]],
    "one feature missing": full[feats[:-1]],
    "features in another order": full[feats[::-1]],
}

def outcome(X_train, X_test):
    try:
        guard(X_train, y, X_test)
        return "accepted"
    except AssertionError as e:
        return "AssertionError"

print(f"{'input':26} {'as X_train':15} as X_test")
for what, X in bad_inputs.items():
    print(f"{what:26} {outcome(X, good):15} {outcome(good, X)}")

try:
    guard(bad_inputs["key column added"], y, good)
except AssertionError as e:
    print("message:", str(e)[:75], "...")
print("fits done:", guard.n_fits)
```

The count of fits is still 1: the checks run before a model is built.

In the real run the info files end up under `chosen_per_fold` in `results/run_config.json`. For
the fold that holds out match `J03WPY`:

```python run
chosen = json.loads(Path("results/run_config.json").read_text())["chosen_per_fold"]["synced"]
for name in ("rules", "xgboost", "tabpfn", "tabpfn_full"):
    for key, value in chosen[name]["J03WPY"].items():
        print(textwrap.fill(f"{name:12} {key:15} {value}", 100, subsequent_indent=" " * 29))
```

The rules chose their five thresholds on the training matches. XGBoost picked configuration 1 of
its 4 (the one with the highest cross-validation score, 0.6507). TabPFN received 13,921 training
rows and used 3,000 of them as context; `tabpfn_full` used all.

**Used by:** called by `evaluate.lomo_predict`, `evaluate.learning_curve_by_rows` and
`evaluate.learning_curve_by_matches`, which receive the object from `run_lomo` and `run_curve`.

**Watch out:** the guards are `assert` statements, which Python removes with `python -O`. The
info file is written before the harness saves the fold's predictions, so after a crash an info
file can exist for a fold that has no predictions; the report reads info files only for finished
folds.

## ENTRY _lomo_cache_dir
line: 318
kind: function

Returns the directory that holds the cached LOMO folds of one label variant:
`<cache_dir>/lomo_<variant>`. Each variant has its own directory because the same model gives
different predictions on different labels.

```python run
cfg = rx.Config()
print(rx._lomo_cache_dir(cfg, "synced"))
print(rx._lomo_cache_dir(cfg, "rawclock"))
```

**Used by:** `_valid_cached_folds`, `run_lomo` and `_model_result`.

## ENTRY _lomo_fingerprint
line: 322
kind: function

Computes the *fingerprint* of a LOMO table: a string that changes whenever a key, a label or a
feature value of any row changes, or rows are added, removed or reordered. The harness
(`evaluate.lomo_predict`) stores this string in every cached fold file and reuses a file only if
its fingerprint equals that of the current table. `_lomo_fingerprint` computes the same string
with the same column list, so the runner can tell which cached folds are still valid without fitting
anything.

The string has three parts separated by colons: the number of rows, the names of the 38 columns
(keys, label, features), and a 16-digit hexadecimal hash of all their values.

```python run
table = rx.load_variant(toy_config(), "synced").table
fp = rx._lomo_fingerprint(table)
n_rows, columns, digest = fp.split(":")
print("rows   :", n_rows)
print("columns:", columns[:40] + "...", f"({len(columns.split(','))} names)")
print("hash   :", digest)

relabelled = table.copy()
relabelled.loc[0, "label"] = 3
print("one label changed  :", rx._lomo_fingerprint(relabelled).split(":")[2])

print("row order reversed :", rx._lomo_fingerprint(table.iloc[::-1]).split(":")[2])
```

**Used by:** `_valid_cached_folds`, `run_lomo` (passes it to `GuardedFitPredict` for the info
files) and `_model_result` (checks the info files against it).

## ENTRY _valid_cached_folds
line: 328
kind: function

Finds the LOMO folds of one model that are already in the cache and still belong to the current
data. A *fold* is the set of predictions for one held-out match. The answer tells `run_lomo` how
much work is left and tells the report which folds it may use. Nothing is fitted.

**Returns** a dict from match id to the cached predictions of that fold (a DataFrame, still with
its `_fingerprint` column), in the order of the matches in the table. A model with no usable fold
gives an empty dict.

**How it works.** For each match of the table:

1. The file would be `<cache_dir>/lomo_<variant>/<cache_name>__<match_id>.parquet`. If it does
   not exist or cannot be read, skip the match.
2. Ask the harness's own test, `evaluate._cached_fold_ok`: the file must have as many rows as the
   match has candidates, the same keys and labels row by row, and the fingerprint of the current
   table (see `_lomo_fingerprint`).

```python run
cfg = toy_config()
data = rx.load_variant(cfg, "synced")
print("before any run     :", list(rx._valid_cached_folds(cfg, data, "rules")))

rx.run_lomo(cfg, data, ["rules"], "lomo")
folds = rx._valid_cached_folds(cfg, data, "rules")
print("after run_lomo     :", {m: f.shape for m, f in folds.items()})
print("another model      :", list(rx._valid_cached_folds(cfg, data, "xgboost")))

(cfg.cache_dir / "lomo_synced" / "standin-rules-s0__M2.parquet").unlink()
print("M2 file deleted    :", list(rx._valid_cached_folds(cfg, data, "rules")))

table = pd.read_parquet(cfg.data_dir / "dataset.parquet")
table.loc[0, "label"] = 3                      # relabel one candidate of M1
table.to_parquet(cfg.data_dir / "dataset.parquet", index=False)
changed = rx.load_variant(cfg, "synced")
print("one M1 label edited:", list(rx._valid_cached_folds(cfg, changed, "rules")))
```

After the label edit no fold is valid, M3 included: its model was trained on M1, so its
predictions were made from other training data than the current table would give.

**Used by:** `run_lomo` (to count the folds left), `load_lomo_predictions` and `_model_result`.

## ENTRY load_lomo_predictions
line: 350
kind: function

The public way to read a model's out-of-sample predictions from the cache. It returns one table
with a row for every candidate of every finished fold, in the row order of the dataset table. Each
row was predicted by a model that never saw that row's match. Only folds that pass the validity
check of `_valid_cached_folds` are included, so stale files are ignored.

**Inputs**

- `model`: `rules`, `xgboost`, `tabpfn` or `tabpfn_full`.
- `variant`: label variant, default `synced`.
- `cfg`: where to look. Default `Config()`, the paths and cache names of the full run.
- `data`: an already loaded `VariantData`, to avoid reading the files again.

**Returns** a DataFrame with the columns written by the harness, or an empty DataFrame if the
dataset files are missing or no fold is cached.

| Column | Meaning |
| --- | --- |
| `match_id`, `period_id`, `frame_idx`, `t` | Key of the candidate |
| `label` | True class, 0 to 3 |
| `fold` | The held-out match of the fold, equal to `match_id` |
| `proba_no_event`, `proba_pass`, `proba_shot`, `proba_other` | Predicted probabilities |
| `pred`, `pred_name` | Most probable class as integer and as name |
| `fit_seconds` | Wall time of the fold's fit plus prediction, repeated on every row |

```python run
cfg = toy_config()
data = rx.load_variant(cfg, "synced")
rx.run_lomo(cfg, data, ["rules"], "lomo")

preds = rx.load_lomo_predictions("rules", "synced", cfg=cfg)
print("shape  :", preds.shape)
print("columns:", list(preds.columns[:6]))
print("        ", list(preds.columns[6:10]))
print("        ", list(preds.columns[10:]))
cols = ["match_id", "period_id", "t", "label", "fold", "proba_pass", "proba_shot", "pred", "pred_name"]
print(preds.loc[[0, 1, 4, 5, 12, 24], cols].to_string())
```

Rows 0 to 11 are M1, 12 to 23 M2, 24 to 35 M3, as in the dataset table. With a fold missing, the
result has only the rows of the other folds:

```python run
(cfg.cache_dir / "lomo_synced" / "standin-rules-s0__M2.parquet").unlink()
partial = rx.load_lomo_predictions("rules", "synced", cfg=cfg, data=data)
print("M2 fold deleted :", len(partial), "rows, folds", list(partial["fold"].unique()))

nothing = rx.load_lomo_predictions("xgboost", "synced", cfg=cfg, data=data)
print("model never run :", nothing.shape)
print("files missing   :", rx.load_lomo_predictions("rules", "rawclock", cfg=cfg).shape)
```

**Used by:** `_model_result` (the report) and `visualize.load_clip_inputs` (the animated clip of
detected events); `tests/test_run_experiments.py`.

**Watch out:** without `cfg` it reads `data/` and `results/cache/` relative to the working
directory and builds the real model object to get its cache name.

## ENTRY run_lomo
line: 382
kind: function

Produces the leave-one-match-out predictions of the given models for one label variant and
leaves them in the cache. For every model and every match, a model is trained on all other
matches and predicts the held-out one. Folds that are already cached and valid are not fitted
again, so calling it twice costs nothing the second time. It returns nothing: the predictions are
read back later with `load_lomo_predictions`.

**Inputs**

- `data`: the `VariantData` to run on.
- `names`: model names. They are processed from cheap to expensive (`COST_RANK`: rules,
  xgboost, tabpfn, tabpfn_full), whatever order they are given in.
- `stage`: only the prefix of the log lines (`lomo`, `rawclock` or `tabpfn_full`).

**How it works.**

1. Create `<cache_dir>/lomo_<variant>/`.
2. Build the lookup from the digest of each match's feature rows to its match id
   (see `_frame_digest`) and the table's fingerprint.
3. For each model: count its valid cached folds with `_valid_cached_folds`, log how many are left,
   and create a `GuardedFitPredict` that knows the lookup and the cache directory.
4. Call `evaluate.lomo_predict` with the table, the 33 feature names, the guard, the cache
   directory and the model's cache name. The harness loops over the matches, reuses valid cached
   folds, fits the others through the guard and writes each new fold to
   `<cache_name>__<match_id>.parquet`. The guard writes the `.info.json` next to it.

```python run
print_log()
cfg = toy_config()
data = rx.load_variant(cfg, "synced")

rx.run_lomo(cfg, data, ["tabpfn", "rules"], "lomo")
print()
for p in sorted((cfg.cache_dir / "lomo_synced").iterdir()):
    print("  ", p.name)
```

`rules` ran first although `tabpfn` was named first. A second call finds everything cached. After
one file is deleted, only that fold is fitted again:

```python run
rx.run_lomo(cfg, data, ["tabpfn", "rules"], "lomo")
print()
(cfg.cache_dir / "lomo_synced" / "standin-tabpfn-s0__M2.parquet").unlink()
rx.run_lomo(cfg, data, ["tabpfn"], "lomo")
```

The real run has 7 matches, so 7 folds per model. Its cost per fold, from the committed
`results/lomo_metrics.json`:

```python run
real = json.loads(Path("results/lomo_metrics.json").read_text())["variants"]["synced"]["models"]
for name, block in real.items():
    secs = [fold["fit_seconds"] for fold in block["per_fold"].values()]
    print(f"{name:12} {block['n_folds_done']} folds, {min(secs):6.1f} to {max(secs):6.1f} s per fold,"
          f" {block['fit_seconds_total'] / 60:5.1f} min in total")
```

**Used by:** `run_stage`, for the stages `lomo` (three core models, variant `cfg.variant`),
`rawclock` (three core models, variant `rawclock`) and `tabpfn_full` (only `tabpfn_full`).

## ENTRY _curve_path
line: 411
kind: function

Returns the cache file of one learning curve: `<cache_dir>/curve_<curve>_<variant>.jsonl`, where
`curve` is `rows` or `matches`. The file is in JSON-lines format: one finished learning-curve
point per line, for all models together.

```python run
cfg = rx.Config()
print(rx._curve_path(cfg, "rows", "synced"))
print(rx._curve_path(cfg, "matches", "synced"))
```

**Used by:** `_cached_curve_rows` and `run_curve`.

## ENTRY _curve_fingerprint
line: 415
kind: function

Computes the fingerprint that the harness stores with every learning-curve point: the same kind
of string as `_lomo_fingerprint` (row count, column names, hash of keys, labels and features),
but computed on the table sorted by its keys. The learning-curve functions sort the table first
so that their random draws do not depend on the incoming row order, and the runner has to
reproduce that to recognise its own cached points.

The `path` argument only switches the fingerprint on: the harness returns an empty string when
no cache file is used. The runner always passes a path.

```python run
table = rx.load_variant(toy_config(), "synced").table
shuffled = table.sample(frac=1.0, random_state=1)
path = Path("curve_rows_synced.jsonl")

def short(fp):
    return fp.split(":")[2]

print("curve fingerprint          :", short(rx._curve_fingerprint(table, path)))
print("curve fingerprint, shuffled:", short(rx._curve_fingerprint(shuffled, path)))
print("LOMO fingerprint           :", short(rx._lomo_fingerprint(table)))
print("LOMO fingerprint, shuffled :", short(rx._lomo_fingerprint(shuffled)))
```

Shuffling the rows leaves the curve fingerprint unchanged and changes the LOMO fingerprint. For
the toy table, which is already sorted by its keys, the two are equal.

**Used by:** `_cached_curve_rows`.

## ENTRY _curve_sizes
line: 420
kind: function

Returns the training-set sizes of a learning curve from the configuration: `cfg.row_sizes` for
the curve `rows` (numbers of training rows, `None` meaning all rows of the training matches) and
`cfg.match_sizes` for the curve `matches` (numbers of training matches).

```python run
cfg = rx.Config()
print("rows   :", rx._curve_sizes(cfg, "rows"))
print("matches:", rx._curve_sizes(cfg, "matches"))
print("smoke  :", rx._curve_sizes(rx.smoke_config(cfg), "rows"), rx._curve_sizes(rx.smoke_config(cfg), "matches"))
```

**Used by:** `run_curve`, and in the report `_curve_report` and `_planned_curve_rows`.

## ENTRY _cached_curve_rows
line: 424
kind: function

Returns the learning-curve points of one model that are in the cache and belong to the current
table and seed. A *point* is one fit: a model trained on a given amount of data in a given
repeat, scored on that repeat's held-out match. Nothing is fitted.

**Returns** a list of dicts, one per point, sorted by repeat and then by size (the "all rows"
size last). Each dict has the harness's columns, among them `model` (the cache name), `curve`,
`seed`, `repeat`, `n_train_matches`, `n_train_rows`, `n_train_rows_requested`, `test_match`,
`macro_f1` (the mean of the four per-class F1 scores), `fit_seconds` and `fingerprint`.
The list is empty if the cache file does not exist.

**How it works.** It reads the file with `_read_curve_cache` and keeps the rows whose `model`
equals the model's cache name, whose `curve` and `seed` match, and whose `fingerprint` equals
`_curve_fingerprint` of the current table.

```python run
cfg = toy_config()
data = rx.load_variant(cfg, "synced")
rx.run_curve(cfg, data, "rows", ["rules", "tabpfn"], "curve_rows")

rows = rx._cached_curve_rows(cfg, data, "rows", "rules")
cols = ["model", "curve", "repeat", "n_train_rows_requested", "n_train_rows", "test_match", "macro_f1"]
print(pd.DataFrame(rows)[cols].round(3).to_string(index=False))
```

Two repeats times three sizes give six points. `n_train_rows_requested` is `NaN` for the size
"all rows", which here means the 24 rows of the two training matches.

```python run
print("tabpfn points           :", len(rx._cached_curve_rows(cfg, data, "rows", "tabpfn")))
print("xgboost (never run)     :", rx._cached_curve_rows(cfg, data, "rows", "xgboost"))
print("matches curve (no file) :", rx._cached_curve_rows(cfg, data, "matches", "rules"))
print("asked with repeats=1    :", len(rx._cached_curve_rows(replace(cfg, repeats=1), data, "rows", "rules")))

smaller = replace(data, table=data.table.iloc[:-1])
print("table with one row less :", rx._cached_curve_rows(cfg, smaller, "rows", "rules"))
```

**Used by:** `run_curve` (to count what is left) and `_curve_report`.

**Watch out:** the result is not limited to `cfg.repeats` or to the configured sizes. A cache
filled with 10 repeats returns all 10 when asked with `repeats=3`. The report filters afterwards
with `_planned_curve_rows`.

## ENTRY _read_curve_cache
line: 441
kind: function

Reads a learning-curve cache file (JSON lines) into a dict, without changing the file. The key
of each row is the one the harness uses: (model cache name, curve, seed, repeat, size,
fingerprint). If two lines have the same key, the later line wins. Empty lines and lines that are
not valid JSON are skipped; such a line appears when a process is killed while writing, or when
the file is read while another process appends to it.

The harness has its own reader (`evaluate._CurveCache`), but that one rewrites a file that has a
broken line. The report must be able to run while an experiment is still writing, so the runner
reads with this function instead.

```python run
path = Path(tempfile.mkdtemp()) / "curve_rows_synced.jsonl"
path.write_text(
    '{"model": "m", "curve": "rows", "seed": 0, "repeat": 0, "n_train_rows_requested": 100, "macro_f1": 0.50}\n'
    '{"model": "m", "curve": "rows", "seed": 0, "repeat": 0, "n_train_rows_requested": null, "macro_f1": 0.60}\n'
    '\n'
    '{"model": "m", "curve": "rows", "seed": 0, "repeat": 0, "n_train_rows_requested": 100, "macro_f1": 0.55}\n'
    '{"model": "m", "curve": "rows", "seed": 0, "repeat": 1, "n_train_rows_req'
)
before = path.read_text()

for key, row in rx._read_curve_cache(path).items():
    print(key, "-> macro_f1", row["macro_f1"])
print("file untouched:", path.read_text() == before)
```

Five lines give two entries. The first and the fourth line have the same key, and the fourth
(0.55) replaced the first. The last line was cut off and is ignored. The last element of each
key is `None` because these hand-written rows carry no fingerprint.

**Used by:** `_cached_curve_rows`.

## ENTRY _size_of
line: 459
kind: function

Returns the size of a learning-curve point, as one value that works for both curves: the number
of training matches for the curve `matches`, the requested number of training rows for the curve
`rows`. "All rows" is stored in different ways (`None` in JSON, `NaN` or `pd.NA` in a DataFrame);
all of them come back as `None`, everything else as an `int`.

```python run
row = {"n_train_matches": 6, "n_train_rows_requested": 300.0, "n_train_rows": 300}
print("rows curve   :", rx._size_of(row, "rows"))
print("matches curve:", rx._size_of(row, "matches"))

for missing in (None, float("nan"), pd.NA):
    all_rows = {"n_train_matches": 6, "n_train_rows_requested": missing, "n_train_rows": 13921}
    print(f"requested = {missing!s:5} ->", rx._size_of(all_rows, "rows"))
```

**Used by:** `_size_sort`, `run_curve`, `_curve_report` and `_planned_curve_rows`.

**Watch out:** for the `rows` curve this is the requested size. The number of rows really used is
in `n_train_rows` and is smaller when fewer rows were available.

## ENTRY _size_sort
line: 464
kind: function

Sort key for learning-curve points by size: the size as a float, with "all rows" (`None`) mapped
to infinity so that it sorts after every number.

```python run
points = [{"n_train_rows_requested": s, "n_train_matches": 6} for s in (3000, None, 100, 1000)]
print("sort keys:", [rx._size_sort(p, "rows") for p in points])
ordered = sorted(points, key=lambda p: rx._size_sort(p, "rows"))
print("sorted   :", [p["n_train_rows_requested"] for p in ordered])
```

**Used by:** `_cached_curve_rows`.

## ENTRY run_curve
line: 469
kind: function

Computes one learning curve for the given models and leaves the points in the cache. A learning
curve shows how the score grows with the amount of training data. In every *repeat* the harness
holds out one match, trains on growing subsets of the other matches (growing by rows for
`curve="rows"`, by whole matches for `curve="matches"`) and scores each fit on the held-out
match. All models see the same subsets, because the draws depend only on the seed and the repeat
number.

The work is ordered repeat by repeat: all sizes of repeat 0 for every model (cheapest model
first), then repeat 1, and so on. If the run is interrupted, every model has the same complete
repeats and the models can still be compared.

**How it works.**

1. Take the cache file from `_curve_path` and the sizes from `_curve_sizes`. Order the models by
   `COST_RANK`.
2. For each model, count the planned points (`cfg.repeats` × number of sizes) that are missing
   from `_cached_curve_rows`, log the count and create one `GuardedFitPredict` with it.
3. Pick the harness function: `evaluate.learning_curve_by_rows` or `learning_curve_by_matches`.
4. For `repeat` = 0, 1, ...: call the harness function for each model with `n_repeats=repeat + 1`.
   The harness then goes through repeats 0 to `repeat`, finds all earlier ones in the cache and
   fits only the new one. Each new point is appended to the cache file at once.

```python run
print_log()
cfg = toy_config()                      # repeats=2, match_sizes=(1, 2)
data = rx.load_variant(cfg, "synced")

rx.run_curve(cfg, data, "matches", ["tabpfn", "rules"], "curve_matches")
```

Each model has 2 repeats × 2 sizes = 4 fits. Within a repeat `rules` goes first, with 12 training
rows (one match) and then 24 (two matches). Asking for a third repeat fits only that repeat;
repeats 0 and 1 are reported complete without a single fit:

```python run
rx.run_curve(replace(cfg, repeats=3), data, "matches", ["tabpfn", "rules"], "curve_matches")

lines = rx._curve_path(cfg, "matches", "synced").read_text().splitlines()
print()
print("lines in", rx._curve_path(cfg, "matches", "synced").name, ":", len(lines))
```

This is how `scripts/run_full.sh` works: a first pass with `--repeats 3`, later a pass with
`--repeats 10` that adds repeats 3 to 9. The points of the real run, from the committed
`results/learning_curve.json`:

```python run
real = json.loads(Path("results/learning_curve.json").read_text())
points = pd.DataFrame(real["variants"]["synced"]["rows"])
print("sizes:", real["sizes"], "| repeats:", real["repeats_planned"])
print(points.groupby(["curve", "model"]).agg(points=("repeat", "size"), repeats=("repeat", "nunique"),
                                             fit_minutes=("fit_seconds", lambda s: round(s.sum() / 60, 1))))
```

**Used by:** `run_stage`, for the stages `curve_rows` and `curve_matches`.

**Watch out:** the guards are created without fold lookup, so no `.info.json` files are written
for learning-curve fits.

## ENTRY _jsonable
line: 504
kind: function

Converts a nested Python object into something `json.dumps` accepts and that reads well in a
result file. Dicts, lists, tuples and NumPy arrays are walked recursively.

| Input | Output |
| --- | --- |
| dict | dict with string keys |
| list, tuple, NumPy array | list |
| `None`, `pd.NA` | `None` (JSON `null`) |
| Python or NumPy bool | `bool` |
| Python or NumPy integer | `int` |
| Python or NumPy float | `float` rounded to 4 decimals; `NaN` and ±infinity become `None` |
| `Path` | its string |
| string | unchanged |
| anything else | `str(obj)` |

```python run
obj = {
    "macro_f1": np.float64(0.654321987),
    "n": np.int64(16261),
    "complete": np.bool_(True),
    "ci95": (0.6376, float("nan")),
    "confusion": np.array([[8359, 492], [354, 5289]]),
    3: Path("results/cache"),
    "std": float("inf"),
    "missing": pd.NA,
    "when": pd.Timestamp("2026-11-30"),
}
for key, value in rx._jsonable(obj).items():
    print(f"{key!r:12} {value!r}")
```

The integer key 3 became the string `'3'`, the tuple a list, `NaN` and infinity `None`, and the
timestamp, which has no rule of its own, its string form.

**Used by:** `_write_json` (all result files) and `GuardedFitPredict.__call__` (the info files).

**Watch out:** every number in the result files is rounded to 4 decimals here. Code that
recomputes a metric and compares it with a result file has to round too.

## ENTRY _write_json
line: 526
kind: function

Writes a dict to a JSON file so that a reader never sees a half-written file. It creates the
parent directory, converts the payload with `_jsonable`, writes it to a temporary file next to
the target (`<name>.<process id>.tmp`) and then renames that file onto the target. The rename is
atomic, so the old file stays complete until the new one is complete. The process id in the
temporary name keeps two reports that run at the same time from writing into the same temporary
file.

```python run
out = Path(tempfile.mkdtemp()) / "results" / "demo.json"
rx._write_json(out, {"macro_f1": np.float64(0.65432), "ci95": [0.63, float("nan")], "folds": ("M1", "M2")})

print(out.read_text())
print("files in the directory:", [p.name for p in out.parent.iterdir()])
```

The file is indented by one space and ends with a newline. Only the target file is left in the
directory.

**Used by:** `report`, for `lomo_metrics.json`, `learning_curve.json`, `error_analysis.json` and
`run_config.json`.

## ENTRY _confusion_units
line: 537
kind: function

Counts, separately for every half of every match, how often each true class was predicted as
each class. The result has one row per match half and 16 count columns, one for each pair
(true class, predicted class).

It exists for the bootstrap. The confidence intervals of the report are computed by resampling
whole match halves many times and recomputing F1 each time. F1 only needs the confusion counts,
and counts of several halves can be added. So the predictions are reduced once to this small
table, and every resample only has to sum some of its rows.

**Inputs**

- `preds`: predictions with the columns `match_id`, `period_id`, `label` (true class 0 to 3) and
  `pred` (predicted class 0 to 3), for example from `load_lomo_predictions`.
- `prefix`: text put in front of every count column name. The report uses `""` for one model and
  `"a|"` / `"b|"` when two models are compared.

**Returns** a DataFrame with `match_id`, `period_id` and the columns `<prefix>c0` to
`<prefix>c15`. Column `c<code>` with `code = 4 * true class + predicted class` holds the count of
that pair, so `c5` is "pass predicted as pass" and `c4` is "pass predicted as no_event".

```python run
preds = pd.DataFrame({
    "match_id":  ["M1"] * 8,
    "period_id": [1, 1, 1, 1, 1, 2, 2, 2],
    "label":     [0, 1, 1, 1, 2, 0, 1, 3],
    "pred":      [0, 1, 1, 0, 2, 1, 1, 0],
})
print(preds.assign(code=4 * preds["label"] + preds["pred"]).to_string(index=False))

units = rx._confusion_units(preds, "")
print()
print("shape:", units.shape)
print(units.loc[:, (units != 0).any()].to_string(index=False))
```

The second table shows only the columns that are not all zero. In the first half the code 5
(pass predicted as pass) occurs twice, the codes 0, 4 and 10 once each. Reshaping the 16 counts
of a half to 4 × 4 gives its confusion matrix, and adding the rows gives the matrix of the match:

```python run
counts = units.drop(columns=["match_id", "period_id"]).to_numpy()
print("first half (rows = true class, columns = predicted class):")
print(counts[0].reshape(4, 4))
print("both halves added:")
print(counts.sum(axis=0).reshape(4, 4))

print("with prefix 'a|':", list(rx._confusion_units(preds, "a|").columns[:4]), "...")
```

**Used by:** `_model_block` (prefix `""`) and `_paired_block` (prefixes `"a|"` and `"b|"`), which
wrap the result in a `_Counts` object for the bootstrap.

**Watch out:** a half without any prediction row has no row in the result.

## ENTRY _outcome_units
line: 550
kind: function

Counts, separately for every half of every match and for each event class, the hits, false
alarms and misses of the end-to-end score. It is the counterpart of `_confusion_units` for the
second way of scoring, and exists for the same reason: the bootstrap resamples match halves and
only needs these counts.

The input is the *outcomes* table from `evaluate.match_events_to_predictions`. That function
pairs every labelled event with a predicted candidate of the same class within the tolerance and
returns one row per event and per unpaired prediction with an `outcome`:

- `tp` (true positive): an event that was paired with a prediction;
- `fn` (false negative): an event with no prediction near it, a miss;
- `fp` (false positive): a prediction with no event near it, a false alarm.

**Returns** a DataFrame with `match_id`, `period_id` and 9 count columns named
`<prefix><class>|<outcome>` for the classes `pass`, `shot`, `other` and the outcomes `tp`, `fp`,
`fn`. Combinations that do not occur are 0. An empty outcomes table gives an empty table with the
same columns.

```python run
events = pd.DataFrame({"match_id": "M1", "period_id": [1, 1, 1, 2, 2],
                       "t": [3.1, 6.1, 20.0, 3.1, 9.1],
                       "label_name": ["pass", "pass", "shot", "pass", "other"]})
predictions = pd.DataFrame({"match_id": "M1", "period_id": [1, 1, 1, 2, 2, 2],
                            "t": [3.0, 6.0, 12.0, 3.0, 9.0, 15.0],
                            "pred_name": ["pass", "shot", "pass", "pass", "other", "no_event"]})

outcomes = evaluate.match_events_to_predictions(events, predictions, 0.5)
print(outcomes.to_string(index=False))

units = rx._outcome_units(outcomes, "")
print()
print(units.to_string(index=False))
```

First half: the pass at 3.1 s is found by the pass prediction at 3.0 s (`pass|tp` = 1). The pass
at 6.1 s was predicted as a shot, which gives a missed pass (`pass|fn`) and a false shot
(`shot|fp`). The pass prediction at 12.0 s has no event (`pass|fp`), and the shot at 20.0 s has
no prediction (`shot|fn`). Second half: one pass and one "other" are found. The prediction
`no_event` at 15.0 s is not an event prediction and appears nowhere.

```python run
empty = rx._outcome_units(outcomes.iloc[:0], "a|")
print("empty input:", empty.shape, list(empty.columns[:5]), "...")
```

**Used by:** `_model_block` (prefix `""`) and `_paired_block` (prefixes `"a|"` and `"b|"`), which
wrap the result in a `_Counts` object for the bootstrap.

# TESTS tests/test_run_experiments.py

These tests run every stage of the runner end to end on a synthetic dataset of 4 matches with 48
candidates each, with fast fake models in place of the real ones, in pytest's temporary
directory. They establish that the result files have the documented structure, that their numbers
equal a direct recomputation from the cached predictions, and that caching, restarts, partial
caches and the leakage guard behave as described.

- `make_dataset` — helper: builds the synthetic candidate table (keys, labels, `cand_*` diagnostics, all features, `ball_speed_after` tied to the label) and the events table, including two events per match that have no candidate and are therefore always misses.
- `write_data` — helper: writes the synthetic tables as the `synced` dataset files and, on request, a `rawclock` version in which every fifth label is set to "no event".
- `FitLog` — helper class: a shared list in which the fake models record every fit, so tests can count fits and inspect the columns a model received.
- `FakeModel` — helper class: a deterministic stand-in for the real models whose predictions depend on the model name, so that different "models" disagree.
- `FakeModel.__init__` — sets the cache name (with the context cap, `none` for `tabpfn_full`) and a per-model offset.
- `FakeModel.fit` — records the model name, the training columns and the row count in `FitLog`; learns nothing.
- `FakeModel.predict_proba` — records the test columns and predicts a class from `ball_speed_after` plus the model's offset times `ball_z`, with probability 0.9 on that class.
- `fake_models` — fixture: empties `FitLog` and replaces `models.make_model` by a factory of `FakeModel` for the duration of a test.
- `fake_models.make` — the replacement factory: same signature as `make_model`, raises `ValueError` for an unknown model name.
- `make_cfg` — helper: a `Config` whose data, results, cache and log paths are all inside the test's temporary directory, with 2 repeats, small curve sizes and 200 bootstrap resamples.
- `read` — helper: loads one result JSON file from the configuration's results directory.
- `test_all_stages_write_documented_results` — after `run(cfg, "all")` the four result files contain every documented key for both label variants, nothing is listed as missing, the paired differences equal the difference of the two models' scores, the learning curve has one point per model, repeat and size, and every fake fit received exactly the feature columns.
- `test_lomo_metrics_match_recomputation_from_cache` — the candidate-level and end-to-end numbers in `lomo_metrics.json` equal (to 4 decimals) what `evaluate` gives directly on the cached fold files, the confidence interval contains the point estimate, and `load_lomo_predictions` returns the same rows in table order without the `_fingerprint` column.
- `test_second_run_performs_no_fits` — the first full run fits exactly once per fold and per curve point; a second full run fits nothing and reports the same numbers.
- `test_more_repeats_only_fit_the_new_ones` — raising the repeats from 1 to 2 fits only repeat 1, and within a repeat the models run in the order rules, xgboost, tabpfn.
- `test_report_on_partial_caches_lists_missing` — with one model never run and one fold file deleted, `report` fits nothing, marks the model with the deleted fold as incomplete and still reports it, lists everything that is absent under `missing`, and scores end to end only on events of the finished folds.
- `_direct_scores` — helper: recomputes one model's four pooled LOMO scores (candidate and end-to-end, macro and pass F1) straight from its cached fold files.
- `test_tabpfn_full_minus_xgboost_pair` — the paired block "tabpfn_full minus xgboost" holds both models' own scores and their difference with an interval around it, uses only the folds both models have, and is absent without error when either model has no fold.
- `test_summary_common_repeats_on_partial_run` — when two models have 3 repeats and one has 2, `summary` keeps each model's own count while `summary_common_repeats` uses only repeats 0 and 1 for all three, and a size that one model lacks completely is left out.
- `test_report_covers_only_planned_repeats_and_sizes` — a report asked for fewer repeats or fewer sizes than are cached leaves the extra points out and counts them in `repeats_cached_beyond_planned`.
- `test_report_with_nothing_cached` — `report` on an empty cache fits nothing, still writes all four files and lists more than five missing items.
- `test_stale_cache_is_not_reported` — after one label in the dataset file changes, the previously cached folds are no longer reported.
- `test_rawclock_stage_skipped_with_warning` — without the `rawclock` files the stage fits nothing, logs a warning, and the report lists the variant as missing.
- `test_guard_rejects_forbidden_columns` — `GuardedFitPredict` accepts the exact feature columns and raises `AssertionError` when a `cand_*` column, a key column or the label is added to the training or the test input.
- `test_model_table_has_only_keys_label_and_features` — the table returned by `load_variant` has exactly the key columns, `label` and the features, and no `cand_*` column.
- `test_smoke_subset` — in smoke mode the table has 3 matches with the requested number of rows each and all four classes present, both label variants contain the same candidates, and the events come only from those matches.
- `test_cli_parses_smoke_defaults` — `--smoke` switches the default results and cache directories to the smoke ones, no arguments give the full-run defaults, and an unknown model name exits with an error.
- `test_main_logs_to_file` — `main` returns 0 and the log file contains the per-fit lines and the report line.
