# evaluate

`src/tracking_events/evaluate.py` · Splits, scores and confidence intervals · 30 definitions explained · [back to the guide](README.md)

This module is the **evaluation harness**: everything that turns model predictions into the
numbers of the README. It answers three questions. How good is a model on matches it has never
seen? How sure are we about that number, given only 7 matches? How does the score grow with the
amount of training data?

It works on plain arrays and DataFrames and imports nothing else from the pipeline (no tracking
data, no features, no models), so every function can be tried on a few hand-made rows. A model
enters only as a `FitPredict` function: `fit_predict(X_train, y_train, X_test)` returns one row
of class probabilities per test row, with one column per class in the order of `CLASS_NAMES`
(`no_event`, `pass`, `shot`, `other`).

The functions fall into six groups, used in this order by `run_experiments.py`:

| Step | Functions | What happens |
| --- | --- | --- |
| 1. Splits | [`lomo_splits`](#lomo-splits) | Each match is the test match once, the others are the training matches |
| 2. Predictions | [`lomo_predict`](#lomo-predict) (uses [`_fit_predict_timed`](#u-fit-predict-timed), [`_check_proba`](#u-check-proba), [`_fingerprint`](#u-fingerprint), [`_cached_fold_ok`](#u-cached-fold-ok)) | Fit on the training matches, predict the held-out match, cache each fold on disk |
| 3. Candidate-level score | [`classification_metrics`](#classification-metrics) (uses [`_class_indices`](#u-class-indices), [`_prf`](#u-prf), [`_safe_div`](#u-safe-div)) | Precision, recall, F1 per class, macro F1, confusion matrix over candidate rows |
| 4. End-to-end score | [`end_to_end_metrics`](#end-to-end-metrics) = [`match_events_to_predictions`](#match-events-to-predictions) (uses [`_match_times`](#u-match-times)) + [`metrics_from_outcomes`](#metrics-from-outcomes) | Detections are matched one-to-one to the labelled events in time, then scored |
| 5. Uncertainty | [`bootstrap_ci`](#bootstrap-ci) | Confidence interval by resampling whole match halves |
| 6. Learning curves | [`learning_curve_by_matches`](#learning-curve-by-matches), [`learning_curve_by_rows`](#learning-curve-by-rows), [`summarise_learning_curve`](#summarise-learning-curve) (use [`_draw_test_and_order`](#u-draw-test-and-order), [`_canonical`](#u-canonical), [`_score_row`](#u-score-row), [`_rows_to_frame`](#u-rows-to-frame), [`_size_key`](#u-size-key), [`_CurveCache`](#u-CurveCache), [`_curve_fingerprint`](#u-curve-fingerprint), [`_check_cached`](#u-check-cached)) | Score against the amount of training data, with nested training subsets |

Constants a reader must know:

- `CLASS_NAMES = ("no_event", "pass", "shot", "other")`: a candidate's label is an index 0 to 3 into this tuple. `EVENT_CLASSES` is the same without `no_event`.
- `KEY_COLUMNS = ("match_id", "period_id", "frame_idx", "t")` identify a candidate row. `period_id` is the half (1 or 2), `t` is seconds since the start of that half.
- `TOLERANCE_S = 0.5`: a detection counts for an event if it is at most 0.5 s away. `MATCH_EPS_S = 1e-6` is added to absorb floating-point error.
- `LEARNING_CURVE_COLUMNS`: the 16 columns of a learning-curve result row.
- Two conventions hold everywhere. A division by zero gives 0 (a class with no rows has F1 = 0). Every random draw is seeded from integers only, so two runs and two models see identical splits.

## Contents

- [`lomo_splits`](#lomo-splits) · function
- [`_safe_div`](#u-safe-div) · function
- [`_prf`](#u-prf) · function
- [`_class_indices`](#u-class-indices) · function
- [`classification_metrics`](#classification-metrics) · function
- [`_match_times`](#u-match-times) · function
- [`match_events_to_predictions`](#match-events-to-predictions) · function
- [`metrics_from_outcomes`](#metrics-from-outcomes) · function
- [`end_to_end_metrics`](#end-to-end-metrics) · function
- [`bootstrap_ci`](#bootstrap-ci) · function
- [`_check_proba`](#u-check-proba) · function
- [`_fit_predict_timed`](#u-fit-predict-timed) · function
- [`_fingerprint`](#u-fingerprint) · function
- [`_cached_fold_ok`](#u-cached-fold-ok) · function
- [`lomo_predict`](#lomo-predict) · function
- [`_draw_test_and_order`](#u-draw-test-and-order) · function
- [`_canonical`](#u-canonical) · function
- [`_size_key`](#u-size-key) · function
- [`_CurveCache`](#u-CurveCache) · class
  - [`_CurveCache.__init__`](#u-CurveCache--u--init) · method
  - [`_CurveCache.key_of`](#u-CurveCache--key-of) · method
  - [`_CurveCache.get`](#u-CurveCache--get) · method
  - [`_CurveCache.add`](#u-CurveCache--add) · method
- [`_score_row`](#u-score-row) · function
- [`_rows_to_frame`](#u-rows-to-frame) · function
- [`_curve_fingerprint`](#u-curve-fingerprint) · function
- [`_check_cached`](#u-check-cached) · function
- [`learning_curve_by_matches`](#learning-curve-by-matches) · function
- [`learning_curve_by_rows`](#learning-curve-by-rows) · function
- [`summarise_learning_curve`](#summarise-learning-curve) · function
- [Tests](#tests)

## Setup for the examples

The examples share one toy table and one stand-in model. A *candidate* is a moment where the
ball's movement changes abruptly while a player is close; the real table has one row per
candidate with about 60 feature columns. The toy table has 3 matches with 8 candidates each
(4 per half) and one meaningful feature, `kick`, which is roughly 10 times the label plus noise.
The column `row_id` is passed along as a second "feature" only so that examples can show which
rows a model was given. The stand-in model ignores it.

```python
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from tracking_events import evaluate as ev
from tracking_events.schema import CLASS_NAMES, EVENT_CLASSES, KEY_COLUMNS

np.set_printoptions(precision=2, suppress=True, linewidth=100)
pd.set_option("display.width", 110)

FEATURES = ["kick", "row_id"]


def toy_table(matches=("A", "B", "C")):
    """8 candidate rows per match, 4 in each half. Labels: 0 no_event, 1 pass, 2 shot, 3 other."""
    rng = np.random.default_rng(2)
    label = np.array([0, 1, 1, 0, 2, 1, 3, 0])
    i = np.arange(8)
    parts = [
        pd.DataFrame({
            "match_id": m,
            "period_id": np.where(i < 4, 1, 2),
            "frame_idx": i * 50,                 # 50 frames = 2 s at 25 frames per second
            "t": (i % 4) * 2.0,                  # seconds since the start of the half
            "label": label,
            "kick": label * 10 + rng.normal(0, 6, 8).round(1),
        })
        for m in matches
    ]
    table = pd.concat(parts, ignore_index=True)
    table["row_id"] = np.arange(len(table))
    return table


def nearest_mean_model(x_train, y_train, x_test):
    """Stand-in model: a test row gets the class whose mean `kick` in the training rows is nearest."""
    classes = np.unique(y_train)
    means = np.array([x_train["kick"][y_train == c].mean() for c in classes])
    nearest = classes[np.abs(x_test["kick"].to_numpy()[:, None] - means).argmin(axis=1)]
    proba = np.zeros((len(x_test), len(CLASS_NAMES)))
    proba[np.arange(len(x_test)), nearest] = 1.0
    return proba


def toy_events():
    """Five labelled events of match A: what really happened, and when."""
    rows = [("A", 1, 10.0, "pass"), ("A", 1, 20.0, "pass"), ("A", 1, 30.0, "shot"),
            ("A", 1, 40.0, "other"), ("A", 2, 10.0, "pass")]
    return pd.DataFrame(rows, columns=["match_id", "period_id", "t", "label_name"])


def toy_detections():
    """Five candidates of match A with the class a model predicted for each."""
    rows = [("A", 1, 9.9, "pass"), ("A", 1, 10.3, "pass"), ("A", 1, 20.2, "shot"),
            ("A", 1, 30.5, "shot"), ("A", 1, 40.0, "no_event")]
    return pd.DataFrame(rows, columns=["match_id", "period_id", "t", "pred_name"])
```

---

<a id="lomo-splits"></a>

## `lomo_splits`

*function* · [`evaluate.py:67`](../../src/tracking_events/evaluate.py#L67)

```python
def lomo_splits(match_ids: Sequence[str]) -> list[tuple[list[str], str]]:
```

Builds the list of **leave-one-match-out** folds. Leave-one-match-out means: train on all
matches but one, test on the one left out, and repeat until every match has been the test match
once. Candidates of one match resemble each other (same teams, same camera system, same
referee), so a model tested on rows of a match it also trained on would look better than it is.

**Inputs** `match_ids`: any sequence of match ids. It may be the `match_id` column of a table
with one id per row. Duplicates are dropped and the order of first appearance is kept.

**Returns** a list with one `(train_match_ids, test_match_id)` pair per distinct match.

```python
for train, test in ev.lomo_splits(["A", "B", "C"]):
    print(f"train on {train}  ->  test on {test!r}")

match_column = toy_table()["match_id"]            # 24 rows: 8 x "A", 8 x "B", 8 x "C"
print("from a 24-row column     :", ev.lomo_splits(match_column))
print("order of first appearance:", ev.lomo_splits(["C", "A", "C", "B"]))

try:
    ev.lomo_splits(["A", "A"])
except ValueError as e:
    print("ValueError:", e)
```

Output:

```text
train on ['B', 'C']  ->  test on 'A'
train on ['A', 'C']  ->  test on 'B'
train on ['A', 'B']  ->  test on 'C'
from a 24-row column     : [(['B', 'C'], 'A'), (['A', 'C'], 'B'), (['A', 'B'], 'C')]
order of first appearance: [(['A', 'B'], 'C'), (['C', 'B'], 'A'), (['C', 'A'], 'B')]
ValueError: leave-one-match-out needs at least two distinct matches
```

Three matches give three folds. With the 7 real matches there are 7 folds, each training on 6
matches. One distinct match is an error because nothing would be left to train on.

**Used by:** [`lomo_predict`](#lomo-predict).

---

<a id="u-safe-div"></a>

## `_safe_div`

*function, internal helper* · [`evaluate.py:84`](../../src/tracking_events/evaluate.py#L84)

```python
def _safe_div(num: float, den: float) -> float:
```

Division that returns 0.0 when the denominator is 0 (or negative) instead of raising or
returning NaN. Precision, recall and F1 all use it, which gives the convention "a score whose
denominator is empty is 0".

```python
print("3 / 4 ->", ev._safe_div(3, 4))
print("0 / 5 ->", ev._safe_div(0, 5))
print("0 / 0 ->", ev._safe_div(0, 0))
print("7 / 0 ->", ev._safe_div(7, 0))
```

Output:

```text
3 / 4 -> 0.75
0 / 5 -> 0.0
0 / 0 -> 0.0
7 / 0 -> 0.0
```

**Used by:** [`_prf`](#u-prf) and the accuracy in [`classification_metrics`](#classification-metrics).

---

<a id="u-prf"></a>

## `_prf`

*function, internal helper* · [`evaluate.py:88`](../../src/tracking_events/evaluate.py#L88)

```python
def _prf(tp: float, fp: float, fn: float) -> tuple[float, float, float]:
```

Computes precision, recall and F1 of one class from three counts. `tp` (true positives) is the
number of correct detections, `fp` (false positives) the number of false alarms, `fn` (false
negatives) the number of misses.

- **Precision** = `tp / (tp + fp)`: of everything predicted as this class, the share that is right.
- **Recall** = `tp / (tp + fn)`: of everything that really is this class, the share that was found.
- **F1** = `2 * precision * recall / (precision + recall)`: the harmonic mean of the two. It is
  high only when both are high, so a model cannot score well by predicting a class always
  (recall 1, precision low) or almost never (precision 1, recall low).

Each of the three is 0 when its denominator is 0.

```python
cases = {
    "2 hits, 1 false alarm, 2 misses": (2, 1, 2),
    "9 hits, 1 false alarm, 9 misses": (9, 1, 9),
    "5 hits, nothing else": (5, 0, 0),
    "only 3 false alarms": (0, 3, 0),
    "only 4 misses": (0, 0, 4),
    "class does not occur at all": (0, 0, 0),
}
for text, (tp, fp, fn) in cases.items():
    p, r, f1 = ev._prf(tp, fp, fn)
    print(f"{text:32} tp={tp} fp={fp} fn={fn}   precision {p:.3f}  recall {r:.3f}  F1 {f1:.3f}")
```

Output:

```text
2 hits, 1 false alarm, 2 misses  tp=2 fp=1 fn=2   precision 0.667  recall 0.500  F1 0.571
9 hits, 1 false alarm, 9 misses  tp=9 fp=1 fn=9   precision 0.900  recall 0.500  F1 0.643
5 hits, nothing else             tp=5 fp=0 fn=0   precision 1.000  recall 1.000  F1 1.000
only 3 false alarms              tp=0 fp=3 fn=0   precision 0.000  recall 0.000  F1 0.000
only 4 misses                    tp=0 fp=0 fn=4   precision 0.000  recall 0.000  F1 0.000
class does not occur at all      tp=0 fp=0 fn=0   precision 0.000  recall 0.000  F1 0.000
```

First line: precision 2/3, recall 2/4, F1 = 2 · (2/3) · (1/2) / (2/3 + 1/2) = 4/7 = 0.571. Second
line: precision 0.9 and recall 0.5 average to 0.7, but F1 is 0.643 because the harmonic mean
leans towards the lower value. The last three lines show the zero convention.

The same function reproduces a published number. The committed results hold the counts of
XGBoost's end-to-end pass detections over all 7 held-out matches:

```python
stored = json.load(open("results/lomo_metrics.json"))
xgb_pass = stored["variants"]["synced"]["models"]["xgboost"]["end_to_end"]["per_class"]["pass"]
tp, fp, fn = xgb_pass["tp"], xgb_pass["fp"], xgb_pass["fn"]
p, r, f1 = ev._prf(tp, fp, fn)
print(f"tp={tp} fp={fp} fn={fn}")
print(f"recomputed: precision {p:.4f}  recall {r:.4f}  F1 {f1:.4f}")
print(f"stored    : precision {xgb_pass['precision']}  recall {xgb_pass['recall']}  F1 {xgb_pass['f1']}")
```

Output:

```text
tp=5326 fp=686 fn=736
recomputed: precision 0.8859  recall 0.8786  F1 0.8822
stored    : precision 0.8859  recall 0.8786  F1 0.8822
```

**Returns** the tuple `(precision, recall, f1)`.

**Used by:** [`classification_metrics`](#classification-metrics), [`metrics_from_outcomes`](#metrics-from-outcomes), and the bootstrap metric
functions [`_cand_metric`](run_experiments.md#u-cand-metric) and [`_e2e_metric`](run_experiments.md#u-e2e-metric) in `run_experiments.py`.

---

<a id="u-class-indices"></a>

## `_class_indices`

*function, internal helper* · [`evaluate.py:95`](../../src/tracking_events/evaluate.py#L95)

```python
def _class_indices(values: Any, name: str, k: int) -> np.ndarray:
```

Checks that a sequence of labels really holds class indices and returns it as a flat `int64`
array. It exists so that a wrong input fails loudly. Without it, a prediction of `1.7` would be
truncated to class 1 and a `NaN` would turn into an arbitrary integer.

**Inputs** `values`: the labels (array, list or pandas Series). `name`: used in the error message
(`"y_true"` or `"y_pred"`). `k`: the number of classes; valid indices are `0 .. k-1`.

**Accepted:** integer dtypes, floats that hold whole numbers, object arrays of such numbers, and
an empty input.

```python
ok = {
    "int64 array": np.array([0, 3, 1]),
    "whole floats": np.array([0.0, 3.0, 1.0]),
    "plain list": [2, 2, 0],
    "object array": np.array([1, 0], dtype=object),
    "nullable pandas Series": pd.Series([1, 2], dtype="Int64"),
    "empty": [],
}
for text, values in ok.items():
    out = ev._class_indices(values, "y_true", k=4)
    print(f"{text:24} -> {out} {out.dtype}")
```

Output:

```text
int64 array              -> [0 3 1] int64
whole floats             -> [0 3 1] int64
plain list               -> [2 2 0] int64
object array             -> [1 0] int64
nullable pandas Series   -> [1 2] int64
empty                    -> [] int64
```

**Rejected with `ValueError`:** everything else.

```python
bad = {
    "1.7 is not whole": [1.0, 1.7],
    "NaN": [0.0, np.nan],
    "4 with k=4": [0, 4],
    "negative": [-1, 1],
    "booleans": [True, False],
    "strings": ["0", "1"],
}
for text, values in bad.items():
    try:
        ev._class_indices(values, "y_pred", k=4)
    except ValueError as e:
        print(f"{text:18} ValueError: {e}")
```

Output:

```text
1.7 is not whole   ValueError: y_pred holds non-integral class indices
NaN                ValueError: y_pred holds NaN or infinite class indices
4 with k=4         ValueError: y_pred holds class indices outside 0..3
negative           ValueError: y_pred holds class indices outside 0..3
booleans           ValueError: y_pred must hold integer class indices, got dtype bool
strings            ValueError: y_pred must hold integer class indices, got dtype <U1
```

**Used by:** [`classification_metrics`](#classification-metrics), for both `y_true` and `y_pred`.

---

<a id="classification-metrics"></a>

## `classification_metrics`

*function* · [`evaluate.py:121`](../../src/tracking_events/evaluate.py#L121)

```python
def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Sequence[str] = CLASS_NAMES,
) -> dict[str, Any]:
```

Scores a classifier at the **candidate level**: every candidate row has a true class and a
predicted class, and the two are compared row by row. Returns precision, recall and F1 per
class, the macro F1, the accuracy and the confusion matrix.

**Macro F1** is the plain average of the per-class F1 values. Every class counts the same, however
rare it is, so the 138 shot rows of the real data weigh as much as the 9,047 `no_event` rows.
The average always runs over **all** classes in `class_names`. A class that occurs neither in the
truth nor in the predictions has F1 = 0 and pulls the average down.

**Inputs** `y_true`, `y_pred`: class indices of equal length (checked by [`_class_indices`](#u-class-indices)).
`class_names`: the names in index order, default `CLASS_NAMES`.

**Returns** a dict:

| Key | Meaning |
| --- | --- |
| `per_class` | `{name: {"precision", "recall", "f1", "support"}}`; `support` is the number of true rows of the class |
| `macro_f1` | mean of the per-class F1 over all classes |
| `accuracy` | share of rows predicted correctly (0 for an empty input) |
| `n` | number of rows |
| `confusion` | nested list; `confusion[i][j]` counts rows of true class `i` predicted as class `j` |

**How it works.**

1. Validate both arrays and check they have the same length.
2. Build the confusion matrix with one `np.bincount` over `y_true * k + y_pred`.
3. For class `i`: `tp` is the diagonal cell, `fp` is the rest of column `i` (predicted `i`, was
   something else), `fn` is the rest of row `i` (was `i`, predicted something else). `_prf` turns
   the three counts into precision, recall and F1.
4. Macro F1 is the mean of the F1 values, accuracy is the diagonal sum divided by `n`.

Six rows are enough to check every number by hand:

```python
names = np.array(CLASS_NAMES)
y_true = np.array([1, 1, 1, 0, 0, 2])
y_pred = np.array([1, 1, 0, 0, 1, 2])
print(pd.DataFrame({"true": names[y_true], "predicted": names[y_pred]}).T.to_string(header=False))

m = ev.classification_metrics(y_true, y_pred)
conf = pd.DataFrame(m["confusion"], index=[f"true {c}" for c in CLASS_NAMES], columns=CLASS_NAMES)
print("\nconfusion matrix (columns = predicted):")
print(conf)

i = 1  # the "pass" class, by hand from the matrix
tp = conf.iloc[i, i]
print(f"\npass by hand: tp={tp}  fp={conf.iloc[:, i].sum() - tp}  fn={conf.iloc[i, :].sum() - tp}")
print(pd.DataFrame(m["per_class"]).T.round(3))
print("macro F1:", round(m["macro_f1"], 3), "  accuracy:", round(m["accuracy"], 3), "  n:", m["n"])
```

Output:

```text
true       pass  pass      pass  no_event  no_event  shot
predicted  pass  pass  no_event  no_event      pass  shot

confusion matrix (columns = predicted):
               no_event  pass  shot  other
true no_event         1     1     0      0
true pass             1     2     0      0
true shot             0     0     1      0
true other            0     0     0      0

pass by hand: tp=2  fp=1  fn=1
          precision  recall     f1  support
no_event      0.500   0.500  0.500      2.0
pass          0.667   0.667  0.667      3.0
shot          1.000   1.000  1.000      1.0
other         0.000   0.000  0.000      0.0
macro F1: 0.542   accuracy: 0.667   n: 6
```

Pass: 2 passes were found, 1 pass was called `no_event` (fn) and 1 `no_event` was called pass
(fp), so precision = recall = F1 = 2/3. `no_event` has 1 of each, so 0.5. The single shot is
right, F1 = 1. `other` never occurs and gets 0. Macro F1 = (0.5 + 0.667 + 1 + 0) / 4 = 0.542,
although 4 of 6 rows (0.667) are correct.

On real results: the committed confusion matrix of XGBoost over all 16,261 candidates can be
expanded back into label arrays, and the function then returns the published macro F1.

```python
stored = json.load(open("results/lomo_metrics.json"))
cand = stored["variants"]["synced"]["models"]["xgboost"]["candidate"]
conf = np.array(cand["confusion"])
true_idx, pred_idx = np.indices(conf.shape)
y_true = np.repeat(true_idx.ravel(), conf.ravel())    # each cell (i, j) becomes conf[i, j] rows
y_pred = np.repeat(pred_idx.ravel(), conf.ravel())

m = ev.classification_metrics(y_true, y_pred)
print(pd.DataFrame(conf, index=[f"true {c}" for c in CLASS_NAMES], columns=CLASS_NAMES))
print(pd.DataFrame(m["per_class"]).T.round(3))
print("macro F1 recomputed:", round(m["macro_f1"], 4), "  stored:", cand["macro_f1"])
```

Output:

```text
               no_event  pass  shot  other
true no_event      8359   492    21    175
true pass           354  5289     6     64
true shot            30    21    83      4
true other         1012   210     1    140
          precision  recall     f1  support
no_event      0.857   0.924  0.889   9047.0
pass          0.880   0.926  0.902   5713.0
shot          0.748   0.601  0.667    138.0
other         0.366   0.103  0.160   1363.0
macro F1 recomputed: 0.6546   stored: 0.6546
```

The row `true other` shows why `other` scores so low: 1,012 of its 1,363 rows are predicted as
`no_event`.

**Used by:** [`_score_row`](#u-score-row) (learning curves), [`run_experiments._model_block`](run_experiments.md#u-model-block) (the
leave-one-match-out tables), and `models.py`, which uses it to compare candidate settings in
XGBoost's inner cross-validation.

**Watch out:** `support` counts true rows only. A class with support 0 can still have false
positives and a precision of 0.

---

<a id="u-match-times"></a>

## `_match_times`

*function, internal helper* · [`evaluate.py:172`](../../src/tracking_events/evaluate.py#L172)

```python
def _match_times(
    ev_t: np.ndarray, pr_t: np.ndarray, tol: float
) -> list[tuple[int, int]]:
```

Pairs the times of labelled events with the times of detections of the same class, one-to-one,
so that no pair is further apart than `tol` seconds. Among all possible pairings it returns the
one with the **most pairs**, and among those the one with the **smallest total time
difference**. This is the core of the end-to-end score: a matched event is a hit.

**Inputs** `ev_t`: event times in seconds. `pr_t`: detection times in seconds. `tol`: the largest
allowed distance (the caller passes 0.5 s plus `MATCH_EPS_S`).

**Returns** a list of `(event_index, detection_index)` pairs. Indices refer to positions in the
two input arrays. Unmatched events and detections do not appear.

**How it works.**

1. Put all times on one line, sort them and cut the line wherever two neighbours are more than
   `tol` apart. Points in different pieces (clusters) can never be paired, so each cluster is
   solved on its own and stays tiny.
2. Inside a cluster, build the matrix of time differences `|dt|` between its events (rows) and
   its detections (columns). A cell is *valid* if `|dt| <= tol`.
3. Replace every invalid cell by a large cost `big = tol * (smaller side + 1) + 1`. One invalid
   pair then costs more than any complete set of valid pairs together.
4. Solve the assignment problem with `scipy.optimize.linear_sum_assignment` (the Hungarian
   algorithm): it picks one cell per row and column with the smallest total cost. Because of
   step 3 it first avoids invalid cells wherever possible, then minimises the sum of `|dt|`.
5. Keep the picked cells that are valid.

A "closest pair first" rule would lose a hit on this input:

```python
from scipy.optimize import linear_sum_assignment

ev_t = np.array([0.0, 0.7])       # two labelled passes
pr_t = np.array([-0.4, 0.3])      # two detected passes
tol = 0.5

# the steps of _match_times for this single cluster (copied from the function)
dt = np.abs(ev_t[:, None] - pr_t[None, :])
valid = dt <= tol
big = tol * (min(ev_t.size, pr_t.size) + 1) + 1.0
cost = np.where(valid, dt, big)
rows, cols = linear_sum_assignment(cost)

print("|dt| (rows = events 0.0 and 0.7, columns = detections -0.4 and 0.3):")
print(dt)
print("valid:")
print(valid)
print("big =", big)
print("cost:")
print(cost)
print("assignment picks cells:", [(int(r), int(c)) for r, c in zip(rows, cols)])
print("_match_times returns  :", ev._match_times(ev_t, pr_t, tol))
```

Output:

```text
|dt| (rows = events 0.0 and 0.7, columns = detections -0.4 and 0.3):
[[0.4 0.3]
 [1.1 0.4]]
valid:
[[ True  True]
 [False  True]]
big = 2.5
cost:
[[0.4 0.3]
 [2.5 0.4]]
assignment picks cells: [(0, 0), (1, 1)]
_match_times returns  : [(0, 0), (1, 1)]
```

The closest pair is event 0.0 with detection 0.3 (0.3 s apart). A rule that pairs the closest
two first would take it, and the event at 0.7 would then have nothing left in reach (detection
-0.4 is 1.1 s away): one hit and one miss. The assignment compares totals instead. The two valid
pairs cost 0.4 + 0.4 = 0.8, the greedy choice costs 0.3 + 2.5 = 2.8, so both events are matched.

Clusters keep the problems small and independent:

```python
ev_t = np.array([10.0, 10.4, 50.0, 80.0])
pr_t = np.array([10.3, 50.2, 50.4, 120.0])
tol = 0.5

times = np.sort(np.concatenate([ev_t, pr_t]))
breaks = np.flatnonzero(np.diff(times) > tol) + 1          # copied from the function
print("clusters:", [c.tolist() for c in np.split(times, breaks)])

pairs = ev._match_times(ev_t, pr_t, tol)
print("pairs (event index, detection index):", pairs)
for e, p in pairs:
    print(f"  event at {ev_t[e]} s  <->  detection at {pr_t[p]} s")
```

Output:

```text
clusters: [[10.0, 10.3, 10.4], [50.0, 50.2, 50.4], [80.0], [120.0]]
pairs (event index, detection index): [(1, 0), (2, 1)]
  event at 10.4 s  <->  detection at 10.3 s
  event at 50.0 s  <->  detection at 50.2 s
```

In the first cluster two events compete for one detection; the nearer one (10.4 s, 0.1 s away)
gets it and the event at 10.0 s stays unmatched. In the second, one event has two detections in
reach and takes the nearer. The event at 80 s and the detection at 120 s are alone in their
clusters.

**Used by:** [`match_events_to_predictions`](#match-events-to-predictions), once per (match, half, class).

**Watch out:** a cluster is a chain. Its two ends can be far more than `tol` apart, which is why
the `valid` check inside the cluster is still needed.

---

<a id="match-events-to-predictions"></a>

## `match_events_to_predictions`

*function* · [`evaluate.py:209`](../../src/tracking_events/evaluate.py#L209)

```python
def match_events_to_predictions(
    events: pd.DataFrame,
    predictions: pd.DataFrame,
    tolerance_s: float = TOLERANCE_S,
) -> pd.DataFrame:
```

Decides, for the **end-to-end** score, which labelled events were detected. "End to end" means
the whole pipeline is judged against the event feed: an event counts as found only if some
candidate was proposed near it *and* classified as the right class. Events that no candidate is
near are misses, which the candidate-level score cannot see.

**Inputs**

- `events`: one row per labelled event with `match_id`, `period_id`, `t` (seconds since the start
  of the half) and `label_name` (`pass`, `shot` or `other`; `no_event` raises `ValueError`).
- `predictions`: one row per candidate with `match_id`, `period_id`, `t` and `pred_name`. Rows
  predicted `no_event` are ignored. An empty frame is allowed.
- `tolerance_s`: largest time distance for a match, default 0.5 s. Exactly 0.5 s still counts.

**Returns** one row per event and one row per unmatched detection:

| Column | Meaning |
| --- | --- |
| `match_id`, `period_id`, `class_name` | the group the row belongs to |
| `outcome` | `tp`: event matched to a detection. `fn`: event with no detection (a miss). `fp`: detection with no event (a false alarm) |
| `t_event` | time of the event, NaN for `fp` rows |
| `t_pred` | time of the detection, NaN for `fn` rows |

**How it works.**

1. Drop the `no_event` predictions.
2. Group events and detections by (match, half, class). Only an event and a detection in the
   same group can be paired, so a detection of the wrong class never helps.
3. In each group, pair the sorted times with [`_match_times`](#u-match-times) (most pairs first, then smallest
   total time difference). Each detection serves at most one event.
4. Paired events become `tp`, the other events `fn`, the unpaired detections `fp`.
5. Sort the rows by match, half, class and time.

```python
events, detections = toy_events(), toy_detections()
print("labelled events:")
print(events.to_string(index=False))
print("\ndetections:")
print(detections.to_string(index=False))

outcomes = ev.match_events_to_predictions(events, detections)
print("\noutcomes:")
print(outcomes.to_string(index=False))
```

Output:

```text
labelled events:
match_id  period_id    t label_name
       A          1 10.0       pass
       A          1 20.0       pass
       A          1 30.0       shot
       A          1 40.0      other
       A          2 10.0       pass

detections:
match_id  period_id    t pred_name
       A          1  9.9      pass
       A          1 10.3      pass
       A          1 20.2      shot
       A          1 30.5      shot
       A          1 40.0  no_event

outcomes:
match_id  period_id class_name outcome  t_event  t_pred
       A          1      other      fn     40.0     NaN
       A          1       pass      tp     10.0     9.9
       A          1       pass      fp      NaN    10.3
       A          1       pass      fn     20.0     NaN
       A          1       shot      fp      NaN    20.2
       A          1       shot      tp     30.0    30.5
       A          2       pass      fn     10.0     NaN
```

Reading the outcome rows from the top:

- The `other` event at 40.0 s has a candidate exactly on it, but that candidate was predicted
  `no_event`, so the event is a miss (`fn`).
- The pass at 10.0 s has two pass detections in reach (9.9 s and 10.3 s). It takes the nearer
  one; the second detection is a false alarm (`fp`).
- The pass at 20.0 s has a detection 0.2 s away, but of class shot. The result is a missed pass
  (`fn`) *and* a false shot (`fp`).
- The shot at 30.0 s is matched to the detection at 30.5 s, exactly at the tolerance.
- The pass at 10.0 s of the second half has no detection in its half. The unused detection at
  10.3 s of the first half cannot serve it.

**Used by:** [`end_to_end_metrics`](#end-to-end-metrics), [`run_experiments._model_result`](run_experiments.md#u-model-result) (the outcome table that the
bootstrap resamples) and `visualize.py`, which colours detections in the animation by these
outcomes.

**Watch out:** the function does not check that `pred_name` is a known class. An unknown name
forms its own group and produces `fp` rows that [`metrics_from_outcomes`](#metrics-from-outcomes) then ignores.

---

<a id="metrics-from-outcomes"></a>

## `metrics_from_outcomes`

*function* · [`evaluate.py:291`](../../src/tracking_events/evaluate.py#L291)

```python
def metrics_from_outcomes(
    outcomes: pd.DataFrame,
    class_names: Sequence[str] = EVENT_CLASSES,
) -> dict[str, Any]:
```

Turns a table of `tp` / `fn` / `fp` rows into the end-to-end scores: precision, recall and F1
per event class and their macro F1 (the plain average over the classes, every class weighing
the same). It is separate from the matching so that the bootstrap can re-score a resampled
outcome table without matching again.

**Inputs** `outcomes`: the output of [`match_events_to_predictions`](#match-events-to-predictions), or any subset or resample of
its rows. Only the columns `class_name` and `outcome` are read. `class_names`: the classes to
score, default `EVENT_CLASSES` (`pass`, `shot`, `other`).

**Returns** a dict with `per_class` (per class: `precision`, `recall`, `f1`, `support` = `tp + fn`
= number of labelled events, and the raw counts `tp`, `fp`, `fn`), `macro_f1`, and `n` (the
number of labelled events over the scored classes).

```python
outcomes = ev.match_events_to_predictions(toy_events(), toy_detections())
print(outcomes[["period_id", "class_name", "outcome"]].T.to_string(header=False))

m = ev.metrics_from_outcomes(outcomes)
print()
print(pd.DataFrame(m["per_class"]).T.round(3))
print("macro F1:", round(m["macro_f1"], 3), "  n events:", m["n"])
```

Output:

```text
period_id       1     1     1     1     1     1     2
class_name  other  pass  pass  pass  shot  shot  pass
outcome        fn    tp    fp    fn    fp    tp    fn

       precision  recall     f1  support   tp   fp   fn
pass         0.5   0.333  0.400      3.0  1.0  1.0  2.0
shot         0.5   1.000  0.667      1.0  1.0  1.0  0.0
other        0.0   0.000  0.000      1.0  0.0  0.0  1.0
macro F1: 0.356   n events: 5
```

Pass: 1 hit, 1 false alarm, 2 misses, so precision 1/2, recall 1/3 and F1 0.4. Shot: 1 hit and
1 false alarm, F1 0.667. Other: 1 miss, F1 0. Macro F1 = (0.4 + 0.667 + 0) / 3 = 0.356.

A subset of the rows is scored the same way, which is what the bootstrap relies on:

```python
outcomes = ev.match_events_to_predictions(toy_events(), toy_detections())
first_half = outcomes[outcomes["period_id"] == 1]
m = ev.metrics_from_outcomes(first_half)
print("first half only   : pass F1", round(m["per_class"]["pass"]["f1"], 3), " n events:", m["n"])

m = ev.metrics_from_outcomes(outcomes, class_names=["pass"])
print("scored on pass only: macro F1", round(m["macro_f1"], 3), " n events:", m["n"])

m = ev.metrics_from_outcomes(outcomes.iloc[:0])
print("no rows at all     : macro F1", m["macro_f1"], " n events:", m["n"])
```

Output:

```text
first half only   : pass F1 0.5  n events: 4
scored on pass only: macro F1 0.4  n events: 3
no rows at all     : macro F1 0.0  n events: 0
```

**Used by:** [`end_to_end_metrics`](#end-to-end-metrics), and [`run_experiments._model_block`](run_experiments.md#u-model-block) for the end-to-end scores
overall and per held-out match.

---

<a id="end-to-end-metrics"></a>

## `end_to_end_metrics`

*function* · [`evaluate.py:327`](../../src/tracking_events/evaluate.py#L327)

```python
def end_to_end_metrics(
    events: pd.DataFrame,
    predictions: pd.DataFrame,
    tolerance_s: float = TOLERANCE_S,
    class_names: Sequence[str] = EVENT_CLASSES,
) -> dict[str, Any]:
```

The end-to-end score in one call: match the detections to the labelled events with
[`match_events_to_predictions`](#match-events-to-predictions), then score the outcome rows with [`metrics_from_outcomes`](#metrics-from-outcomes). An
event is found if a detection of the same class lies within `tolerance_s` seconds in the same
match and half; an event with no candidate anywhere near it is a miss.

**Inputs** `events`, `predictions` and `tolerance_s` as in [`match_events_to_predictions`](#match-events-to-predictions);
`class_names` as in [`metrics_from_outcomes`](#metrics-from-outcomes).

**Returns** the dict of [`metrics_from_outcomes`](#metrics-from-outcomes): `per_class`, `macro_f1` and `n` (number of
labelled events).

```python
events, detections = toy_events(), toy_detections()
m = ev.end_to_end_metrics(events, detections)
print(pd.DataFrame(m["per_class"]).T.round(3))
print("macro F1:", round(m["macro_f1"], 3), "  n events:", m["n"])

two_steps = ev.metrics_from_outcomes(ev.match_events_to_predictions(events, detections))
print("same as the two steps:", m == two_steps)

for tol in (0.05, 0.25, 0.5):
    m = ev.end_to_end_metrics(events, detections, tolerance_s=tol)
    hits = {c: m["per_class"][c]["tp"] for c in EVENT_CLASSES}
    print(f"tolerance {tol:4} s: hits {hits}  macro F1 {m['macro_f1']:.3f}")
```

Output:

```text
       precision  recall     f1  support   tp   fp   fn
pass         0.5   0.333  0.400      3.0  1.0  1.0  2.0
shot         0.5   1.000  0.667      1.0  1.0  1.0  0.0
other        0.0   0.000  0.000      1.0  0.0  0.0  1.0
macro F1: 0.356   n events: 5
same as the two steps: True
tolerance 0.05 s: hits {'pass': 0, 'shot': 0, 'other': 0}  macro F1 0.000
tolerance 0.25 s: hits {'pass': 1, 'shot': 0, 'other': 0}  macro F1 0.133
tolerance  0.5 s: hits {'pass': 1, 'shot': 1, 'other': 0}  macro F1 0.356
```

The tolerance decides what counts. At 0.05 s nothing matches (the nearest detection is 0.1 s
off). At 0.25 s the pass at 10.0 s is found. At 0.5 s the shot detected 0.5 s late counts too.

**Used by:** tests only (`tests/test_evaluate.py`, `tests/test_run_experiments.py`). The
experiment runner calls the two steps separately because it needs the outcome table for the
bootstrap.

**Watch out:** the docstring says the result has the structure of [`classification_metrics`](#classification-metrics)
without `accuracy`. It also has no `confusion` entry.

---

<a id="bootstrap-ci"></a>

## `bootstrap_ci`

*function* · [`evaluate.py:348`](../../src/tracking_events/evaluate.py#L348)

```python
def bootstrap_ci(
    units: pd.DataFrame,
    metric_fn: Callable[[pd.DataFrame], float],
    group_cols: Sequence[str] = ("match_id", "period_id"),
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, float]:
```

Puts a confidence interval around a score with a **percentile bootstrap over match halves**. A
bootstrap asks "how much would this score move if we had collected slightly different data?" by
recomputing it many times on resampled copies of the data, each drawn with replacement from the
original. The percentile interval is the range that holds the middle 95% of these recomputed
scores.

The resampling unit is a whole match half (`match_id`, `period_id`), never a single row. Rows of
one half are not independent (same teams, same game state), and resampling single rows would
make the interval too narrow.

**Inputs**

- `units`: any DataFrame that has the `group_cols`. Typically one row per event outcome or per
  candidate.
- `metric_fn`: a function that takes such a DataFrame and returns one number.
- `group_cols`: the columns that define a resampling unit, default `("match_id", "period_id")`.
- `n_boot`: number of resamples, default 1000. `alpha`: 0.05 gives a 95% interval. `seed`: seed of
  the random draws.

**Returns** a dict:

| Key | Meaning |
| --- | --- |
| `point` | `metric_fn(units)` on the original data |
| `lo`, `hi` | the `alpha/2` and `1 - alpha/2` quantiles of the resampled values |
| `n_groups` | number of distinct groups (halves) |
| `n_boot` | number of resamples requested |
| `n_failed` | resamples where `metric_fn` returned NaN; they are left out of the quantiles |

**How it works.**

1. Compute the point value on the original table.
2. Number the groups 0 to `G-1` in sorted order of their key and remember the rows of each.
3. For each resample, draw `G` group numbers with replacement (`rng.integers(0, G, size=G)`),
   concatenate the rows of the drawn groups (a group drawn twice appears twice) and call
   `metric_fn` on the result.
4. Take the two quantiles of the collected values with `np.quantile`.

The example has 4 halves and scores the recall (share of events that were hit). Six resamples
are few enough to follow each one:

```python
units = pd.DataFrame({
    "match_id": ["A"] * 6 + ["B"] * 8,
    "period_id": [1] * 4 + [2] * 2 + [1] * 5 + [2] * 3,
    "hit": [1, 1, 1, 1,   1, 0,   1, 1, 0, 0, 0,   1, 1, 1],
})
per_half = units.groupby(["match_id", "period_id"])["hit"].agg(events="size", hits="sum")
print(per_half.reset_index().assign(group=range(4)).to_string(index=False))

seen = []
def recall(df):
    value = float(df["hit"].mean())
    seen.append((int(df["hit"].sum()), len(df), value))
    return value

res = ev.bootstrap_ci(units, recall, n_boot=6, seed=0)

rng = np.random.default_rng(0)                      # the same draws as inside the function
print("\npoint value: %d hits / %d events = %.3f" % seen[0])
for b, (hits, n, value) in enumerate(seen[1:]):
    draw = rng.integers(0, 4, size=4)
    print(f"resample {b}: groups {draw} -> {hits:2d} hits / {n:2d} events = {value:.3f}")

values = sorted(v for _, _, v in seen[1:])
print("\nsorted values:", np.round(values, 3))
print("2.5% and 97.5% quantile:", np.round(np.quantile(values, [0.025, 0.975]), 3))
print("returned:", {k: round(v, 3) for k, v in res.items()})
```

Output:

```text
match_id  period_id  events  hits  group
       A          1       4     4      0
       A          2       2     1      1
       B          1       5     2      2
       B          2       3     3      3

point value: 10 hits / 14 events = 0.714
resample 0: groups [3 2 2 1] ->  8 hits / 15 events = 0.533
resample 1: groups [1 0 0 0] -> 13 hits / 14 events = 0.929
resample 2: groups [0 3 2 3] -> 12 hits / 15 events = 0.800
resample 3: groups [2 2 3 2] ->  9 hits / 18 events = 0.500
resample 4: groups [2 2 2 3] ->  9 hits / 18 events = 0.500
resample 5: groups [1 3 2 0] -> 10 hits / 14 events = 0.714

sorted values: [0.5  0.5  0.53 0.71 0.8  0.93]
2.5% and 97.5% quantile: [0.5  0.91]
returned: {'point': 0.714, 'lo': 0.5, 'hi': 0.913, 'n_groups': 4, 'n_boot': 6, 'n_failed': 0}
```

Resample 0 drew groups 3, 2, 2, 1: half B-2 once, B-1 twice and A-2 once. That gives
3 + 2 + 2 + 1 = 8 hits in 3 + 5 + 5 + 2 = 15 events, recall 0.533. Resample 1 drew A-1 three times
and reached 0.929. The interval is read off the sorted values: with six values the 2.5% quantile
sits at the lowest one and the 97.5% quantile just below the highest (`np.quantile`
interpolates linearly between neighbours).

With the default 1000 resamples the interval settles. Four halves are very few, so it is wide:

```python
units = pd.DataFrame({
    "match_id": ["A"] * 6 + ["B"] * 8,
    "period_id": [1] * 4 + [2] * 2 + [1] * 5 + [2] * 3,
    "hit": [1, 1, 1, 1,   1, 0,   1, 1, 0, 0, 0,   1, 1, 1],
})
recall = lambda df: float(df["hit"].mean())
for alpha in (0.05, 0.5):
    res = ev.bootstrap_ci(units, recall, n_boot=1000, alpha=alpha, seed=0)
    print(f"{100 * (1 - alpha):.0f}% interval: recall {res['point']:.3f} [{res['lo']:.3f}, {res['hi']:.3f}]")
print("same seed, same result:", ev.bootstrap_ci(units, recall) == ev.bootstrap_ci(units, recall))
```

Output:

```text
95% interval: recall 0.714 [0.429, 1.000]
50% interval: recall 0.714 [0.615, 0.818]
same seed, same result: True
```

**Paired differences.** To compare two models, the README reports the interval of "model a minus
model b". This needs no extra function: `metric_fn` returns the difference of the two scores
on the *same* resampled halves. Whatever makes a half easy or hard affects both models alike and
cancels, so the interval of the difference can be much tighter than the two separate intervals
suggest.

```python
both = pd.DataFrame({
    "match_id": ["A"] * 6 + ["B"] * 8,
    "period_id": [1] * 4 + [2] * 2 + [1] * 5 + [2] * 3,
    "hit_a": [1, 1, 1, 1,   1, 0,   1, 1, 0, 0, 0,   1, 1, 1],
    "hit_b": [1, 1, 1, 0,   0, 0,   1, 0, 0, 0, 0,   1, 1, 0],   # one hit fewer in every half
})
metrics = {
    "recall of model a": lambda df: float(df["hit_a"].mean()),
    "recall of model b": lambda df: float(df["hit_b"].mean()),
    "a minus b (paired)": lambda df: float(df["hit_a"].mean() - df["hit_b"].mean()),
}
for text, fn in metrics.items():
    res = ev.bootstrap_ci(both, fn, n_boot=1000, seed=0)
    print(f"{text:19} {res['point']:+.3f}  95% interval [{res['lo']:+.3f}, {res['hi']:+.3f}]")
```

Output:

```text
recall of model a   +0.714  95% interval [+0.429, +1.000]
recall of model b   +0.429  95% interval [+0.143, +0.714]
a minus b (paired)  +0.286  95% interval [+0.222, +0.400]
```

The two separate intervals overlap widely, yet the interval of the difference stays clear of 0:
model a is ahead in every half, so it is ahead in every resample.

A resample can make a metric undefined. Such resamples are counted, not hidden:

```python
units = pd.DataFrame({
    "match_id": ["A"] * 6 + ["B"] * 8,
    "period_id": [1] * 4 + [2] * 2 + [1] * 5 + [2] * 3,
    "hit": [1, 1, 1, 1,   1, 0,   1, 1, 0, 0, 0,   1, 1, 1],
})
def recall_in_match_a(df):
    part = df[df["match_id"] == "A"]
    return float(part["hit"].mean()) if len(part) else float("nan")   # NaN if no half of A was drawn

res = ev.bootstrap_ci(units, recall_in_match_a, n_boot=1000, seed=0)
print({k: round(v, 3) for k, v in res.items()})
```

Output:

```text
{'point': 0.833, 'lo': 0.5, 'hi': 1.0, 'n_groups': 4, 'n_boot': 1000, 'n_failed': 62}
```

A resample holds no half of match A with probability (1/2)^4 = 1/16, about 62 of 1000.

**Used by:** [`run_experiments._multi_ci`](run_experiments.md#u-multi-ci), which produces every bracketed interval of the README
(1000 resamples, seed 0, 14 halves from 7 matches) and the paired differences between models.
It feeds a compact table with one row per half and a custom `group_cols`.

**Watch out:**

- `metric_fn` is called `n_boot + 1` times; the first call is the point value.
- With only 14 halves the interval is approximate and tends to be slightly too narrow.
- A missing value in a group column makes the function fail with the unhelpful message
  `cannot convert float NaN to integer`.
- If every resample returns NaN, `lo` and `hi` are NaN.

---

<a id="u-check-proba"></a>

## `_check_proba`

*function, internal helper* · [`evaluate.py:405`](../../src/tracking_events/evaluate.py#L405)

```python
def _check_proba(proba: np.ndarray, n_rows: int) -> np.ndarray:
```

Guards the harness against a model that returns the wrong thing. A `FitPredict` function must
return one row per test row and one probability column per class (4 columns, in the order of
`CLASS_NAMES`). Anything else raises `ValueError` right after the fit, before a wrongly shaped
array can turn into wrong scores.

**Returns** the input as a float array when the shape is right.

```python
good = [[0.7, 0.1, 0.1, 0.1], [0, 1, 0, 0]]
print("accepted:")
print(ev._check_proba(good, n_rows=2))

bad = {
    "3 columns": np.zeros((2, 3)),
    "one row short": np.zeros((1, 4)),
    "class labels, not probabilities": np.array([1, 0]),
}
for text, proba in bad.items():
    try:
        ev._check_proba(proba, n_rows=2)
    except ValueError as e:
        print(f"{text:32} ValueError: {e}")
```

Output:

```text
accepted:
[[0.7 0.1 0.1 0.1]
 [0.  1.  0.  0. ]]
3 columns                        ValueError: fit_predict returned shape (2, 3), expected (2, 4)
one row short                    ValueError: fit_predict returned shape (1, 4), expected (2, 4)
class labels, not probabilities  ValueError: fit_predict returned shape (2,), expected (2, 4)
```

**Used by:** [`_fit_predict_timed`](#u-fit-predict-timed).

**Watch out:** only the shape is checked. Rows that do not sum to 1, or NaN values, pass.

---

<a id="u-fit-predict-timed"></a>

## `_fit_predict_timed`

*function, internal helper* · [`evaluate.py:414`](../../src/tracking_events/evaluate.py#L414)

```python
def _fit_predict_timed(
    fit_predict: FitPredict,
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: Sequence[str],
    label_col: str,
) -> tuple[np.ndarray, float]:
```

Runs one fit-and-predict of a model and measures how long it took. It is the single place where
the harness hands data to a model, so it also fixes what the model gets to see: the feature
columns only, never the keys (`match_id`, time) or the label column of the test rows.

**Inputs** `fit_predict`: the model function. `train`, `test`: two slices of the candidate table.
`feature_cols`: the columns the model may read. `label_col`: the column with the class index.

**Returns** `(proba, seconds)`: the checked probability array with one row per test row, and the
wall-clock time of the call in seconds.

**How it works.** It cuts `train` and `test` down to the feature columns and resets their index
to 0, 1, 2, …, converts the training labels to an `int64` array, calls
`fit_predict(x_train, y_train, x_test)` between two readings of `time.perf_counter()`, and
passes the result through [`_check_proba`](#u-check-proba).

```python
table = toy_table()
train = table[table["match_id"] != "C"]
test = table[table["match_id"] == "C"]
print("test slice as the harness holds it (index 16..23, with keys and label):")
print(test.head(3).to_string())

def spy_model(x_train, y_train, x_test):
    print("\nthe model receives:")
    print("  x_train", x_train.shape, list(x_train.columns))
    print("  y_train", y_train.dtype, y_train)
    print("  x_test ", x_test.shape, list(x_test.columns), "index", x_test.index.tolist())
    return nearest_mean_model(x_train, y_train, x_test)

proba, seconds = ev._fit_predict_timed(spy_model, train, test, FEATURES, "label")
print("\nproba shape:", proba.shape, " first rows:")
print(proba[:3])
print("seconds is a non-negative float:", isinstance(seconds, float) and seconds >= 0)
```

Output:

```text
test slice as the harness holds it (index 16..23, with keys and label):
   match_id  period_id  frame_idx    t  label  kick  row_id
16        C          1          0  0.0      0   3.3      16
17        C          1         50  2.0      1   6.4      17
18        C          1        100  4.0      1  10.8      18

the model receives:
  x_train (16, 2) ['kick', 'row_id']
  y_train int64 [0 1 1 0 2 1 3 0 0 1 1 0 2 1 3 0]
  x_test  (8, 2) ['kick', 'row_id'] index [0, 1, 2, 3, 4, 5, 6, 7]

proba shape: (8, 4)  first rows:
[[1. 0. 0. 0.]
 [0. 1. 0. 0.]
 [0. 1. 0. 0.]]
seconds is a non-negative float: True
```

**Used by:** [`lomo_predict`](#lomo-predict) (once per fold) and [`_score_row`](#u-score-row) (once per learning-curve point).

---

<a id="u-fingerprint"></a>

## `_fingerprint`

*function, internal helper* · [`evaluate.py:431`](../../src/tracking_events/evaluate.py#L431)

```python
def _fingerprint(table: pd.DataFrame, cols: Sequence[str]) -> str:
```

Computes a short text that identifies the *content* of some columns of a table. Two tables get
the same fingerprint only if they have the same number of rows, the same column names and the
same values in the same row order. The caches use it to notice that the data has changed since
a result was stored.

**Returns** a string `"<number of rows>:<column names>:<16 hex digits>"`.

**How it works.**

1. `pd.util.hash_pandas_object` turns each row of the chosen columns into one 64-bit number (the
   index is left out).
2. Row `i` (counting from 1) is multiplied by `i * 0x9E3779B97F4A7C15`, with 64-bit wrap-around.
   The multiplier depends on the position, so swapping two rows changes the result.
3. All products are combined with XOR into one 64-bit number, printed as 16 hex digits. An empty
   table gives 16 zeros.

```python
table = toy_table()
cols = ["match_id", "label", "kick"]
print("original           :", ev._fingerprint(table, cols))
print("same content again :", ev._fingerprint(toy_table(), cols))

changed = table.copy()
changed.loc[5, "kick"] += 0.1
print("one value changed  :", ev._fingerprint(changed, cols))
print("rows reversed      :", ev._fingerprint(table.iloc[::-1], cols))
print("fewer columns      :", ev._fingerprint(table, ["match_id", "label"]))
print("first 8 rows       :", ev._fingerprint(table.head(8), cols))

other = table.assign(row_id=0)            # row_id is not among the hashed columns
print("unhashed col changed:", ev._fingerprint(other, cols))
```

Output:

```text
original           : 24:match_id,label,kick:76e6fcd20bcb4ff7
same content again : 24:match_id,label,kick:76e6fcd20bcb4ff7
one value changed  : 24:match_id,label,kick:21fcccd9f0e26cd3
rows reversed      : 24:match_id,label,kick:b6b1eec2f07a5052
fewer columns      : 24:match_id,label:46ba840dac2c5685
first 8 rows       : 8:match_id,label,kick:e0ec646c571abf8e
unhashed col changed: 24:match_id,label,kick:76e6fcd20bcb4ff7
```

Only the first two lines and the last agree: the fingerprint reacts to values, row order, the
column set and the row count, and ignores columns that are not listed.

**Used by:** [`lomo_predict`](#lomo-predict) (over the keys, the label and all feature columns of the whole table),
[`_curve_fingerprint`](#u-curve-fingerprint) for the learning-curve cache, and [`run_experiments._lomo_fingerprint`](run_experiments.md#u-lomo-fingerprint).

**Watch out:** the dtype matters. A column of integers `1, 2` and a column of floats `1.0, 2.0`
give different fingerprints.

---

<a id="u-cached-fold-ok"></a>

## `_cached_fold_ok`

*function, internal helper* · [`evaluate.py:441`](../../src/tracking_events/evaluate.py#L441)

```python
def _cached_fold_ok(
    cached: pd.DataFrame, test: pd.DataFrame, label_col: str, fingerprint: str
) -> bool:
```

Decides whether a fold stored on disk by an earlier run may be reused in place of a new fit. A
*fold* is the set of predictions for one held-out match. Reusing is safe only if the stored
predictions belong to exactly the rows now being asked for and were computed from the same
data.

**Inputs** `cached`: the DataFrame read from the fold's parquet file. `test`: the rows of the
held-out match in the current table. `label_col`: name of the label column. `fingerprint`: the
[`_fingerprint`](#u-fingerprint) of the current table.

**Returns** `True` only if all of these hold:

1. `cached` and `test` have the same number of rows.
2. `cached` has the key columns, the label column and a [`_fingerprint`](#u-fingerprint) column.
3. Every row of `cached` carries the current fingerprint.
4. Keys and labels agree row by row. `t` is compared with a slack of 1e-9 s, the other columns
   as text.

```python
table = toy_table()
cache_dir = Path(tempfile.mkdtemp())
ev.lomo_predict(table, FEATURES, nearest_mean_model, cache_dir=cache_dir, model_name="toy")

cached = pd.read_parquet(cache_dir / "toy__A.parquet")       # the stored fold of match A
test = table[table["match_id"] == "A"]
fp = ev._fingerprint(table, [*KEY_COLUMNS, "label", *FEATURES])
print("stored columns:", list(cached.columns))
print("stored fingerprint:", cached["_fingerprint"].iloc[0])

checks = {
    "unchanged": (cached, test, fp),
    "t differs by 1e-12 s": (cached, test.assign(t=test["t"] + 1e-12), fp),
    "table changed (other fingerprint)": (cached, test, "24:other:0000000000000000"),
    "one row fewer in the file": (cached.iloc[:-1], test, fp),
    "a label differs": (cached, test.assign(label=0), fp),
    "file from before fingerprints": (cached.drop(columns="_fingerprint"), test, fp),
}
for text, (c, t, f) in checks.items():
    print(f"{text:34} -> {ev._cached_fold_ok(c, t, 'label', f)}")
```

Output:

```text
stored columns: ['match_id', 'period_id', 'frame_idx', 't', 'label', 'fold', 'proba_no_event', 'proba_pass', 'proba_shot', 'proba_other', 'pred', 'pred_name', 'fit_seconds', '_fingerprint']
stored fingerprint: 24:match_id,period_id,frame_idx,t,label,kick,row_id:4d9dc15eefabb5e8
unchanged                          -> True
t differs by 1e-12 s               -> True
table changed (other fingerprint)  -> False
one row fewer in the file          -> False
a label differs                    -> False
file from before fingerprints      -> False
```

**Used by:** [`lomo_predict`](#lomo-predict), and [`run_experiments._valid_cached_folds`](run_experiments.md#u-valid-cached-folds), which uses the same test
to report which folds of a model are finished.

---

<a id="lomo-predict"></a>

## `lomo_predict`

*function* · [`evaluate.py:462`](../../src/tracking_events/evaluate.py#L462)

```python
def lomo_predict(
    table: pd.DataFrame,
    feature_cols: Sequence[str],
    fit_predict: FitPredict,
    label_col: str = "label",
    cache_dir: Path | None = None,
    model_name: str = "model",
) -> pd.DataFrame:
```

Produces an honest prediction for **every** candidate row: each match is predicted by a model
that was trained on the other matches only (leave-one-match-out, see [`lomo_splits`](#lomo-splits)). The result
is the table that all scores of the main results are computed from.

**Inputs**

- [`table`](readme_tables.md#table): one row per candidate with the `KEY_COLUMNS`, the label column and the feature columns.
- `feature_cols`: the columns the model may read. Key or label columns in this list raise
  `ValueError`.
- `fit_predict`: the model, as a function `(X_train, y_train, X_test) -> probabilities`.
- `label_col`: default `"label"`.
- `cache_dir`, `model_name`: if a directory is given, each fold is saved as
  `<model_name>__<test match>.parquet` and reused by later runs.

**Returns** a DataFrame with the rows of [`table`](readme_tables.md#table) in their original order:

| Column | Meaning |
| --- | --- |
| `match_id`, `period_id`, `frame_idx`, `t` | the keys, copied |
| `label` | the true class index, copied |
| `fold` | the held-out match of the fold that predicted this row (equal to `match_id`) |
| `proba_no_event`, `proba_pass`, `proba_shot`, `proba_other` | the model's class probabilities |
| `pred`, `pred_name` | index and name of the most probable class |
| `fit_seconds` | wall time of the fold's fit and predict, repeated on every row of the fold |

**How it works.**

1. Get the folds from [`lomo_splits`](#lomo-splits) over the match ids in order of first appearance.
2. For each fold, if a valid cached file exists ([`_cached_fold_ok`](#u-cached-fold-ok)), load it.
3. Otherwise select the training rows (all other matches), assert that the test match is not
   among them, call [`_fit_predict_timed`](#u-fit-predict-timed), take the argmax of the probabilities as the
   prediction, and write the fold to the cache (to a temporary file that is then renamed, so a
   crash never leaves half a file).
4. Put the folds back into the row order of [`table`](readme_tables.md#table).

```python
table = toy_table()
print("the toy table, match A (matches B and C look alike):")
print(table.head(8).to_string())

fits = []
def logging_model(x_train, y_train, x_test):
    fits.append(f"fit on rows {x_train['row_id'].min()}..{x_train['row_id'].max()} minus test, "
                f"{len(x_train)} rows; predict rows {x_test['row_id'].min()}..{x_test['row_id'].max()}")
    return nearest_mean_model(x_train, y_train, x_test)

out = ev.lomo_predict(table, FEATURES, logging_model)
print()
print("\n".join(fits))
print("\ncolumns:", list(out.columns))
```

Output:

```text
the toy table, match A (matches B and C look alike):
  match_id  period_id  frame_idx    t  label  kick  row_id
0        A          1          0  0.0      0   1.1       0
1        A          1         50  2.0      1   6.9       1
2        A          1        100  4.0      1   7.5       2
3        A          1        150  6.0      0 -14.6       3
4        A          2        200  0.0      2  30.8       4
5        A          2        250  2.0      1  16.9       5
6        A          2        300  4.0      3  28.0       6
7        A          2        350  6.0      0   4.6       7

fit on rows 8..23 minus test, 16 rows; predict rows 0..7
fit on rows 0..23 minus test, 16 rows; predict rows 8..15
fit on rows 0..15 minus test, 16 rows; predict rows 16..23

columns: ['match_id', 'period_id', 'frame_idx', 't', 'label', 'fold', 'proba_no_event', 'proba_pass', 'proba_shot', 'proba_other', 'pred', 'pred_name', 'fit_seconds']
```

Three matches, three fits. Each fit sees the 16 rows of two matches and predicts the 8 rows of
the third.

```python
table = toy_table()
out = ev.lomo_predict(table, FEATURES, nearest_mean_model)
show = ["match_id", "period_id", "t", "label", "fold", "proba_pass", "pred", "pred_name"]
print("match A:")
print(out.loc[out["match_id"] == "A", show].to_string())
print("\nwrong rows in all three matches:")
print(out.loc[out["pred"] != out["label"], show].assign(kick=table["kick"]).to_string())

m = ev.classification_metrics(out["label"], out["pred"])
print("\ncandidate-level macro F1 over all 24 rows:", round(m["macro_f1"], 3))
```

Output:

```text
match A:
  match_id  period_id    t  label fold  proba_pass  pred pred_name
0        A          1  0.0      0    A         0.0     0  no_event
1        A          1  2.0      1    A         1.0     1      pass
2        A          1  4.0      1    A         1.0     1      pass
3        A          1  6.0      0    A         0.0     0  no_event
4        A          2  0.0      2    A         0.0     3     other
5        A          2  2.0      1    A         0.0     2      shot
6        A          2  4.0      3    A         0.0     3     other
7        A          2  6.0      0    A         0.0     0  no_event

wrong rows in all three matches:
   match_id  period_id    t  label fold  proba_pass  pred pred_name  kick
4         A          2  0.0      2    A         0.0     3     other  30.8
5         A          2  2.0      1    A         0.0     2      shot  16.9
12        B          2  0.0      2    B         1.0     1      pass  18.0

candidate-level macro F1 over all 24 rows: 0.787
```

The stand-in model gets most rows right and fails where the noise moved `kick` across a class
boundary. Every one of the 24 predictions comes from a model that never saw that row's match, so
scoring `pred` against `label` over the whole table is a fair estimate.

The cache makes a long run restartable and notices changed data:

```python
table = toy_table()
cache_dir = Path(tempfile.mkdtemp())
n_fits = [0]
def counting_model(x_train, y_train, x_test):
    n_fits[0] += 1
    return nearest_mean_model(x_train, y_train, x_test)

def run(tab, name="toy"):
    n_fits[0] = 0
    out = ev.lomo_predict(tab, FEATURES, counting_model, cache_dir=cache_dir, model_name=name)
    return out, n_fits[0]

first, n = run(table)
print("first run        :", n, "fits, files:", sorted(p.name for p in cache_dir.iterdir()))
second, n = run(table)
print("second run       :", n, "fits, same predictions:", first.equals(second))

(cache_dir / "toy__B.parquet").unlink()            # as if the run had crashed before fold B
print("fold B missing   :", run(table)[1], "fit")
print("a feature changed:", run(table.assign(kick=table["kick"] + 1.0))[1], "fits")
print("other model name :", run(table, name="other")[1], "fits")
```

Output:

```text
first run        : 3 fits, files: ['toy__A.parquet', 'toy__B.parquet', 'toy__C.parquet']
second run       : 0 fits, same predictions: True
fold B missing   : 1 fit
a feature changed: 3 fits
other model name : 3 fits
```

**Used by:** `run_experiments.py` in its leave-one-match-out stage, once per model and label
variant, always with a cache directory.

**Watch out:**

- The fingerprint covers the whole table, so changing any feature value, label or row
  invalidates **all** cached folds, including folds whose test match did not change.
- The cache key is `model_name` plus the match id. The function cannot see whether the model's
  own settings changed; the caller must put those into `model_name` (the experiment runner uses
  names such as `xgboost-3.4.1-gcfb605a1-s0`).
- A cached fold returns the `fit_seconds` of the run that computed it.

---

<a id="u-draw-test-and-order"></a>

## `_draw_test_and_order`

*function, internal helper* · [`evaluate.py:548`](../../src/tracking_events/evaluate.py#L548)

```python
def _draw_test_and_order(sorted_ids: list[str], seed: int, repeat: int) -> tuple[str, list[str]]:
```

Decides, for one repeat of a learning curve, which match is held out as the test match and in
which random order the remaining matches are added to the training set. A *repeat* is one
independent run of the curve; the curve's points are averaged over the repeats.

**Inputs** `sorted_ids`: the match ids as sorted strings. `seed`: the experiment seed. `repeat`:
the number of the repeat, starting at 0.

**Returns** `(test_match, order)`, where `order` is a shuffled list of all other matches.

**How it works.**

1. The held-out matches are **balanced**. With `n` matches, repeats `0 .. n-1` form cycle 0,
   repeats `n .. 2n-1` cycle 1, and so on. Each cycle has one random permutation of the matches,
   seeded from `[seed, cycle, 2]`, and repeat `r` holds out entry `r % n` of its cycle's
   permutation. Every match is therefore held out once before any is held out a second time.
2. The order of the other matches comes from a second generator seeded from `[seed, repeat]`.

Both draws depend only on `(seed, repeat)` and the match list. They do not depend on the model,
on how many repeats are run, or on which curve asks, so every model is tested on the same match
in a given repeat.

```python
ids = ["A", "B", "C"]
for repeat in range(7):
    cycle, pos = divmod(repeat, len(ids))
    perm = np.random.default_rng([0, cycle, 2]).permutation(len(ids))   # copied from the function
    test, order = ev._draw_test_and_order(ids, seed=0, repeat=repeat)
    print(f"repeat {repeat}: cycle {cycle} permutation {perm}, entry {pos} -> hold out {test}, "
          f"training order {order}")
```

Output:

```text
repeat 0: cycle 0 permutation [2 1 0], entry 0 -> hold out C, training order ['A', 'B']
repeat 1: cycle 0 permutation [2 1 0], entry 1 -> hold out B, training order ['A', 'C']
repeat 2: cycle 0 permutation [2 1 0], entry 2 -> hold out A, training order ['B', 'C']
repeat 3: cycle 1 permutation [1 0 2], entry 0 -> hold out B, training order ['A', 'C']
repeat 4: cycle 1 permutation [1 0 2], entry 1 -> hold out A, training order ['B', 'C']
repeat 5: cycle 1 permutation [1 0 2], entry 2 -> hold out C, training order ['B', 'A']
repeat 6: cycle 2 permutation [0 2 1], entry 0 -> hold out A, training order ['C', 'B']
```

Cycle 0 has the permutation `[2 1 0]`, so repeats 0, 1, 2 hold out matches C, B, A. Repeats 3 to 5
use a new permutation and again cover each match once. For repeat 0 the training order is A
then B: the 1-match training set is `{A}`, the 2-match set `{A, B}`.

For the 7 real matches and seed 0 the function reproduces the held-out matches stored in the
committed learning-curve results:

```python
from tracking_events.schema import MATCH_IDS

drawn = [ev._draw_test_and_order(sorted(MATCH_IDS), seed=0, repeat=r)[0] for r in range(10)]
rows = pd.DataFrame(json.load(open("results/learning_curve.json"))["variants"]["synced"]["rows"])
stored = rows.groupby("repeat")["test_match"].first().tolist()
print("drawn :", drawn)
print("stored:", stored)
print("repeats 0-6 cover all 7 matches:", sorted(drawn[:7]) == sorted(MATCH_IDS))
```

Output:

```text
drawn : ['J03WR9', 'J03WQQ', 'J03WN1', 'J03WOH', 'J03WPY', 'J03WOY', 'J03WMX', 'J03WR9', 'J03WQQ', 'J03WN1']
stored: ['J03WR9', 'J03WQQ', 'J03WN1', 'J03WOH', 'J03WPY', 'J03WOY', 'J03WMX', 'J03WR9', 'J03WQQ', 'J03WN1']
repeats 0-6 cover all 7 matches: True
```

Repeats 7 to 9 start the second cycle and hold out three matches a second time.

**Used by:** [`learning_curve_by_matches`](#learning-curve-by-matches) and [`learning_curve_by_rows`](#learning-curve-by-rows). The second one uses only
the test match and the length of `order`.

---

<a id="u-canonical"></a>

## `_canonical`

*function, internal helper* · [`evaluate.py:570`](../../src/tracking_events/evaluate.py#L570)

```python
def _canonical(table: pd.DataFrame) -> pd.DataFrame:
```

Returns a copy of the candidate table sorted by match, half, frame and time, with a fresh index
0, 1, 2, …. The learning curves draw random rows by *position*. Sorting first means the same
positions always hold the same candidates, whatever order the caller's table came in.

Match ids are sorted by their text form, so integer ids work as well.

```python
table = toy_table()
shuffled = table.sample(frac=1.0, random_state=0)
print("shuffled input, first rows:")
print(shuffled.head(4).to_string())

canon = ev._canonical(shuffled)
print("\ncanonical, first rows:")
print(canon.head(4).to_string())
print("\nidentical to the unshuffled table:", canon.equals(table))
```

Output:

```text
shuffled input, first rows:
   match_id  period_id  frame_idx    t  label  kick  row_id
11        B          1        150  6.0      0  -1.9      11
10        B          1        100  4.0      1  15.9      10
22        C          2        300  4.0      3  32.0      22
14        B          2        300  4.0      3  32.7      14

canonical, first rows:
  match_id  period_id  frame_idx    t  label  kick  row_id
0        A          1          0  0.0      0   1.1       0
1        A          1         50  2.0      1   6.9       1
2        A          1        100  4.0      1   7.5       2
3        A          1        150  6.0      0 -14.6       3

identical to the unshuffled table: True
```

**Used by:** [`learning_curve_by_matches`](#learning-curve-by-matches), [`learning_curve_by_rows`](#learning-curve-by-rows) and
[`run_experiments._curve_fingerprint`](run_experiments.md#u-curve-fingerprint), which needs the same row order to compute the same
fingerprint as the harness.

**Watch out:** text order is not numeric order: match id 10 sorts before match id 2. This only
affects which position a row gets and is consistent between runs.

---

<a id="u-size-key"></a>

## `_size_key`

*function, internal helper* · [`evaluate.py:578`](../../src/tracking_events/evaluate.py#L578)

```python
def _size_key(value: Any) -> int | None:
```

Normalises a training-set size to either a plain `int` or `None`. In the learning curve by rows,
`None` means "all available rows". After a round trip through a DataFrame or a JSON file that
`None` can come back as `NaN` or `pd.NA`, and a size such as 100 as `100.0` or a numpy integer.
All of these must lead to the same cache key.

```python
values = [100, 100.0, np.int64(100), None, float("nan"), pd.NA]
for v in values:
    print(f"{v!r:>16} -> {ev._size_key(v)!r}")
```

Output:

```text
             100 -> 100
           100.0 -> 100
   np.int64(100) -> 100
            None -> None
             nan -> None
            <NA> -> None
```

**Used by:** [`_CurveCache.key_of`](#u-CurveCache--key-of), [`_rows_to_frame`](#u-rows-to-frame), [`learning_curve_by_rows`](#learning-curve-by-rows),
[`summarise_learning_curve`](#summarise-learning-curve) and `run_experiments.py`.

---

<a id="u-CurveCache"></a>

## `_CurveCache`

*class, internal helper* · [`evaluate.py:588`](../../src/tracking_events/evaluate.py#L588)

```python
class _CurveCache:
```

The on-disk memory of the learning curves. One learning-curve point is one model fit, and with
TabPFN on CPU a fit can take minutes, so each finished point is written to a file at once and a
restarted run picks up where the last one stopped.

The file is in JSON-lines format: one JSON object per line, one line per finished point, only
ever appended to. In memory the cache is a dict `rows` from a key to the row. The key is
`(model, curve, seed, repeat, size, fingerprint)`:

- `curve` is `"matches"` or `"rows"`, `size` the number of training matches or the requested
  number of training rows (`None` = all).
- `fingerprint` identifies the table the point was computed on (see [`_curve_fingerprint`](#u-curve-fingerprint)). A
  lookup with the current table's fingerprint can never return a result from other data.

| Method | Purpose |
| --- | --- |
| `__init__(path)` | read the file if it exists, drop broken lines |
| `key_of(row)` | the key of a row |
| `get(key)` | the stored row, or `None` |
| `add(row)` | remember the row and append it to the file |

```python
path = Path(tempfile.mkdtemp()) / "curve.jsonl"
cache = ev._CurveCache(path)
print("new cache, rows:", len(cache.rows), " file exists:", path.exists())

row = {"model": "toy", "curve": "rows", "seed": 0, "repeat": 0, "n_train_matches": 2,
       "n_train_rows_requested": 4, "fingerprint": "24:cols:00ab", "macro_f1": 0.58}
cache.add(row)
cache.add({**row, "repeat": 1, "macro_f1": 0.64})
print("file after two add():")
print(path.read_text().rstrip())

reopened = ev._CurveCache(path)                   # what a restarted run does
key = ("toy", "rows", 0, 1, 4, "24:cols:00ab")
print("lookup", key, "->", reopened.get(key)["macro_f1"])
print("same point, other table ->", reopened.get(("toy", "rows", 0, 1, 4, "24:cols:ffff")))
```

Output:

```text
new cache, rows: 0  file exists: False
file after two add():
{"model": "toy", "curve": "rows", "seed": 0, "repeat": 0, "n_train_matches": 2, "n_train_rows_requested": 4, "fingerprint": "24:cols:00ab", "macro_f1": 0.58}
{"model": "toy", "curve": "rows", "seed": 0, "repeat": 1, "n_train_matches": 2, "n_train_rows_requested": 4, "fingerprint": "24:cols:00ab", "macro_f1": 0.64}
lookup ('toy', 'rows', 0, 1, 4, '24:cols:00ab') -> 0.64
same point, other table -> None
```

**Used by:** [`learning_curve_by_matches`](#learning-curve-by-matches) and [`learning_curve_by_rows`](#learning-curve-by-rows). `run_experiments.py`
reads the same files with its own read-only reader and borrows `key_of`.

---

<a id="u-CurveCache--u--init"></a>

## `_CurveCache.__init__`

*method* · [`evaluate.py:599`](../../src/tracking_events/evaluate.py#L599)

```python
def __init__(self, path: Path | None) -> None:
```

Opens the cache. With `path=None` the cache lives in memory only. With a path to a file that does
not exist yet, it starts empty and the file is created by the first `add`. With an existing
file, every line is parsed and stored under its key.

A run that is killed while writing leaves a half-written last line. Such a line is skipped, and
the file is rewritten without it (through a temporary file that is renamed). Without that
cleanup the next appended row would be glued to the broken fragment and be lost as well.

```python
path = Path(tempfile.mkdtemp()) / "curve.jsonl"
good = {"model": "toy", "curve": "matches", "seed": 0, "repeat": 0, "n_train_matches": 1,
        "n_train_rows_requested": None, "fingerprint": "fp", "macro_f1": 0.5}
line = json.dumps(good)
path.write_text(line + "\n" + line.replace('"repeat": 0', '"repeat": 1')[:40])   # crash mid-line
print("file before, 2 lines, the second is cut off:")
print(path.read_text())

cache = ev._CurveCache(path)
print("\nrows loaded:", len(cache.rows), " keys:", list(cache.rows))
print("lines in the file after opening:", len(path.read_text().splitlines()))
print("in-memory cache: path =", ev._CurveCache(None).path)
```

Output:

```text
file before, 2 lines, the second is cut off:
{"model": "toy", "curve": "matches", "seed": 0, "repeat": 0, "n_train_matches": 1, "n_train_rows_requested": null, "fingerprint": "fp", "macro_f1": 0.5}
{"model": "toy", "curve": "matches", "se

rows loaded: 1  keys: [('toy', 'matches', 0, 0, 1, 'fp')]
lines in the file after opening: 1
in-memory cache: path = None
```

**Used by:** both learning-curve functions, once at the start of each call.

**Watch out:** if two lines have the same key, the later line wins. A line that is valid JSON
but lacks a key field such as `"model"` raises `KeyError`.

---

<a id="u-CurveCache--key-of"></a>

## `_CurveCache.key_of`

*method* · [`evaluate.py:622`](../../src/tracking_events/evaluate.py#L622)

```python
@staticmethod
def key_of(row: dict[str, Any]) -> tuple[Any, ...]:
```

Computes the key under which a result row is stored:
`(model, curve, seed, repeat, size, fingerprint)`. The size is read from a different field
depending on the curve: `n_train_matches` for the curve by matches, `n_train_rows_requested` for
the curve by rows (normalised by [`_size_key`](#u-size-key), so `None`, `NaN` and a missing value all become
`None`). A row without a `fingerprint` field gets `None` in the last slot.

It is a static method: it needs no cache object.

```python
by_matches = {"model": "xgboost", "curve": "matches", "seed": 0, "repeat": 3,
              "n_train_matches": 2, "n_train_rows_requested": None, "fingerprint": "fp1"}
by_rows = {"model": "xgboost", "curve": "rows", "seed": 0, "repeat": 3,
           "n_train_matches": 6, "n_train_rows_requested": 300.0, "fingerprint": "fp1"}
all_rows = {**by_rows, "n_train_rows_requested": float("nan")}
legacy = {k: v for k, v in by_rows.items() if k != "fingerprint"}

for text, row in [("by matches", by_matches), ("by rows", by_rows),
                  ("by rows, all rows", all_rows), ("no fingerprint field", legacy)]:
    print(f"{text:21} {ev._CurveCache.key_of(row)}")
```

Output:

```text
by matches            ('xgboost', 'matches', 0, 3, 2, 'fp1')
by rows               ('xgboost', 'rows', 0, 3, 300, 'fp1')
by rows, all rows     ('xgboost', 'rows', 0, 3, None, 'fp1')
no fingerprint field  ('xgboost', 'rows', 0, 3, 300, None)
```

In the curve by rows `n_train_matches` is always the number of pooled training matches (6 in
the real data), so it is not part of the key there.

**Used by:** [`_CurveCache.__init__`](#u-CurveCache--u--init), [`_CurveCache.add`](#u-CurveCache--add), and
`run_experiments.py` when it reads the cache files for its reports.

---

<a id="u-CurveCache--get"></a>

## `_CurveCache.get`

*method* · [`evaluate.py:635`](../../src/tracking_events/evaluate.py#L635)

```python
def get(self, key: tuple[Any, ...]) -> dict[str, Any] | None:
```

Looks up a key and returns the stored row dict, or `None` if this point has not been computed
yet. The learning-curve loops call it before every fit and skip the fit on a hit.

```python
cache = ev._CurveCache(None)
cache.add({"model": "toy", "curve": "matches", "seed": 0, "repeat": 0, "n_train_matches": 2,
           "n_train_rows_requested": None, "fingerprint": "fp1", "macro_f1": 0.71})

print("stored point     :", cache.get(("toy", "matches", 0, 0, 2, "fp1")))
print("other size       :", cache.get(("toy", "matches", 0, 0, 1, "fp1")))
print("other model      :", cache.get(("xgboost", "matches", 0, 0, 2, "fp1")))
print("other fingerprint:", cache.get(("toy", "matches", 0, 0, 2, "fp2")))
```

Output:

```text
stored point     : {'model': 'toy', 'curve': 'matches', 'seed': 0, 'repeat': 0, 'n_train_matches': 2, 'n_train_rows_requested': None, 'fingerprint': 'fp1', 'macro_f1': 0.71}
other size       : None
other model      : None
other fingerprint: None
```

**Used by:** [`learning_curve_by_matches`](#learning-curve-by-matches) and [`learning_curve_by_rows`](#learning-curve-by-rows).

---

<a id="u-CurveCache--add"></a>

## `_CurveCache.add`

*method* · [`evaluate.py:638`](../../src/tracking_events/evaluate.py#L638)

```python
def add(self, row: dict[str, Any]) -> None:
```

Stores a finished row under its key and, if the cache has a file, appends the row to it as one
JSON line and flushes it right away. A crash therefore loses at most the point that was being
computed. The parent directory is created if needed.

```python
path = Path(tempfile.mkdtemp()) / "cache" / "curve.jsonl"       # the directory does not exist yet
cache = ev._CurveCache(path)
row = {"model": "toy", "curve": "rows", "seed": 0, "repeat": 0, "n_train_matches": 2,
       "n_train_rows_requested": None, "fingerprint": "fp1", "macro_f1": 0.9}
cache.add(row)
cache.add({**row, "repeat": 1})
print("rows in memory:", len(cache.rows), "  lines in", path.name + ":", len(path.read_text().splitlines()))
print("last line:", path.read_text().splitlines()[-1])

memory_only = ev._CurveCache(None)
memory_only.add(row)
print("without a path: rows in memory:", len(memory_only.rows), " (nothing written)")
```

Output:

```text
rows in memory: 2   lines in curve.jsonl: 2
last line: {"model": "toy", "curve": "rows", "seed": 0, "repeat": 1, "n_train_matches": 2, "n_train_rows_requested": null, "fingerprint": "fp1", "macro_f1": 0.9}
without a path: rows in memory: 1  (nothing written)
```

A requested size of `None` (all rows) is written as JSON `null`.

**Used by:** [`learning_curve_by_matches`](#learning-curve-by-matches) and [`learning_curve_by_rows`](#learning-curve-by-rows), after every fit.

**Watch out:** the file is append-only. Adding a row whose key already exists replaces the row
in memory and adds a second line to the file.

---

<a id="u-score-row"></a>

## `_score_row`

*function, internal helper* · [`evaluate.py:648`](../../src/tracking_events/evaluate.py#L648)

```python
def _score_row(
    *,
    model_name: str,
    curve: str,
    seed: int,
    repeat: int,
    train: pd.DataFrame,
    test: pd.DataFrame,
    test_match: str,
    n_train_matches: int,
    n_requested: int | None,
    feature_cols: Sequence[str],
    fit_predict: FitPredict,
    label_col: str,
) -> dict[str, Any]:
```

Computes **one point of a learning curve**: fit the model on the given training rows, predict
the given test rows, score the predictions and return everything as one flat dict. Both curve
functions build their training sets differently and then hand over to this function.

All arguments are keyword-only. `train` and `test` are slices of the candidate table,
`test_match` the id of the held-out match as text, `n_requested` the requested number of
training rows (`None` for "all" and for the curve by matches).

**How it works.**

1. Assert that no training row belongs to the test match and that all test rows do.
2. Fit and predict with [`_fit_predict_timed`](#u-fit-predict-timed).
3. Take the most probable class per row and score it with [`classification_metrics`](#classification-metrics).
4. Return the row described by `LEARNING_CURVE_COLUMNS`.

```python
table = toy_table()
train = table[table["match_id"] == "A"]
test = table[table["match_id"] == "C"]

row = ev._score_row(
    model_name="toy", curve="matches", seed=0, repeat=0, train=train, test=test, test_match="C",
    n_train_matches=1, n_requested=None, feature_cols=FEATURES, fit_predict=nearest_mean_model,
    label_col="label",
)
for key, value in row.items():
    if key != "fit_seconds":
        print(f"{key:24} {round(value, 3) if isinstance(value, float) else value!r}")
print(f"{'fit_seconds':24} (wall time of the fit, a float)")
```

Output:

```text
model                    'toy'
curve                    'matches'
seed                     0
repeat                   0
n_train_matches          1
n_train_rows             8
n_train_rows_requested   None
test_match               'C'
n_test_rows              8
macro_f1                 0.5
f1_no_event              1.0
f1_pass                  1.0
f1_shot                  0.0
f1_other                 0.0
accuracy                 0.75
fit_seconds              (wall time of the fit, a float)
```

Trained on match A alone, the stand-in model reaches a macro F1 of 0.5 on match C.

The safety check in step 1 stops a split that leaks the test match:

```python
table = toy_table()
try:
    ev._score_row(
        model_name="toy", curve="rows", seed=0, repeat=0, train=table, test=table[table["match_id"] == "C"],
        test_match="C", n_train_matches=3, n_requested=None, feature_cols=FEATURES,
        fit_predict=nearest_mean_model, label_col="label",
    )
except AssertionError as e:
    print("AssertionError:", e)
```

Output:

```text
AssertionError: test match leaked into training
```

**Used by:** [`learning_curve_by_matches`](#learning-curve-by-matches) and [`learning_curve_by_rows`](#learning-curve-by-rows).

---

<a id="u-rows-to-frame"></a>

## `_rows_to_frame`

*function, internal helper* · [`evaluate.py:687`](../../src/tracking_events/evaluate.py#L687)

```python
def _rows_to_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
```

Turns the list of result dicts of a learning curve into a DataFrame with exactly the columns of
`LEARNING_CURVE_COLUMNS`, in that order, and with stable dtypes. Rows that come from the JSON
cache and rows computed in this run then look the same.

- `seed`, `repeat`, `n_train_matches`, `n_train_rows`, `n_test_rows` become `int64`.
- `n_train_rows_requested` becomes pandas' nullable `Int64`, so "all rows" shows as `<NA>` and the
  other sizes stay integers.
- Extra fields of a row, such as the cache's `fingerprint`, are dropped.

```python
table = toy_table()
common = dict(model_name="toy", seed=0, repeat=0, test=table[table["match_id"] == "C"],
              test_match="C", feature_cols=FEATURES, fit_predict=nearest_mean_model, label_col="label")
rows = [
    ev._score_row(curve="rows", train=table.iloc[[1, 4, 6, 8]], n_train_matches=2, n_requested=4, **common),
    ev._score_row(curve="rows", train=table.iloc[:16], n_train_matches=2, n_requested=None, **common),
]
rows[0]["fingerprint"] = "dropped"

df = ev._rows_to_frame(rows)
print(df.drop(columns=["fit_seconds", "seed"]).round(3).to_string())
print("\ndtypes:", df.dtypes.astype(str)[["repeat", "n_train_rows", "n_train_rows_requested", "macro_f1"]].to_dict())
print("columns equal LEARNING_CURVE_COLUMNS:", list(df.columns) == list(ev.LEARNING_CURVE_COLUMNS))
```

Output:

```text
  model curve  repeat  n_train_matches  n_train_rows  n_train_rows_requested test_match  n_test_rows  macro_f1  f1_no_event  f1_pass  f1_shot  f1_other  accuracy
0   toy  rows       0                2             4                       4          C            8       0.5          1.0      1.0      0.0       0.0      0.75
1   toy  rows       0                2            16                    <NA>          C            8       1.0          1.0      1.0      1.0       1.0      1.00

dtypes: {'repeat': 'int64', 'n_train_rows': 'int64', 'n_train_rows_requested': 'Int64', 'macro_f1': 'float64'}
columns equal LEARNING_CURVE_COLUMNS: True
```

**Used by:** [`learning_curve_by_matches`](#learning-curve-by-matches) and [`learning_curve_by_rows`](#learning-curve-by-rows) for their return value.

---

<a id="u-curve-fingerprint"></a>

## `_curve_fingerprint`

*function, internal helper* · [`evaluate.py:697`](../../src/tracking_events/evaluate.py#L697)

```python
def _curve_fingerprint(
    tab: pd.DataFrame, feature_cols: Sequence[str], label_col: str, cache_path: Path | None
) -> str:
```

Returns the fingerprint that tags learning-curve cache rows: the [`_fingerprint`](#u-fingerprint) of the key
columns, the label column and the feature columns of the key-sorted table. If no cache file is
used (`cache_path` is `None`) it returns an empty string and skips the hashing.

Because the table is sorted first (by [`_canonical`](#u-canonical)), the fingerprint does not depend on the row
order of the caller's table. It does change with any label, feature value, feature selection
or row.

```python
table = toy_table()
canon = ev._canonical(table)
path = Path("curve.jsonl")                 # only tested for None here, never opened

print("no cache file   :", repr(ev._curve_fingerprint(canon, FEATURES, "label", None)))
fp = ev._curve_fingerprint(canon, FEATURES, "label", path)
print("with cache file :", fp)

shuffled = ev._canonical(table.sample(frac=1.0, random_state=3))
print("shuffled input  :", ev._curve_fingerprint(shuffled, FEATURES, "label", path) == fp, "(same)")
relabelled = ev._canonical(table.assign(label=0))
print("labels changed  :", ev._curve_fingerprint(relabelled, FEATURES, "label", path) == fp)
print("one feature less:", ev._curve_fingerprint(canon, ["kick"], "label", path) == fp)
```

Output:

```text
no cache file   : ''
with cache file : 24:match_id,period_id,frame_idx,t,label,kick,row_id:4d9dc15eefabb5e8
shuffled input  : True (same)
labels changed  : False
one feature less: False
```

The text between the two colons lists the hashed columns: the four keys, the label, then the
features.

**Used by:** [`learning_curve_by_matches`](#learning-curve-by-matches), [`learning_curve_by_rows`](#learning-curve-by-rows) and
[`run_experiments._curve_fingerprint`](run_experiments.md#u-curve-fingerprint), which computes the same value to find a table's rows in
the cache file.

---

<a id="u-check-cached"></a>

## `_check_cached`

*function, internal helper* · [`evaluate.py:710`](../../src/tracking_events/evaluate.py#L710)

```python
def _check_cached(row: dict[str, Any], test_match: str) -> dict[str, Any]:
```

A last safety check before a cached learning-curve row is reused. It compares the test match
stored in the row with the test match that the current run has drawn for that repeat. If they
agree, the row is returned unchanged. If they differ, the cache belongs to another set of
matches and the function raises `ValueError` and tells the user to delete the cache file.

```python
cached_row = {"model": "toy", "curve": "matches", "repeat": 0, "test_match": "C", "macro_f1": 0.5}

print("this run also draws C:", ev._check_cached(cached_row, "C") is cached_row)
try:
    ev._check_cached(cached_row, "B")
except ValueError as e:
    print("this run draws B     : ValueError:", e)
```

Output:

```text
this run also draws C: True
this run draws B     : ValueError: learning-curve cache row toy/matches/repeat 0 has test match C, but this run draws B: the match set changed; delete the cache file
```

**Used by:** [`learning_curve_by_matches`](#learning-curve-by-matches) and [`learning_curve_by_rows`](#learning-curve-by-rows) on every cache hit.

**Watch out:** in normal use this cannot fire. The cache key contains the table's fingerprint,
which covers the match ids, and the same table always draws the same test match. The check
guards against a hand-edited or corrupted cache file.

---

<a id="learning-curve-by-matches"></a>

## `learning_curve_by_matches`

*function* · [`evaluate.py:720`](../../src/tracking_events/evaluate.py#L720)

```python
def learning_curve_by_matches(
    table: pd.DataFrame,
    feature_cols: Sequence[str],
    fit_predict: FitPredict,
    n_train_matches: Sequence[int] = (1, 2, 3, 4, 5, 6),
    n_repeats: int = 10,
    seed: int = 0,
    label_col: str = "label",
    cache_path: Path | None = None,
    model_name: str = "model",
) -> pd.DataFrame:
```

Measures how the score grows with the **number of training matches**. A learning curve plots a
model's score against the amount of training data; it shows whether more data would still help
and which model needs less of it.

**Inputs**

- [`table`](readme_tables.md#table), `feature_cols`, `fit_predict`, `label_col`: as in [`lomo_predict`](#lomo-predict).
- `n_train_matches`: the training-set sizes `k` to try, default 1 to 6. Each must lie between 1
  and the number of matches minus 1, otherwise `ValueError`.
- `n_repeats`: number of repeats, default 10. `seed`: default 0.
- `cache_path`, `model_name`: an optional `.jsonl` file in which finished points are stored (see
  [`_CurveCache`](#u-CurveCache)), and the name under which this model's rows are stored.

**Returns** one row per (repeat, `k`) with the columns of `LEARNING_CURVE_COLUMNS`:

| Column | Meaning |
| --- | --- |
| `model`, `curve`, `seed`, `repeat` | `curve` is `"matches"` |
| `n_train_matches` | `k` |
| `n_train_rows` | number of candidate rows in those `k` matches |
| `n_train_rows_requested` | always `<NA>` for this curve |
| `test_match`, `n_test_rows` | the held-out match and its number of rows |
| `macro_f1`, `f1_no_event`, `f1_pass`, `f1_shot`, `f1_other`, `accuracy` | candidate-level scores on the held-out match |
| `fit_seconds` | wall time of fit and predict |

**How it works.**

1. Sort the table by its keys ([`_canonical`](#u-canonical)).
2. For each repeat, [`_draw_test_and_order`](#u-draw-test-and-order) picks the held-out match and a random order of the
   others. The held-out matches are balanced: every match is held out once before any is held
   out twice.
3. For each `k`, train on the first `k` matches of that order and test on the held-out match
   ([`_score_row`](#u-score-row)). The training sets are **nested**: the 2-match set is the 1-match set plus one
   more match. Along the curve, data is only ever added, so a change in the score is caused by
   the extra match and not by a different draw.
4. With a cache file, a point that is already stored for this table is taken from the file.

```python
table = toy_table()                       # matches A, B, C with row_id 0-7, 8-15, 16-23
trained_on = []
def recording_model(x_train, y_train, x_test):
    trained_on.append(sorted({"ABC"[r // 8] for r in x_train["row_id"]}))
    return nearest_mean_model(x_train, y_train, x_test)

df = ev.learning_curve_by_matches(table, FEATURES, recording_model, n_train_matches=(1, 2),
                                  n_repeats=4, model_name="toy")
show = df[["repeat", "test_match", "n_train_matches", "n_train_rows", "n_test_rows", "macro_f1", "f1_shot"]]
print(show.assign(trained_on=trained_on).round(3).to_string())
```

Output:

```text
   repeat test_match  n_train_matches  n_train_rows  n_test_rows  macro_f1  f1_shot trained_on
0       0          C                1             8            8     0.500      0.0        [A]
1       0          C                2            16            8     1.000      1.0     [A, B]
2       1          B                1             8            8     0.464      0.0        [A]
3       1          B                2            16            8     0.714      0.0     [A, C]
4       2          A                1             8            8     0.533      0.0        [B]
5       2          A                2            16            8     0.617      0.0     [B, C]
6       3          B                1             8            8     0.464      0.0        [A]
7       3          B                2            16            8     0.714      0.0     [A, C]
```

Repeats 0, 1 and 2 hold out C, B and A, and repeat 3 starts the next cycle. Within a repeat the
second row trains on the first row's match plus one more. In repeats 1 and 3 the single training
match is A, and the model trained on it finds no shot in match B (`f1_shot` 0); with two
training matches it does.

The same call with a cache file fits only what is missing:

```python
table = toy_table()
cache_path = Path(tempfile.mkdtemp()) / "curve.jsonl"
n_fits = [0]
def counting_model(x_train, y_train, x_test):
    n_fits[0] += 1
    return nearest_mean_model(x_train, y_train, x_test)

def run(tab, n_repeats):
    n_fits[0] = 0
    ev.learning_curve_by_matches(tab, FEATURES, counting_model, (1, 2), n_repeats=n_repeats,
                                 cache_path=cache_path, model_name="toy")
    return n_fits[0]

print("first run, 2 repeats :", run(table, 2), "fits")
print("same call again      :", run(table, 2), "fits")
print("4 repeats            :", run(table, 4), "fits (only repeats 2 and 3)")
print("labels changed       :", run(table.assign(label=table["label"].clip(upper=2)), 4), "fits")
print("lines in", cache_path.name, ":", len(cache_path.read_text().splitlines()))
stored = json.loads(cache_path.read_text().splitlines()[0])
print("a stored row has the result columns plus:", sorted(set(stored) - set(ev.LEARNING_CURVE_COLUMNS)))
```

Output:

```text
first run, 2 repeats : 4 fits
same call again      : 0 fits
4 repeats            : 4 fits (only repeats 2 and 3)
labels changed       : 8 fits
lines in curve.jsonl : 16
a stored row has the result columns plus: ['fingerprint']
```

After the labels change, every point is recomputed and stored next to the old rows under the
new fingerprint, so the file now holds 16 lines.

**Used by:** `run_experiments.py`, stage `curve_matches`, with 1 to 6 training matches and 10
repeats for each model.

**Watch out:**

- The default sizes (1 to 6) need at least 7 matches. With the 3-match toy table the default
  raises `ValueError`.
- With 6 of 7 matches in training, two repeats that hold out the same match train on the same
  data and give the same point.
- The model's own settings are not part of the cache key. They have to be encoded in
  `model_name`.

---

<a id="learning-curve-by-rows"></a>

## `learning_curve_by_rows`

*function* · [`evaluate.py:793`](../../src/tracking_events/evaluate.py#L793)

```python
def learning_curve_by_rows(
    table: pd.DataFrame,
    feature_cols: Sequence[str],
    fit_predict: FitPredict,
    n_train_rows: Sequence[int | None] = (100, 300, 1000, 3000, None),
    n_repeats: int = 10,
    seed: int = 0,
    label_col: str = "label",
    cache_path: Path | None = None,
    model_name: str = "model",
) -> pd.DataFrame:
```

Measures how the score grows with the **number of training rows** (candidates). It answers the
data-efficiency question of the project at a finer scale than whole matches: how good is a
model with only 100 or 300 labelled candidates?

**Inputs** as in [`learning_curve_by_matches`](#learning-curve-by-matches), except `n_train_rows`: the sizes to try, default
`(100, 300, 1000, 3000, None)`. `None` means all rows of the training matches. Sizes below 1
raise `ValueError`.

**Returns** one row per (repeat, size) with the columns of `LEARNING_CURVE_COLUMNS`. Here `curve`
is `"rows"`, `n_train_rows_requested` is the requested size (`<NA>` for `None`), `n_train_rows`
the number actually used, and `n_train_matches` the number of matches in the pool.

**How it works.**

1. Sort the table by its keys ([`_canonical`](#u-canonical)).
2. For each repeat, hold out the same test match as [`learning_curve_by_matches`](#learning-curve-by-matches) does in that
   repeat ([`_draw_test_and_order`](#u-draw-test-and-order)). All rows of the other matches form the *pool*.
3. Draw one random permutation of the pool, seeded from `[seed, repeat, 1]`.
4. For a size `n`, the training set is the first `n` entries of that permutation. The sample is
   uniform, without replacement and without stratification (rare classes may be missing from a
   small sample). The samples are **nested**: the 100-row sample is contained in the 300-row
   sample, which is contained in the 1000-row sample.
5. A size larger than the pool is clipped to the pool.
6. Score each training set with [`_score_row`](#u-score-row); use the cache file as in the curve by matches.

```python
table = toy_table()                            # 24 rows; each repeat has a pool of 16
trained_on = []
def recording_model(x_train, y_train, x_test):
    trained_on.append(sorted(x_train["row_id"]))
    return nearest_mean_model(x_train, y_train, x_test)

df = ev.learning_curve_by_rows(table, FEATURES, recording_model, n_train_rows=(4, 8, 100, None),
                               n_repeats=3, model_name="toy")
show = ["repeat", "test_match", "n_train_matches", "n_train_rows_requested", "n_train_rows", "macro_f1"]
print(df[show].round(3).to_string())

print("\nrow_ids the model was trained on in repeat 0:")
for requested, ids in zip([4, 8, 100, None], trained_on[:4]):
    print(f"  requested {requested!s:>4}: {ids}")

# the same draw by hand (copied from the function); match C, rows 16-23, is held out in repeat 0
pool_pos = np.arange(16)
perm = np.random.default_rng([0, 0, 1]).permutation(pool_pos.size)
print("\npermutation of the pool:", perm)
print("first 4, sorted        :", np.sort(pool_pos[perm[:4]]))
```

Output:

```text
    repeat test_match  n_train_matches  n_train_rows_requested  n_train_rows  macro_f1
0        0          C                2                       4             4     0.581
1        0          C                2                       8             8     0.667
2        0          C                2                     100            16     1.000
3        0          C                2                    <NA>            16     1.000
4        1          B                2                       4             4     0.638
5        1          B                2                       8             8     0.464
6        1          B                2                     100            16     0.714
7        1          B                2                    <NA>            16     0.714
8        2          A                2                       4             4     0.367
9        2          A                2                       8             8     0.617
10       2          A                2                     100            16     0.617
11       2          A                2                    <NA>            16     0.617

row_ids the model was trained on in repeat 0:
  requested    4: [1, 6, 12, 15]
  requested    8: [1, 5, 6, 9, 11, 12, 13, 15]
  requested  100: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
  requested None: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]

permutation of the pool: [ 1  6 15 12 11  5  9 13 10  3  4 14  8  7  2  0]
first 4, sorted        : [ 1  6 12 15]
```

In repeat 0 the four rows of the smallest sample are the first four entries of the permutation,
and they reappear in the 8-row sample. The request for 100 rows is clipped to the 16 rows of the
pool and trains on the same data as `None`. Small samples are noisy: the 4-row sample of
repeat 2 gives a macro F1 of 0.37.

Different models get the same rows, and the caller's row order does not matter:

```python
table = toy_table()
def majority_model(x_train, y_train, x_test):       # a second stand-in: always the most frequent class
    proba = np.zeros((len(x_test), len(CLASS_NAMES)))
    proba[:, np.bincount(y_train, minlength=4).argmax()] = 1.0
    return proba

seen = {"nearest": [], "majority": []}
def recorder(name, model):
    def fit_predict(x_train, y_train, x_test):
        seen[name].append(sorted(x_train["row_id"]))
        return model(x_train, y_train, x_test)
    return fit_predict

a = ev.learning_curve_by_rows(table, FEATURES, recorder("nearest", nearest_mean_model), (4, None), 3)
shuffled = table.sample(frac=1.0, random_state=5)
b = ev.learning_curve_by_rows(shuffled, FEATURES, recorder("majority", majority_model), (4, None), 3)
print("same training rows for both models:", seen["nearest"] == seen["majority"])
print("same test matches                 :", a["test_match"].tolist() == b["test_match"].tolist())
print(pd.DataFrame({"n_train_rows": a["n_train_rows"], "nearest_mean": a["macro_f1"].round(3),
                    "majority": b["macro_f1"].round(3)}).to_string())
```

Output:

```text
same training rows for both models: True
same test matches                 : True
   n_train_rows  nearest_mean  majority
0             4         0.581     0.136
1            16         1.000     0.136
2             4         0.638     0.056
3            16         0.714     0.136
4             4         0.367     0.136
5            16         0.617     0.136
```

**Used by:** `run_experiments.py`, stage `curve_rows`, with sizes 100, 300, 1000, 3000 and all
rows, 10 repeats per model.

**Watch out:**

- The model receives exactly the sampled rows. Any further subsampling (TabPFN's context cap of
  3,000 rows) happens inside the model.
- A clipped size and `None` are fitted separately although their training sets are identical.
- Because samples are not stratified, a small one can lack a class entirely. The model must cope
  with that (the stand-in model does: it can only predict classes it has seen).

---

<a id="summarise-learning-curve"></a>

## `summarise_learning_curve`

*function* · [`evaluate.py:864`](../../src/tracking_events/evaluate.py#L864)

```python
def summarise_learning_curve(df: pd.DataFrame) -> pd.DataFrame:
```

Averages the learning-curve rows over the repeats: one output row per model, curve and size,
with the mean and the spread of the macro F1. This is the table behind the learning-curve
figure.

**Inputs** `df`: rows from [`learning_curve_by_matches`](#learning-curve-by-matches) and/or [`learning_curve_by_rows`](#learning-curve-by-rows), for one or
several models (concatenated).

**Returns** a DataFrame sorted by model, curve and size:

| Column | Meaning |
| --- | --- |
| `model`, `curve` | as in the input |
| `size` | `n_train_matches` for curve `"matches"`, `n_train_rows_requested` for curve `"rows"`; `<NA>` = all rows, sorted last |
| `n_train_rows_mean` | mean number of training rows actually used |
| `macro_f1_mean` | mean macro F1 over the repeats |
| `macro_f1_std` | sample standard deviation (divides by `n - 1`); NaN with a single repeat |
| `n` | number of repeats in the group |

```python
table = toy_table()
by_matches = ev.learning_curve_by_matches(table, FEATURES, nearest_mean_model, (1, 2), n_repeats=3,
                                          model_name="toy")
by_rows = ev.learning_curve_by_rows(table, FEATURES, nearest_mean_model, (4, 8, None), n_repeats=3,
                                    model_name="toy")
both = pd.concat([by_matches, by_rows], ignore_index=True)
print("input, the 3 repeats of two of the points:")
pick = both[(both["n_train_matches"] == 1) | (both["n_train_rows_requested"] == 4)]
print(pick[["curve", "repeat", "n_train_matches", "n_train_rows_requested", "n_train_rows", "macro_f1"]]
      .round(3).to_string())

print("\nsummary:")
print(ev.summarise_learning_curve(both).round(3).to_string())
```

Output:

```text
input, the 3 repeats of two of the points:
      curve  repeat  n_train_matches  n_train_rows_requested  n_train_rows  macro_f1
0   matches       0                1                    <NA>             8     0.500
2   matches       1                1                    <NA>             8     0.464
4   matches       2                1                    <NA>             8     0.533
6      rows       0                2                       4             4     0.581
9      rows       1                2                       4             4     0.638
12     rows       2                2                       4             4     0.367

summary:
  model    curve  size  n_train_rows_mean  macro_f1_mean  macro_f1_std  n
0   toy  matches     1                8.0          0.499         0.035  3
1   toy  matches     2               16.0          0.777         0.199  3
2   toy     rows     4                4.0          0.528         0.143  3
3   toy     rows     8                8.0          0.583         0.105  3
4   toy     rows  <NA>               16.0          0.777         0.199  3
```

The first summary row is the mean of the three 1-match values shown above it. Training on two
matches and training on all rows of the pool are the same thing in this toy setup, so the
`matches` row of size 2 and the `rows` row of size `<NA>` agree.

On the committed results of the real run (10 repeats, 7 matches) for XGBoost:

```python
stored = json.load(open("results/learning_curve.json"))["variants"]["synced"]
rows = pd.DataFrame(stored["rows"])
xgb = rows.loc[rows["model"] == "xgboost", list(ev.LEARNING_CURVE_COLUMNS)]
print(len(xgb), "result rows of xgboost")
print(ev.summarise_learning_curve(xgb).round(4).to_string())
```

Output:

```text
110 result rows of xgboost
      model    curve  size  n_train_rows_mean  macro_f1_mean  macro_f1_std   n
0   xgboost  matches     1             2371.6         0.6158        0.0453  10
1   xgboost  matches     2             4666.2         0.6448        0.0245  10
2   xgboost  matches     3             7111.2         0.6450        0.0185  10
3   xgboost  matches     4             9420.2         0.6371        0.0267  10
4   xgboost  matches     5            11709.7         0.6489        0.0246  10
5   xgboost  matches     6            13946.2         0.6523        0.0246  10
6   xgboost     rows   100              100.0         0.4642        0.0413  10
7   xgboost     rows   300              300.0         0.5586        0.0541  10
8   xgboost     rows  1000             1000.0         0.5760        0.0433  10
9   xgboost     rows  3000             3000.0         0.6233        0.0336  10
10  xgboost     rows  <NA>            13946.2         0.6523        0.0246  10
```

With 100 training rows XGBoost reaches a macro F1 of 0.46, with all rows of six matches (about
13,900) 0.65. The `matches` row of size 6 and the `rows` row `<NA>` are the same training sets and
give the same numbers.

**Used by:** `run_experiments.py` for the `summary` blocks of `results/learning_curve.json`.

**Watch out:** an empty input returns an empty frame with the output columns.

---

<a id="tests"></a>

## Tests: `tests/test_evaluate.py`

These tests establish that the harness computes known scores on synthetic data, never leaks the
test match into training, draws identical and nested splits for every model, and reuses its
caches only for unchanged data. Inputs are a synthetic table of 7 matches with a fixed label
cycle and fake models that record every call and predict from an `oracle` column, a constant or
the class frequencies.

- `make_table` — helper: builds 7 matches with `n` candidate rows each (two halves, a fixed 10-row label cycle so every class occurs in every match) and the feature columns `match_code`, `oracle` (the true label), `row_id` and `noise`.
- `one_hot` — helper: turns class indices into a probability array with a 1 in the given class column.
- `Recorder` — helper: a fake `fit_predict` that remembers the training rows, test rows and labels of every call.
- `Recorder.__init__` — sets the fake model's behaviour (`perfect`, `constant` or `prior`) and the empty call logs.
- `Recorder.__call__` — asserts that training and test matches do not overlap and that the model sees exactly the feature columns, logs the call, then predicts the oracle label, a constant class or the training class frequencies.
- `test_lomo_splits_seven_folds` — 7 matches give 7 folds in input order, each test match is absent from its own training list, and repeated calls agree.
- `test_lomo_splits_dedupes_and_needs_two` — duplicate ids are dropped, and a single distinct match raises `ValueError`.
- `test_classification_metrics_hand_computed` — on 10 hand-made rows every precision, recall, F1, support, the macro F1 (13/21), the accuracy and the first confusion row equal the values worked out by hand.
- `test_classification_metrics_matches_sklearn` — on 200 random labels the macro F1 equals scikit-learn's `f1_score(average="macro", zero_division=0)`.
- `test_classification_metrics_perfect` — identical truth and prediction give F1 = 1 for every class, macro F1 1 and accuracy 1.
- `test_classification_metrics_absent_class_counts_zero` — two classes that never occur each get F1 0, so a perfect prediction of the other two has macro F1 0.5.
- `test_classification_metrics_rejects_bad_input` — a class index of 4 and arrays of different length raise `ValueError`.
- `test_classification_metrics_rejects_non_integer_labels` — 1.7, NaN, infinity, negative or too large indices, booleans and strings raise `ValueError`, whether they appear in the truth or in the prediction.
- `test_classification_metrics_accepts_integer_dtypes_and_integral_floats` — small integer dtypes, whole-number floats, nullable pandas integers, object arrays and lists give the same result as `int64`, and an empty input gives `n` 0 and macro F1 0.
- `events_df` — helper: builds an events table from `(match, half, time, class)` tuples.
- `preds_df` — helper: builds a predictions table from `(match, half, time, predicted class)` tuples.
- `outcome_counts` — helper: counts the outcome rows per (class, outcome).
- `test_e2e_exact_hit` — an event and a same-class detection at the same time give one `tp` row, and the output starts with the four documented columns.
- `test_e2e_tolerance_boundary` — a detection 0.5 s away is a hit and one 0.51 s away gives a miss plus a false alarm; a distance of 0.5 s that floating-point arithmetic makes slightly larger still counts.
- `test_e2e_wrong_class_is_fn_and_fp` — a detection at the right time with the wrong class gives a miss for the event's class and a false alarm for the detected class.
- `test_e2e_two_predictions_one_event` — two detections near one event give one hit and one false alarm, and the nearer detection is the one matched.
- `test_e2e_two_events_one_prediction` — one detection near two events gives one hit and one miss, and the nearer event gets the hit.
- `test_e2e_matching_is_maximal_not_greedy` — where pairing the closest two first would leave an event unmatched, both events are still matched.
- `test_e2e_different_period_or_match_never_match` — a detection at the same time in the other half or in another match does not count.
- `test_e2e_no_event_predictions_ignored` — detections predicted `no_event` neither hit an event nor count as false alarms.
- `test_e2e_events_without_predictions_and_empty_frames` — with no predictions (an empty frame with or without columns) every event is a miss and macro F1 is 0; with no events a detection is a false alarm.
- `test_end_to_end_metrics_known_scores` — a five-event example gives the hand-computed pass, shot and other scores and macro F1, and [`end_to_end_metrics`](#end-to-end-metrics) equals matching followed by [`metrics_from_outcomes`](#metrics-from-outcomes).
- `test_e2e_rejects_no_event_labels` — an event labelled `no_event` raises `ValueError`.
- `halves_table` — helper: builds one group per match half, where group `g` has a chosen number of rows that all carry the value `values[g]`.
- `mean_v` — helper: the metric used in the bootstrap tests, the mean of column `v`.
- `test_bootstrap_deterministic_and_contains_point` — the same seed gives the same interval and another seed a different one, 14 halves are counted, the interval contains the point value, and a 50% interval is narrower than a 95% interval.
- `test_bootstrap_constant_groups_collapse` — if every half has the same value, the interval collapses to that value.
- `test_bootstrap_resamples_whole_groups` — every resample consists of whole copies of halves, 14 draws in total, and the metric is called once for the point value and once per resample.
- `test_bootstrap_resamples_whole_groups.record` — nested metric that stores each DataFrame it is given so the test can inspect the resamples.
- `test_bootstrap_nan_replicates_dropped` — resamples whose metric is NaN are counted in `n_failed` and left out of the interval; if all are NaN, the interval is NaN.
- `test_bootstrap_nan_replicates_dropped.needs_group0` — nested metric that returns NaN whenever the first half is absent from the resample.
- `test_bootstrap_on_e2e_outcomes` — the bootstrap runs directly on an outcome table with [`metrics_from_outcomes`](#metrics-from-outcomes) as the metric; all-correct detections give point = lo = hi = 1 over 14 halves.
- `test_lomo_predict_no_leakage_and_columns` — 7 fits, each on 6 matches and never on the test match; the output has the documented columns in order, keeps the keys, and a perfect model reaches macro F1 1.
- `test_lomo_predict_keeps_input_order` — the output rows follow a shuffled input table row by row.
- `test_lomo_predict_cache` — a second run with the cache fits nothing and returns the same predictions; a truncated fold file is refit alone; a changed feature value refits all 7 folds; another model name does not reuse the files.
- `test_lomo_predict_rejects_bad_proba_and_feature_cols` — a model returning 3 probability columns, and a feature list that contains the label column, raise `ValueError`.
- `test_learning_curve_by_matches_columns_and_scores` — 3 repeats of 6 sizes give 18 rows with the documented columns, a perfect model scores 1, the test match is never trained on, and each training set contains the previous one.
- `test_constant_model_known_score` — a model that always predicts pass gets exactly the pass F1, macro F1 and accuracy that follow from the label cycle (30% passes).
- `test_learning_curves_identical_draws_across_models` — two models get the same training rows and test matches, also when one receives a shuffled table; both curves hold out the same match per repeat; another seed changes the draws.
- `test_learning_curve_by_rows_nested_and_clipped` — row samples are nested, exclude the test match, a request for 1000 rows is clipped to the pool of 240, and `None` is reported as a missing requested size.
- `test_small_training_sets_missing_classes_do_not_crash` — samples of 2 and 5 rows that lack some class still produce scores between 0 and 1.
- `test_learning_curve_resume_from_cache` — a rerun fits nothing; after a simulated crash with a half-written line only the missing points are refit; more repeats add only the new points; both curves and several models share one file, and the broken line is removed.
- [`run_curve`](run_experiments.md#run-curve) — helper: runs either curve with fixed small sizes and the model name `m`.
- `without_time` — helper: drops the `fit_seconds` column so results can be compared.
- `changed_tables` — helper: four variants of a table (other labels, other feature values, fewer features, fewer rows) with a fitting fake model for each.
- `test_learning_curve_cache_misses_on_changed_table` — for each of the four changes and both curves, a cache written for the original table is not used; the changed table is recomputed, both tables then hit their own rows, and no key occurs twice in the file.
- `test_learning_curve_cache_hits_on_shuffled_rows_and_ignores_legacy_rows` — a shuffled copy of the same table hits the cache, and rows without a fingerprint field are ignored and recomputed.
- `test_learning_curves_integer_match_id` — both curves and [`lomo_predict`](#lomo-predict) work when match ids are integers.
- `test_held_out_matches_balanced` — every full cycle of 7 repeats holds out each match once for several seeds, the training order is a permutation of the other six, and 10 repeats hold out every match once or twice, identically for both curves and both models.
- `test_learning_curve_draws_independent_of_n_repeats_and_sizes` — the first repeats of a 10-repeat run equal a 3-repeat run, and asking for fewer sizes does not change the training rows of the remaining sizes.
- `test_learning_curve_rejects_bad_sizes` — 7 training matches out of 7 and a row count of 0 raise `ValueError`.
- `test_summarise_learning_curve` — the summary has the documented columns and order (sizes ascending, "all rows" last), counts 3 repeats per point and reports the right mean training rows, with standard deviation 0 for a perfect model.
