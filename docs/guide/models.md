# models

`src/tracking_events/models.py` · Rules, XGBoost and TabPFN classifiers · 30 definitions explained · [back to the guide](README.md)

This module holds the three classifiers that are compared in the project. Each one gets the
**feature table** of the *candidates* (one row per moment where the tracking data suggests the
ball was touched, with the 33 numeric features of `tracking_events.features.FEATURE_NAMES`) and
says for every row which of four classes it belongs to, in the order of
`schema.CLASS_NAMES`:

| Integer | Class | Meaning |
| --- | --- | --- |
| 0 | `no_event` | no logged event at this touch (a dribble touch, a bounce, noise) |
| 1 | `pass` | a pass |
| 2 | `shot` | a shot |
| 3 | `other` | another logged ball contact (duel, tackle, clearance, ...) |

All models share one interface: `fit(X, y)` with `y` the integer labels, then
`predict_proba(X)`, which returns an array of shape `(n_rows, 4)` whose rows sum to 1. A class
that was absent from the training rows gets a column of zeros. Every model reads exactly the
`FEATURE_NAMES` columns of the table it is given; extra columns are ignored, a missing one raises.

The three models:

1. [`RulesModel`](#RulesModel) (`"rules"`): a hand-written rule list ("ball fast towards goal means shot",
   "possession moves away means pass") with five thresholds tuned on the training rows.
2. [`XGBoostModel`](#XGBoostModel) (`"xgboost"`): gradient-boosted trees, one of four configurations picked by
   an inner cross-validation.
3. [`TabPFNModel`](#TabPFNModel) (`"tabpfn"`, and `"tabpfn_full"` without the row cap): a pretrained neural
   network for small tables, used without any tuning.

[`make_model(name, seed)`](#make-model) builds one of them; [`as_fit_predict`](#as-fit-predict) wraps that into the
`fit_predict(X_train, y_train, X_test)` function that `evaluate.py` expects. The small helpers
[`feature_matrix`](#feature-matrix), [`_labels`](#u-labels), [`_one_hot`](#u-one-hot), [`_expand`](#u-expand), [`_short_hash`](#u-short-hash) and [`stratified_subsample`](#stratified-subsample)
are shared by the models.

Each model also has a [`cache_name`](run_experiments.md#cache-name) (a string that changes whenever anything that affects its
predictions changes, because the experiment runner caches predictions by that name) and, after
`fit`, an `info` dict that records what it chose.

Constants a reader meets below:

- `RULE_GRID`, `RULE_DEFAULTS`, `RULE_FEATURES`, `RULES_TEXT`: the rule thresholds that are
  tried, their defaults, the seven features the rules read, and the rules in words.
- `XGB_GRID` (four configurations), `XGB_CV_FOLDS = 3`, `XGB_MIN_CV_ROWS = 30`,
  `XGB_FIXED_PARAMS = {"tree_method": "hist", "n_jobs": 4}`.
- `TABPFN_MAX_CONTEXT = 3000`: the most training rows TabPFN is given per fit.

## Contents

- [`EventModel`](#EventModel) · class
  - [`EventModel.fit`](#EventModel--fit) · method
  - [`EventModel.predict_proba`](#EventModel--predict-proba) · method
- [`feature_matrix`](#feature-matrix) · function
- [`_labels`](#u-labels) · function
- [`_one_hot`](#u-one-hot) · function
- [`_expand`](#u-expand) · function
- [`_short_hash`](#u-short-hash) · function
- [`stratified_subsample`](#stratified-subsample) · function
- [`RulesModel`](#RulesModel) · class
  - [`RulesModel.__init__`](#RulesModel--u--init) · method
  - [`RulesModel._columns`](#RulesModel--u-columns) · method
  - [`RulesModel._apply`](#RulesModel--u-apply) · method
  - [`RulesModel.fit`](#RulesModel--fit) · method
  - [`RulesModel.predict`](#RulesModel--predict) · method
  - [`RulesModel.predict_proba`](#RulesModel--predict-proba) · method
- [`XGBoostModel`](#XGBoostModel) · class
  - [`XGBoostModel.__init__`](#XGBoostModel--u--init) · method
  - [`XGBoostModel._new`](#XGBoostModel--u-new) · method
  - [`XGBoostModel._cv_score`](#XGBoostModel--u-cv-score) · method
  - [`XGBoostModel.fit`](#XGBoostModel--fit) · method
  - [`XGBoostModel.predict_proba`](#XGBoostModel--predict-proba) · method
- [`tabpfn_version_info`](#tabpfn-version-info) · function
- [`TabPFNModel`](#TabPFNModel) · class
  - [`TabPFNModel.__init__`](#TabPFNModel--u--init) · method
  - [`TabPFNModel.fit`](#TabPFNModel--fit) · method
  - [`TabPFNModel.predict_proba`](#TabPFNModel--predict-proba) · method
- [`make_model`](#make-model) · function
- [`as_fit_predict`](#as-fit-predict) · function
  - [`as_fit_predict.fit_predict`](#as-fit-predict--fit-predict) · nested function
- [Tests](#tests)

## Setup for the examples

The examples share one helper. `toy_candidates(counts)` builds a synthetic feature table with
all 33 feature columns and a label vector; `counts` maps a class number to a number of rows.
Most features are random noise, but the seven features the rule model reads are drawn so that
they carry a realistic signal: shots are close to goal and fast towards it, passes leave fast
towards another player, "other" rows have an opponent touching the ball soon after, and
`no_event` rows usually keep the same player nearest to the ball.

```python
import numpy as np
import pandas as pd
from tracking_events.features import FEATURE_NAMES
from tracking_events.schema import CLASS_NAMES, CLASS_TO_INT
from tracking_events import models as M
from tracking_events.models import (RULE_FEATURES, RULE_DEFAULTS, RULE_GRID, XGB_GRID,
                                    RulesModel, XGBoostModel, TabPFNModel, make_model)

np.set_printoptions(precision=2, suppress=True, linewidth=100)
pd.set_option("display.width", 110)

def toy_candidates(counts, seed=0):
    """Synthetic candidates: (feature table, labels). `counts` maps class number -> rows."""
    rng = np.random.default_rng(seed)
    y = rng.permutation(np.repeat(list(counts), list(counts.values())))
    n = y.size
    X = pd.DataFrame(rng.normal(size=(n, len(FEATURE_NAMES))), columns=list(FEATURE_NAMES))
    no_event, is_pass, is_shot, is_other = (y == k for k in range(4))
    X["goal_dist"] = np.where(is_shot, rng.uniform(8, 35, n), rng.uniform(20, 90, n))
    X["ball_heading_to_goal_deg"] = np.where(is_shot, rng.uniform(0, 20, n),
                                             rng.uniform(0, 180, n))
    X["ball_speed_after"] = np.select(
        [is_pass, is_shot, is_other],
        [rng.uniform(4, 20, n), rng.uniform(12, 30, n), rng.uniform(1, 12, n)],
        rng.uniform(0, 7, n))
    X["ball_speed_to_goal_after"] = (X["ball_speed_after"]
                                     * np.cos(np.radians(X["ball_heading_to_goal_deg"])))
    X["same_player_nearest_1s"] = (rng.random(n) < np.where(no_event, 0.85, 0.1)).astype(float)
    X["next_other_touch_opponent"] = (rng.random(n) < np.where(is_other, 0.8, 0.1)).astype(float)
    X["next_other_touch_time_s"] = np.where(is_other, rng.uniform(0.12, 0.8, n),
                                            rng.uniform(0.6, 2.5, n))
    return X, y
```

---

<a id="EventModel"></a>

## `EventModel`

*class* · [`models.py:124`](../../src/tracking_events/models.py#L124)

```python
class EventModel(Protocol):
```

The common interface of the three models, written as a `typing.Protocol`. A protocol is a
description of what an object must offer (here the attributes `name`, [`cache_name`](run_experiments.md#cache-name), `info` and
the methods `fit` and `predict_proba`); classes do not inherit from it, they only need to have
those members. It exists so that [`make_model`](#make-model) can declare one return type for all three models.

| Member | Meaning |
| --- | --- |
| `name` | short model name: `rules`, `xgboost`, `tabpfn` or `tabpfn_full` |
| [`cache_name`](run_experiments.md#cache-name) | string that encodes everything that changes the predictions |
| `info` | dict filled by `fit` with what the model chose |
| `fit(X, y)` | learn from a feature table and integer labels, return the model itself |
| `predict_proba(X)` | array `(n_rows, 4)` of class probabilities |

```python
for cls in (RulesModel, XGBoostModel, TabPFNModel):
    model = cls(seed=0)
    has = [m for m in ("name", "cache_name", "info", "fit", "predict_proba") if hasattr(model, m)]
    print(f"{cls.__name__:13s} name={model.name!r:10s} has {has}")
```

Output:

```text
RulesModel    name='rules'    has ['name', 'cache_name', 'info', 'fit', 'predict_proba']
XGBoostModel  name='xgboost'  has ['name', 'cache_name', 'info', 'fit', 'predict_proba']
TabPFNModel   name='tabpfn'   has ['name', 'cache_name', 'info', 'fit', 'predict_proba']
```

**Used by:** only as a type annotation ([`make_model`](#make-model) returns an `EventModel`).

**Watch out:** the protocol is not `runtime_checkable`, so `isinstance(model, EventModel)`
raises `TypeError`; check members with `hasattr` as above.

---

<a id="EventModel--fit"></a>

## `EventModel.fit`

*method* · [`models.py:131`](../../src/tracking_events/models.py#L131)

```python
def fit(self, X: pd.DataFrame, y: np.ndarray) -> EventModel:
```

The interface's training method; its body is `...`, it only states the contract. `X` is a
feature table with the `FEATURE_NAMES` columns, `y` the integer labels 0 to 3 (one per row). A
real model returns itself so that calls can be chained: `model.fit(X, y).predict_proba(X_test)`.

```python
X, y = toy_candidates({0: 6, 1: 4, 2: 2, 3: 3})
model = RulesModel()
returned = model.fit(X, y)
print("fit returns the same object:", returned is model)
print("info after fit:", sorted(model.info))
```

Output:

```text
fit returns the same object: True
info after fit: ['thresholds', 'train_macro_f1']
```

**Used by:** nothing calls the protocol method itself; [`RulesModel.fit`](#RulesModel--fit), [`XGBoostModel.fit`](#XGBoostModel--fit) and
[`TabPFNModel.fit`](#TabPFNModel--fit) implement it.

---

<a id="EventModel--predict-proba"></a>

## `EventModel.predict_proba`

*method* · [`models.py:135`](../../src/tracking_events/models.py#L135)

```python
def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
```

The interface's prediction method; its body is `...`. Every implementation returns a float
array with one row per input row and four columns in `CLASS_NAMES` order
(`no_event`, `pass`, `shot`, `other`), each row summing to 1.

```python
X, y = toy_candidates({0: 6, 1: 4, 2: 2, 3: 3})
p = RulesModel().fit(X, y).predict_proba(X.head(4))
print("columns:", CLASS_NAMES)
print(p)
print("shape:", p.shape, " row sums:", p.sum(axis=1))
```

Output:

```text
columns: ('no_event', 'pass', 'shot', 'other')
[[1. 0. 0. 0.]
 [0. 0. 1. 0.]
 [1. 0. 0. 0.]
 [0. 0. 1. 0.]]
shape: (4, 4)  row sums: [1. 1. 1. 1.]
```

The rule model gives one-hot rows (probability 1 for the chosen class); the two learned models
give spread-out probabilities.

**Used by:** nothing calls the protocol method itself; the three models implement it.

---

<a id="feature-matrix"></a>

## `feature_matrix`

*function* · [`models.py:145`](../../src/tracking_events/models.py#L145)

```python
def feature_matrix(X: pd.DataFrame) -> pd.DataFrame:
```

Cuts a table down to the model inputs: the 33 `FEATURE_NAMES` columns, in that order, converted
to `float64`, with a fresh index 0, 1, 2, ... Every model calls it first, so the models never
see keys, labels or the `cand_*` columns (the detector's own measurements) even when the
caller passes the whole dataset table. A missing feature column raises `ValueError` that names
it.

```python
data = pd.read_parquet("data/dataset.parquet")
print("dataset table:", data.shape, " first columns:", list(data.columns[:4]))
part = data.iloc[100:103]
F = M.feature_matrix(part)
print("feature matrix:", F.shape, " index:", list(F.index), " dtypes:", set(F.dtypes.astype(str)))
print(F.iloc[:, :5].round(2).to_string())
try:
    M.feature_matrix(part.drop(columns="goal_dist"))
except ValueError as e:
    print("ValueError:", e)
```

Output:

```text
dataset table: (16261, 50)  first columns: ['match_id', 'period_id', 'frame_idx', 't']
feature matrix: (3, 33)  index: [0, 1, 2]  dtypes: {'float64'}
   ball_speed_before  ball_speed_after  ball_direction_change_deg  ball_accel_peak  ball_speed_peak_after_1s
0               8.72             12.68                     165.80           153.26                     13.15
1              11.89              1.57                      90.33            86.17                     14.73
2               1.36             14.48                       7.35           104.69                     14.73
ValueError: feature table lacks columns ['goal_dist']
```

The real table has 50 columns; 33 of them are features. Rows 100 to 102 come back with index 0
to 2.

**Used by:** [`RulesModel._columns`](#RulesModel--u-columns), [`XGBoostModel.fit`](#XGBoostModel--fit) and `.predict_proba`,
[`TabPFNModel.fit`](#TabPFNModel--fit) and `.predict_proba`; also the tests.

---

<a id="u-labels"></a>

## `_labels`

*function, internal helper* · [`models.py:154`](../../src/tracking_events/models.py#L154)

```python
def _labels(y: Any) -> np.ndarray:
```

Checks and normalises a label vector: flattens it to one dimension, raises `ValueError` if any
label lies outside 0 to 3, and returns it as `int64`. An empty vector passes.

```python
from tracking_events.models import _labels
print(_labels([[0, 1], [3, 2]]))
print(_labels(np.array([1.0, 2.0])).dtype)
try:
    _labels([0, 4])
except ValueError as e:
    print("ValueError:", e)
print(_labels(np.array([0.0, 1.7])))
```

Output:

```text
[0 1 3 2]
int64
ValueError: labels must lie in 0..3
[0 1]
```

**Used by:** the `fit` methods of all three models.

**Watch out:** a non-whole float such as 1.7 is silently truncated to 1 by `astype`; NaN is not
caught by the range check either. The real labels are always whole numbers, so this does not
happen in the pipeline.

---

<a id="u-one-hot"></a>

## `_one_hot`

*function, internal helper* · [`models.py:161`](../../src/tracking_events/models.py#L161)

```python
def _one_hot(pred: np.ndarray) -> np.ndarray:
```

Turns predicted class numbers into a probability table with a 1 in the predicted class's column
and 0 elsewhere. The rule model predicts hard classes and uses this to meet the
`predict_proba` interface.

```python
from tracking_events.models import _one_hot
pred = np.array([0, 2, 3, 1])
print("classes:", pred)
print(_one_hot(pred))
```

Output:

```text
classes: [0 2 3 1]
[[1. 0. 0. 0.]
 [0. 0. 1. 0.]
 [0. 0. 0. 1.]
 [0. 1. 0. 0.]]
```

**Used by:** [`RulesModel.predict_proba`](#RulesModel--predict-proba).

---

<a id="u-expand"></a>

## `_expand`

*function, internal helper* · [`models.py:167`](../../src/tracking_events/models.py#L167)

```python
def _expand(proba: np.ndarray, classes: Sequence[int], n_rows: int) -> np.ndarray:
```

Places a probability table that has one column per class *seen in training* into the full four
columns. XGBoost and TabPFN only know the classes they were trained on, so a model trained
without shots returns three columns; `_expand` puts them under `no_event`, `pass` and `other`
and fills the `shot` column with zeros. Each row is then divided by its sum (a row that sums to
0 is left as zeros).

**Inputs**: `proba` with `len(classes)` columns, `classes` the class number of each column,
`n_rows` the number of rows.

```python
from tracking_events.models import _expand
proba = np.array([[0.7, 0.2, 0.1],
                  [0.1, 0.1, 0.8]])
classes = [0, 1, 3]          # the model never saw class 2 (shot)
print("model output, columns", classes)
print(proba)
print("expanded to", CLASS_NAMES)
print(_expand(proba, classes, 2))
print("single class 1, unnormalised input:")
print(_expand(np.full((2, 1), 5.0), [1], 2))
```

Output:

```text
model output, columns [0, 1, 3]
[[0.7 0.2 0.1]
 [0.1 0.1 0.8]]
expanded to ('no_event', 'pass', 'shot', 'other')
[[0.7 0.2 0.  0.1]
 [0.1 0.1 0.  0.8]]
single class 1, unnormalised input:
[[0. 1. 0. 0.]
 [0. 1. 0. 0.]]
```

The second call shows the single-class case: a column of fives becomes a column of ones after the
row normalisation.

**Used by:** [`XGBoostModel.predict_proba`](#XGBoostModel--predict-proba) and [`TabPFNModel.predict_proba`](#TabPFNModel--predict-proba).

---

<a id="u-short-hash"></a>

## `_short_hash`

*function, internal helper* · [`models.py:175`](../../src/tracking_events/models.py#L175)

```python
def _short_hash(obj: Any) -> str:
```

The first 8 hexadecimal characters of the SHA-1 hash of an object written as JSON with sorted
keys. It turns a settings dict (a grid of thresholds or configurations) into a short tag for a
[`cache_name`](run_experiments.md#cache-name). Sorting the keys makes the tag independent of the order in which the dict was
written.

```python
from tracking_events.models import _short_hash
print(_short_hash({"a": 1, "b": 2}), _short_hash({"b": 2, "a": 1}), "(same dict, other order)")
print(_short_hash({"a": 1, "b": 3}), "(one value changed)")
print(_short_hash(RULE_GRID), "(the rule grid, as in the rules cache_name)")
```

Output:

```text
1744f53e 1744f53e (same dict, other order)
a4f65ef7 (one value changed)
0ebb23e8 (the rule grid, as in the rules cache_name)
```

**Used by:** [`RulesModel.__init__`](#RulesModel--u--init) and [`XGBoostModel.__init__`](#XGBoostModel--u--init).

---

<a id="stratified-subsample"></a>

## `stratified_subsample`

*function* · [`models.py:179`](../../src/tracking_events/models.py#L179)

```python
def stratified_subsample(y: np.ndarray, cap: int, seed: int) -> np.ndarray:
```

Picks exactly `cap` rows out of a label vector so that each class keeps its share, and returns
their positions, sorted. It implements the TabPFN *context cap*. TabPFN does not learn weights
from the training rows; it reads all of them at prediction time (they are its "context"), and
its cost grows quickly with their number. On the 4 CPU cores of this project a fold with about
14,000 training rows would take hours, so TabPFN gets at most 3,000 rows (`TABPFN_MAX_CONTEXT`),
drawn with this function. *Stratified* means the draw is done per class, so the class mix of
the sample matches the full set.

**Returns** an array of `cap` sorted row positions, or all positions `0 .. n-1` when
`len(y) <= cap`.

**How it works.**

1. If `n <= cap`, return every position.
2. Each class `c` with `n_c` rows gets the quota `floor(cap * n_c / n)`, but at least 1 (a rare
   class is never dropped) and at most `n_c`.
3. While the quotas add up to less than `cap`, the class with the largest fractional part
   `cap * n_c / n - quota` (among classes that still have rows to give) gets one more row. Ties
   go to the lower class number.
4. While the quotas add up to more than `cap` (possible after the "at least 1" rule), the
   largest quota loses one row.
5. With `np.random.default_rng(seed)`, draw each class's quota without replacement, class by
   class in class order, and return the sorted union. The same `(y, cap, seed)` always gives
   the same rows.

It raises `ValueError` if `cap < 1` or if `cap` is smaller than the number of classes present.

The example repeats steps 2 to 4 for a toy vector of 24 labels and a cap of 9, then calls the
function.

```python
y = np.array([0]*12 + [1]*6 + [2]*1 + [3]*5)
y = np.random.default_rng(3).permutation(y)
cap = 9
counts = np.bincount(y, minlength=4)
exact = cap * counts / y.size
quota = np.minimum(np.maximum(np.floor(exact).astype(int), 1), counts)
print("labels        :", y)
print("counts before :", counts)
print("exact shares  :", exact)
print("floor, min 1  :", quota, "sum", quota.sum())
frac = exact - quota
print("fraction left :", frac, "-> one more row for class", int(np.argmax(frac)))

pos = M.stratified_subsample(y, cap, seed=0)
print("positions     :", pos)
print("counts after  :", np.bincount(y[pos], minlength=4))
```

Output:

```text
labels        : [1 1 1 3 0 1 0 3 0 0 2 0 0 0 0 0 3 1 1 0 0 0 3 3]
counts before : [12  6  1  5]
exact shares  : [4.5  2.25 0.38 1.88]
floor, min 1  : [4 2 1 1] sum 8
fraction left : [ 0.5   0.25 -0.62  0.88] -> one more row for class 3
positions     : [ 0  1  9 10 12 13 14 16 23]
counts after  : [4 2 1 2]
```

The shot class (2) would get 0.375 of a row, which is raised to 1. That leaves 8 rows, one short
of 9; class 3 has the largest remainder (0.875) and gets the ninth row. Step 4 shows up when
many classes are rare:

```python
y = np.array([0]*20 + [1, 2, 3])
pos = M.stratified_subsample(y, 5, seed=0)
print("counts before:", np.bincount(y, minlength=4),
      " exact shares:", 5 * np.bincount(y, minlength=4) / y.size)
print("counts after :", np.bincount(y[pos], minlength=4))
```

Output:

```text
counts before: [20  1  1  1]  exact shares: [4.35 0.22 0.22 0.22]
counts after : [2 1 1 1]
```

Floors with a minimum of 1 give 4 + 1 + 1 + 1 = 7 rows, two too many, so class 0 gives two back.
On the real modelling table (all seven matches) the cap keeps the class mix:

```python
y = pd.read_parquet("data/dataset.parquet", columns=["label"])["label"].to_numpy()
pos = M.stratified_subsample(y, M.TABPFN_MAX_CONTEXT, seed=0)
before = np.bincount(y, minlength=4)
after = np.bincount(y[pos], minlength=4)
print(pd.DataFrame({"class": CLASS_NAMES, "before": before,
                    "share_before": (before / before.sum()).round(3), "after": after,
                    "share_after": (after / after.sum()).round(3)}).to_string(index=False))
print("same seed, same rows:", np.array_equal(pos, M.stratified_subsample(y, 3000, seed=0)))
```

Output:

```text
   class  before  share_before  after  share_after
no_event    9047         0.556   1669        0.556
    pass    5713         0.351   1054        0.351
    shot     138         0.008     25        0.008
   other    1363         0.084    252        0.084
same seed, same rows: True
```

**Used by:** [`TabPFNModel.fit`](#TabPFNModel--fit) (the context cap) and [`run_experiments._smoke_rows`](run_experiments.md#u-smoke-rows), which uses
it to pick a small, class-balanced subset of rows for the quick smoke run.

---

<a id="RulesModel"></a>

## `RulesModel`

*class* · [`models.py:221`](../../src/tracking_events/models.py#L221)

```python
class RulesModel:
```

The baseline: a fixed, ordered list of four rules over seven features, written by hand from
football common sense. The first rule that matches a row decides its class. Only the five
thresholds are learned: `fit` tries every combination from a small grid and keeps the one with
the best training score. The predictions are hard (one-hot) probabilities.

The rules, in order (also stored as text in `RULES_TEXT`). The default thresholds
(`RULE_DEFAULTS`) are in bold among the values that `fit` tries (`RULE_GRID`):

| # | Class | Condition | Thresholds tried |
| --- | --- | --- | --- |
| 1 | `shot` | `goal_dist <= shot_max_goal_dist` and `ball_heading_to_goal_deg <= shot_max_heading_deg` and `ball_speed_to_goal_after >= shot_min_speed_to_goal` | distance 20, **30**, 40 m; heading 15, **30**, 45 degrees; speed 5, **10**, 15 m/s |
| 2 | `other` | `next_other_touch_opponent == 1` and `next_other_touch_time_s <= other_max_opponent_time` | 0 (rule off), 0.25, **0.5**, 1.0 s |
| 3 | `pass` | `same_player_nearest_1s == 0` and `ball_speed_after >= pass_min_speed` | 2, **5**, 8, 12 m/s |
| 4 | `no_event` | anything else | |

In words: a ball close to goal that leaves fast and nearly straight towards it is a shot; a ball
that an opponent reaches almost at once is a duel or tackle (`other`); a ball that leaves fast
and is near a different player one second later is a pass. The features come from
`features.py`: `goal_dist` is the distance from the ball to the goal being attacked (m),
`ball_heading_to_goal_deg` the angle between the ball's direction and the direction to goal,
`ball_speed_to_goal_after` the ball's speed component towards goal after the touch (m/s),
`same_player_nearest_1s` is 1 when the player nearest to the ball now is still nearest 1 s
later, and `next_other_touch_*` describe the next candidate touch by another player.

The grid has 3 x 3 x 3 x 4 x 4 = 432 points.

```python
import textwrap
m = RulesModel()
for line in M.RULES_TEXT:
    print(textwrap.fill(line, 100, subsequent_indent="   "))
print("grid points:", int(np.prod([len(v) for v in m.grid.values()])))
for k, v in m.thresholds.items():
    print(f"default {k:24s} {v:5}   tried {m.grid[k]}")
```

Output:

```text
1. shot if goal_dist <= shot_max_goal_dist and ball_heading_to_goal_deg <= shot_max_heading_deg and
   ball_speed_to_goal_after >= shot_min_speed_to_goal
2. other if next_other_touch_opponent == 1 and next_other_touch_time_s <= other_max_opponent_time
   (an opponent reaches the ball almost at once)
3. pass if same_player_nearest_1s == 0 and ball_speed_after >= pass_min_speed (possession moves away
   from the player)
4. otherwise no_event
grid points: 432
default shot_max_goal_dist        30.0   tried (20.0, 30.0, 40.0)
default shot_max_heading_deg      30.0   tried (15.0, 30.0, 45.0)
default shot_min_speed_to_goal    10.0   tried (5.0, 10.0, 15.0)
default other_max_opponent_time    0.5   tried (0.0, 0.25, 0.5, 1.0)
default pass_min_speed             5.0   tried (2.0, 5.0, 8.0, 12.0)
```

**Used by:** [`make_model("rules")`](#make-model).

---

<a id="RulesModel--u--init"></a>

## `RulesModel.__init__`

*method* · [`models.py:242`](../../src/tracking_events/models.py#L242)

```python
def __init__(self, seed: int = 0, grid: dict[str, tuple[float, ...]] | None = None) -> None:
```

Sets up an unfitted rule model with the default thresholds `RULE_DEFAULTS`, so `predict` works
even before `fit`. `grid` replaces `RULE_GRID` if given. `seed` is stored only so the interface
matches the other models; the rules use no randomness. The [`cache_name`](run_experiments.md#cache-name) is
`rules-<RULES_VERSION>-g<hash of the grid>-s<seed>`, so a changed grid gives a new name.

```python
for kw in ({}, {"seed": 1}, {"grid": {**RULE_GRID, "pass_min_speed": (3.0,)}}):
    m = RulesModel(**kw)
    print(f"{str(list(kw))[:20]:20s} cache_name={m.cache_name}  info={m.info}")
```

Output:

```text
[]                   cache_name=rules-r1-g0ebb23e8-s0  info={}
['seed']             cache_name=rules-r1-g0ebb23e8-s1  info={}
['grid']             cache_name=rules-r1-gf15d674e-s0  info={}
```

**Used by:** [`make_model("rules", seed)`](#make-model).

---

<a id="RulesModel--u-columns"></a>

## `RulesModel._columns`

*method, internal helper* · [`models.py:250`](../../src/tracking_events/models.py#L250)

```python
@staticmethod
def _columns(X: pd.DataFrame) -> dict[str, np.ndarray]:
```

Pulls the seven `RULE_FEATURES` columns out of a table as plain NumPy arrays in a dict (via
[`feature_matrix`](#feature-matrix), so all 33 features must still be present and are converted to float).

```python
X, y = toy_candidates({0: 2, 1: 1, 2: 1})
cols = RulesModel._columns(X)
for name, values in cols.items():
    print(f"{name:26s}", values)
```

Output:

```text
goal_dist                  [61.57 79.38 30.18 22.92]
ball_heading_to_goal_deg   [149.36   1.79  65.71   8.31]
ball_speed_to_goal_after   [-12.43   1.89   2.49  18.66]
next_other_touch_opponent  [0. 0. 0. 0.]
next_other_touch_time_s    [1.07 0.87 1.87 1.96]
same_player_nearest_1s     [0. 1. 0. 0.]
ball_speed_after           [14.44  1.89  6.04 18.85]
```

**Used by:** [`RulesModel.fit`](#RulesModel--fit) and [`RulesModel.predict`](#RulesModel--predict).

---

<a id="RulesModel--u-apply"></a>

## `RulesModel._apply`

*method, internal helper* · [`models.py:255`](../../src/tracking_events/models.py#L255)

```python
@staticmethod
def _apply(cols: dict[str, np.ndarray], th: dict[str, float]) -> np.ndarray:
```

Applies the rule list to the columns from `_columns` with a given threshold dict and returns one
class number per row. "First match wins" is implemented by writing the classes in reverse
order: start with `no_event` everywhere, overwrite with `pass` where rule 3 holds, then with
`other` (rule 2), then with `shot` (rule 1). Binary features are compared with 0.5
(`>= 0.5` means 1).

The example uses five hand-made candidates and the default thresholds (shot: within 30 m,
heading within 30 degrees, at least 10 m/s towards goal; other: opponent within 0.5 s; pass: at
least 5 m/s and a different player nearest after 1 s).

```python
rows = pd.DataFrame(0.0, index=range(5), columns=list(FEATURE_NAMES))
rows.loc[:, list(RULE_FEATURES)] = [
    # goal  head  to_goal opp  opp_t same speed
    [18.0,   8.0, 22.0,   0.0, 1.8,  0.0, 22.0],   # A: strike from 18 m
    [55.0, 120.0, -3.0,   1.0, 0.3,  0.0,  9.0],   # B: opponent there after 0.3 s
    [60.0,  90.0,  0.5,   0.0, 1.4,  0.0, 12.0],   # C: fast ball, someone else has it 1 s later
    [40.0,  70.0,  1.0,   0.0, 1.2,  1.0,  3.0],   # D: slow touch, same player keeps it
    [25.0,  10.0, 16.0,   1.0, 0.2,  0.0, 16.0],   # E: shot that is blocked at once
]
cols = RulesModel._columns(rows)
th = RULE_DEFAULTS
shot = ((cols["goal_dist"] <= th["shot_max_goal_dist"])
        & (cols["ball_heading_to_goal_deg"] <= th["shot_max_heading_deg"])
        & (cols["ball_speed_to_goal_after"] >= th["shot_min_speed_to_goal"]))
other = (cols["next_other_touch_opponent"] >= 0.5) & (
    cols["next_other_touch_time_s"] <= th["other_max_opponent_time"])
passed = (cols["same_player_nearest_1s"] < 0.5) & (cols["ball_speed_after"] >= th["pass_min_speed"])
pred = RulesModel._apply(cols, th)
table = rows[list(RULE_FEATURES)].set_axis(["goal", "head", "to_goal", "opp", "opp_t", "same", "speed"],
                                           axis=1)
table.index = list("ABCDE")
table["shot?"], table["other?"], table["pass?"] = shot, other, passed
table["class"] = [CLASS_NAMES[k] for k in pred]
print(table.to_string())
```

Output:

```text
   goal   head  to_goal  opp  opp_t  same  speed  shot?  other?  pass?     class
A  18.0    8.0     22.0  0.0    1.8   0.0   22.0   True   False   True      shot
B  55.0  120.0     -3.0  1.0    0.3   0.0    9.0  False    True   True     other
C  60.0   90.0      0.5  0.0    1.4   0.0   12.0  False   False   True      pass
D  40.0   70.0      1.0  0.0    1.2   1.0    3.0  False   False  False  no_event
E  25.0   10.0     16.0  1.0    0.2   0.0   16.0   True    True   True      shot
```

A, B and C each meet exactly one rule. D meets none (slow, and the same player keeps the ball),
so it is `no_event`. E meets the shot rule and the other rule; the shot rule comes first, so it
is a shot.

**Used by:** [`RulesModel.fit`](#RulesModel--fit) (once per grid point) and [`RulesModel.predict`](#RulesModel--predict).

---

<a id="RulesModel--fit"></a>

## `RulesModel.fit`

*method* · [`models.py:273`](../../src/tracking_events/models.py#L273)

```python
def fit(self, X: pd.DataFrame, y: np.ndarray) -> RulesModel:
```

Chooses the five thresholds. For each of the 432 combinations in the grid it applies the rules
to the training rows and computes the *macro F1*: the F1 score (harmonic mean of precision and
recall) of each of the four classes, averaged with equal weight, so the rare `shot` class counts
as much as `no_event`. The combination with the highest score wins; on a tie the earlier one in
`itertools.product` order (first grid values first) is kept. An empty training set keeps
`RULE_DEFAULTS`.

**Returns** the model itself. `info` holds `thresholds` and `train_macro_f1`.

On the real modelling table (16,261 candidates from seven matches; the fit takes a fraction of
a second):

```python
from tracking_events.evaluate import classification_metrics
data = pd.read_parquet("data/dataset.parquet")
y = data["label"].to_numpy()
print("default thresholds, macro F1:",
      round(classification_metrics(y, RulesModel().predict(data))["macro_f1"], 3))
m = RulesModel().fit(data, y)
for k, v in m.info["thresholds"].items():
    print(f"fitted {k:24s} {v:5}   (default {RULE_DEFAULTS[k]})")
print("fitted, training macro F1:  ", round(m.info["train_macro_f1"], 3))
res = classification_metrics(y, m.predict(data))
print("per-class F1:", {c: round(v["f1"], 2) for c, v in res["per_class"].items()})
print("confusion (rows true, columns predicted):")
print(pd.DataFrame(res["confusion"], index=CLASS_NAMES, columns=CLASS_NAMES).to_string())
```

Output:

```text
default thresholds, macro F1: 0.591
fitted shot_max_goal_dist        30.0   (default 30.0)
fitted shot_max_heading_deg      15.0   (default 30.0)
fitted shot_min_speed_to_goal    10.0   (default 10.0)
fitted other_max_opponent_time   0.25   (default 0.5)
fitted pass_min_speed             5.0   (default 5.0)
fitted, training macro F1:   0.597
per-class F1: {'no_event': 0.84, 'pass': 0.79, 'shot': 0.51, 'other': 0.25}
confusion (rows true, columns predicted):
          no_event  pass  shot  other
no_event      7086   954    18    989
pass           210  4567    49    887
shot             8    33    70     27
other          560   328     1    474
```

The search tightens the shot heading to 15 degrees and the duel window to 0.25 s, and gains
little (0.591 to 0.597). The rules separate `no_event` and `pass` well; `other` is the weak
class, because an opponent arriving quickly also follows many passes (887 of them land in
`other`) and many plain touches. This score is on the training rows; the experiments evaluate
on held-out matches.

**Used by:** `make_model("rules").fit`, via the evaluation harness.

**Watch out:** the score counts all four classes, so a class absent from the training rows adds
an F1 of 0 for every threshold choice. A threshold of 0 for `other_max_opponent_time` switches
rule 2 off only because the real `next_other_touch_time_s` is never below 0.12 s.

---

<a id="RulesModel--predict"></a>

## `RulesModel.predict`

*method* · [`models.py:292`](../../src/tracking_events/models.py#L292)

```python
def predict(self, X: pd.DataFrame) -> np.ndarray:
```

Applies the rule list with the current thresholds (the fitted ones, or `RULE_DEFAULTS` before
`fit`) and returns one class number per row. Only the seven `RULE_FEATURES` matter; the other 26
features are read (all 33 must exist) but have no effect.

```python
X, y = toy_candidates({0: 4, 1: 3, 2: 2, 3: 3}, seed=2)
pred = RulesModel().predict(X)
print("classes  :", dict(enumerate(CLASS_NAMES)))
print("true     :", y)
print("predicted:", pred)
```

Output:

```text
classes  : {0: 'no_event', 1: 'pass', 2: 'shot', 3: 'other'}
true     : [0 0 3 3 3 2 1 1 0 1 2 0]
predicted: [0 0 1 3 3 2 1 0 0 1 2 0]
```

**Used by:** [`RulesModel.predict_proba`](#RulesModel--predict-proba); tests compare it with the rule list.

---

<a id="RulesModel--predict-proba"></a>

## `RulesModel.predict_proba`

*method* · [`models.py:295`](../../src/tracking_events/models.py#L295)

```python
def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
```

`predict` turned into a probability table with [`_one_hot`](#u-one-hot): probability 1 for the chosen class,
0 for the others. The rules give no graded confidence.

```python
X, y = toy_candidates({0: 2, 1: 1, 2: 1, 3: 1}, seed=4)
m = RulesModel().fit(X, y)
print("predicted:", m.predict(X))
print(m.predict_proba(X))
```

Output:

```text
predicted: [1 3 0 0 2]
[[0. 1. 0. 0.]
 [0. 0. 0. 1.]
 [1. 0. 0. 0.]
 [1. 0. 0. 0.]
 [0. 0. 1. 0.]]
```

**Used by:** the evaluation harness through [`make_model`](#make-model) / [`as_fit_predict`](#as-fit-predict).

---

<a id="XGBoostModel"></a>

## `XGBoostModel`

*class* · [`models.py:304`](../../src/tracking_events/models.py#L304)

```python
class XGBoostModel:
```

The standard machine-learning baseline for tables: XGBoost, an ensemble of decision trees built
one after the other, each correcting the errors of the previous ones (*gradient boosting*). It
reads all 33 features. Its main settings are chosen per fit from a fixed grid of four
configurations (`XGB_GRID`):

| Index | `max_depth` | `learning_rate` | `n_estimators` (trees) |
| --- | --- | --- | --- |
| 0 (default) | 3 | 0.1 | 300 |
| 1 | 6 | 0.1 | 300 |
| 2 | 3 | 0.05 | 600 |
| 3 | 6 | 0.05 | 600 |

Every configuration also gets `tree_method="hist"`, `n_jobs=4` and `random_state=seed`; XGBoost
picks the multi-class log-loss objective by itself (binary log-loss with two classes).

**How a configuration is chosen** (in `fit`): each configuration is scored by 3-fold stratified
cross-validation on the training rows (split them into three parts with the same class mix,
train on two, predict the third, repeat), and the score is the macro F1 of the pooled
out-of-fold predictions. The configuration with the highest score is refitted on all training
rows. If a class has fewer than 3 rows, or there are fewer than 30 rows, the folds cannot be
built and configuration 0 is used directly.

```python
m = XGBoostModel(seed=0)
print("name:", m.name)
print("cache_name:", m.cache_name)
for i, cfg in enumerate(m.grid):
    print(i, cfg)
```

Output:

```text
name: xgboost
cache_name: xgboost-3.4.1-gcfb605a1-s0
0 {'max_depth': 3, 'learning_rate': 0.1, 'n_estimators': 300}
1 {'max_depth': 6, 'learning_rate': 0.1, 'n_estimators': 300}
2 {'max_depth': 3, 'learning_rate': 0.05, 'n_estimators': 600}
3 {'max_depth': 6, 'learning_rate': 0.05, 'n_estimators': 600}
```

**Used by:** [`make_model("xgboost")`](#make-model).

**Watch out:** the inner folds are stratified by class but not grouped by match: the harness
interface passes no match ids, so rows from the same match can be on both sides of an inner
split. That can make the inner scores optimistic, but it only affects which of the four
configurations is picked.

---

<a id="XGBoostModel--u--init"></a>

## `XGBoostModel.__init__`

*method* · [`models.py:313`](../../src/tracking_events/models.py#L313)

```python
def __init__(
    self, seed: int = 0, grid: Sequence[dict[str, float | int]] = XGB_GRID
) -> None:
```

Stores the seed and a copy of the grid and builds the [`cache_name`](run_experiments.md#cache-name)
`xgboost-<xgboost version>-g<hash>-s<seed>`, where the hash covers the grid, the fixed
parameters, the number of folds, the minimum rows for CV and the selection rule. It imports
`xgboost` here, so a missing library fails at construction. Nothing is fitted yet.

```python
small = [{"max_depth": 2, "learning_rate": 0.3, "n_estimators": 20}]
for m in (XGBoostModel(), XGBoostModel(seed=1), XGBoostModel(grid=small)):
    print(m.cache_name, " grid size", len(m.grid), " info", m.info)
```

Output:

```text
xgboost-3.4.1-gcfb605a1-s0  grid size 4  info {}
xgboost-3.4.1-gcfb605a1-s1  grid size 4  info {}
xgboost-3.4.1-gdbea6033-s0  grid size 1  info {}
```

**Used by:** [`make_model("xgboost", seed)`](#make-model).

---

<a id="XGBoostModel--u-new"></a>

## `XGBoostModel._new`

*method, internal helper* · [`models.py:327`](../../src/tracking_events/models.py#L327)

```python
def _new(self, config: dict[str, float | int]) -> Any:
```

Creates one untrained `xgboost.XGBClassifier` for a configuration from the grid, adding the fixed
parameters and the model's seed.

```python
clf = XGBoostModel(seed=5)._new(XGB_GRID[1])
print(type(clf).__name__)
params = clf.get_params()
for k in ("max_depth", "learning_rate", "n_estimators", "tree_method", "n_jobs", "random_state"):
    print(f"  {k:14s} {params[k]}")
```

Output:

```text
XGBClassifier
  max_depth      6
  learning_rate  0.1
  n_estimators   300
  tree_method    hist
  n_jobs         4
  random_state   5
```

**Used by:** [`XGBoostModel._cv_score`](#XGBoostModel--u-cv-score) (three times per configuration) and [`XGBoostModel.fit`](#XGBoostModel--fit)
(the final refit).

---

<a id="XGBoostModel--u-cv-score"></a>

## `XGBoostModel._cv_score`

*method, internal helper* · [`models.py:332`](../../src/tracking_events/models.py#L332)

```python
def _cv_score(self, F: pd.DataFrame, yy: np.ndarray, config: dict[str, Any]) -> float:
```

Scores one configuration by 3-fold stratified cross-validation and returns the macro F1 of the
out-of-fold predictions.

**How it works.**

1. Split the rows with `StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)`: three
   parts, each with about the same class mix.
2. For each part: train a fresh classifier (`_new`) on the other two parts and store the most
   likely class for each row of this part. After three rounds every row has one *out-of-fold*
   prediction, made by a model that did not see it.
3. Compute the macro F1 of these predictions against the labels, over the classes
   `0 .. max label` (the labels arrive already renumbered to consecutive integers by `fit`).

The example repeats step 1 to show the folds, then calls the method for two configurations with
fewer trees (to keep it quick).

```python
from sklearn.model_selection import StratifiedKFold
X, y = toy_candidates({0: 60, 1: 40, 2: 9, 3: 20})
F = M.feature_matrix(X)
skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=0)
for k, (tr, va) in enumerate(skf.split(F, y)):
    print(f"fold {k}: train {len(tr)} rows, validate {len(va)} rows,"
          f" validation classes {np.bincount(y[va], minlength=4)}")
m = XGBoostModel(seed=0)
for cfg in ({"max_depth": 3, "learning_rate": 0.1, "n_estimators": 30},
            {"max_depth": 6, "learning_rate": 0.1, "n_estimators": 30}):
    print(cfg, "-> out-of-fold macro F1", round(m._cv_score(F, y, cfg), 3))
```

Output:

```text
fold 0: train 86 rows, validate 43 rows, validation classes [20 13  3  7]
fold 1: train 86 rows, validate 43 rows, validation classes [20 13  3  7]
fold 2: train 86 rows, validate 43 rows, validation classes [20 14  3  6]
{'max_depth': 3, 'learning_rate': 0.1, 'n_estimators': 30} -> out-of-fold macro F1 0.795
{'max_depth': 6, 'learning_rate': 0.1, 'n_estimators': 30} -> out-of-fold macro F1 0.744
```

**Used by:** [`XGBoostModel.fit`](#XGBoostModel--fit), once per grid configuration.

---

<a id="XGBoostModel--fit"></a>

## `XGBoostModel.fit`

*method* · [`models.py:345`](../../src/tracking_events/models.py#L345)

```python
def fit(self, X: pd.DataFrame, y: np.ndarray) -> XGBoostModel:
```

Trains the model: picks a configuration from the grid and fits it on all training rows.

**How it works.**

1. Take the feature columns ([`feature_matrix`](#feature-matrix)) and check the labels ([`_labels`](#u-labels)); an empty
   training set raises `ValueError`.
2. Renumber the classes that occur to `0, 1, ...` (XGBoost needs consecutive labels) and remember
   the original numbers in `_classes`. With only one class, stop: no trees are trained and
   `predict_proba` will return that class with probability 1.
3. If every class has at least 3 rows and there are at least 30 rows, score each grid
   configuration with `_cv_score` and take the best (the first one on ties). Otherwise take
   configuration 0 without scoring.
4. Fit the chosen configuration on all rows.

**Returns** the model itself. `info` holds `config`, `config_index`, `cv` (`"stratified"` or
the reason it was skipped) and `cv_scores` (one per configuration, or `None`).

A run with the real four-configuration grid on 220 synthetic rows (about 10 s; a fit on the real
dataset takes minutes and is not run here):

```python
X, y = toy_candidates({0: 100, 1: 60, 2: 20, 3: 40})
m = XGBoostModel(seed=0).fit(X, y)
for i, (cfg, s) in enumerate(zip(XGB_GRID, m.info["cv_scores"])):
    print(f"config {i} {cfg}: CV macro F1 {s:.3f}")
print("chosen:", m.info["config_index"], m.info["config"], " cv:", m.info["cv"])

X2, y2 = toy_candidates({0: 60, 1: 30, 2: 2, 3: 8})
m2 = XGBoostModel(seed=0).fit(X2, y2)
print("only 2 shots -> config", m2.info["config_index"], "| cv:", m2.info["cv"],
      "| cv_scores:", m2.info["cv_scores"])
```

Output:

```text
config 0 {'max_depth': 3, 'learning_rate': 0.1, 'n_estimators': 300}: CV macro F1 0.886
config 1 {'max_depth': 6, 'learning_rate': 0.1, 'n_estimators': 300}: CV macro F1 0.883
config 2 {'max_depth': 3, 'learning_rate': 0.05, 'n_estimators': 600}: CV macro F1 0.886
config 3 {'max_depth': 6, 'learning_rate': 0.05, 'n_estimators': 600}: CV macro F1 0.892
chosen: 3 {'max_depth': 6, 'learning_rate': 0.05, 'n_estimators': 600}  cv: stratified
only 2 shots -> config 0 | cv: too few rows per class for stratified CV | cv_scores: None
```

With two shots in the training rows, one of the three folds would have no shot, so the
cross-validation is skipped and configuration 0 is used.

**Used by:** the evaluation harness through [`make_model`](#make-model) / [`as_fit_predict`](#as-fit-predict).

---

<a id="XGBoostModel--predict-proba"></a>

## `XGBoostModel.predict_proba`

*method* · [`models.py:371`](../../src/tracking_events/models.py#L371)

```python
def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
```

Predicts class probabilities for new rows and returns them in the four `CLASS_NAMES` columns:
XGBoost's columns (one per class seen in training) are put in place by [`_expand`](#u-expand), and absent
classes get 0. A model trained on a single class returns probability 1 for it. Calling it before
`fit` raises `RuntimeError`.

```python
X, y = toy_candidates({0: 40, 1: 30, 3: 20})          # no shots in training
Xt, yt = toy_candidates({0: 2, 1: 2, 2: 1, 3: 1}, seed=1)
small = [{"max_depth": 3, "learning_rate": 0.1, "n_estimators": 30}]
m = XGBoostModel(grid=small).fit(X, y)
print("classes seen:", m._classes)
print("true:", yt)
print(m.predict_proba(Xt))
single = XGBoostModel(grid=small).fit(X.head(5), np.ones(5, dtype=int))
print("single-class model:", single.predict_proba(Xt.head(2)).tolist())
```

Output:

```text
classes seen: [0 1 3]
true: [2 0 1 0 3 1]
[[0.08 0.9  0.   0.02]
 [0.95 0.03 0.   0.02]
 [0.21 0.78 0.   0.02]
 [0.69 0.06 0.   0.26]
 [0.13 0.17 0.   0.7 ]
 [0.09 0.86 0.   0.05]]
single-class model: [[0.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]
```

The `shot` column is 0 for every row because the model never saw a shot; the shot in the test
rows (the first row) is called a pass, the class it resembles most.

**Used by:** the evaluation harness through [`make_model`](#make-model) / [`as_fit_predict`](#as-fit-predict).

---

<a id="tabpfn-version-info"></a>

## `tabpfn_version_info`

*function* · [`models.py:387`](../../src/tracking_events/models.py#L387)

```python
@lru_cache(maxsize=1)
def tabpfn_version_info() -> dict[str, str]:
```

Reports which TabPFN is installed: the `tabpfn` package version, the model version the library is
set to use, and the file name of the default classifier weights (without `.safetensors`). It
reads only local settings, never the network. The result goes into the TabPFN [`cache_name`](run_experiments.md#cache-name) and
the experiment metadata, so predictions from other weights are never mixed up. It is computed
once per process (`lru_cache`). If the library's internal helpers have moved, `weights` reads
`unknown (<error type>)` instead of failing.

```python
info = M.tabpfn_version_info()
for k, v in info.items():
    print(f"{k:14s} {v}")
M.tabpfn_version_info()
print(M.tabpfn_version_info.cache_info())
```

Output:

```text
package        10.3.0
weights        tabpfn-v3.5-20260909
model_version  v3.5
CacheInfo(hits=1, misses=1, maxsize=1, currsize=1)
```

The second call is served from the cache (`hits=1`).

**Used by:** [`TabPFNModel.__init__`](#TabPFNModel--u--init) (for [`cache_name`](run_experiments.md#cache-name)) and `run_experiments`, which writes it to
the run metadata.

---

<a id="TabPFNModel"></a>

## `TabPFNModel`

*class* · [`models.py:406`](../../src/tracking_events/models.py#L406)

```python
class TabPFNModel:
```

The model under test. *TabPFN* is a neural network pretrained on millions of synthetic tables.
It does not train on our data in the usual sense: `fit` stores the training rows, and at
prediction time the network reads the training rows and the new rows together and outputs class
probabilities in one pass (*in-context learning*; the training rows are its *context*). The cost
of that pass grows quickly with the number of context rows, so on CPU the training rows are
capped at `max_context` (3,000 by default) with a class-stratified subsample
([`stratified_subsample`](#stratified-subsample)). `max_context=None` removes the cap; that variant is called
`tabpfn_full` and is only run on the leave-one-match-out folds to measure what the cap costs.

The classifier is created with library defaults apart from `device="cpu"`,
`random_state=seed` and `ignore_pretraining_limits=True`. The last one only switches off the
library's size checks (on CPU it refuses more than 5,000 rows otherwise); it does not change the
predictions. There is no tuning.

```python
for kw in ({}, {"max_context": 200}, {"max_context": None}):
    m = TabPFNModel(seed=0, **kw)
    print(f"{str(kw):22s} name={m.name:12s} cache_name={m.cache_name}")
```

Output:

```text
{}                     name=tabpfn       cache_name=tabpfn-10.3.0-tabpfn-v3.5-20260909-cap3000-s0
{'max_context': 200}   name=tabpfn       cache_name=tabpfn-10.3.0-tabpfn-v3.5-20260909-cap200-s0
{'max_context': None}  name=tabpfn_full  cache_name=tabpfn-10.3.0-tabpfn-v3.5-20260909-capnone-s0
```

**Used by:** [`make_model("tabpfn")`](#make-model) and [`make_model("tabpfn_full")`](#make-model).

---

<a id="TabPFNModel--u--init"></a>

## `TabPFNModel.__init__`

*method* · [`models.py:413`](../../src/tracking_events/models.py#L413)

```python
def __init__(self, seed: int = 0, max_context: int | None = TABPFN_MAX_CONTEXT) -> None:
```

Stores the seed and the context cap, sets `name` from the cap (`tabpfn` with a cap,
`tabpfn_full` without), and builds the [`cache_name`](run_experiments.md#cache-name)
`tabpfn-<package version>-<weights>-cap<cap or none>-s<seed>`. No network or weights are
loaded here; the classifier is only created in `fit`.

```python
m = TabPFNModel(seed=3, max_context=500)
print("name:", m.name, " max_context:", m.max_context, " seed:", m.seed)
print("cache_name:", m.cache_name)
print("before fit: classes", m._classes, " classifier", m._clf, " info", m.info)
```

Output:

```text
name: tabpfn  max_context: 500  seed: 3
cache_name: tabpfn-10.3.0-tabpfn-v3.5-20260909-cap500-s3
before fit: classes []  classifier None  info {}
```

**Used by:** [`make_model("tabpfn", seed, tabpfn_max_context=...)`](#make-model) and
[`make_model("tabpfn_full", seed)`](#make-model).

---

<a id="TabPFNModel--fit"></a>

## `TabPFNModel.fit`

*method* · [`models.py:425`](../../src/tracking_events/models.py#L425)

```python
def fit(self, X: pd.DataFrame, y: np.ndarray) -> TabPFNModel:
```

Prepares TabPFN for prediction on the given training rows.

**How it works.**

1. Take the feature columns ([`feature_matrix`](#feature-matrix)) and check the labels; an empty set raises
   `ValueError`.
2. If a cap is set and there are more rows than the cap, keep the rows chosen by
   [`stratified_subsample(y, max_context, seed)`](#stratified-subsample).
3. Record the classes present, the class shares (`_prior`) and `info`: `n_train_rows` (before
   the cap), `n_context_rows` (after) and `classes`.
4. With a single class, stop: no network is needed.
5. If every feature column is constant, stop as well and later predict the class shares
   (`info["fallback"]` says so).
6. Otherwise create the `TabPFNClassifier` and call its `fit` with the (possibly subsampled)
   rows, with library warnings silenced.

A real fit on 150 synthetic rows with a cap of 60 (it takes about 15 s on CPU):

```python
X, y = toy_candidates({0: 80, 1: 45, 2: 5, 3: 20})
m = TabPFNModel(seed=0, max_context=60).fit(X, y)
print("info:", m.info)
print("classes before cap:", np.bincount(y, minlength=4))
print("class shares in the context (_prior):", m._prior)
print("classifier:", type(m._clf).__name__)
```

Output:

```text
info: {'n_train_rows': 150, 'n_context_rows': 60, 'classes': [0, 1, 2, 3]}
classes before cap: [80 45  5 20]
class shares in the context (_prior): [0.53 0.3  0.03 0.13]
classifier: TabPFNClassifier
```

The 150 rows (80 / 45 / 5 / 20) shrink to 60 with the same mix (32 / 18 / 2 / 8); the shot
class keeps its 2 rows.

**Used by:** the evaluation harness through [`make_model`](#make-model) / [`as_fit_predict`](#as-fit-predict).

**Watch out:** `n_train_rows` is the number of labels passed in, before the cap; the model only
ever sees `n_context_rows`.

---

<a id="TabPFNModel--predict-proba"></a>

## `TabPFNModel.predict_proba`

*method* · [`models.py:455`](../../src/tracking_events/models.py#L455)

```python
def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
```

Returns class probabilities for new rows in the four `CLASS_NAMES` columns. Three cases:

1. Trained on one class: that class gets probability 1.
2. Every feature was constant in training: each row gets the training class shares.
3. Normal case: TabPFN predicts one column per class it saw (its `classes_`), and [`_expand`](#u-expand)
   puts them into the four columns, with 0 for classes absent from the context.

Calling it before `fit` raises `RuntimeError`.

A real fit on 120 rows without shots, then predictions for six rows (about 15 s):

```python
X, y = toy_candidates({0: 60, 1: 40, 3: 20})
Xt, yt = toy_candidates({0: 2, 1: 2, 2: 1, 3: 1}, seed=1)
m = TabPFNModel(seed=0).fit(X, y)
p = m.predict_proba(Xt)
print("columns:", CLASS_NAMES)
print(p.round(3))
print("true     :", yt)
print("predicted:", p.argmax(axis=1))

const = pd.DataFrame(1.0, index=range(40), columns=list(FEATURE_NAMES))
prior = TabPFNModel().fit(const, np.array([0] * 30 + [1] * 10))
print("constant table:", prior.info["fallback"], "->", prior.predict_proba(const.head(1)))
```

Output:

```text
columns: ('no_event', 'pass', 'shot', 'other')
[[0.   1.   0.   0.  ]
 [0.99 0.01 0.   0.  ]
 [0.02 0.98 0.   0.  ]
 [0.99 0.   0.   0.01]
 [0.   0.   0.   1.  ]
 [0.   1.   0.   0.  ]]
true     : [2 0 1 0 3 1]
predicted: [1 0 1 0 3 1]
constant table: all features constant: class priors -> [[0.75 0.25 0.   0.  ]]
```

The `shot` column is exactly 0 because no shot was in the context, so the true shot (first row)
is called a pass; the other five rows are right. The constant table never
reaches the network and predicts the training shares 0.75 / 0.25.

**Used by:** the evaluation harness through [`make_model`](#make-model) / [`as_fit_predict`](#as-fit-predict).

---

<a id="make-model"></a>

## `make_model`

*function* · [`models.py:475`](../../src/tracking_events/models.py#L475)

```python
def make_model(
    name: str, seed: int = 0, *, tabpfn_max_context: int | None = TABPFN_MAX_CONTEXT
) -> EventModel:
```

Builds an unfitted model from its name: `rules`, `xgboost`, `tabpfn` (with the context cap
`tabpfn_max_context`, default 3,000) or `tabpfn_full` (never capped, whatever
`tabpfn_max_context` says). Any other name raises `ValueError`. Every model gets the same seed.

```python
for name in M.MODEL_NAMES:
    print(f"{name:12s} -> {type(make_model(name, 0)).__name__:13s}",
          make_model(name, 0).cache_name)
print("tabpfn, cap 200:", make_model("tabpfn", 0, tabpfn_max_context=200).cache_name)
try:
    make_model("lightgbm")
except ValueError as e:
    print("ValueError:", e)
```

Output:

```text
rules        -> RulesModel    rules-r1-g0ebb23e8-s0
xgboost      -> XGBoostModel  xgboost-3.4.1-gcfb605a1-s0
tabpfn       -> TabPFNModel   tabpfn-10.3.0-tabpfn-v3.5-20260909-cap3000-s0
tabpfn_full  -> TabPFNModel   tabpfn-10.3.0-tabpfn-v3.5-20260909-capnone-s0
tabpfn, cap 200: tabpfn-10.3.0-tabpfn-v3.5-20260909-cap200-s0
ValueError: unknown model 'lightgbm'; expected one of ('rules', 'xgboost', 'tabpfn', 'tabpfn_full')
```

**Used by:** [`as_fit_predict`](#as-fit-predict); [`run_experiments.GuardedFitPredict`](run_experiments.md#GuardedFitPredict) (one fresh model per fit) and
`run_experiments` for the [`cache_name`](run_experiments.md#cache-name) of each model.

**Watch out:** `make_model("tabpfn", tabpfn_max_context=None)` returns a model whose `name` is
`tabpfn_full`, since the name is derived from the cap.

---

<a id="as-fit-predict"></a>

## `as_fit_predict`

*function* · [`models.py:494`](../../src/tracking_events/models.py#L494)

```python
def as_fit_predict(
    name: str, seed: int = 0, *, tabpfn_max_context: int | None = TABPFN_MAX_CONTEXT
) -> FitPredict:
```

Wraps a model name into a plain function `fit_predict(X_train, y_train, X_test)` that returns
test probabilities. That is the shape `evaluate.py` expects for any model (its `FitPredict`
type), so the evaluation code never needs to know about model classes. Each call of the
returned function builds a fresh model, so no state carries over from one fold to the next.

```python
X, y = toy_candidates({0: 30, 1: 20, 2: 5, 3: 10})
Xt, yt = toy_candidates({0: 2, 1: 1, 2: 1, 3: 1}, seed=1)
fp = M.as_fit_predict("rules", seed=0)
print("returned function:", fp.__name__)
p = fp(X, y, Xt)
print("true:", yt)
print(p)
```

Output:

```text
returned function: fit_predict
true: [3 0 0 1 2]
[[0. 0. 0. 1.]
 [1. 0. 0. 0.]
 [1. 0. 0. 0.]
 [1. 0. 0. 0.]
 [0. 0. 1. 0.]]
```

**Used by:** the tests. The experiment runner uses its own wrapper,
[`run_experiments.GuardedFitPredict`](run_experiments.md#GuardedFitPredict), which does the same with extra checks and logging.

---

<a id="as-fit-predict--fit-predict"></a>

## `as_fit_predict.fit_predict`

*nested function* · [`models.py:499`](../../src/tracking_events/models.py#L499)

```python
def fit_predict(X_train: pd.DataFrame, y_train: np.ndarray, X_test: pd.DataFrame) -> np.ndarray:
```

The function that [`as_fit_predict`](#as-fit-predict) returns. Its two lines (copied below) make a new model with
the name, seed and cap captured from [`as_fit_predict`](#as-fit-predict), fit it on the training rows and return
`predict_proba` of the test rows. Because the model is created inside, two calls with different
training sets are fully independent: below, the second training set leads to a different
pass threshold, and calling `fp` on it after a call on the first set gives the same result as a
fresh fit.

```python
X1, y1 = toy_candidates({0: 30, 1: 20, 2: 5, 3: 10}, seed=0)
X2, y2 = toy_candidates({0: 30, 1: 20, 2: 5, 3: 10}, seed=7)
Xt, yt = toy_candidates({0: 1, 1: 1, 2: 1, 3: 1}, seed=1)

def fit_predict(X_train, y_train, X_test, name="rules", seed=0):   # copy of the nested function
    model = make_model(name, seed)
    return model.fit(X_train, y_train).predict_proba(X_test)

fp = M.as_fit_predict("rules", 0)
print("copy == real:", np.array_equal(fit_predict(X1, y1, Xt), fp(X1, y1, Xt)))
th1 = make_model("rules").fit(X1, y1).info["thresholds"]
th2 = make_model("rules").fit(X2, y2).info["thresholds"]
print("pass_min_speed fitted on set 1:", th1["pass_min_speed"], "| on set 2:", th2["pass_min_speed"])
print("set 2 again, through fp == fresh fit:",
      np.array_equal(fp(X2, y2, Xt), make_model("rules").fit(X2, y2).predict_proba(Xt)))
```

Output:

```text
copy == real: True
pass_min_speed fitted on set 1: 5.0 | on set 2: 2.0
set 2 again, through fp == fresh fit: True
```

**Used by:** whoever calls the result of [`as_fit_predict`](#as-fit-predict): the `evaluate.py` harness functions
(`fit_predict` argument) and the tests.

---

<a id="tests"></a>

## Tests: `tests/test_models.py`

These tests pin down the shared interface (four probability columns in class order, zeros for
absent classes, only `FEATURE_NAMES` read), the rule list, the XGBoost selection and fallback,
the TabPFN cap and edge cases, and the stratified subsample. Inputs are synthetic feature tables
in which `ball_speed_after` and `goal_dist` depend on the label; most TabPFN behaviour is tested
with a fake classifier, and two small real TabPFN fits (at most 150 rows) check the real library.

- `make_features` — helper: builds a 33-column feature table of noise in which `ball_speed_after` grows by 4 m/s per class number and `goal_dist` falls by 12 m, and the binary features stay 0 or 1.
- `labels_with` — helper: a shuffled label vector with the given number of rows per class.
- `check_proba` — helper: asserts shape `(n, 4)`, no negative values and rows summing to 1.
- `FakeTabPFN` — stand-in for `TabPFNClassifier` that records its constructor arguments and training data in a class-level list.
- `FakeTabPFN.__init__` — records the keyword arguments of each construction.
- `FakeTabPFN.fit` — records the training rows and labels it was given and sets `classes_` to the sorted labels.
- `FakeTabPFN.predict_proba` — returns distinct, row-normalised values per column so that tests can check where each column ends up.
- `fake_tabpfn` — fixture: swaps the real `TabPFNClassifier` for `FakeTabPFN` for one test and clears its call log.
- `test_cheap_models_shape_and_classes` — rules and XGBoost return valid four-column probabilities for every class mix (all classes, no shot, one or two shots, a single class, two classes); XGBoost gives exactly 0 to absent classes and 1 to the only class.
- `test_tabpfn_shape_and_classes_with_fake` — with the fake, absent classes get 0, a single-class training set never constructs TabPFN, and the fake's columns land under the right class names.
- `test_tabpfn_constructor_and_input_columns` — TabPFN is built with exactly `device="cpu"`, the seed and `ignore_pretraining_limits=True`, and receives exactly the 33 feature columns in order even when keys, labels and `cand_*` columns are present.
- `test_tabpfn_all_constant_features_falls_back_to_prior` — a table of constant features never reaches TabPFN and predicts the training class shares (0.75 / 0.25).
- `test_tabpfn_cap_subsamples_before_fit` — with a cap of 100, TabPFN receives 100 of 500 rows with every class present, and `tabpfn_full` receives all 500.
- `test_tabpfn_real_edge_cases_and_determinism` — a real TabPFN fit with a missing class, a 2-row class and a constant column gives valid probabilities, 0 for the missing class, the same output twice, and over 80 % accuracy on the seen classes.
- `test_tabpfn_real_cap` — a real fit with a cap of 60 uses 60 context rows that still contain all four classes.
- `test_stratified_subsample_exact_stratified_deterministic` — 3,000 of about 14,000 rows: exactly 3,000 distinct sorted positions, every class count within 1 of its proportional share, the same rows for the same seed and different rows for another seed.
- `test_stratified_subsample_keeps_rare_classes_and_small_sets` — classes with 1 and 2 rows out of 6,003 still appear in a 100-row sample, a set smaller than the cap is returned whole, and a cap below the number of classes raises.
- `test_determinism` — rules and XGBoost give identical probabilities when fitted twice with the same seed.
- `test_rules_read_only_documented_features` — scrambling every feature outside `RULE_FEATURES` leaves the rule predictions unchanged, while changing `ball_speed_after` and `goal_dist` changes them; the output is one-hot.
- `test_rules_follow_the_rule_list` — four hand-made rows with default thresholds come out as shot, other, pass and no_event, as the rule list says.
- `test_rules_fit_improves_on_training_data` — the fitted thresholds score at least as well on the training rows as the defaults, and all five thresholds are recorded.
- `test_xgboost_beats_chance_and_uses_cv` — on 440 informative rows XGBoost reaches a test macro F1 above 0.8, ran the stratified CV over all four configurations and chose one of them.
- `test_xgboost_falls_back_without_cv_on_rare_classes` — with only 2 shots, no CV scores are computed and configuration 0 is used.
- `test_cache_names_encode_seed_cap_and_model` — the eight combinations of model, seed and cap give eight different cache names, the same settings give the same name, the cap appears as `cap3000` / `capnone`, and an unknown model name raises.
- `test_models_ignore_columns_outside_feature_names` — extra columns and a different column order do not change rules or XGBoost predictions, and a missing feature column raises `ValueError`.
- `test_as_fit_predict_builds_a_fresh_model` — [`as_fit_predict("rules")`](#as-fit-predict) returns the same probabilities as fitting [`make_model("rules")`](#make-model) directly.
