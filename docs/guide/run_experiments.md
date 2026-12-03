# run_experiments

`src/tracking_events/run_experiments.py` · Run every experiment, write results · 63 definitions explained · [back to the guide](README.md)

This module is the experiment driver. It loads the modelling tables, runs the three models
(`rules`, `xgboost`, `tabpfn`) on them, caches every prediction and writes the JSON files from
which all numbers in the README are generated. The models come from [`models.make_model(name)`](models.md#make-model)
(objects with `fit` and `predict_proba`). Splitting, scoring and the bootstrap are the *harness*
in `evaluate.py`. The runner adds the order of work, the cache checks, the logging and the report.

Two terms are used everywhere. *Leave-one-match-out* (LOMO): for each match in turn, train on all
other matches and predict that one. A *label variant* is one way of attaching the event labels to
the candidates: `synced` (event times moved onto the touch in the tracking, 0.5 s tolerance) or
`rawclock` (one clock offset per half only, 1.0 s tolerance).

| Stage (`--stage`) | What it does |
| --- | --- |
| `lomo` | LOMO predictions of the three models, variant `synced` ([`run_lomo`](#run-lomo)) |
| `curve_rows` | learning curve over 100, 300, 1000, 3000 and all training rows ([`run_curve`](#run-curve)) |
| `curve_matches` | learning curve over 1 to 6 training matches ([`run_curve`](#run-curve)) |
| `rawclock` | LOMO on the `rawclock` labels; skipped with a warning if its files are missing |
| `tabpfn_full` | LOMO of TabPFN without its 3,000-row context cap |
| [`report`](#report) | turns whatever is cached into the result files; never fits a model |

`--stage all` runs the first five in this order. Every stage ends with [`report`](#report).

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
3 to 9 are fitted), and a final [`report`](#report). This order gives a complete result with 3 repeats
early. The full run took about 4.3 hours on 4 CPU cores.

**Call order.** [`main`](#main) → [`parse_args`](#parse-args) (builds a [`Config`](#Config)) → [`run`](#run) → [`run_stage`](#run-stage) → [`load_variant`](#load-variant),
then [`run_lomo`](#run-lomo) or [`run_curve`](#run-curve) (both fit through a [`GuardedFitPredict`](#GuardedFitPredict)) → [`report`](#report).

**Constants.** `CORE_MODELS` (the three model names), `COST_RANK` (models from cheap to
expensive), `TOLERANCES` (seconds per variant), `ROW_SIZES` and `MATCH_SIZES` (curve sizes,
`None` = all rows), `K = 4` classes (`no_event`, `pass`, `shot`, `other`) and
`HALF = ["match_id", "period_id"]`, one half of one match. Never run the module with
`python -O`: its leakage guards are `assert` statements.

## Contents

- [`Config`](#Config) · class
- [`smoke_config`](#smoke-config) · function
- [`cache_name`](#cache-name) · function
- [`VariantData`](#VariantData) · class
- [`model_columns`](#model-columns) · function
- [`_smoke_rows`](#u-smoke-rows) · function
- [`load_variant`](#load-variant) · function
- [`_frame_digest`](#u-frame-digest) · function
- [`GuardedFitPredict`](#GuardedFitPredict) · class
  - [`GuardedFitPredict.__init__`](#GuardedFitPredict--u--init) · method
  - [`GuardedFitPredict.__call__`](#GuardedFitPredict--u--call) · method
- [`_lomo_cache_dir`](#u-lomo-cache-dir) · function
- [`_lomo_fingerprint`](#u-lomo-fingerprint) · function
- [`_valid_cached_folds`](#u-valid-cached-folds) · function
- [`load_lomo_predictions`](#load-lomo-predictions) · function
- [`run_lomo`](#run-lomo) · function
- [`_curve_path`](#u-curve-path) · function
- [`_curve_fingerprint`](#u-curve-fingerprint) · function
- [`_curve_sizes`](#u-curve-sizes) · function
- [`_cached_curve_rows`](#u-cached-curve-rows) · function
- [`_read_curve_cache`](#u-read-curve-cache) · function
- [`_size_of`](#u-size-of) · function
- [`_size_sort`](#u-size-sort) · function
- [`run_curve`](#run-curve) · function
- [`_jsonable`](#u-jsonable) · function
- [`_write_json`](#u-write-json) · function
- [`_confusion_units`](#u-confusion-units) · function
- [`_outcome_units`](#u-outcome-units) · function
- [`_Counts`](#u-Counts) · class
  - [`_Counts.__init__`](#u-Counts--u--init) · method
  - [`_Counts.__len__`](#u-Counts--u--len) · method
  - [`_Counts.total`](#u-Counts--total) · method
- [`_cand_metric`](#u-cand-metric) · function
  - [`_cand_metric.fn`](#u-cand-metric--fn) · nested function
- [`_e2e_metric`](#u-e2e-metric) · function
  - [`_e2e_metric.fn`](#u-e2e-metric--fn) · nested function
- [`_diff`](#u-diff) · function
- [`_multi_ci`](#u-multi-ci) · function
  - [`_multi_ci.primary`](#u-multi-ci--primary) · nested function
- [`_merge_units`](#u-merge-units) · function
- [`ModelResult`](#ModelResult) · class
- [`_model_result`](#u-model-result) · function
- [`_model_block`](#u-model-block) · function
- [`_paired_block`](#u-paired-block) · function
- [`_dataset_block`](#u-dataset-block) · function
- [`_lomo_report`](#u-lomo-report) · function
- [`_curve_report`](#u-curve-report) · function
- [`_planned_curve_rows`](#u-planned-curve-rows) · function
- [`_common_repeat_summary`](#u-common-repeat-summary) · function
- [`_error_report`](#u-error-report) · function
  - [`_error_report.table2x2`](#u-error-report--table2x2) · nested function
- [`_versions`](#u-versions) · function
- [`_stage_times_path`](#u-stage-times-path) · function
- [`_read_stage_times`](#u-read-stage-times) · function
- [`_record_stage_time`](#u-record-stage-time) · function
- [`_run_config`](#u-run-config) · function
- [`report`](#report) · function
- [`_need`](#u-need) · function
- [`run_stage`](#run-stage) · function
- [`run`](#run) · function
- [`setup_logging`](#setup-logging) · function
- [`parse_args`](#parse-args) · function
- [`main`](#main) · function
- [Tests](#tests)

## Setup for the examples in this part of the module

A real stage takes minutes to hours, so the examples run on a toy dataset with a stand-in model,
in temporary directories. Three pieces are defined once here and used by every example below.

Imports and print settings:

```python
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
and returns a [`Config`](#Config) that reads and writes only there.

```python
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
disagree. The runner gets its models from [`models.make_model`](models.md#make-model), so that name is pointed at the
stand-in; from here on every fit in the examples takes microseconds. `print_log()` makes the
runner's log lines appear in the example output (lines longer than 100 characters are wrapped).

```python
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

---

<a id="Config"></a>

## `Config`

*class* · [`run_experiments.py:125`](../../src/tracking_events/run_experiments.py#L125)

```python
@dataclass(frozen=True)
class Config:
```

All settings of one run in a single object: where to read and write, which models to fit, how
many learning-curve repeats, and the sizes and seeds. Every function of the runner takes a
`Config` as its first argument, so a test or an example can redirect a whole run by changing
paths here. It is *frozen*: a field cannot be changed after creation, and `dataclasses.replace`
makes a modified copy.

| Field | Default | Meaning |
| --- | --- | --- |
| `data_dir` | `data` | Directory with the dataset parquet files |
| `results_dir` | `results` | Where [`report`](#report) writes the four result JSON files |
| `cache_dir` | `results/cache` | Cached fold predictions, learning-curve points and stage times |
| `log_path` | `logs/experiments.log` | Log file opened by [`main`](#main) |
| `models` | `("rules", "xgboost", "tabpfn")` | Models the fitting stages run (the `tabpfn_full` stage ignores it) |
| `variant` | `"synced"` | Label variant used by the `lomo`, curve and `tabpfn_full` stages |
| `repeats` | 10 | Learning-curve repeats; each repeat holds out one match |
| `seed` | 0 | Seed of the models, the learning-curve draws and the smoke subset |
| `row_sizes` | `(100, 300, 1000, 3000, None)` | Training-row counts of the `rows` curve; `None` = all rows |
| `match_sizes` | `(1, 2, 3, 4, 5, 6)` | Numbers of training matches of the `matches` curve |
| `tabpfn_cap` | 3000 | Most training rows `tabpfn` is given; larger training sets are subsampled |
| `n_boot` | 1000 | Bootstrap resamples behind each confidence interval of the report |
| `smoke` | `False` | `True` = tiny plumbing test, see [`smoke_config`](#smoke-config) |
| `smoke_matches` | 3 | Smoke mode: number of matches kept |
| `smoke_rows_per_match` | 300 | Smoke mode: candidate rows kept per match |

```python
cfg = rx.Config()
for f in fields(cfg):
    print(f"{f.name:21} {getattr(cfg, f.name)!r}")
```

Output:

```text
data_dir              PosixPath('data')
results_dir           PosixPath('results')
cache_dir             PosixPath('results/cache')
log_path              PosixPath('logs/experiments.log')
models                ('rules', 'xgboost', 'tabpfn')
variant               'synced'
repeats               10
seed                  0
row_sizes             (100, 300, 1000, 3000, None)
match_sizes           (1, 2, 3, 4, 5, 6)
tabpfn_cap            3000
n_boot                1000
smoke                 False
smoke_matches         3
smoke_rows_per_match  300
```

```python
quick = replace(cfg, models=("rules",), repeats=3)
print("modified copy:", quick.models, quick.repeats, "| original:", cfg.models, cfg.repeats)

try:
    cfg.repeats = 3
except Exception as e:
    print("changing a field fails:", type(e).__name__)
```

Output:

```text
modified copy: ('rules',) 3 | original: ('rules', 'xgboost', 'tabpfn') 10
changing a field fails: FrozenInstanceError
```

**Used by:** [`parse_args`](#parse-args) builds one from the command line; every other function of the module
receives it. [`visualize.load_clip_inputs`](visualize.md#load-clip-inputs) builds one to read cached predictions.

---

<a id="smoke-config"></a>

## `smoke_config`

*function* · [`run_experiments.py:145`](../../src/tracking_events/run_experiments.py#L145)

```python
def smoke_config(cfg: Config) -> Config:
```

Turns a configuration into its *smoke* version: a run so small that all stages finish in a few
minutes, used to test the plumbing before the hours-long real run (`--smoke` on the command
line). It returns a copy with `smoke=True`, at most 2 repeats, row sizes (50, 150), match sizes
(1, 2) and a TabPFN context cap of 200 rows. The reduction of the data itself (3 matches, 300
rows each) happens later, in [`load_variant`](#load-variant), which checks `cfg.smoke`.

```python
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

Output:

```text
field        full run                         smoke run
repeats      10                               2
row_sizes    (100, 300, 1000, 3000, None)     (50, 150)
match_sizes  (1, 2, 3, 4, 5, 6)               (1, 2)
tabpfn_cap   3000                             200
smoke        False                            True
paths unchanged: results | results/cache
repeats=1 stays 1: 1
```

The paths are the same as before. The separate smoke directories (`results/smoke`,
`results/cache_smoke`) are chosen by [`parse_args`](#parse-args), so a smoke run started from the command line
cannot overwrite real results.

**Used by:** [`parse_args`](#parse-args) when `--smoke` is given; `tests/test_run_experiments.py`.

**Watch out:** the match sizes come from the module constant `SMOKE_MATCHES` (3), giving (1, 2).
Changing `cfg.smoke_matches` does not change them.

---

<a id="cache-name"></a>

## `cache_name`

*function* · [`run_experiments.py:157`](../../src/tracking_events/run_experiments.py#L157)

```python
def cache_name(cfg: Config, name: str) -> str:
```

Returns the name under which a model's results are stored in the cache. The name is made by the
model itself (`models.make_model(name, ...).cache_name`) and encodes everything that changes its
predictions: the model, its library or weights version, a hash of its tuning grid, the TabPFN
context cap and the seed. The harness finds cached results by this name only, so two runs with
different seeds or caps never read each other's files. No model is fitted; the object is built
only to ask for its name.

SETUP replaced [`make_model`](models.md#make-model) by a stand-in. This example puts the real one back to show the real
names (building the TabPFN model object imports the library, which takes a few seconds).

```python
rx.mdl.make_model = real_make_model

cfg = rx.Config()
for name in ("rules", "xgboost", "tabpfn", "tabpfn_full"):
    print(f"{name:12} -> {rx.cache_name(cfg, name)}")

print("smoke run    ->", rx.cache_name(rx.smoke_config(cfg), "tabpfn"))
print("seed 7       ->", rx.cache_name(replace(cfg, seed=7), "xgboost"))
```

Output:

```text
rules        -> rules-r1-g0ebb23e8-s0
xgboost      -> xgboost-3.4.1-gcfb605a1-s0
tabpfn       -> tabpfn-10.3.0-tabpfn-v3.5-20260909-cap3000-s0
tabpfn_full  -> tabpfn-10.3.0-tabpfn-v3.5-20260909-capnone-s0
smoke run    -> tabpfn-10.3.0-tabpfn-v3.5-20260909-cap200-s0
seed 7       -> xgboost-3.4.1-gcfb605a1-s7
```

Reading `tabpfn-10.3.0-tabpfn-v3.5-20260909-cap3000-s0` from left to right: package version,
weights file, context cap of 3,000 rows, seed 0. `tabpfn_full` has `capnone` whatever the
configured cap is. The smoke run's cap of 200 gives a different name, and so does another seed.

In all other examples the stand-in model answers, with names such as `standin-rules-s0`:

```python
rx.mdl.make_model = StandInModel
print(rx.cache_name(toy_config(), "rules"), "|", rx.cache_name(toy_config(), "tabpfn_full"))
```

Output:

```text
standin-rules-s0 | standin-tabpfn_full-s0
```

**Used by:** [`_valid_cached_folds`](#u-valid-cached-folds), [`run_lomo`](#run-lomo), [`_cached_curve_rows`](#u-cached-curve-rows), [`run_curve`](#run-curve), and in the
report [`_model_result`](#u-model-result), [`_curve_report`](#u-curve-report) and [`_run_config`](#u-run-config).

**Watch out:** the name does not change when the model's code changes. After editing model code
the cache has to be deleted (`make clean`).

---

<a id="VariantData"></a>

## `VariantData`

*class* · [`run_experiments.py:167`](../../src/tracking_events/run_experiments.py#L167)

```python
@dataclass
class VariantData:
```

The data of one label variant, bundled so that it can be passed around as one argument. A plain
dataclass without methods, created by [`load_variant`](#load-variant).

| Field | Content |
| --- | --- |
| `variant` | `"synced"` or `"rawclock"` |
| [`table`](readme_tables.md#table) | The modelling table: one row per candidate (a moment where the ball may have been touched), with the 4 key columns, `label` (0 to 3) and the 33 feature columns, index 0..n-1 |
| `events` | The labelled events of the table's matches: `match_id`, `period_id`, `t` (seconds since the start of the half), `label_name` (`pass`, `shot` or `other`). Needed for the end-to-end score, where also events without any candidate count as misses |
| `files` | The two file paths the data came from |
| `tolerance_s` | How far apart, in seconds, an event and a predicted candidate may be to count as the same moment (0.5 for `synced`, 1.0 for `rawclock`) |

```python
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

Output:

```text
variant    : synced
table      : (36, 38) rows x columns
events     : (27, 4)
files      : ['dataset.parquet', 'events_labelled.parquet']
tolerance_s: 0.5

match_id  period_id  frame_idx   t  label  ball_speed_before  ball_speed_after
      M1          1          0 0.0      0               0.13              6.38
      M1          1         75 3.0      1               0.54              5.62
      M1          1        150 6.0      1               1.58             11.45
      M1          1        225 9.0      0              -1.40              1.78

match_id  period_id    t label_name
      M1          1  3.1       pass
      M1          1  6.1       pass
      M1          1 12.1       shot
      M1          1 15.1      other
```

The table shows the keys, the label and the first two of 33 features. The events are the same
moments 0.1 s later, as built by `toy_dataset`.

**Used by:** [`run_lomo`](#run-lomo), [`run_curve`](#run-curve), [`load_lomo_predictions`](#load-lomo-predictions) and all report helpers.

---

<a id="model-columns"></a>

## `model_columns`

*function* · [`run_experiments.py:175`](../../src/tracking_events/run_experiments.py#L175)

```python
def model_columns() -> list[str]:
```

Lists the columns the runner keeps from a dataset file, in order: the 4 key columns that identify
a candidate (`match_id`, `period_id`, `frame_idx`, `t`), the `label`, and the 33 features of
`features.FEATURE_NAMES`. Everything else in the file (label names, event ids, the detector's
`cand_*` diagnostics) is dropped at loading time, so it cannot reach a model by accident.

```python
cols = rx.model_columns()
print(len(cols), "columns")
print("keys    :", cols[:4])
print("label   :", cols[4])
print("features:", cols[5:8], "...")
print("          ...", cols[-2:], f"({len(cols) - 5} in total)")
```

Output:

```text
38 columns
keys    : ['match_id', 'period_id', 'frame_idx', 't']
label   : label
features: ['ball_speed_before', 'ball_speed_after', 'ball_direction_change_deg'] ...
          ... ['next_other_touch_teammate', 'next_other_touch_opponent'] (33 in total)
```

**Used by:** [`load_variant`](#load-variant).

---

<a id="u-smoke-rows"></a>

## `_smoke_rows`

*function, internal helper* · [`run_experiments.py:179`](../../src/tracking_events/run_experiments.py#L179)

```python
def _smoke_rows(table: pd.DataFrame, cfg: Config) -> pd.DataFrame:
```

Chooses the rows of the smoke subset and returns their keys. It takes the first
`cfg.smoke_matches` matches in alphabetical order and from each one `cfg.smoke_rows_per_match`
rows, drawn *stratified*: every class keeps roughly its share of the rows and at least one row, so
that the rare class `shot` cannot vanish from a tiny sample. The draw is done by
[`models.stratified_subsample`](models.md#stratified-subsample) with `cfg.seed`, so it is the same every time.

**Returns** a table with only the 4 key columns. [`load_variant`](#load-variant) uses it as a filter.

```python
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

Output:

```text
labels of M1 (12 rows)       : [0, 1, 1, 0, 2, 3, 0, 1, 0, 1, 3, 1]
positions drawn for M1       : [ 2  4  5  6  8 11]
their labels                 : [1, 2, 3, 0, 0, 1]

match_id  period_id  frame_idx    t
      M1          1        150  6.0
      M1          1        300 12.0
      M1          1        375 15.0
      M1          2        450  0.0
      M1          2        600  6.0
      M1          2        825 15.0
      M2          1        150  6.0
      M2          1        300 12.0
      M2          1        375 15.0
      M2          2        450  0.0
      M2          2        600  6.0
      M2          2        825 15.0
```

M1 has 4, 5, 1 and 2 rows of the classes 0 to 3. Half of that is 2, 2.5, 0.5 and 1; the shot
class is lifted to its minimum of one row and the pass class gets 2, which gives 6 rows.
M3 is not in the result because only the first two matches are kept.

**Used by:** [`load_variant`](#load-variant) in smoke mode.

---

<a id="load-variant"></a>

## `load_variant`

*function* · [`run_experiments.py:192`](../../src/tracking_events/run_experiments.py#L192)

```python
def load_variant(cfg: Config, variant: str) -> VariantData | None:
```

Reads the two files of one label variant from `cfg.data_dir` and returns them as a [`VariantData`](#VariantData),
or `None` if either file does not exist. This is the only place where the runner reads the
dataset.

**How it works.**

1. Look up the file names in `DATASET_FILES` (`dataset.parquet` and `events_labelled.parquet`
   for `synced`, the same with `_rawclock` for `rawclock`). If one is missing, return `None`.
2. Read the candidate table. If a column of [`model_columns()`](#model-columns) is missing, raise `ValueError`.
   Keep exactly those columns, reset the index and make `label` an integer.
3. In smoke mode, keep only the rows chosen by [`_smoke_rows`](#u-smoke-rows). The rows are always chosen on the
   `synced` table, also when `rawclock` is loaded, so both variants contain the same candidates.
4. Read the events, keep the classes `pass`, `shot`, `other` and only the matches present in the
   table, and keep the columns `match_id`, `period_id`, `t`, `label_name`.
5. Attach the tolerance of the variant from `TOLERANCES`.

```python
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

Output:

```text
columns in the file: 40
columns kept       : 38
dropped            : ['cand_accel', 'label_name']
rows per match     : {'M1': 12, 'M2': 12, 'M3': 12}
events per class   : {'pass': 18, 'other': 6, 'shot': 3}
tolerance          : 0.5 s
rawclock variant   : None (its files were not written)
```

Smoke mode, with both variants on disk. In the toy `rawclock` table every fifth label was set to
0, so the two variants differ in labels while the candidates are the same:

```python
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

Output:

```text
synced   rows per match: {'M1': 6, 'M2': 6}
rawclock rows per match: {'M1': 6, 'M2': 6}
same candidates in both: True
M1 frames  : [150, 300, 375, 450, 600, 825]
M1 synced  : [1, 2, 3, 0, 0, 1]
M1 rawclock: [1, 2, 0, 0, 0, 1]
events only from       : ['M1', 'M2'] -> 18 events
tolerances             : 0.5 s and 1.0 s
```

The six frames are those picked by [`_smoke_rows`](#u-smoke-rows) on the `synced` labels. One of them, frame 375,
is among the rows that were relabelled in the `rawclock` toy table: its 3 (`other`) became 0.

A file without one of the needed columns is rejected:

```python
cfg = toy_config()
raw_file.drop(columns="goal_dist").to_parquet(cfg.data_dir / "dataset.parquet", index=False)
try:
    rx.load_variant(cfg, "synced")
except ValueError as e:
    print("ValueError:", str(e).split("/")[-1])
```

Output:

```text
ValueError: dataset.parquet lacks columns ['goal_dist']
```

**Used by:** [`report`](#report), [`_need`](#u-need) (which every fitting stage calls first), [`load_lomo_predictions`](#load-lomo-predictions)
and [`visualize.load_clip_inputs`](visualize.md#load-clip-inputs).

---

<a id="u-frame-digest"></a>

## `_frame_digest`

*function, internal helper* · [`run_experiments.py:231`](../../src/tracking_events/run_experiments.py#L231)

```python
def _frame_digest(X: pd.DataFrame) -> str:
```

Computes a short identifier of the content of a table: 40 hexadecimal characters (SHA-1) that
depend on every value and on the order of the rows and columns, and on nothing else. The index
labels and the column names do not matter.

It exists because of how the harness calls a model. During LOMO the harness hands the model only
feature tables (`X_train`, `y_train`, `X_test`), without saying which match is being held out. The
runner wants to log that match and write a file about it. So [`run_lomo`](#run-lomo) computes the digest of
each match's feature rows beforehand, and the wrapper around the model computes the digest of the
`X_test` it receives and looks the match up.

```python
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

Output:

```text
M1                      : 3c9cf7b97ef1a41b1796d656a8b7229276c94bc7
M2                      : d92dcf4a1ef3baba938abcbf970d25de9c6ba234
M1, other index labels  : True
M1, one value + 1e-9    : False
M1, rows reversed       : False
```

**How it works.** `pd.util.hash_pandas_object` gives one 64-bit number per row; SHA-1 over those
numbers in row order gives the digest.

**Used by:** [`run_lomo`](#run-lomo) (builds the table digest → match id) and [`GuardedFitPredict.__call__`](#GuardedFitPredict--u--call)
(looks up the digest of the test rows).

---

<a id="GuardedFitPredict"></a>

## `GuardedFitPredict`

*class* · [`run_experiments.py:236`](../../src/tracking_events/run_experiments.py#L236)

```python
class GuardedFitPredict:
```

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

The example passes one to the harness's [`lomo_predict`](evaluate.md#lomo-predict) for the toy table. Three matches mean
three folds, so the harness calls it three times.

```python
print_log()
cfg = toy_config()
table = rx.load_variant(cfg, "synced").table

guard = rx.GuardedFitPredict(cfg, "xgboost", "demo", pending=3)
preds = evaluate.lomo_predict(table, FEATURE_NAMES, guard)

print()
print("fits done:", guard.n_fits, "| timings kept:", len(guard.seconds))
print(preds[["match_id", "label", "proba_no_event", "proba_pass", "pred_name"]].head(4))
```

Output:

```text
[demo] xgboost fit 1/3: n_train=24 n_test=12 0.0s
[demo] xgboost fit 2/3: n_train=24 n_test=12 0.0s
[demo] xgboost fit 3/3: n_train=24 n_test=12 0.0s

fits done: 3 | timings kept: 3
  match_id  label  proba_no_event  proba_pass pred_name
0       M1      0            0.05        0.85      pass
1       M1      1            0.05        0.85      pass
2       M1      1            0.05        0.85      pass
3       M1      0            0.85        0.05  no_event
```

The three lines at the top are the log. Each fold trains on 24 rows (two matches) and predicts 12.

**Used by:** [`run_lomo`](#run-lomo) (one per model, with fold lookup and info directory) and [`run_curve`](#run-curve) (one
per model, without them); `tests/test_run_experiments.py`.

---

<a id="GuardedFitPredict--u--init"></a>

## `GuardedFitPredict.__init__`

*method* · [`run_experiments.py:247`](../../src/tracking_events/run_experiments.py#L247)

```python
def __init__(
    self,
    cfg: Config,
    name: str,
    stage: str,
    pending: int,
    fold_lookup: dict[str, str] | None = None,
    info_dir: Path | None = None,
    fingerprint: str = "",
) -> None:
```

Stores what the wrapper needs and sets its counters to zero. Nothing is computed.

| Argument | Meaning |
| --- | --- |
| `cfg` | The run configuration; `cfg.seed` and `cfg.tabpfn_cap` are passed to [`make_model`](models.md#make-model) |
| `name` | Model name: `rules`, `xgboost`, `tabpfn` or `tabpfn_full` |
| `stage` | Stage name, used only as the `[stage]` prefix of the log lines |
| `pending` | How many fits the caller expects in this stage (cached work already subtracted). Used for the `fit 2/7` counter and the time estimate |
| `fold_lookup` | Optional dict from [`_frame_digest`](#u-frame-digest) of a match's feature rows to the match id. With it, the held-out match of a LOMO fold can be recognised |
| `info_dir` | Optional directory for the per-fold `.info.json` files |
| `fingerprint` | The content fingerprint of the table, copied into each info file so that the report can tell whether the file belongs to the current data |

Two attributes are filled during the calls: `n_fits` (number of fits so far) and `seconds` (wall
time of each fit plus prediction).

```python
guard = rx.GuardedFitPredict(rx.Config(), "tabpfn", "lomo", pending=7)
for attr in ("name", "stage", "pending", "fold_lookup", "info_dir", "fingerprint", "n_fits", "seconds"):
    print(f"{attr:12} {getattr(guard, attr)!r}")
```

Output:

```text
name         'tabpfn'
stage        'lomo'
pending      7
fold_lookup  None
info_dir     None
fingerprint  ''
n_fits       0
seconds      []
```

**Used by:** [`run_lomo`](#run-lomo) and [`run_curve`](#run-curve).

---

<a id="GuardedFitPredict--u--call"></a>

## `GuardedFitPredict.__call__`

*method* · [`run_experiments.py:267`](../../src/tracking_events/run_experiments.py#L267)

```python
def __call__(
    self, X_train: pd.DataFrame, y_train: np.ndarray, X_test: pd.DataFrame
) -> np.ndarray:
```

One guarded fit: checks the inputs, fits a fresh model on `X_train` / `y_train`, predicts
`X_test`, logs the fit and returns the probabilities. This is the function the harness calls once
per LOMO fold and once per learning-curve point.

**Returns** an array of shape (rows of `X_test`, 4): the probability of `no_event`, `pass`, `shot`,
`other` for each test row.

**How it works.**

1. For `X_train` and `X_test`: assert that the columns are exactly `FEATURE_NAMES`, in that order.
   A second assert rejects any `cand_*`, key or label column by name. After the first check it
   could only fire if such a name were added to `FEATURE_NAMES` itself.
2. Build a new model with [`models.make_model(name, cfg.seed, tabpfn_max_context=cfg.tabpfn_cap)`](models.md#make-model).
3. Time `model.fit(X_train, y_train)` plus `model.predict_proba(X_test)`.
4. Increase `n_fits`, append the time to `seconds`.
5. If a `fold_lookup` was given, look up the digest of `X_test` to get the held-out match.
6. Log one line. For model names starting with `tabpfn` the line ends with an estimate:
   mean seconds per fit so far × fits left.
7. If the fold is known and `info_dir` is set, write `<cache_name>__<fold>.info.json` there
   (to a `.tmp` file first, then renamed, so a crash cannot leave half a file).

The example plays one LOMO fold by hand: M1 is held out, M2 and M3 are the training data.

```python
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

Output:

```text
[lomo] tabpfn fit 1/3 fold M1: n_train=24 n_test=12 0.0s; ETA for 2 remaining tabpfn fits in this
        stage: 0.0 min
returned shape: (12, 4)
true labels   : [0, 1, 1, 0, 2, 3, 0, 1, 0, 1, 3, 1]
predicted     : [1, 0, 1, 0, 2, 3, 0, 2, 0, 1, 2, 1]
[[0.05 0.85 0.05 0.05]
 [0.85 0.05 0.05 0.05]
 [0.05 0.85 0.05 0.05]]
```

The first two output lines are the log line: fit 1 of 3, fold M1 recognised from the test rows,
and a time estimate for the 2 fits left (0.0 min because the stand-in is instant). The stand-in
gets 8 of the 12 candidates right. The info file that
was written (the wall time is left out here because it differs from run to run):

```python
print("files:", [p.name for p in info_dir.iterdir()])
record = json.loads((info_dir / "standin-tabpfn-s0__M1.info.json").read_text())
record.pop("fit_seconds")
print(json.dumps(record, indent=1))
```

Output:

```text
files: ['standin-tabpfn-s0__M1.info.json']
{
 "model": "tabpfn",
 "cache_name": "standin-tabpfn-s0",
 "fold": "M1",
 "fingerprint": "demo-fingerprint",
 "n_train": 24,
 "n_test": 12,
 "info": {
  "n_train": 24,
  "mean_speed_per_class": {
   "0": 0.5479,
   "1": 7.7007,
   "2": 19.5256,
   "3": 31.9483
  }
 }
}
```

`info` is whatever the model stored in its `info` attribute during `fit`. For the stand-in that is
the mean ball speed per class. The guard refuses inputs with the wrong columns before any fit:

```python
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

Output:

```text
input                      as X_train      as X_test
detector diagnostic added  AssertionError  AssertionError
key column added           AssertionError  AssertionError
label added                AssertionError  AssertionError
one feature missing        AssertionError  AssertionError
features in another order  AssertionError  AssertionError
message: model input is not FEATURE_NAMES: ['match_id', 'ball_speed_before', 'ball_s ...
fits done: 1
```

The count of fits is still 1: the checks run before a model is built.

In the real run the info files end up under `chosen_per_fold` in `results/run_config.json`. For
the fold that holds out match `J03WPY`:

```python
chosen = json.loads(Path("results/run_config.json").read_text())["chosen_per_fold"]["synced"]
for name in ("rules", "xgboost", "tabpfn", "tabpfn_full"):
    for key, value in chosen[name]["J03WPY"].items():
        print(textwrap.fill(f"{name:12} {key:15} {value}", 100, subsequent_indent=" " * 29))
```

Output:

```text
rules        thresholds      {'shot_max_goal_dist': 30.0, 'shot_max_heading_deg': 15.0,
                             'shot_min_speed_to_goal': 10.0, 'other_max_opponent_time': 0.25,
                             'pass_min_speed': 5.0}
rules        train_macro_f1  0.5979
xgboost      config          {'max_depth': 6, 'learning_rate': 0.1, 'n_estimators': 300}
xgboost      config_index    1
xgboost      cv              stratified
xgboost      cv_scores       [0.6387, 0.6507, 0.6426, 0.6437]
tabpfn       n_train_rows    13921
tabpfn       n_context_rows  3000
tabpfn       classes         [0, 1, 2, 3]
tabpfn_full  n_train_rows    13921
tabpfn_full  n_context_rows  13921
tabpfn_full  classes         [0, 1, 2, 3]
```

The rules chose their five thresholds on the training matches. XGBoost picked configuration 1 of
its 4 (the one with the highest cross-validation score, 0.6507). TabPFN received 13,921 training
rows and used 3,000 of them as context; `tabpfn_full` used all.

**Used by:** called by [`evaluate.lomo_predict`](evaluate.md#lomo-predict), [`evaluate.learning_curve_by_rows`](evaluate.md#learning-curve-by-rows) and
[`evaluate.learning_curve_by_matches`](evaluate.md#learning-curve-by-matches), which receive the object from [`run_lomo`](#run-lomo) and [`run_curve`](#run-curve).

**Watch out:** the guards are `assert` statements, which Python removes with `python -O`. The
info file is written before the harness saves the fold's predictions, so after a crash an info
file can exist for a fold that has no predictions; the report reads info files only for finished
folds.

---

<a id="u-lomo-cache-dir"></a>

## `_lomo_cache_dir`

*function, internal helper* · [`run_experiments.py:318`](../../src/tracking_events/run_experiments.py#L318)

```python
def _lomo_cache_dir(cfg: Config, variant: str) -> Path:
```

Returns the directory that holds the cached LOMO folds of one label variant:
`<cache_dir>/lomo_<variant>`. Each variant has its own directory because the same model gives
different predictions on different labels.

```python
cfg = rx.Config()
print(rx._lomo_cache_dir(cfg, "synced"))
print(rx._lomo_cache_dir(cfg, "rawclock"))
```

Output:

```text
results/cache/lomo_synced
results/cache/lomo_rawclock
```

**Used by:** [`_valid_cached_folds`](#u-valid-cached-folds), [`run_lomo`](#run-lomo) and [`_model_result`](#u-model-result).

---

<a id="u-lomo-fingerprint"></a>

## `_lomo_fingerprint`

*function, internal helper* · [`run_experiments.py:322`](../../src/tracking_events/run_experiments.py#L322)

```python
def _lomo_fingerprint(table: pd.DataFrame) -> str:
```

Computes the *fingerprint* of a LOMO table: a string that changes whenever a key, a label or a
feature value of any row changes, or rows are added, removed or reordered. The harness
([`evaluate.lomo_predict`](evaluate.md#lomo-predict)) stores this string in every cached fold file and reuses a file only if
its fingerprint equals that of the current table. `_lomo_fingerprint` computes the same string
with the same column list, so the runner can tell which cached folds are still valid without fitting
anything.

The string has three parts separated by colons: the number of rows, the names of the 38 columns
(keys, label, features), and a 16-digit hexadecimal hash of all their values.

```python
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

Output:

```text
rows   : 36
columns: match_id,period_id,frame_idx,t,label,bal... (38 names)
hash   : 67a3da1d43ab8a82
one label changed  : 44475035592ded72
row order reversed : b83d0d6a97e6dba8
```

**Used by:** [`_valid_cached_folds`](#u-valid-cached-folds), [`run_lomo`](#run-lomo) (passes it to [`GuardedFitPredict`](#GuardedFitPredict) for the info
files) and [`_model_result`](#u-model-result) (checks the info files against it).

---

<a id="u-valid-cached-folds"></a>

## `_valid_cached_folds`

*function, internal helper* · [`run_experiments.py:328`](../../src/tracking_events/run_experiments.py#L328)

```python
def _valid_cached_folds(
    cfg: Config, data: VariantData, name: str
) -> dict[str, pd.DataFrame]:
```

Finds the LOMO folds of one model that are already in the cache and still belong to the current
data. A *fold* is the set of predictions for one held-out match. The answer tells [`run_lomo`](#run-lomo) how
much work is left and tells the report which folds it may use. Nothing is fitted.

**Returns** a dict from match id to the cached predictions of that fold (a DataFrame, still with
its [`_fingerprint`](evaluate.md#u-fingerprint) column), in the order of the matches in the table. A model with no usable fold
gives an empty dict.

**How it works.** For each match of the table:

1. The file would be `<cache_dir>/lomo_<variant>/<cache_name>__<match_id>.parquet`. If it does
   not exist or cannot be read, skip the match.
2. Ask the harness's own test, [`evaluate._cached_fold_ok`](evaluate.md#u-cached-fold-ok): the file must have as many rows as the
   match has candidates, the same keys and labels row by row, and the fingerprint of the current
   table (see [`_lomo_fingerprint`](#u-lomo-fingerprint)).

```python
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

Output:

```text
before any run     : []
after run_lomo     : {'M1': (12, 14), 'M2': (12, 14), 'M3': (12, 14)}
another model      : []
M2 file deleted    : ['M1', 'M3']
one M1 label edited: []
```

After the label edit no fold is valid, M3 included: its model was trained on M1, so its
predictions were made from other training data than the current table would give.

**Used by:** [`run_lomo`](#run-lomo) (to count the folds left), [`load_lomo_predictions`](#load-lomo-predictions) and [`_model_result`](#u-model-result).

---

<a id="load-lomo-predictions"></a>

## `load_lomo_predictions`

*function* · [`run_experiments.py:350`](../../src/tracking_events/run_experiments.py#L350)

```python
def load_lomo_predictions(
    model: str,
    variant: str = "synced",
    *,
    cfg: Config | None = None,
    data: VariantData | None = None,
) -> pd.DataFrame:
```

The public way to read a model's out-of-sample predictions from the cache. It returns one table
with a row for every candidate of every finished fold, in the row order of the dataset table. Each
row was predicted by a model that never saw that row's match. Only folds that pass the validity
check of [`_valid_cached_folds`](#u-valid-cached-folds) are included, so stale files are ignored.

**Inputs**

- `model`: `rules`, `xgboost`, `tabpfn` or `tabpfn_full`.
- `variant`: label variant, default `synced`.
- `cfg`: where to look. Default [`Config()`](#Config), the paths and cache names of the full run.
- `data`: an already loaded [`VariantData`](#VariantData), to avoid reading the files again.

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

```python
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

Output:

```text
shape  : (36, 13)
columns: ['match_id', 'period_id', 'frame_idx', 't', 'label', 'fold']
         ['proba_no_event', 'proba_pass', 'proba_shot', 'proba_other']
         ['pred', 'pred_name', 'fit_seconds']
   match_id  period_id     t  label fold  proba_pass  proba_shot  pred pred_name
0        M1          1   0.0      0   M1        0.85        0.05     1      pass
1        M1          1   3.0      1   M1        0.85        0.05     1      pass
4        M1          1  12.0      2   M1        0.05        0.85     2      shot
5        M1          1  15.0      3   M1        0.05        0.05     3     other
12       M2          1   0.0      0   M2        0.05        0.05     0  no_event
24       M3          1   0.0      0   M3        0.05        0.05     0  no_event
```

Rows 0 to 11 are M1, 12 to 23 M2, 24 to 35 M3, as in the dataset table. With a fold missing, the
result has only the rows of the other folds:

```python
(cfg.cache_dir / "lomo_synced" / "standin-rules-s0__M2.parquet").unlink()
partial = rx.load_lomo_predictions("rules", "synced", cfg=cfg, data=data)
print("M2 fold deleted :", len(partial), "rows, folds", list(partial["fold"].unique()))

nothing = rx.load_lomo_predictions("xgboost", "synced", cfg=cfg, data=data)
print("model never run :", nothing.shape)
print("files missing   :", rx.load_lomo_predictions("rules", "rawclock", cfg=cfg).shape)
```

Output:

```text
M2 fold deleted : 24 rows, folds ['M1', 'M3']
model never run : (0, 0)
files missing   : (0, 0)
```

**Used by:** [`_model_result`](#u-model-result) (the report) and [`visualize.load_clip_inputs`](visualize.md#load-clip-inputs) (the animated clip of
detected events); `tests/test_run_experiments.py`.

**Watch out:** without `cfg` it reads `data/` and `results/cache/` relative to the working
directory and builds the real model object to get its cache name.

---

<a id="run-lomo"></a>

## `run_lomo`

*function* · [`run_experiments.py:382`](../../src/tracking_events/run_experiments.py#L382)

```python
def run_lomo(cfg: Config, data: VariantData, names: Sequence[str], stage: str) -> None:
```

Produces the leave-one-match-out predictions of the given models for one label variant and
leaves them in the cache. For every model and every match, a model is trained on all other
matches and predicts the held-out one. Folds that are already cached and valid are not fitted
again, so calling it twice costs nothing the second time. It returns nothing: the predictions are
read back later with [`load_lomo_predictions`](#load-lomo-predictions).

**Inputs**

- `data`: the [`VariantData`](#VariantData) to run on.
- `names`: model names. They are processed from cheap to expensive (`COST_RANK`: rules,
  xgboost, tabpfn, tabpfn_full), whatever order they are given in.
- `stage`: only the prefix of the log lines (`lomo`, `rawclock` or `tabpfn_full`).

**How it works.**

1. Create `<cache_dir>/lomo_<variant>/`.
2. Build the lookup from the digest of each match's feature rows to its match id
   (see [`_frame_digest`](#u-frame-digest)) and the table's fingerprint.
3. For each model: count its valid cached folds with [`_valid_cached_folds`](#u-valid-cached-folds), log how many are left,
   and create a [`GuardedFitPredict`](#GuardedFitPredict) that knows the lookup and the cache directory.
4. Call [`evaluate.lomo_predict`](evaluate.md#lomo-predict) with the table, the 33 feature names, the guard, the cache
   directory and the model's cache name. The harness loops over the matches, reuses valid cached
   folds, fits the others through the guard and writes each new fold to
   `<cache_name>__<match_id>.parquet`. The guard writes the `.info.json` next to it.

```python
print_log()
cfg = toy_config()
data = rx.load_variant(cfg, "synced")

rx.run_lomo(cfg, data, ["tabpfn", "rules"], "lomo")
print()
for p in sorted((cfg.cache_dir / "lomo_synced").iterdir()):
    print("  ", p.name)
```

Output:

```text
[lomo] LOMO synced/rules (standin-rules-s0): 0 of 3 folds cached, 3 to fit
[lomo] rules fit 1/3 fold M1: n_train=24 n_test=12 0.0s
[lomo] rules fit 2/3 fold M2: n_train=24 n_test=12 0.0s
[lomo] rules fit 3/3 fold M3: n_train=24 n_test=12 0.0s
[lomo] LOMO synced/tabpfn (standin-tabpfn-s0): 0 of 3 folds cached, 3 to fit
[lomo] tabpfn fit 1/3 fold M1: n_train=24 n_test=12 0.0s; ETA for 2 remaining tabpfn fits in this
        stage: 0.0 min
[lomo] tabpfn fit 2/3 fold M2: n_train=24 n_test=12 0.0s; ETA for 1 remaining tabpfn fits in this
        stage: 0.0 min
[lomo] tabpfn fit 3/3 fold M3: n_train=24 n_test=12 0.0s; ETA for 0 remaining tabpfn fits in this
        stage: 0.0 min

   standin-rules-s0__M1.info.json
   standin-rules-s0__M1.parquet
   standin-rules-s0__M2.info.json
   standin-rules-s0__M2.parquet
   standin-rules-s0__M3.info.json
   standin-rules-s0__M3.parquet
   standin-tabpfn-s0__M1.info.json
   standin-tabpfn-s0__M1.parquet
   standin-tabpfn-s0__M2.info.json
   standin-tabpfn-s0__M2.parquet
   standin-tabpfn-s0__M3.info.json
   standin-tabpfn-s0__M3.parquet
```

`rules` ran first although `tabpfn` was named first. A second call finds everything cached. After
one file is deleted, only that fold is fitted again:

```python
rx.run_lomo(cfg, data, ["tabpfn", "rules"], "lomo")
print()
(cfg.cache_dir / "lomo_synced" / "standin-tabpfn-s0__M2.parquet").unlink()
rx.run_lomo(cfg, data, ["tabpfn"], "lomo")
```

Output:

```text
[lomo] LOMO synced/rules (standin-rules-s0): 3 of 3 folds cached, 0 to fit
[lomo] LOMO synced/tabpfn (standin-tabpfn-s0): 3 of 3 folds cached, 0 to fit

[lomo] LOMO synced/tabpfn (standin-tabpfn-s0): 2 of 3 folds cached, 1 to fit
[lomo] tabpfn fit 1/1 fold M2: n_train=24 n_test=12 0.0s; ETA for 0 remaining tabpfn fits in this
        stage: 0.0 min
```

The real run has 7 matches, so 7 folds per model. Its cost per fold, from the committed
`results/lomo_metrics.json`:

```python
real = json.loads(Path("results/lomo_metrics.json").read_text())["variants"]["synced"]["models"]
for name, block in real.items():
    secs = [fold["fit_seconds"] for fold in block["per_fold"].values()]
    print(f"{name:12} {block['n_folds_done']} folds, {min(secs):6.1f} to {max(secs):6.1f} s per fold,"
          f" {block['fit_seconds_total'] / 60:5.1f} min in total")
```

Output:

```text
rules        7 folds,    0.1 to    0.1 s per fold,   0.0 min in total
xgboost      7 folds,   24.5 to   28.8 s per fold,   3.1 min in total
tabpfn       7 folds,  159.5 to  210.4 s per fold,  21.4 min in total
tabpfn_full  7 folds,  359.7 to  398.3 s per fold,  43.5 min in total
```

**Used by:** [`run_stage`](#run-stage), for the stages `lomo` (three core models, variant `cfg.variant`),
`rawclock` (three core models, variant `rawclock`) and `tabpfn_full` (only `tabpfn_full`).

---

<a id="u-curve-path"></a>

## `_curve_path`

*function, internal helper* · [`run_experiments.py:411`](../../src/tracking_events/run_experiments.py#L411)

```python
def _curve_path(cfg: Config, curve: str, variant: str) -> Path:
```

Returns the cache file of one learning curve: `<cache_dir>/curve_<curve>_<variant>.jsonl`, where
`curve` is `rows` or `matches`. The file is in JSON-lines format: one finished learning-curve
point per line, for all models together.

```python
cfg = rx.Config()
print(rx._curve_path(cfg, "rows", "synced"))
print(rx._curve_path(cfg, "matches", "synced"))
```

Output:

```text
results/cache/curve_rows_synced.jsonl
results/cache/curve_matches_synced.jsonl
```

**Used by:** [`_cached_curve_rows`](#u-cached-curve-rows) and [`run_curve`](#run-curve).

---

<a id="u-curve-fingerprint"></a>

## `_curve_fingerprint`

*function, internal helper* · [`run_experiments.py:415`](../../src/tracking_events/run_experiments.py#L415)

```python
def _curve_fingerprint(table: pd.DataFrame, path: Path) -> str:
```

Computes the fingerprint that the harness stores with every learning-curve point: the same kind
of string as [`_lomo_fingerprint`](#u-lomo-fingerprint) (row count, column names, hash of keys, labels and features),
but computed on the table sorted by its keys. The learning-curve functions sort the table first
so that their random draws do not depend on the incoming row order, and the runner has to
reproduce that to recognise its own cached points.

The `path` argument only switches the fingerprint on: the harness returns an empty string when
no cache file is used. The runner always passes a path.

```python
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

Output:

```text
curve fingerprint          : 67a3da1d43ab8a82
curve fingerprint, shuffled: 67a3da1d43ab8a82
LOMO fingerprint           : 67a3da1d43ab8a82
LOMO fingerprint, shuffled : cf5324029d91d717
```

Shuffling the rows leaves the curve fingerprint unchanged and changes the LOMO fingerprint. For
the toy table, which is already sorted by its keys, the two are equal.

**Used by:** [`_cached_curve_rows`](#u-cached-curve-rows).

---

<a id="u-curve-sizes"></a>

## `_curve_sizes`

*function, internal helper* · [`run_experiments.py:420`](../../src/tracking_events/run_experiments.py#L420)

```python
def _curve_sizes(cfg: Config, curve: str) -> list[int | None]:
```

Returns the training-set sizes of a learning curve from the configuration: `cfg.row_sizes` for
the curve `rows` (numbers of training rows, `None` meaning all rows of the training matches) and
`cfg.match_sizes` for the curve `matches` (numbers of training matches).

```python
cfg = rx.Config()
print("rows   :", rx._curve_sizes(cfg, "rows"))
print("matches:", rx._curve_sizes(cfg, "matches"))
print("smoke  :", rx._curve_sizes(rx.smoke_config(cfg), "rows"), rx._curve_sizes(rx.smoke_config(cfg), "matches"))
```

Output:

```text
rows   : [100, 300, 1000, 3000, None]
matches: [1, 2, 3, 4, 5, 6]
smoke  : [50, 150] [1, 2]
```

**Used by:** [`run_curve`](#run-curve), and in the report [`_curve_report`](#u-curve-report) and [`_planned_curve_rows`](#u-planned-curve-rows).

---

<a id="u-cached-curve-rows"></a>

## `_cached_curve_rows`

*function, internal helper* · [`run_experiments.py:424`](../../src/tracking_events/run_experiments.py#L424)

```python
def _cached_curve_rows(
    cfg: Config, data: VariantData, curve: str, name: str
) -> list[dict[str, Any]]:
```

Returns the learning-curve points of one model that are in the cache and belong to the current
table and seed. A *point* is one fit: a model trained on a given amount of data in a given
repeat, scored on that repeat's held-out match. Nothing is fitted.

**Returns** a list of dicts, one per point, sorted by repeat and then by size (the "all rows"
size last). Each dict has the harness's columns, among them `model` (the cache name), `curve`,
`seed`, `repeat`, `n_train_matches`, `n_train_rows`, `n_train_rows_requested`, `test_match`,
`macro_f1` (the mean of the four per-class F1 scores), `fit_seconds` and `fingerprint`.
The list is empty if the cache file does not exist.

**How it works.** It reads the file with [`_read_curve_cache`](#u-read-curve-cache) and keeps the rows whose `model`
equals the model's cache name, whose `curve` and `seed` match, and whose `fingerprint` equals
[`_curve_fingerprint`](#u-curve-fingerprint) of the current table.

```python
cfg = toy_config()
data = rx.load_variant(cfg, "synced")
rx.run_curve(cfg, data, "rows", ["rules", "tabpfn"], "curve_rows")

rows = rx._cached_curve_rows(cfg, data, "rows", "rules")
cols = ["model", "curve", "repeat", "n_train_rows_requested", "n_train_rows", "test_match", "macro_f1"]
print(pd.DataFrame(rows)[cols].round(3).to_string(index=False))
```

Output:

```text
           model curve  repeat  n_train_rows_requested  n_train_rows test_match  macro_f1
standin-rules-s0  rows       0                     8.0             8         M3     0.700
standin-rules-s0  rows       0                    16.0            16         M3     0.644
standin-rules-s0  rows       0                     NaN            24         M3     0.944
standin-rules-s0  rows       1                     8.0             8         M2     0.500
standin-rules-s0  rows       1                    16.0            16         M2     0.942
standin-rules-s0  rows       1                     NaN            24         M2     0.942
```

Two repeats times three sizes give six points. `n_train_rows_requested` is `NaN` for the size
"all rows", which here means the 24 rows of the two training matches.

```python
print("tabpfn points           :", len(rx._cached_curve_rows(cfg, data, "rows", "tabpfn")))
print("xgboost (never run)     :", rx._cached_curve_rows(cfg, data, "rows", "xgboost"))
print("matches curve (no file) :", rx._cached_curve_rows(cfg, data, "matches", "rules"))
print("asked with repeats=1    :", len(rx._cached_curve_rows(replace(cfg, repeats=1), data, "rows", "rules")))

smaller = replace(data, table=data.table.iloc[:-1])
print("table with one row less :", rx._cached_curve_rows(cfg, smaller, "rows", "rules"))
```

Output:

```text
tabpfn points           : 6
xgboost (never run)     : []
matches curve (no file) : []
asked with repeats=1    : 6
table with one row less : []
```

**Used by:** [`run_curve`](#run-curve) (to count what is left) and [`_curve_report`](#u-curve-report).

**Watch out:** the result is not limited to `cfg.repeats` or to the configured sizes. A cache
filled with 10 repeats returns all 10 when asked with `repeats=3`. The report filters afterwards
with [`_planned_curve_rows`](#u-planned-curve-rows).

---

<a id="u-read-curve-cache"></a>

## `_read_curve_cache`

*function, internal helper* · [`run_experiments.py:441`](../../src/tracking_events/run_experiments.py#L441)

```python
def _read_curve_cache(path: Path) -> dict[tuple[Any, ...], dict[str, Any]]:
```

Reads a learning-curve cache file (JSON lines) into a dict, without changing the file. The key
of each row is the one the harness uses: (model cache name, curve, seed, repeat, size,
fingerprint). If two lines have the same key, the later line wins. Empty lines and lines that are
not valid JSON are skipped; such a line appears when a process is killed while writing, or when
the file is read while another process appends to it.

The harness has its own reader ([`evaluate._CurveCache`](evaluate.md#u-CurveCache)), but that one rewrites a file that has a
broken line. The report must be able to run while an experiment is still writing, so the runner
reads with this function instead.

```python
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

Output:

```text
('m', 'rows', 0, 0, 100, None) -> macro_f1 0.55
('m', 'rows', 0, 0, None, None) -> macro_f1 0.6
file untouched: True
```

Five lines give two entries. The first and the fourth line have the same key, and the fourth
(0.55) replaced the first. The last line was cut off and is ignored. The last element of each
key is `None` because these hand-written rows carry no fingerprint.

**Used by:** [`_cached_curve_rows`](#u-cached-curve-rows).

---

<a id="u-size-of"></a>

## `_size_of`

*function, internal helper* · [`run_experiments.py:459`](../../src/tracking_events/run_experiments.py#L459)

```python
def _size_of(row: dict[str, Any], curve: str) -> int | None:
```

Returns the size of a learning-curve point, as one value that works for both curves: the number
of training matches for the curve `matches`, the requested number of training rows for the curve
`rows`. "All rows" is stored in different ways (`None` in JSON, `NaN` or `pd.NA` in a DataFrame);
all of them come back as `None`, everything else as an `int`.

```python
row = {"n_train_matches": 6, "n_train_rows_requested": 300.0, "n_train_rows": 300}
print("rows curve   :", rx._size_of(row, "rows"))
print("matches curve:", rx._size_of(row, "matches"))

for missing in (None, float("nan"), pd.NA):
    all_rows = {"n_train_matches": 6, "n_train_rows_requested": missing, "n_train_rows": 13921}
    print(f"requested = {missing!s:5} ->", rx._size_of(all_rows, "rows"))
```

Output:

```text
rows curve   : 300
matches curve: 6
requested = None  -> None
requested = nan   -> None
requested = <NA>  -> None
```

**Used by:** [`_size_sort`](#u-size-sort), [`run_curve`](#run-curve), [`_curve_report`](#u-curve-report) and [`_planned_curve_rows`](#u-planned-curve-rows).

**Watch out:** for the `rows` curve this is the requested size. The number of rows really used is
in `n_train_rows` and is smaller when fewer rows were available.

---

<a id="u-size-sort"></a>

## `_size_sort`

*function, internal helper* · [`run_experiments.py:464`](../../src/tracking_events/run_experiments.py#L464)

```python
def _size_sort(row: dict[str, Any], curve: str) -> float:
```

Sort key for learning-curve points by size: the size as a float, with "all rows" (`None`) mapped
to infinity so that it sorts after every number.

```python
points = [{"n_train_rows_requested": s, "n_train_matches": 6} for s in (3000, None, 100, 1000)]
print("sort keys:", [rx._size_sort(p, "rows") for p in points])
ordered = sorted(points, key=lambda p: rx._size_sort(p, "rows"))
print("sorted   :", [p["n_train_rows_requested"] for p in ordered])
```

Output:

```text
sort keys: [3000.0, inf, 100.0, 1000.0]
sorted   : [100, 1000, 3000, None]
```

**Used by:** [`_cached_curve_rows`](#u-cached-curve-rows).

---

<a id="run-curve"></a>

## `run_curve`

*function* · [`run_experiments.py:469`](../../src/tracking_events/run_experiments.py#L469)

```python
def run_curve(cfg: Config, data: VariantData, curve: str, names: Sequence[str], stage: str) -> None:
```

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

1. Take the cache file from [`_curve_path`](#u-curve-path) and the sizes from [`_curve_sizes`](#u-curve-sizes). Order the models by
   `COST_RANK`.
2. For each model, count the planned points (`cfg.repeats` × number of sizes) that are missing
   from [`_cached_curve_rows`](#u-cached-curve-rows), log the count and create one [`GuardedFitPredict`](#GuardedFitPredict) with it.
3. Pick the harness function: [`evaluate.learning_curve_by_rows`](evaluate.md#learning-curve-by-rows) or [`learning_curve_by_matches`](evaluate.md#learning-curve-by-matches).
4. For `repeat` = 0, 1, ...: call the harness function for each model with `n_repeats=repeat + 1`.
   The harness then goes through repeats 0 to `repeat`, finds all earlier ones in the cache and
   fits only the new one. Each new point is appended to the cache file at once.

```python
print_log()
cfg = toy_config()                      # repeats=2, match_sizes=(1, 2)
data = rx.load_variant(cfg, "synced")

rx.run_curve(cfg, data, "matches", ["tabpfn", "rules"], "curve_matches")
```

Output:

```text
[curve_matches] curve matches/synced/rules: 0 points cached, 4 to fit
[curve_matches] curve matches/synced/tabpfn: 0 points cached, 4 to fit
[curve_matches] rules fit 1/4: n_train=12 n_test=12 0.0s
[curve_matches] rules fit 2/4: n_train=24 n_test=12 0.0s
[curve_matches] tabpfn fit 1/4: n_train=12 n_test=12 0.0s; ETA for 3 remaining tabpfn fits in this
        stage: 0.0 min
[curve_matches] tabpfn fit 2/4: n_train=24 n_test=12 0.0s; ETA for 2 remaining tabpfn fits in this
        stage: 0.0 min
[curve_matches] curve matches: repeat 0 complete for rules, tabpfn
[curve_matches] rules fit 3/4: n_train=12 n_test=12 0.0s
[curve_matches] rules fit 4/4: n_train=24 n_test=12 0.0s
[curve_matches] tabpfn fit 3/4: n_train=12 n_test=12 0.0s; ETA for 1 remaining tabpfn fits in this
        stage: 0.0 min
[curve_matches] tabpfn fit 4/4: n_train=24 n_test=12 0.0s; ETA for 0 remaining tabpfn fits in this
        stage: 0.0 min
[curve_matches] curve matches: repeat 1 complete for rules, tabpfn
```

Each model has 2 repeats × 2 sizes = 4 fits. Within a repeat `rules` goes first, with 12 training
rows (one match) and then 24 (two matches). Asking for a third repeat fits only that repeat;
repeats 0 and 1 are reported complete without a single fit:

```python
rx.run_curve(replace(cfg, repeats=3), data, "matches", ["tabpfn", "rules"], "curve_matches")

lines = rx._curve_path(cfg, "matches", "synced").read_text().splitlines()
print()
print("lines in", rx._curve_path(cfg, "matches", "synced").name, ":", len(lines))
```

Output:

```text
[curve_matches] curve matches/synced/rules: 4 points cached, 2 to fit
[curve_matches] curve matches/synced/tabpfn: 4 points cached, 2 to fit
[curve_matches] curve matches: repeat 0 complete for rules, tabpfn
[curve_matches] curve matches: repeat 1 complete for rules, tabpfn
[curve_matches] rules fit 1/2: n_train=12 n_test=12 0.0s
[curve_matches] rules fit 2/2: n_train=24 n_test=12 0.0s
[curve_matches] tabpfn fit 1/2: n_train=12 n_test=12 0.0s; ETA for 1 remaining tabpfn fits in this
        stage: 0.0 min
[curve_matches] tabpfn fit 2/2: n_train=24 n_test=12 0.0s; ETA for 0 remaining tabpfn fits in this
        stage: 0.0 min
[curve_matches] curve matches: repeat 2 complete for rules, tabpfn

lines in curve_matches_synced.jsonl : 12
```

This is how `scripts/run_full.sh` works: a first pass with `--repeats 3`, later a pass with
`--repeats 10` that adds repeats 3 to 9. The points of the real run, from the committed
`results/learning_curve.json`:

```python
real = json.loads(Path("results/learning_curve.json").read_text())
points = pd.DataFrame(real["variants"]["synced"]["rows"])
print("sizes:", real["sizes"], "| repeats:", real["repeats_planned"])
print(points.groupby(["curve", "model"]).agg(points=("repeat", "size"), repeats=("repeat", "nunique"),
                                             fit_minutes=("fit_seconds", lambda s: round(s.sum() / 60, 1))))
```

Output:

```text
sizes: {'rows': [100, 300, 1000, 3000, None], 'matches': [1, 2, 3, 4, 5, 6]} | repeats: 10
                 points  repeats  fit_minutes
curve   model                                
matches rules        60       10          0.1
        tabpfn       60       10         87.1
        xgboost      60       10         23.2
rows    rules        50       10          0.0
        tabpfn       50       10         49.8
        xgboost      50       10         12.3
```

**Used by:** [`run_stage`](#run-stage), for the stages `curve_rows` and `curve_matches`.

**Watch out:** the guards are created without fold lookup, so no `.info.json` files are written
for learning-curve fits.

---

<a id="u-jsonable"></a>

## `_jsonable`

*function, internal helper* · [`run_experiments.py:504`](../../src/tracking_events/run_experiments.py#L504)

```python
def _jsonable(obj: Any) -> Any:
```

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

```python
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

Output:

```text
'macro_f1'   0.6543
'n'          16261
'complete'   True
'ci95'       [0.6376, None]
'confusion'  [[8359, 492], [354, 5289]]
'3'          'results/cache'
'std'        None
'missing'    None
'when'       '2026-11-30 00:00:00'
```

The integer key 3 became the string `'3'`, the tuple a list, `NaN` and infinity `None`, and the
timestamp, which has no rule of its own, its string form.

**Used by:** [`_write_json`](#u-write-json) (all result files) and [`GuardedFitPredict.__call__`](#GuardedFitPredict--u--call) (the info files).

**Watch out:** every number in the result files is rounded to 4 decimals here. Code that
recomputes a metric and compares it with a result file has to round too.

---

<a id="u-write-json"></a>

## `_write_json`

*function, internal helper* · [`run_experiments.py:526`](../../src/tracking_events/run_experiments.py#L526)

```python
def _write_json(path: Path, payload: dict[str, Any]) -> None:
```

Writes a dict to a JSON file so that a reader never sees a half-written file. It creates the
parent directory, converts the payload with [`_jsonable`](#u-jsonable), writes it to a temporary file next to
the target (`<name>.<process id>.tmp`) and then renames that file onto the target. The rename is
atomic, so the old file stays complete until the new one is complete. The process id in the
temporary name keeps two reports that run at the same time from writing into the same temporary
file.

```python
out = Path(tempfile.mkdtemp()) / "results" / "demo.json"
rx._write_json(out, {"macro_f1": np.float64(0.65432), "ci95": [0.63, float("nan")], "folds": ("M1", "M2")})

print(out.read_text())
print("files in the directory:", [p.name for p in out.parent.iterdir()])
```

Output:

```text
{
 "macro_f1": 0.6543,
 "ci95": [
  0.63,
  null
 ],
 "folds": [
  "M1",
  "M2"
 ]
}

files in the directory: ['demo.json']
```

The file is indented by one space and ends with a newline. Only the target file is left in the
directory.

**Used by:** [`report`](#report), for `lomo_metrics.json`, `learning_curve.json`, `error_analysis.json` and
`run_config.json`.

---

<a id="u-confusion-units"></a>

## `_confusion_units`

*function, internal helper* · [`run_experiments.py:537`](../../src/tracking_events/run_experiments.py#L537)

```python
def _confusion_units(preds: pd.DataFrame, prefix: str) -> pd.DataFrame:
```

Counts, separately for every half of every match, how often each true class was predicted as
each class. The result has one row per match half and 16 count columns, one for each pair
(true class, predicted class).

It exists for the bootstrap. The confidence intervals of the report are computed by resampling
whole match halves many times and recomputing F1 each time. F1 only needs the confusion counts,
and counts of several halves can be added. So the predictions are reduced once to this small
table, and every resample only has to sum some of its rows.

**Inputs**

- `preds`: predictions with the columns `match_id`, `period_id`, `label` (true class 0 to 3) and
  `pred` (predicted class 0 to 3), for example from [`load_lomo_predictions`](#load-lomo-predictions).
- `prefix`: text put in front of every count column name. The report uses `""` for one model and
  `"a|"` / `"b|"` when two models are compared.

**Returns** a DataFrame with `match_id`, `period_id` and the columns `<prefix>c0` to
`<prefix>c15`. Column `c<code>` with `code = 4 * true class + predicted class` holds the count of
that pair, so `c5` is "pass predicted as pass" and `c4` is "pass predicted as no_event".

```python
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

Output:

```text
match_id  period_id  label  pred  code
      M1          1      0     0     0
      M1          1      1     1     5
      M1          1      1     1     5
      M1          1      1     0     4
      M1          1      2     2    10
      M1          2      0     1     1
      M1          2      1     1     5
      M1          2      3     0    12

shape: (2, 18)
match_id  period_id  c0  c1  c4  c5  c10  c12
      M1          1   1   0   1   2    1    0
      M1          2   0   1   0   1    0    1
```

The second table shows only the columns that are not all zero. In the first half the code 5
(pass predicted as pass) occurs twice, the codes 0, 4 and 10 once each. Reshaping the 16 counts
of a half to 4 × 4 gives its confusion matrix, and adding the rows gives the matrix of the match:

```python
counts = units.drop(columns=["match_id", "period_id"]).to_numpy()
print("first half (rows = true class, columns = predicted class):")
print(counts[0].reshape(4, 4))
print("both halves added:")
print(counts.sum(axis=0).reshape(4, 4))

print("with prefix 'a|':", list(rx._confusion_units(preds, "a|").columns[:4]), "...")
```

Output:

```text
first half (rows = true class, columns = predicted class):
[[1 0 0 0]
 [1 2 0 0]
 [0 0 1 0]
 [0 0 0 0]]
both halves added:
[[1 1 0 0]
 [1 3 0 0]
 [0 0 1 0]
 [1 0 0 0]]
with prefix 'a|': ['match_id', 'period_id', 'a|c0', 'a|c1'] ...
```

**Used by:** [`_model_block`](#u-model-block) (prefix `""`) and [`_paired_block`](#u-paired-block) (prefixes `"a|"` and `"b|"`), which
wrap the result in a [`_Counts`](#u-Counts) object for the bootstrap.

**Watch out:** a half without any prediction row has no row in the result.

---

<a id="u-outcome-units"></a>

## `_outcome_units`

*function, internal helper* · [`run_experiments.py:550`](../../src/tracking_events/run_experiments.py#L550)

```python
def _outcome_units(outcomes: pd.DataFrame, prefix: str) -> pd.DataFrame:
```

Counts, separately for every half of every match and for each event class, the hits, false
alarms and misses of the end-to-end score. It is the counterpart of [`_confusion_units`](#u-confusion-units) for the
second way of scoring, and exists for the same reason: the bootstrap resamples match halves and
only needs these counts.

The input is the *outcomes* table from [`evaluate.match_events_to_predictions`](evaluate.md#match-events-to-predictions). That function
pairs every labelled event with a predicted candidate of the same class within the tolerance and
returns one row per event and per unpaired prediction with an `outcome`:

- `tp` (true positive): an event that was paired with a prediction;
- `fn` (false negative): an event with no prediction near it, a miss;
- `fp` (false positive): a prediction with no event near it, a false alarm.

**Returns** a DataFrame with `match_id`, `period_id` and 9 count columns named
`<prefix><class>|<outcome>` for the classes `pass`, `shot`, `other` and the outcomes `tp`, `fp`,
`fn`. Combinations that do not occur are 0. An empty outcomes table gives an empty table with the
same columns.

```python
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

Output:

```text
match_id  period_id class_name outcome  t_event  t_pred
      M1          1       pass      tp      3.1     3.0
      M1          1       pass      fn      6.1     NaN
      M1          1       pass      fp      NaN    12.0
      M1          1       shot      fp      NaN     6.0
      M1          1       shot      fn     20.0     NaN
      M1          2      other      tp      9.1     9.0
      M1          2       pass      tp      3.1     3.0

match_id  period_id  pass|tp  pass|fp  pass|fn  shot|tp  shot|fp  shot|fn  other|tp  other|fp  other|fn
      M1          1        1        1        1        0        1        1         0         0         0
      M1          2        1        0        0        0        0        0         1         0         0
```

First half: the pass at 3.1 s is found by the pass prediction at 3.0 s (`pass|tp` = 1). The pass
at 6.1 s was predicted as a shot, which gives a missed pass (`pass|fn`) and a false shot
(`shot|fp`). The pass prediction at 12.0 s has no event (`pass|fp`), and the shot at 20.0 s has
no prediction (`shot|fn`). Second half: one pass and one "other" are found. The prediction
`no_event` at 15.0 s is not an event prediction and appears nowhere.

```python
empty = rx._outcome_units(outcomes.iloc[:0], "a|")
print("empty input:", empty.shape, list(empty.columns[:5]), "...")
```

Output:

```text
empty input: (0, 11) ['match_id', 'period_id', 'a|pass|tp', 'a|pass|fp', 'a|pass|fn'] ...
```

**Used by:** [`_model_block`](#u-model-block) (prefix `""`) and [`_paired_block`](#u-paired-block) (prefixes `"a|"` and `"b|"`), which
wrap the result in a [`_Counts`](#u-Counts) object for the bootstrap.

## Setup for the examples in this part of the module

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

```python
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

```python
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

```python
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

```python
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

---

<a id="u-Counts"></a>

## `_Counts`

*class, internal helper* · [`run_experiments.py:562`](../../src/tracking_events/run_experiments.py#L562)

```python
class _Counts:
```

A table of event counts per match half, stored in the compact form that makes the bootstrap
fast. The *bootstrap* estimates how much a score depends on which matches happened to be
recorded: it draws match halves at random with replacement, recomputes the score on the drawn
halves, and repeats this 1,000 times. Recomputing a score from 16,000 prediction rows 1,000
times would be slow. `_Counts` avoids that: every half is reduced once to a row of integer
counts, and a resample is then scored by adding up a few rows.

**Input** `units`: one row per match half with the columns `match_id`, `period_id` and any
number of count columns. Such tables come from [`_confusion_units`](#u-confusion-units) (candidate level, 16 columns
`c0`..`c15`) and [`_outcome_units`](#u-outcome-units) (end to end, 9 columns such as `pass|tp`).

| Attribute | Content |
| --- | --- |
| `cols` | names of the count columns |
| `mat` | integer matrix, one row per half, one column per count column |
| `idx` | column name → column position in `mat` |
| `frame` | a DataFrame with the single column `_g` = 0, 1, 2, …: the row of `mat` each half owns. This is what [`evaluate.bootstrap_ci`](evaluate.md#bootstrap-ci) resamples |

`len(counts)` is the number of halves, and `counts.total(frame)` adds up the rows of `mat`
that `frame["_g"]` lists.

```python
show_toy()
data = toy_data()
xgb = toy_result(data, "xgboost", XGB)
units = rx._outcome_units(xgb.outcomes, "")       # end-to-end counts of the pretend xgboost
print()
print(units.to_string(index=False))
```

Output:

```text
half      M1/1   M1/2   M2/1   M2/2  
true      011203 110130 012110 101301
xgboost   011003 110110 012110 111101
tabpfn    011201 010100 011110 101300

match_id  period_id  pass|tp  pass|fp  pass|fn  shot|tp  shot|fp  shot|fn  other|tp  other|fp  other|fn
      M1          1        2        0        1        0        0        1         1         0         0
      M1          2        3        1        0        0        0        0         0         0         1
      M2          1        3        0        1        1        0        0         0         0         0
      M2          2        3        2        0        0        0        0         0         0         1
```

Half M1/1 reads: 2 passes found and 1 missed (the pass at 300 s), the shot missed, the `other`
event found. Now the compact form, the total over all halves, and the total over one bootstrap
resample in which half 0 was drawn twice and half 1 not at all:

```python
counts = rx._Counts(units)
print("number of halves :", len(counts))
print("frame['_g']      :", counts.frame["_g"].to_numpy())
print("columns          :", " ".join(counts.cols))
print("halves 0 1 2 3   :", counts.total(counts.frame))

resample = counts.frame.iloc[[0, 0, 3, 2]].reset_index(drop=True)
print("halves 0 0 3 2   :", counts.total(resample))
```

Output:

```text
number of halves : 4
frame['_g']      : [0 1 2 3]
columns          : pass|tp pass|fp pass|fn shot|tp shot|fp shot|fn other|tp other|fp other|fn
halves 0 1 2 3   : [11  3  2  1  0  1  1  0  2]
halves 0 0 3 2   : [10  2  3  1  0  2  2  0  1]
```

The first total says that over the whole toy set 11 passes were found, 3 pass predictions were
false alarms and 2 passes were missed. The second total is what a metric function sees in one
bootstrap replicate.

**Used by:** [`_model_block`](#u-model-block) and [`_paired_block`](#u-paired-block) create the objects; [`_cand_metric`](#u-cand-metric),
[`_e2e_metric`](#u-e2e-metric) and [`_multi_ci`](#u-multi-ci) read them.

---

<a id="u-Counts--u--init"></a>

## `_Counts.__init__`

*method* · [`run_experiments.py:571`](../../src/tracking_events/run_experiments.py#L571)

```python
def __init__(self, units: pd.DataFrame) -> None:
```

Splits the per-half table into the pieces listed above. The two key columns (`match_id`,
`period_id`) are dropped: after this point a half is only known by its row number, which is
all the bootstrap needs. `_last` starts as `None`; it is the one-entry cache of `total`.

```python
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

Output:

```text
match_id  period_id  pass|tp  pass|fp  pass|fn
      M1          1       20        3        4
      M1          2       25        2        1
      M2          1       18        5        6

cols : ['pass|tp', 'pass|fp', 'pass|fn']
idx  : {'pass|tp': 0, 'pass|fp': 1, 'pass|fn': 2}
mat  :
[[20  3  4]
 [25  2  1]
 [18  5  6]]
frame['_g'] : [0, 1, 2]   _last : None
```

**Used by:** [`_model_block`](#u-model-block) ([`_Counts(_confusion_units(...))`](#u-Counts), [`_Counts(_outcome_units(...))`](#u-Counts))
and [`_paired_block`](#u-paired-block) (on the merged tables of two models).

---

<a id="u-Counts--u--len"></a>

## `_Counts.__len__`

*method* · [`run_experiments.py:578`](../../src/tracking_events/run_experiments.py#L578)

```python
def __len__(self) -> int:
```

The number of match halves in the table. The callers use it to skip the bootstrap when there is
nothing to resample: a model whose folds contain no labelled event and no predicted event has
an empty end-to-end table.

```python
units = pd.DataFrame({"match_id": ["M1", "M1", "M2"], "period_id": [1, 2, 1],
                      "pass|tp": [20, 25, 18], "pass|fp": [3, 2, 5], "pass|fn": [4, 1, 6]})
print("three halves  :", len(rx._Counts(units)))

no_outcomes = rx._outcome_units(pd.DataFrame(), "")       # no events and no predictions at all
print("empty table   :", len(rx._Counts(no_outcomes)))
```

Output:

```text
three halves  : 3
empty table   : 0
```

**Used by:** [`_model_block`](#u-model-block) (`if len(eu):`) and [`_paired_block`](#u-paired-block) (`if len(units) == 0:`).

---

<a id="u-Counts--total"></a>

## `_Counts.total`

*method* · [`run_experiments.py:581`](../../src/tracking_events/run_experiments.py#L581)

```python
def total(self, frame: pd.DataFrame) -> np.ndarray:
```

Adds up the count rows of the halves listed in `frame["_g"]` and returns one total per count
column. A half that appears twice in `frame` is counted twice, which is exactly what a bootstrap
resample means.

The result for the last frame seen is kept in `_last`. During the bootstrap several metric
functions (macro F1, pass F1, shot F1, …) are evaluated on the same resampled frame one after
the other, and only the first of them pays for the sum. "Same frame" is tested with `is`
(the very same object), so an equal copy is recomputed.

```python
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

Output:

```text
rows picked    : [2, 2, 0]
total tp fp fn : [56 13 16]  = 18+18+20, 5+5+3, 6+6+4
same frame again gives the stored array : True
an equal copy is summed again           : True [56 13 16]
```

**Used by:** the functions returned by [`_cand_metric`](#u-cand-metric) and [`_e2e_metric`](#u-e2e-metric).

**Watch out:** the cache does not notice if a frame is changed in place after its first use.
The bootstrap never does that: [`evaluate.bootstrap_ci`](evaluate.md#bootstrap-ci) builds a new frame for every replicate.

---

<a id="u-cand-metric"></a>

## `_cand_metric`

*function, internal helper* · [`run_experiments.py:593`](../../src/tracking_events/run_experiments.py#L593)

```python
def _cand_metric(counts: _Counts, prefix: str, cls: str | None) -> Metric:
```

Builds a *metric function* for the bootstrap: a function that takes a frame of resampled match
halves and returns one candidate-level F1 value. With `cls=None` the value is macro F1 over the
four classes; with a class name (`"pass"`) it is the F1 of that class.

**Inputs**

- `counts`: a [`_Counts`](#u-Counts) object made from [`_confusion_units`](#u-confusion-units). Its columns are `<prefix>c0` to
  `<prefix>c15`; column `c<4*i + j>` holds how many candidates of true class `i` were predicted
  as class `j` in that half. So `c5` (i = 1, j = 1) counts passes predicted as passes and `c8`
  (i = 2, j = 0) counts shots predicted as `no_event`.
- `prefix`: `""` for one model. `"a|"` or `"b|"` when the table holds two models side by side
  (see [`_paired_block`](#u-paired-block)).
- `cls`: `None` or one of `no_event`, `pass`, `shot`, `other`.

**Returns** a function `fn(frame) -> float`; what it computes is described under
[`_cand_metric.fn`](#u-cand-metric--fn). The positions of the 16 columns are looked up once here, so each later call
only sums and divides.

```python
show_toy()
data = toy_data()
xgb = toy_result(data, "xgboost", XGB)
units = rx._confusion_units(xgb.preds, "")
print()
print(units.to_string(index=False))
```

Output:

```text
half      M1/1   M1/2   M2/1   M2/2  
true      011203 110130 012110 101301
xgboost   011003 110110 012110 111101
tabpfn    011201 010100 011110 101300

match_id  period_id  c0  c1  c2  c3  c4  c5  c6  c7  c8  c9  c10  c11  c12  c13  c14  c15
      M1          1   2   0   0   0   0   2   0   0   1   0    0    0    0    0    0    1
      M1          2   2   0   0   0   0   3   0   0   0   0    0    0    0    1    0    0
      M2          1   2   0   0   0   0   3   0   0   0   0    1    0    0    0    0    0
      M2          2   1   1   0   0   0   3   0   0   0   0    0    0    0    1    0    0
```

In half M1/1 the pretend xgboost got 2 `no_event` rows right (`c0`), 2 passes right (`c5`),
called the shot `no_event` (`c8`) and got the `other` right (`c15`).

```python
cu = rx._Counts(units)
macro = rx._cand_metric(cu, "", None)
f1_pass = rx._cand_metric(cu, "", "pass")
print(f"all four halves : macro F1 {macro(cu.frame):.4f}   pass F1 {f1_pass(cu.frame):.4f}")

ref = evaluate.classification_metrics(xgb.preds["label"], xgb.preds["pred"])
print(f"from the 24 rows: macro F1 {ref['macro_f1']:.4f}   pass F1 {ref['per_class']['pass']['f1']:.4f}")

resample = cu.frame.iloc[[0, 0, 3, 2]].reset_index(drop=True)
print(f"halves 0 0 3 2  : macro F1 {macro(resample):.4f}   pass F1 {f1_pass(resample):.4f}")
```

Output:

```text
all four halves : macro F1 0.7304   pass F1 0.8800
from the 24 rows: macro F1 0.7304   pass F1 0.8800
halves 0 0 3 2  : macro F1 0.7582   pass F1 0.9091
```

On all halves the metric function reproduces what [`evaluate.classification_metrics`](evaluate.md#classification-metrics) computes
from the 24 prediction rows. On the resample (half 0 twice, half 1 left out) the scores change:
this spread over many resamples becomes the confidence interval.

**Used by:** [`_model_block`](#u-model-block) (macro and each of the four classes) and [`_paired_block`](#u-paired-block) (macro and
`pass`, once per model).

---

<a id="u-cand-metric--fn"></a>

## `_cand_metric.fn`

*nested function* · [`run_experiments.py:596`](../../src/tracking_events/run_experiments.py#L596)

```python
def fn(frame: pd.DataFrame) -> float:
```

The metric function that [`_cand_metric`](#u-cand-metric) returns. For one frame of (resampled) halves it does
this:

1. `counts.total(frame)` sums the 16 confusion counts over the halves in the frame; the result
   is reshaped to a 4 x 4 matrix `conf`, where `conf[i, j]` is the number of candidates of true
   class `i` predicted as `j`.
2. For each class `i`: `tp = conf[i, i]`, `fp` = rest of column `i` (predicted `i`, was something
   else), `fn` = rest of row `i` (was `i`, predicted something else). `evaluate._prf` turns the
   three numbers into precision, recall and F1, with 0 for an empty denominator.
3. It returns the mean of the four F1 values, or the F1 of the requested class.

The block below repeats these steps outside the closure, on all four halves of the toy set.

```python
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

Output:

```text
conf (rows: true class, columns: predicted class)
[[ 7  1  0  0]
 [ 0 11  0  0]
 [ 1  0  1  0]
 [ 0  2  0  1]]
no_event  tp  7  fp 1  fn 1  F1 = 14/16 = 0.8750
pass      tp 11  fp 3  fn 0  F1 = 22/25 = 0.8800
shot      tp  1  fp 0  fn 1  F1 = 2/3 = 0.6667
other     tp  1  fp 0  fn 2  F1 = 2/4 = 0.5000
macro F1 = mean of the four = 0.7304
fn says: 0.7304
```

Pass has 11 hits and no miss, but three other candidates were called a pass (one `no_event`,
two `other`), so its F1 is 22/25. The two rare classes pull the macro value down to 0.73.

**Used by:** [`evaluate.bootstrap_ci`](evaluate.md#bootstrap-ci), which calls it once on the original halves and once per
replicate (through [`_multi_ci.primary`](#u-multi-ci--primary)), and directly by [`_paired_block`](#u-paired-block) for the two models'
own values.

---

<a id="u-e2e-metric"></a>

## `_e2e_metric`

*function, internal helper* · [`run_experiments.py:607`](../../src/tracking_events/run_experiments.py#L607)

```python
def _e2e_metric(counts: _Counts, prefix: str, cls: str | None) -> Metric:
```

Builds a metric function for the bootstrap that returns an *end-to-end* F1: how well the
labelled events of the event feed were found, counting events that never became a candidate as
misses. With `cls=None` the value is macro F1 over the three event classes `pass`, `shot`,
`other`; with a class name it is the F1 of that class. (`no_event` has no end-to-end score:
there is no list of "non-events" to find.)

**Inputs**

- `counts`: a [`_Counts`](#u-Counts) object made from [`_outcome_units`](#u-outcome-units). Its columns are
  `<prefix><class>|tp`, `<prefix><class>|fp`, `<prefix><class>|fn` for the three event classes.
- `prefix`: `""` for one model, `"a|"` / `"b|"` in a two-model table.
- `cls`: `None`, `"pass"`, `"shot"` or `"other"`.

**Returns** `fn(frame) -> float`, see [`_e2e_metric.fn`](#u-e2e-metric--fn).

```python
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

Output:

```text
half      M1/1   M1/2   M2/1   M2/2  
true      011203 110130 012110 101301
xgboost   011003 110110 012110 111101
tabpfn    011201 010100 011110 101300

match_id  period_id  pass|tp  pass|fp  pass|fn  shot|tp  shot|fp  shot|fn  other|tp  other|fp  other|fn
      M1          1        2        0        1        0        0        1         1         0         0
      M1          2        3        1        0        0        0        0         0         0         1
      M2          1        3        0        1        1        0        0         0         0         0
      M2          2        3        2        0        0        0        0         0         0         1

all four halves : {'macro': 0.6605, 'pass': 0.8148, 'shot': 0.6667, 'other': 0.5}
halves 0 0 3 2  : {'macro': 0.7, 'pass': 0.8, 'shot': 0.5, 'other': 0.8}
```

Over all halves the pass counts are tp 11, fp 3, fn 2, so pass F1 = 22/27 = 0.8148. Macro F1 is
the mean of 0.8148, 0.6667 and 0.5. In the resample the one found shot (half 2) appears once and
the missed shot (half 0) twice, so shot F1 drops to 2/4.

**Used by:** [`_model_block`](#u-model-block) (macro and each event class) and [`_paired_block`](#u-paired-block) (macro and `pass`,
once per model).

---

<a id="u-e2e-metric--fn"></a>

## `_e2e_metric.fn`

*nested function* · [`run_experiments.py:611`](../../src/tracking_events/run_experiments.py#L611)

```python
def fn(frame: pd.DataFrame) -> float:
```

The metric function that [`_e2e_metric`](#u-e2e-metric) returns. It sums the per-half counts of the halves in
the frame (`counts.total(frame)`), picks the `tp`, `fp`, `fn` totals of each requested class,
turns each triple into an F1 with [`evaluate._prf`](evaluate.md#u-prf), and returns the mean. For a single class the
"mean" is over one value.

The block repeats the steps for the pretend xgboost on all four toy halves.

```python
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

Output:

```text
pass   tp 11  fp 3  fn 2  F1 = 22/27 = 0.8148
shot   tp  1  fp 0  fn 1  F1 = 2/3 = 0.6667
other  tp  1  fp 0  fn 2  F1 = 2/4 = 0.5000
macro F1 = 0.6605
fn says : 0.6605
```

Compare with the candidate level ([`_cand_metric.fn`](#u-cand-metric--fn)), where pass F1 was 22/25: end to end the
two passes without a candidate add two misses, so the same predictions score 22/27.

**Used by:** [`evaluate.bootstrap_ci`](evaluate.md#bootstrap-ci) (through [`_multi_ci.primary`](#u-multi-ci--primary)) and [`_paired_block`](#u-paired-block).

---

<a id="u-diff"></a>

## `_diff`

*function, internal helper* · [`run_experiments.py:618`](../../src/tracking_events/run_experiments.py#L618)

```python
def _diff(a: Metric, b: Metric) -> Metric:
```

Combines two metric functions into one that returns their difference, `a(frame) - b(frame)`.
Both are evaluated on the same frame. This is what makes a model comparison *paired*: in every
bootstrap replicate both models are scored on the same resampled match halves, so a half that is
hard for every model lowers both scores and mostly cancels in the difference.

```python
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

Output:

```text
half      M1/1   M1/2   M2/1   M2/2  
true      011203 110130 012110 101301
xgboost   011003 110110 012110 111101
tabpfn    011201 010100 011110 101300

all four halves  tabpfn 0.7500  xgboost 0.8148  difference -0.0648
halves 0 0 3 2   tabpfn 0.7200  xgboost 0.8000  difference -0.0800
```

The pretend tabpfn finds 9 of the 13 passes with 2 false alarms (F1 18/24 = 0.75), the pretend
xgboost 11 with 3 false alarms (22/27). On the resample both scores move, and the difference
moves less than either score.

**Used by:** [`_paired_block`](#u-paired-block), which bootstraps the difference with [`_multi_ci`](#u-multi-ci).

---

<a id="u-multi-ci"></a>

## `_multi_ci`

*function, internal helper* · [`run_experiments.py:622`](../../src/tracking_events/run_experiments.py#L622)

```python
def _multi_ci(counts: _Counts, fns: dict[str, Metric], cfg: Config) -> dict[str, dict[str, Any]]:
```

Computes bootstrap confidence intervals for several metrics in one pass. For each metric it
returns the value on the real data (`point`) and a 95 % interval (`ci95`): the range that holds
the middle 95 % of the values obtained by scoring 1,000 random resamples of the match halves.
Halves are resampled as whole units because candidates within one half are not independent of
each other (same teams, same weather, same tracking quality).

**Inputs**

- `counts`: a [`_Counts`](#u-Counts) object; its `frame` is what gets resampled.
- `fns`: metric name → metric function (from [`_cand_metric`](#u-cand-metric), [`_e2e_metric`](#u-e2e-metric) or [`_diff`](#u-diff)).
- `cfg`: only `cfg.n_boot` is used (1,000 in the full run). The seed is the module constant
  `BOOT_SEED = 0` and the interval level comes from `ALPHA = 0.05`.

**Returns** a dict: metric name → `{"point", "ci95": [lo, hi], "n_halves", "n_failed"}`.
`n_failed` counts replicates where the metric was NaN (they are left out of the percentiles; the
metric functions of this module never return NaN).

**How it works.**

1. It wraps all metric functions in one function, `primary` (see [`_multi_ci.primary`](#u-multi-ci--primary)), that
   evaluates every metric on a frame, stores the values and returns the first.
2. It hands `primary` to [`evaluate.bootstrap_ci`](evaluate.md#bootstrap-ci) with `group_cols=("_g",)`. That function calls
   it once on the original frame and then once per replicate, each time on a frame of `n` halves
   drawn with replacement from the `n` halves.
3. The stored values form a table with `1 + n_boot` rows. Row 0 holds the point values. From the
   other rows it takes, per metric, the 2.5th and 97.5th percentile.
4. It asserts that the first metric's point and interval equal what [`bootstrap_ci`](evaluate.md#bootstrap-ci) itself
   returned.

Doing all metrics in one pass has two effects: the resamples are drawn once, and every metric
sees the same resamples.

The first block replays the first five replicates by hand, with the same random generator
[`bootstrap_ci`](evaluate.md#bootstrap-ci) uses, for the end-to-end scores of the pretend xgboost.

```python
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

Output:

```text
half      M1/1   M1/2   M2/1   M2/2  
true      011203 110130 012110 101301
xgboost   011003 110110 012110 111101
tabpfn    011201 010100 011110 101300

point        halves [0 1 2 3] {'macro': 0.66, 'pass': 0.815, 'shot': 0.667}
replicate 0  halves [3 2 2 1] {'macro': 0.609, 'pass': 0.828, 'shot': 1.0}
replicate 1  halves [1 0 0 0] {'macro': 0.558, 'pass': 0.818, 'shot': 0.0}
replicate 2  halves [0 3 2 3] {'macro': 0.651, 'pass': 0.786, 'shot': 0.667}
replicate 3  halves [2 2 3 2] {'macro': 0.609, 'pass': 0.828, 'shot': 1.0}
replicate 4  halves [2 2 2 3] {'macro': 0.609, 'pass': 0.828, 'shot': 1.0}
```

The two shots sit in halves 0 (missed) and 2 (found). A replicate without half 2 has shot F1 = 0,
one without half 0 has shot F1 = 1. Now the real call with 1,000 replicates:

```python
out = rx._multi_ci(eu, fns, rx.Config(n_boot=1000))
for name, r in out.items():
    print(f"{name:<6} point {r['point']:.4f}  ci95 [{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}]"
          f"  n_halves {r['n_halves']}  n_failed {r['n_failed']}")

print()
for name, f in fns.items():                                # one bootstrap per metric gives the same
    r = evaluate.bootstrap_ci(eu.frame, f, group_cols=("_g",), n_boot=1000, seed=rx.BOOT_SEED)
    print(f"{name:<6} separate bootstrap_ci call: [{r['lo']:.4f}, {r['hi']:.4f}]")
```

Output:

```text
macro  point 0.6605  ci95 [0.2667, 0.8333]  n_halves 4  n_failed 0
pass   point 0.8148  ci95 [0.7692, 0.8571]  n_halves 4  n_failed 0
shot   point 0.6667  ci95 [0.0000, 1.0000]  n_halves 4  n_failed 0

macro  separate bootstrap_ci call: [0.2667, 0.8333]
pass   separate bootstrap_ci call: [0.7692, 0.8571]
shot   separate bootstrap_ci call: [0.0000, 1.0000]
```

With only four halves and two shots the shot interval covers everything from 0 to 1, and the
macro interval is wide as well. Pass, with 13 events spread over all halves, is much tighter.
The full run has 14 halves and thousands of events, and its intervals are a few hundredths
wide. Three separate [`bootstrap_ci`](evaluate.md#bootstrap-ci) calls give the same intervals because each starts from the
same seed; `_multi_ci` gets them from one set of draws.

**Used by:** [`_model_block`](#u-model-block) (candidate level and end to end, one call each) and [`_paired_block`](#u-paired-block)
(on differences).

**Watch out:** the checks in step 4 are `assert` statements, so they vanish under `python -O`.

---

<a id="u-multi-ci--primary"></a>

## `_multi_ci.primary`

*nested function* · [`run_experiments.py:634`](../../src/tracking_events/run_experiments.py#L634)

```python
def primary(frame: pd.DataFrame) -> float:
```

The function [`_multi_ci`](#u-multi-ci) passes to [`evaluate.bootstrap_ci`](evaluate.md#bootstrap-ci) as "the metric". [`bootstrap_ci`](evaluate.md#bootstrap-ci) can
bootstrap one number per call. `primary` satisfies that interface and smuggles the other metrics
along: on every frame it evaluates all metric functions, appends the list of values to `record`
(a list in the enclosing function) and returns only the first value. After the bootstrap,
`record` has one row for the original data followed by one row per replicate.

The block uses a copy of the function with 6 replicates so the whole record fits on screen.

```python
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

Output:

```text
columns: ['macro', 'pass', 'shot']
[[0.66  0.815 0.667]
 [0.609 0.828 1.   ]
 [0.558 0.818 0.   ]
 [0.651 0.786 0.667]
 [0.609 0.828 1.   ]
 [0.609 0.828 1.   ]
 [0.66  0.815 0.667]]
bootstrap_ci saw only the first column:
{'point': 0.6605, 'lo': 0.5648, 'hi': 0.6593, 'n_groups': 4, 'n_boot': 6, 'n_failed': 0}
```

Row 0 is the point estimate (macro 0.6605, pass 0.8148, shot 0.6667); rows 1 to 6 are the six
replicates. [`_multi_ci`](#u-multi-ci) takes the percentiles of each column from row 1 on.

**Used by:** [`_multi_ci`](#u-multi-ci) only.

---

<a id="u-merge-units"></a>

## `_merge_units`

*function, internal helper* · [`run_experiments.py:659`](../../src/tracking_events/run_experiments.py#L659)

```python
def _merge_units(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
```

Puts the per-half count tables of two models side by side, so that one bootstrap draw of halves
scores both. The two tables are joined on `(match_id, period_id)` with an outer join: a half
that only one table has is kept, and its missing counts become 0. All count columns come back
as integers.

The two inputs must use different column prefixes (`"a|"` and `"b|"`), otherwise the column
names would clash.

```python
a = pd.DataFrame({"match_id": ["M1", "M1"], "period_id": [1, 2],
                  "a|pass|tp": [5, 7], "a|pass|fp": [1, 0]})
b = pd.DataFrame({"match_id": ["M1", "M2"], "period_id": [2, 1],
                  "b|pass|tp": [6, 4], "b|pass|fp": [2, 3]})
print(a.to_string(index=False), "\n")
print(b.to_string(index=False), "\n")
print(rx._merge_units(a, b).to_string(index=False))
```

Output:

```text
match_id  period_id  a|pass|tp  a|pass|fp
      M1          1          5          1
      M1          2          7          0 

match_id  period_id  b|pass|tp  b|pass|fp
      M1          2          6          2
      M2          1          4          3 

match_id  period_id  a|pass|tp  a|pass|fp  b|pass|tp  b|pass|fp
      M1          1          5          1          0          0
      M1          2          7          0          6          2
      M2          1          0          0          4          3
```

Half M1/2 is in both tables. M1/1 is only in `a` and M2/1 only in `b`; their missing counts are
filled with 0. In practice both models are compared on the same folds, so the halves normally
agree. A half can still be missing on one side of an end-to-end table when it has no labelled
event and only one model predicted an event there.

**Used by:** [`_paired_block`](#u-paired-block) (once for the confusion counts, once for the end-to-end counts).

---

<a id="ModelResult"></a>

## `ModelResult`

*class* · [`run_experiments.py:667`](../../src/tracking_events/run_experiments.py#L667)

```python
@dataclass
class ModelResult:
```

Everything the report needs about one model on one label variant, collected from the cache in
one place: its pooled leave-one-match-out predictions, which labelled events those predictions
found or missed, and which folds exist. A plain dataclass without methods.

| Field | Content |
| --- | --- |
| `name` | model name as the report uses it: `rules`, `xgboost`, `tabpfn`, `tabpfn_full` |
| [`cache_name`](#cache-name) | the model's file-name stem in the cache, e.g. `xgboost-g…-s0` (here `standin-xgboost`) |
| `preds` | one row per candidate of the finished folds: keys, `label`, `fold`, `proba_<class>`, `pred`, `pred_name`, `fit_seconds` |
| `outcomes` | [`evaluate.match_events_to_predictions`](evaluate.md#match-events-to-predictions) output: one row per labelled event (`tp` / `fn`) and per unmatched predicted event (`fp`) |
| `folds_done` | held-out matches with a valid cached fold, in table order |
| `folds_missing` | the other matches of the table |
| `infos` | match → what the model chose when trained without that match (rule thresholds, XGBoost settings) |

```python
data = toy_data()
res = toy_result(data, "xgboost", XGB)          # SETUP builds a ModelResult by hand
print(res.name, res.cache_name, res.folds_done, res.folds_missing, res.infos)
cols = ["match_id", "period_id", "t", "label", "pred", "pred_name", "proba_pass", "fit_seconds"]
print(res.preds[cols].head(3).to_string(index=False))
print(res.outcomes.head(3).to_string(index=False))
```

Output:

```text
xgboost toy-xgboost ['M1', 'M2'] [] {}
match_id  period_id    t  label  pred pred_name  proba_pass  fit_seconds
      M1          1 10.0      0     0  no_event         0.1          1.5
      M1          1 20.0      1     1      pass         0.7          1.5
      M1          1 30.0      1     1      pass         0.7          1.5
match_id  period_id class_name outcome  t_event  t_pred
      M1          1      other      tp     60.2    60.0
      M1          1       pass      tp     20.2    20.0
      M1          1       pass      tp     30.2    30.0
```

**Used by:** [`_model_result`](#u-model-result) creates it; [`_model_block`](#u-model-block), [`_paired_block`](#u-paired-block), [`_error_report`](#u-error-report) and
[`_run_config`](#u-run-config) read it; [`_lomo_report`](#u-lomo-report) returns them per variant and model.

---

<a id="u-model-result"></a>

## `_model_result`

*function, internal helper* · [`run_experiments.py:677`](../../src/tracking_events/run_experiments.py#L677)

```python
def _model_result(cfg: Config, data: VariantData, name: str) -> ModelResult | None:
```

Reads one model's cached leave-one-match-out predictions for one label variant and builds its
[`ModelResult`](#ModelResult). It never fits anything. Returns `None` when no valid fold is cached. A cached
fold is *valid* when its file exists and its rows and fingerprint (a hash of the keys, labels
and features) still match the current dataset; folds left over from an older dataset are
ignored.

**How it works.**

1. [`_valid_cached_folds`](#u-valid-cached-folds) lists the valid folds; none means `None`.
2. [`load_lomo_predictions`](#load-lomo-predictions) loads their predictions in dataset order.
3. `folds_done` = matches of the table (in table order) that have a valid fold.
4. The labelled events are restricted to those matches and matched to the predicted events
   with the variant's tolerance (0.5 s for `synced`, 1.0 s for `rawclock`). Events of matches
   without predictions are left out, so a partial model is not punished for folds it has not run.
5. For each finished fold it reads `<cache_name>__<match>.info.json` and keeps the model's
   `info` if the file parses and carries the current fingerprint.

The example fills a miniature cache for `xgboost` (stand-in model, see SETUP) and then deletes
the fold of match `M3`.

```python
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

Output:

```text
cached: ['standin-xgboost__M1', 'standin-xgboost__M2', 'standin-xgboost__M3', 'standin-xgboost__M4']
folds_done   : ['M1', 'M2', 'M4']  folds_missing: ['M3']
preds        : 120 rows of 160 ; matches ['M1', 'M2', 'M4']
events used  : 70 of 95
infos['M1']  : {'class_means': [0.8, 9.4, 19.8, 28.7]}
tabpfn       : None
```

The model has 3 of 4 folds, so its predictions cover 120 of the 160 rows and only the events of
`M1`, `M2`, `M4` are scored. `infos` holds what the stand-in learned (its four class means).
`tabpfn` has nothing cached and gives `None`.

**Used by:** [`_lomo_report`](#u-lomo-report), once per planned model and variant.

---

<a id="u-model-block"></a>

## `_model_block`

*function, internal helper* · [`run_experiments.py:704`](../../src/tracking_events/run_experiments.py#L704)

```python
def _model_block(cfg: Config, data: VariantData, res: ModelResult) -> dict[str, Any]:
```

Turns one [`ModelResult`](#ModelResult) into the JSON block `lomo_metrics.json` holds per model: candidate-level
and end-to-end scores with bootstrap intervals, the confusion matrix, per-fold scores and the
total fit time. This is where the headline numbers of the README come from.

**How it works.**

1. Candidate level: [`evaluate.classification_metrics`](evaluate.md#classification-metrics) on all pooled rows gives precision,
   recall, F1 and support per class, accuracy and the 4 x 4 confusion matrix.
2. End to end: [`evaluate.metrics_from_outcomes`](evaluate.md#metrics-from-outcomes) on the outcomes gives `tp`, `fp`, `fn` and F1
   per event class.
3. Both are reduced to per-half counts ([`_confusion_units`](#u-confusion-units), [`_outcome_units`](#u-outcome-units)) and bootstrapped
   with [`_multi_ci`](#u-multi-ci): macro F1 plus every class, `cfg.n_boot` replicates. Assertions check that
   the bootstrap's point values equal the values of steps 1 and 2.
4. Each class block gets its `f1_ci95`; the end-to-end intervals stay `None` if there are no
   outcomes at all.
5. Per fold (held-out match): candidate macro F1, end-to-end macro F1, rows, labelled events
   (`tp` + `fn`) and the fit time stored in the predictions.

| Key | Content |
| --- | --- |
| [`cache_name`](#cache-name), `complete`, `n_folds_done`, `folds_done`, `folds_missing` | which folds exist |
| `candidate` | `macro_f1`, `macro_f1_ci95`, `accuracy`, `n`, `per_class`, `confusion`, `confusion_note` |
| `end_to_end` | `tolerance_s`, `macro_f1`, `macro_f1_ci95`, `n_events`, `per_class` (with `tp`/`fp`/`fn`) |
| `per_fold` | match → the five numbers of step 5 |
| `fit_seconds_total` | sum of the per-fold fit times |

On the toy set (pretend xgboost, 200 bootstrap replicates):

```python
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

Output:

```text
half      M1/1   M1/2   M2/1   M2/2  
true      011203 110130 012110 101301
xgboost   011003 110110 012110 111101
tabpfn    011201 010100 011110 101300
{'cache_name': 'toy-xgboost', 'complete': True, 'folds_done': ['M1', 'M2'], 'fit_seconds_total': 3.0}
candidate  macro_f1 0.7304 [0.4143, 0.8423]  accuracy 0.8333  n 24
           pass     {'precision': 0.7857, 'recall': 1.0, 'f1': 0.88, 'support': 11, 'f1_ci95': [0.7857, 1.0]}
           confusion [[7, 1, 0, 0], [0, 11, 0, 0], [1, 0, 1, 0], [0, 2, 0, 1]]
end_to_end macro_f1 0.6605 [0.2667, 0.7725]  n_events 18
           shot     {'tp': 1, 'fp': 0, 'fn': 1, 'f1': 0.6667, 'f1_ci95': [0.0, 1.0]}
per_fold M1 {candidate: 0.6162, end_to_end: 0.5, n_rows: 12, n_events: 9, fit_seconds: 1.5}
per_fold M2 {candidate: 0.6786, end_to_end: 0.6, n_rows: 12, n_events: 9, fit_seconds: 1.5}
```

The candidate numbers repeat those worked out by hand under [`_cand_metric.fn`](#u-cand-metric--fn) (macro 0.73,
pass F1 22/25 = 0.88); end to end the macro F1 is 0.6605 as under [`_e2e_metric.fn`](#u-e2e-metric--fn). With only
four halves and two shots the shot interval spans 0 to 1. `n_events` is 18: 16 labelled
candidates plus the two passes at 300 s. Fold `M1` holds 9 of them.

The same block of the real run, `tabpfn` on the synced labels (from `results/lomo_metrics.json`):

```python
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

Output:

```text
complete True  folds 7  fit_seconds_total 1282.7226
candidate  macro_f1 0.6521 [0.6289, 0.6754]  n 16261
end_to_end macro_f1 0.5307 [0.5066, 0.5542]  n_events 9316
  pass   tp  5345  fp  687  fn   717  f1 0.8839  ci95 [0.8729, 0.8941]
  shot   tp    97  fp   28  fn    74  f1 0.6554  ci95 [0.5981, 0.7152]
  other  tp    86  fp   98  fn  2997  f1 0.0526  ci95 [0.0318, 0.0736]
```

With 14 halves and 9,316 events the intervals are a few hundredths wide. End to end, `other` is
almost never found (86 of 3,083).

**Used by:** [`_lomo_report`](#u-lomo-report), once per model and variant with cached folds.

**Watch out:** the per-fold `fit_seconds` is read from the first prediction row of the fold;
every row of a fold carries the same value, so this is the fold's fit time.

---

<a id="u-paired-block"></a>

## `_paired_block`

*function, internal helper* · [`run_experiments.py:774`](../../src/tracking_events/run_experiments.py#L774)

```python
def _paired_block(cfg: Config, a: ModelResult, b: ModelResult) -> dict[str, Any]:
```

Compares two models directly: model `a` minus model `b`, with a bootstrap interval for the
difference. Two separate intervals overlap even when one model is better on almost every match
half; a *paired* interval scores both models on the same resampled halves, so the variation
that comes from the halves themselves cancels (see [`_diff`](#u-diff)). If the interval excludes 0, the
difference is larger than what the choice of matches explains.

**How it works.**

1. `common` = folds both models have. Predictions and outcomes of both are restricted to them.
2. The per-half counts of `a` (prefix `a|`) and `b` (prefix `b|`) are joined into one table
   per level ([`_merge_units`](#u-merge-units)), so one draw of halves scores both.
3. For each level (`candidate`, `end_to_end`) and each metric (macro F1, pass F1) it builds the
   two metric functions and bootstraps their difference with [`_multi_ci`](#u-multi-ci).
4. Each entry holds both models' values on all halves, the `difference`, its `ci95` and
   `n_halves`. A level without any half (no events at all) gets `None`.

```python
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

Output:

```text
half      M1/1   M1/2   M2/1   M2/2  
true      011203 110130 012110 101301
xgboost   011003 110110 012110 111101
tabpfn    011201 010100 011110 101300

tabpfn minus xgboost ['M1', 'M2']
candidate_macro_f1   tabpfn 0.7067  xgboost 0.7304  difference -0.0237  ci95 [-0.3359, 0.313]  n_halves 4
candidate_pass_f1    tabpfn 0.8182  xgboost 0.8800  difference -0.0618  ci95 [-0.1667, 0.0182]  n_halves 4
end_to_end_macro_f1  tabpfn 0.6389  xgboost 0.6605  difference -0.0216  ci95 [-0.373, 0.4143]  n_halves 4
end_to_end_pass_f1   tabpfn 0.7500  xgboost 0.8148  difference -0.0648  ci95 [-0.1225, 0.0084]  n_halves 4
```

End to end, the pretend tabpfn loses on passes by 0.75 - 0.8148 = -0.065. Its interval, from
four halves, still reaches 0. The real run's pair (from `results/lomo_metrics.json`), 14 halves:

```python
real = json.loads(Path("results/lomo_metrics.json").read_text())["variants"]["synced"]["paired"]
for pair in ("tabpfn_minus_xgboost", "tabpfn_full_minus_tabpfn"):
    for k in ("candidate_macro_f1", "end_to_end_macro_f1"):
        r = real[pair][k]
        print(f"{pair:<25} {k:<20} difference {r['difference']:+.4f}  ci95 {r['ci95']}")
```

Output:

```text
tabpfn_minus_xgboost      candidate_macro_f1   difference -0.0025  ci95 [-0.0255, 0.0217]
tabpfn_minus_xgboost      end_to_end_macro_f1  difference +0.0019  ci95 [-0.0214, 0.0278]
tabpfn_full_minus_tabpfn  candidate_macro_f1   difference +0.0065  ci95 [-0.0101, 0.0233]
tabpfn_full_minus_tabpfn  end_to_end_macro_f1  difference +0.0068  ci95 [-0.0098, 0.0228]
```

Every interval contains 0: on these seven matches TabPFN and XGBoost score the same within the
precision the data allow.

**Used by:** [`_lomo_report`](#u-lomo-report), for each pair in `PAIRED_LOMO` (`tabpfn`−`xgboost`,
`tabpfn_full`−`tabpfn`, `tabpfn_full`−`xgboost`) whose two models both have cached folds.

---

<a id="u-dataset-block"></a>

## `_dataset_block`

*function, internal helper* · [`run_experiments.py:805`](../../src/tracking_events/run_experiments.py#L805)

```python
def _dataset_block(data: VariantData) -> dict[str, Any]:
```

A summary of the data one label variant is scored on, written at the top of each variant in
`lomo_metrics.json` so a reader can see what the scores refer to: files, row and match counts,
candidates per class, labelled events per class and the matching tolerance.

```python
show_toy()
for k, v in rx._dataset_block(toy_data()).items():
    print(f"{k:<17}", v)
```

Output:

```text
half      M1/1   M1/2   M2/1   M2/2  
true      011203 110130 012110 101301
xgboost   011003 110110 012110 111101
tabpfn    011201 010100 011110 101300
files             ['toy.parquet', 'toy_events.parquet']
n_rows            24
n_matches         2
matches           ['M1', 'M2']
rows_per_match    {'M1': 12, 'M2': 12}
class_counts      {'no_event': 8, 'pass': 11, 'shot': 2, 'other': 3}
n_events          18
events_per_class  {'pass': 13, 'shot': 2, 'other': 3}
tolerance_s       0.5
```

The toy set has 24 candidates (8 `no_event`, 11 `pass`, 2 `shot`, 3 `other`) and 18 labelled
events: one per labelled candidate plus the two unreachable passes. The real file:

```python
real = json.loads(Path("results/lomo_metrics.json").read_text())["variants"]["synced"]["dataset"]
for k, v in real.items():
    print(f"{k:<15}", str(v).replace("'", "").replace(" ", ""))
```

Output:

```text
files           [data/dataset.parquet,data/events_labelled.parquet]
n_rows          16261
n_matches       7
matches         [J03WPY,J03WMX,J03WN1,J03WOH,J03WOY,J03WQQ,J03WR9]
rows_per_match  {J03WMX:2906,J03WN1:2123,J03WOH:1981,J03WOY:2147,J03WPY:2340,J03WQQ:2426,J03WR9:2338}
class_counts    {no_event:9047,pass:5713,shot:138,other:1363}
n_events        9316
events_per_class {pass:6062,shot:171,other:3083}
tolerance_s     0.5
```

**Used by:** [`_lomo_report`](#u-lomo-report), once per variant whose files exist.

---

<a id="u-lomo-report"></a>

## `_lomo_report`

*function, internal helper* · [`run_experiments.py:827`](../../src/tracking_events/run_experiments.py#L827)

```python
def _lomo_report(
    cfg: Config, datas: dict[str, VariantData | None], missing: list[str]
) -> tuple[dict[str, Any], dict[str, dict[str, ModelResult]]]:
```

Builds the whole content of `results/lomo_metrics.json` from the cache, and also returns the
[`ModelResult`](#ModelResult) objects so that the error analysis and the run configuration can reuse them
without reading the cache again.

**Inputs** `datas`: variant → [`VariantData`](#VariantData), or `None` when that variant's files are missing.
`missing`: a list the function appends to; each entry is a short note on something the full plan
expects but the cache does not have yet ([`report`](#report) copies the list into every result file).

**Returns** `(payload, results)`: the JSON payload, and `results[variant][model]` → [`ModelResult`](#ModelResult).

**How it works.**

1. The header: a long `description` of the file, the class names, the bootstrap settings
   (`n_boot`, `seed` = `BOOT_SEED`, unit = match half) and `smoke`.
2. For each variant (`synced`, `rawclock`): a missing variant adds
   `lomo/<variant>: dataset files missing` and is skipped. Otherwise [`_dataset_block`](#u-dataset-block), then for
   each model in `PLANNED_LOMO[variant]` (`synced`: rules, xgboost, tabpfn, tabpfn_full;
   `rawclock`: the first three) [`_model_result`](#u-model-result) and [`_model_block`](#u-model-block). A model without folds is
   left out and noted; a model with some folds is reported and its missing folds are noted.
3. For each pair in `PAIRED_LOMO` whose two models are present: [`_paired_block`](#u-paired-block).

The miniature experiment below has three models cached, no `tabpfn_full` and no `rawclock` files.

```python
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

Output:

```text
datas: {'synced': True, 'rawclock': False}
missing  : ['lomo/synced/tabpfn_full: no fold cached', 'lomo/rawclock: dataset files missing']
keys     : ['description', 'class_names', 'event_classes', 'bootstrap', 'smoke', 'variants']
bootstrap: {'n_boot': 200, 'seed': 0, 'interval': 'percentile 2.5-97.5'}
synced   : ['dataset', 'models', 'paired'] ; paired: ['tabpfn_minus_xgboost']
  rules    candidate macro F1 0.634 [0.578 0.694]  end to end 0.575
  xgboost  candidate macro F1 0.756 [0.681 0.826]  end to end 0.717
  tabpfn   candidate macro F1 0.780 [0.72  0.837]  end to end 0.746
results  : {'synced': ['rules', 'xgboost', 'tabpfn']}
```

Of the three planned pairs only `tabpfn_minus_xgboost` is possible. The stand-in `tabpfn` reads
the useful feature without noise and scores best, `rules` has the most noise and scores worst.
The committed file of the real run has every model, pair and variant, and `missing` is empty:

```python
real = json.loads(Path("results/lomo_metrics.json").read_text())
print("missing:", real["missing"], " smoke:", real["smoke"], " n_boot:", real["bootstrap"]["n_boot"])
for v, vb in real["variants"].items():
    print(v, "models:", list(vb["models"]))
    print(v, "paired:", list(vb["paired"]))
```

Output:

```text
missing: []  smoke: False  n_boot: 1000
synced models: ['rules', 'xgboost', 'tabpfn', 'tabpfn_full']
synced paired: ['tabpfn_minus_xgboost', 'tabpfn_full_minus_tabpfn', 'tabpfn_full_minus_xgboost']
rawclock models: ['rules', 'xgboost', 'tabpfn']
rawclock paired: ['tabpfn_minus_xgboost']
```

**Used by:** [`report`](#report).

---

<a id="u-curve-report"></a>

## `_curve_report`

*function, internal helper* · [`run_experiments.py:877`](../../src/tracking_events/run_experiments.py#L877)

```python
def _curve_report(
    cfg: Config, datas: dict[str, VariantData | None], missing: list[str]
) -> dict[str, Any]:
```

Builds the content of `results/learning_curve.json`. A *learning curve* trains a model on more
and more data and scores it on one held-out match each time: by number of training rows (curve
`rows`, sizes such as 100, 300, …, `None` = all rows of the six training matches) or by number of
training matches (curve `matches`, 1 to 6). Each (model, curve, repeat, size) is one *point*; a
*repeat* draws a different held-out match and training subset. The points are cached in JSON
lines files by [`run_curve`](#run-curve); this function only reads them.

**How it works**, per variant with data:

1. For each curve and each of `rules`, `xgboost`, `tabpfn`: read the model's cached points
   ([`_cached_curve_rows`](#u-cached-curve-rows), which keeps only points of the current dataset and seed) and keep the
   *planned* ones ([`_planned_curve_rows`](#u-planned-curve-rows): repeat below `cfg.repeats`, size in the configured
   sizes). Points left out are counted in `repeats_cached_beyond_planned`. For `synced`, a
   model with fewer points than `repeats x sizes` is noted in `missing`.
2. Each kept point becomes a row: the columns of `evaluate.LEARNING_CURVE_COLUMNS`, `model` set to
   the plain name (the cache name moves to `model_cache_name`) and `size`.
3. `summary`: mean, standard deviation (ddof 1) and count of macro F1 per model, curve and size
   ([`evaluate.summarise_learning_curve`](evaluate.md#summarise-learning-curve)).
4. `summary_common_repeats`: the same, restricted to the repeats all models have
   ([`_common_repeat_summary`](#u-common-repeat-summary)).
5. `paired_tabpfn_minus_xgboost`: per curve and size, the difference of the two models' macro
   F1 on identical splits (same repeat and size), its mean and standard deviation, and in how
   many repeats TabPFN was better (`n_tabpfn_wins`) or equal (`n_ties`).

A variant without any cached point is left out of `variants`.

The example caches the `matches` curve (sizes 1, 2, 3 training matches, 2 repeats) of the three
stand-in models, but not the `rows` curve.

```python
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

Output:

```text
missing:
  curve_rows/synced/rules: 6 of 6 points missing
  curve_rows/synced/xgboost: 6 of 6 points missing
  curve_rows/synced/tabpfn: 6 of 6 points missing
sizes: {'rows': [30, 60, None], 'matches': [1, 2, 3]}  repeats_planned: 2  beyond: 0
models: {'rules': 'standin-rules', 'xgboost': 'standin-xgboost', 'tabpfn': 'standin-tabpfn'}
rows: 18
first row: {'model': 'rules', 'curve': 'matches', 'repeat': 0, 'size': 1, 'test_match': 'M2'}
           {'n_train_rows': 40, 'macro_f1': 0.62}

summary
  model   curve  size  n_train_rows_mean  macro_f1_mean  macro_f1_std  n
  rules matches     1               40.0          0.632         0.017  2
  rules matches     2               80.0          0.627         0.037  2
  rules matches     3              120.0          0.629         0.036  2
 tabpfn matches     1               40.0          0.794         0.188  2
 tabpfn matches     2               80.0          0.854         0.103  2
 tabpfn matches     3              120.0          0.864         0.089  2
xgboost matches     1               40.0          0.829         0.124  2
xgboost matches     2               80.0          0.834         0.118  2
xgboost matches     3              120.0          0.825         0.129  2

paired_tabpfn_minus_xgboost
  curve  size  n_repeats  diff_mean  diff_std  n_tabpfn_wins  n_ties
matches     1          2     -0.035     0.064              1       0
matches     2          2      0.021     0.014              2       0
matches     3          2      0.039     0.040              2       0
```

Each model has 2 repeats x 3 sizes = 6 points, 18 rows in all; the `rows` curve is reported as
missing for all three models. Reporting with `repeats=1` drops the second repeat and counts the
dropped points:

```python
cfg = mini_experiment(models=(), curves=("matches",))
datas = {v: rx.load_variant(cfg, v) for v in rx.VARIANTS}
out = rx._curve_report(replace(cfg, repeats=1), datas, [])
print("rows:", len(out["variants"]["synced"]["rows"]), " beyond:", out["repeats_cached_beyond_planned"])
```

Output:

```text
rows: 9  beyond: 9
```

The real file has 10 repeats of every point:

```python
real = json.loads(Path("results/learning_curve.json").read_text())
print("repeats_planned", real["repeats_planned"], " sizes", real["sizes"], " missing", real["missing"])
s = pd.DataFrame(real["variants"]["synced"]["summary"])
print(s.loc[s["curve"] == "rows", ["model", "size", "n_train_rows_mean", "macro_f1_mean",
                                   "macro_f1_std", "n"]].to_string(index=False))
```

Output:

```text
repeats_planned 10  sizes {'rows': [100, 300, 1000, 3000, None], 'matches': [1, 2, 3, 4, 5, 6]}  missing []
  model   size  n_train_rows_mean  macro_f1_mean  macro_f1_std  n
  rules  100.0              100.0         0.5823        0.0236 10
  rules  300.0              300.0         0.5794        0.0209 10
  rules 1000.0             1000.0         0.5817        0.0181 10
  rules 3000.0             3000.0         0.5781        0.0148 10
  rules    NaN            13946.2         0.5882        0.0187 10
 tabpfn  100.0              100.0         0.5005        0.0622 10
 tabpfn  300.0              300.0         0.5922        0.0454 10
 tabpfn 1000.0             1000.0         0.6011        0.0341 10
 tabpfn 3000.0             3000.0         0.6304        0.0295 10
 tabpfn    NaN            13946.2         0.6431        0.0114 10
xgboost  100.0              100.0         0.4642        0.0413 10
xgboost  300.0              300.0         0.5586        0.0541 10
xgboost 1000.0             1000.0         0.5760        0.0433 10
xgboost 3000.0             3000.0         0.6233        0.0336 10
xgboost    NaN            13946.2         0.6523        0.0246 10
```

**Used by:** [`report`](#report).

---

<a id="u-planned-curve-rows"></a>

## `_planned_curve_rows`

*function, internal helper* · [`run_experiments.py:966`](../../src/tracking_events/run_experiments.py#L966)

```python
def _planned_curve_rows(
    cfg: Config, rows: list[dict[str, Any]], curve: str
) -> list[dict[str, Any]]:
```

Filters cached learning-curve points to those the current configuration asks for: repeat number
below `cfg.repeats` and size among the configured sizes of that curve (`cfg.row_sizes` or
`cfg.match_sizes`). The cache can hold more, for example after an earlier run with more repeats
or other sizes; the report then shows exactly the planned set. The size of a row is
`n_train_rows_requested` for curve `rows` (`None` = all rows) and `n_train_matches` for
curve `matches`.

```python
cfg = rx.Config(repeats=2, row_sizes=(100, None))
rows = [{"repeat": r, "n_train_rows_requested": s, "n_train_matches": 6}
        for r, s in [(0, 100), (0, None), (0, 300), (1, 100), (1, None), (2, 100)]]
for r in rows:
    print(r)
print("kept:")
for r in rx._planned_curve_rows(cfg, rows, "rows"):
    print(r)
```

Output:

```text
{'repeat': 0, 'n_train_rows_requested': 100, 'n_train_matches': 6}
{'repeat': 0, 'n_train_rows_requested': None, 'n_train_matches': 6}
{'repeat': 0, 'n_train_rows_requested': 300, 'n_train_matches': 6}
{'repeat': 1, 'n_train_rows_requested': 100, 'n_train_matches': 6}
{'repeat': 1, 'n_train_rows_requested': None, 'n_train_matches': 6}
{'repeat': 2, 'n_train_rows_requested': 100, 'n_train_matches': 6}
kept:
{'repeat': 0, 'n_train_rows_requested': 100, 'n_train_matches': 6}
{'repeat': 0, 'n_train_rows_requested': None, 'n_train_matches': 6}
{'repeat': 1, 'n_train_rows_requested': 100, 'n_train_matches': 6}
{'repeat': 1, 'n_train_rows_requested': None, 'n_train_matches': 6}
```

Size 300 is not configured and repeat 2 is not below 2, so those two rows are dropped.

**Used by:** [`_curve_report`](#u-curve-report).

---

<a id="u-common-repeat-summary"></a>

## `_common_repeat_summary`

*function, internal helper* · [`run_experiments.py:974`](../../src/tracking_events/run_experiments.py#L974)

```python
def _common_repeat_summary(df: pd.DataFrame) -> list[dict[str, Any]]:
```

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
common repeats are dropped, the rest go through [`evaluate.summarise_learning_curve`](evaluate.md#summarise-learning-curve). A size where
some model has no repeat at all has an empty intersection and disappears from the summary.

```python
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

Output:

```text
 model  size  repeat  macro_f1
 rules     1       0      0.50
 rules     1       1      0.60
 rules     1       2      0.70
 rules     2       0      0.55
 rules     2       1      0.65
tabpfn     1       0      0.58
tabpfn     1       1      0.62
tabpfn     2       0      0.66
 rules     3       0      0.60

summary over each model's own repeats
 model  size  macro_f1_mean  n
 rules     1           0.60  3
 rules     2           0.60  2
 rules     3           0.60  1
tabpfn     1           0.60  2
tabpfn     2           0.66  1

_common_repeat_summary
 model  size  macro_f1_mean  n repeats
 rules     1           0.55  2  [0, 1]
 rules     2           0.55  1     [0]
tabpfn     1           0.60  2  [0, 1]
tabpfn     2           0.66  1     [0]
```

For size 1, `rules` has repeats 0, 1, 2 and `tabpfn` 0, 1, so the common summary averages `rules`
over 0.50 and 0.60 only (0.55 instead of 0.60). Size 2 keeps repeat 0. Size 3 only exists for
`rules`, so it has no common repeat and is left out.

**Used by:** [`_curve_report`](#u-curve-report) (key `summary_common_repeats`).

---

<a id="u-error-report"></a>

## `_error_report`

*function, internal helper* · [`run_experiments.py:1003`](../../src/tracking_events/run_experiments.py#L1003)

```python
def _error_report(
    cfg: Config, datas: dict[str, VariantData | None], results: dict[str, dict[str, ModelResult]],
    missing: list[str],
) -> dict[str, Any]:
```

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

```python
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

Output:

```text
half      M1/1   M1/2   M2/1   M2/2  
true      011203 110130 012110 101301
xgboost   011003 110110 012110 111101
tabpfn    011201 010100 011110 101300

{'available': True, 'folds': ['M1', 'M2'], 'n_rows': 24, 'agreement_rate': 0.6667}
accuracy: {'xgboost': 0.8333, 'tabpfn': 0.7917}
table_2x2: {'both_right': 16, 'only_xgboost_right': 4, 'only_tabpfn_right': 3, 'both_wrong': 1}
  no_event  {'both_right': 7, 'only_xgboost_right': 0, 'only_tabpfn_right': 1, 'both_wrong': 0}
  pass      {'both_right': 9, 'only_xgboost_right': 2, 'only_tabpfn_right': 0, 'both_wrong': 0}
  shot      {'both_right': 0, 'only_xgboost_right': 1, 'only_tabpfn_right': 1, 'both_wrong': 0}
  other     {'both_right': 0, 'only_xgboost_right': 1, 'only_tabpfn_right': 1, 'both_wrong': 1}
top_disagreement_triples:
   {'true': 'pass', 'xgboost': 'pass', 'tabpfn': 'no_event', 'count': 2}
   {'true': 'shot', 'xgboost': 'no_event', 'tabpfn': 'shot', 'count': 1}
   {'true': 'other', 'xgboost': 'other', 'tabpfn': 'pass', 'count': 1}
   {'true': 'other', 'xgboost': 'pass', 'tabpfn': 'no_event', 'count': 1}
   {'true': 'shot', 'xgboost': 'shot', 'tabpfn': 'pass', 'count': 1}
   {'true': 'no_event', 'xgboost': 'pass', 'tabpfn': 'no_event', 'count': 1}
   {'true': 'other', 'xgboost': 'pass', 'tabpfn': 'other', 'count': 1}
```

Reading the digit strings column by column: the models disagree on 8 of 24 candidates. In M1/1
the shot is right for tabpfn only and the closing `other` for xgboost only. In M1/2 the first
pass is right for xgboost only, and the `other` is wrong for both (xgboost says pass, tabpfn
`no_event`): that is the single `both_wrong` row. The other parts of the report:

```python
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

Output:

```text
only_xgboost_right
   ball_speed_after   group_mean   12.75  overall_mean  9.0  overall_std 4.7871  std_diff 0.7833
   ball_z             group_mean    0.15  overall_mean 0.5667  overall_std 0.8673  std_diff -0.4804
   ball_speed_before  group_mean     0.0  overall_mean  0.0  overall_std    0.0  std_diff None
only_tabpfn_right
   ball_z             group_mean  1.7333  overall_mean 0.5667  overall_std 0.8673  std_diff 1.3452
   ball_speed_after   group_mean 12.3333  overall_mean  9.0  overall_std 4.7871  std_diff 0.6963
   ball_speed_before  group_mean     0.0  overall_mean  0.0  overall_std    0.0  std_diff None
examples per group: {'both_right': 10, 'only_xgboost_right': 4, 'only_tabpfn_right': 3, 'both_wrong': 1}
one example: {'match_id': 'M1', 'period_id': 1, 't': 40.0, 'true': 'shot'}
             {'xgboost_pred': 'no_event', 'tabpfn_pred': 'shot'}
             {'xgboost_proba': [0.7, 0.1, 0.1, 0.1], 'tabpfn_proba': [0.1, 0.1, 0.7, 0.1]}

without tabpfn: ['description', 'variant', 'available'] False
missing: ['error_analysis: needs synced LOMO predictions of xgboost and tabpfn']
```

In the toy table only `ball_z` and `ball_speed_after` vary; every other feature is constant, has
a standardised difference of NaN (written as `None`) and sorts last. Two of the three rows only
tabpfn gets right sit at the fourth position of a half, where the toy ball is 2.5 m high, so
`ball_z` tops that list at 1.35 standard deviations above the mean. Without tabpfn predictions
the report is only the description and `available: False`. The real file:

```python
real = json.loads(Path("results/error_analysis.json").read_text())
print({k: real[k] for k in ("n_rows", "agreement_rate", "accuracy")})
print("table_2x2:", real["table_2x2"])
for t in real["top_disagreement_triples"][:4]:
    print("  ", t)
for s in real["feature_shift"]["only_tabpfn_right"][:3]:
    print("  only_tabpfn_right", s["feature"], "std_diff", s["std_diff"])
```

Output:

```text
{'n_rows': 16261, 'agreement_rate': 0.9522, 'accuracy': {'xgboost': 0.853, 'tabpfn': 0.8569}}
table_2x2: {'both_right': 13582, 'only_xgboost_right': 289, 'only_tabpfn_right': 352, 'both_wrong': 2038}
   {'true': 'no_event', 'xgboost': 'other', 'tabpfn': 'no_event', 'count': 132}
   {'true': 'other', 'xgboost': 'other', 'tabpfn': 'no_event', 'count': 90}
   {'true': 'no_event', 'xgboost': 'pass', 'tabpfn': 'no_event', 'count': 73}
   {'true': 'no_event', 'xgboost': 'no_event', 'tabpfn': 'pass', 'count': 70}
  only_tabpfn_right n_players_within_3m std_diff 0.8597
  only_tabpfn_right ball_z std_diff 0.8568
  only_tabpfn_right n_opponents_within_5m std_diff 0.7744
```

The two models agree on 95 % of the 16,261 candidates; the most frequent disagreement is a
`no_event` that XGBoost calls `other`.

**Used by:** [`report`](#report).

---

<a id="u-error-report--table2x2"></a>

## `_error_report.table2x2`

*nested function* · [`run_experiments.py:1042`](../../src/tracking_events/run_experiments.py#L1042)

```python
def table2x2(mask: np.ndarray) -> dict[str, int]:
```

Counts how many rows of each of the four agreement groups fall inside a boolean mask. With a mask
of all `True` this is the overall 2 x 2 table (xgboost right or wrong against tabpfn right or
wrong); with `y == i` it is the table for true class `i`. The four counts always add up to the
number of rows in the mask.

```python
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

Output:

```text
all rows : {'both_right': 2, 'only_xgboost_right': 2, 'only_tabpfn_right': 1, 'both_wrong': 1}
true pass: {'both_right': 1, 'only_xgboost_right': 1, 'only_tabpfn_right': 1, 'both_wrong': 0}
```

The three passes are rows 1, 2 and 5: one right for both, one only for xgboost, one only for
tabpfn.

**Used by:** [`_error_report`](#u-error-report) (`table_2x2` and `table_2x2_by_true_class`).

---

<a id="u-versions"></a>

## `_versions`

*function, internal helper* · [`run_experiments.py:1107`](../../src/tracking_events/run_experiments.py#L1107)

```python
def _versions() -> dict[str, str]:
```

The Python version and the installed versions of the packages that can change the results
(`numpy`, `pandas`, `scikit-learn`, `xgboost`, `tabpfn`, `torch`, `scipy`), read from the package
metadata. A package that is not installed is reported as `"not installed"`.

```python
for k, v in rx._versions().items():
    print(f"{k:<13} {v}")
```

Output:

```text
python        3.13.18
numpy         2.5.5
pandas        3.1.2
scikit-learn  1.9.1
xgboost       3.4.1
tabpfn        10.3.0
torch         2.15.0
scipy         1.18.1
```

**Used by:** [`_run_config`](#u-run-config) (key `versions`).

---

<a id="u-stage-times-path"></a>

## `_stage_times_path`

*function, internal helper* · [`run_experiments.py:1117`](../../src/tracking_events/run_experiments.py#L1117)

```python
def _stage_times_path(cfg: Config) -> Path:
```

Where the wall-clock time of each stage is kept: `stage_times.json` in the cache directory
(`results/cache/stage_times.json` in the full run). It sits next to the cached predictions
because, like them, it survives between runs.

```python
print(rx._stage_times_path(rx.Config()))
print(rx._stage_times_path(rx.Config(cache_dir=Path("results/cache_smoke"))))
```

Output:

```text
results/cache/stage_times.json
results/cache_smoke/stage_times.json
```

**Used by:** [`_read_stage_times`](#u-read-stage-times), [`_record_stage_time`](#u-record-stage-time).

---

<a id="u-read-stage-times"></a>

## `_read_stage_times`

*function, internal helper* · [`run_experiments.py:1121`](../../src/tracking_events/run_experiments.py#L1121)

```python
def _read_stage_times(cfg: Config) -> dict[str, Any]:
```

Reads `stage_times.json` and returns its content as a dict (stage → record, see
[`_record_stage_time`](#u-record-stage-time)). A missing or unreadable file gives `{}`, so a report never fails over
the timing file.

```python
cfg = rx.Config(cache_dir=Path(tempfile.mkdtemp()))
path = rx._stage_times_path(cfg)
print("no file    :", rx._read_stage_times(cfg))
path.write_text('{"lomo": {"runs": 1, "total_seco')
print("broken file:", rx._read_stage_times(cfg))
path.write_text('{"lomo": {"runs": 1, "total_seconds": 1475.1}}')
print("good file  :", rx._read_stage_times(cfg))
```

Output:

```text
no file    : {}
broken file: {}
good file  : {'lomo': {'runs': 1, 'total_seconds': 1475.1}}
```

**Used by:** [`_record_stage_time`](#u-record-stage-time) and [`_run_config`](#u-run-config) (key `stage_wall_seconds`).

---

<a id="u-record-stage-time"></a>

## `_record_stage_time`

*function, internal helper* · [`run_experiments.py:1131`](../../src/tracking_events/run_experiments.py#L1131)

```python
def _record_stage_time(cfg: Config, stage: str, seconds: float) -> None:
```

Adds one finished run of a stage to `stage_times.json`. Each stage keeps the number of runs, the
total seconds over all runs, the seconds of the last run and when it finished (UTC). Since every
stage is restartable, a stage interrupted and resumed shows up as two runs whose total is the
real cost. The file is created with its directory if needed.

```python
cfg = rx.Config(cache_dir=Path(tempfile.mkdtemp()) / "cache")
rx._record_stage_time(cfg, "lomo", 1200.0)
rx._record_stage_time(cfg, "lomo", 275.5)
rx._record_stage_time(cfg, "rawclock", 848.2)
for stage, rec in rx._read_stage_times(cfg).items():
    print(stage, {k: v for k, v in rec.items() if k != "last_finished"},
          " last_finished has", len(rec["last_finished"]), "characters")
```

Output:

```text
lomo {'runs': 2, 'total_seconds': 1475.5, 'last_run_seconds': 275.5}  last_finished has 25 characters
rawclock {'runs': 1, 'total_seconds': 848.2, 'last_run_seconds': 848.2}  last_finished has 25 characters
```

The real `results/run_config.json` shows the curve stages were run twice:

```python
times = json.loads(Path("results/run_config.json").read_text())["stage_wall_seconds"]
for stage, rec in times.items():
    print(f"{stage:<14} runs {rec['runs']}  total {rec['total_seconds'] / 60:6.1f} min"
          f"  last run {rec['last_run_seconds'] / 60:6.1f} min")
```

Output:

```text
lomo           runs 1  total   24.6 min  last run   24.6 min
curve_rows     runs 2  total   62.3 min  last run   41.5 min
curve_matches  runs 2  total  110.4 min  last run   76.8 min
rawclock       runs 1  total   14.1 min  last run   14.1 min
tabpfn_full    runs 1  total   43.5 min  last run   43.5 min
```

**Used by:** [`run_stage`](#run-stage), after a stage that had its data (the [`report`](#report) stage is not timed).

---

<a id="u-run-config"></a>

## `_run_config`

*function, internal helper* · [`run_experiments.py:1144`](../../src/tracking_events/run_experiments.py#L1144)

```python
def _run_config(cfg: Config, results: dict[str, dict[str, ModelResult]]) -> dict[str, Any]:
```

Builds `results/run_config.json`: everything needed to reproduce or audit the run. Package
versions, the cache name of each model, the feature list, the TabPFN and XGBoost settings, the
rule baseline's rules and grid, what each model chose on each fold, all seeds, the learning-curve
plan, the matching tolerances, the dataset files, the bootstrap settings and the recorded stage
times.

**Inputs** `results`: the [`ModelResult`](#ModelResult) objects from [`_lomo_report`](#u-lomo-report). Only their `infos`
(what the model chose per held-out match) are used, collected into `chosen_per_fold`
(variant → model → match → info). Models without infos are left out.

Most values are constants of the `models` module copied in, so the file describes the code
that produced the numbers. `generated_at` is the current UTC time.

```python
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

Output:

```text
keys: generated_at, smoke, versions, platform, models, feature_names, tabpfn, xgboost, rules,
      chosen_per_fold, seeds, learning_curve, tolerances_s, dataset_files, bootstrap,
      stage_wall_seconds
models         : ['standin-rules', 'standin-xgboost', 'standin-tabpfn', 'standin-tabpfn_full']
chosen_per_fold: {'synced': {'rules': ['M1', 'M2', 'M3', 'M4'], 'xgboost': ['M1', 'M2', 'M3', 'M4']}}
  xgboost / M1 : {'class_means': [0.8, 9.4, 19.8, 28.7]}
seeds          : {'model_seed': 0, 'curve_seed': 0, 'bootstrap_seed': 0, 'error_examples_seed': 0}
learning_curve : {'repeats': 2, 'row_sizes': [30, 60, None], 'match_sizes': [1, 2, 3]}
bootstrap      : {'n_boot': 200, 'unit': 'match half'}
stage_wall_seconds: {'lomo': 1} (runs)
```

With the stand-in models `chosen_per_fold` holds the class means each learned. In the real file
it holds what XGBoost picked by cross-validation on each training set:

```python
real = json.loads(Path("results/run_config.json").read_text())
print(textwrap.fill("selection: " + real["xgboost"]["selection"], 100))
for m, info in real["chosen_per_fold"]["synced"]["xgboost"].items():
    c = info["config"]
    print(f"  without {m}: max_depth {c['max_depth']}  learning_rate {c['learning_rate']:<4}"
          f"  n_estimators {c['n_estimators']}  cv {info['cv_scores']}")
print("tabpfn:", {k: real["tabpfn"][k] for k in ("package", "model_version", "context_cap", "device")})
```

Output:

```text
selection: 3-fold stratified CV on the training rows (not grouped by match), pooled out-of-fold
macro F1; default grid[0] without CV when a class has < 3 rows or the training set < 30 rows
  without J03WPY: max_depth 6  learning_rate 0.1   n_estimators 300  cv [0.6387, 0.6507, 0.6426, 0.6437]
  without J03WMX: max_depth 6  learning_rate 0.1   n_estimators 300  cv [0.6506, 0.6627, 0.652, 0.6524]
  without J03WN1: max_depth 3  learning_rate 0.05  n_estimators 600  cv [0.6624, 0.6536, 0.6635, 0.6522]
  without J03WOH: max_depth 6  learning_rate 0.1   n_estimators 300  cv [0.6471, 0.6538, 0.6515, 0.6464]
  without J03WOY: max_depth 6  learning_rate 0.1   n_estimators 300  cv [0.6434, 0.6506, 0.6434, 0.6433]
  without J03WQQ: max_depth 6  learning_rate 0.05  n_estimators 600  cv [0.626, 0.6242, 0.6208, 0.6283]
  without J03WR9: max_depth 6  learning_rate 0.1   n_estimators 300  cv [0.6532, 0.6561, 0.6487, 0.6521]
tabpfn: {'package': '10.3.0', 'model_version': 'v3.5', 'context_cap': 3000, 'device': 'cpu'}
```

**Used by:** [`report`](#report).

---

<a id="report"></a>

## `report`

*function* · [`run_experiments.py:1196`](../../src/tracking_events/run_experiments.py#L1196)

```python
def report(cfg: Config) -> dict[str, Any]:
```

The `report` stage: reads everything that is cached and writes the four result files. It never
fits a model, so it can run at any time, even while another process is still filling the cache,
and reports whatever is there.

**How it works.**

1. Load both label variants (`None` where the files are missing).
2. [`_lomo_report`](#u-lomo-report), [`_curve_report`](#u-curve-report), [`_error_report`](#u-error-report), [`_run_config`](#u-run-config), all appending to one
   `missing` list.
3. Copy `missing` into each of the four payloads.
4. Write `lomo_metrics.json`, `learning_curve.json`, `error_analysis.json`, `run_config.json`
   to `cfg.results_dir` ([`_write_json`](#u-write-json): floats rounded to 4 decimals, NaN written as `null`,
   written to a temporary file and renamed so a reader never sees half a file).
5. Log a summary line and each missing item.

**Returns** `{"missing": [...]}`.

```python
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

Output:

```text
INFO [report] wrote <tmp>/results/{lomo_metrics,learning_curve,error_analysis,run_config}.json in <t>s;
    missing: 5 item(s)
INFO [report] missing: lomo/synced/tabpfn_full: no fold cached
INFO [report] missing: lomo/rawclock: dataset files missing
INFO [report] missing: curve_rows/synced/rules: 6 of 6 points missing
INFO [report] missing: curve_rows/synced/xgboost: 6 of 6 points missing
INFO [report] missing: curve_rows/synced/tabpfn: 6 of 6 points missing

returned: {'missing': [
     'lomo/synced/tabpfn_full: no fold cached'
     'lomo/rawclock: dataset files missing'
     'curve_rows/synced/rules: 6 of 6 points missing'
     'curve_rows/synced/xgboost: 6 of 6 points missing'
     'curve_rows/synced/tabpfn: 6 of 6 points missing'
]}
error_analysis.json  14 top-level keys, the last is 'missing' with 5 items
learning_curve.json   9 top-level keys, the last is 'missing' with 5 items
lomo_metrics.json     7 top-level keys, the last is 'missing' with 5 items
run_config.json      17 top-level keys, the last is 'missing' with 5 items
```

The miniature cache lacks `tabpfn_full`, the `rawclock` variant and the `rows` curve, and every
one of these gaps is listed. In the committed result files of the full run the list is empty
(`"missing": []` in each).

**Used by:** [`run_stage`](#run-stage) (at the end of every stage, and as the `report` stage itself).

---

<a id="u-need"></a>

## `_need`

*function, internal helper* · [`run_experiments.py:1226`](../../src/tracking_events/run_experiments.py#L1226)

```python
def _need(cfg: Config, variant: str, stage: str) -> VariantData | None:
```

Loads the data a stage needs. If the files of that label variant are missing, it logs a warning
naming the files and returns `None`, and the stage is skipped instead of failing. This matters
for `rawclock`: its files are produced by a separate step and may not exist yet.

```python
cfg = mini_config()                      # writes only the synced files
show_log(cfg)
print("synced  :", type(rx._need(cfg, "synced", "lomo")).__name__)
print("rawclock:", rx._need(cfg, "rawclock", "rawclock"))
```

Output:

```text
synced  : VariantData
WARNING [rawclock] rawclock dataset files missing (['<tmp>/data/dataset_rawclock.parquet',
    '<tmp>/data/events_labelled_rawclock.parquet']): skipping stage rawclock
rawclock: None
```

**Used by:** [`run_stage`](#run-stage).

---

<a id="run-stage"></a>

## `run_stage`

*function* · [`run_experiments.py:1234`](../../src/tracking_events/run_experiments.py#L1234)

```python
def run_stage(cfg: Config, stage: str) -> None:
```

Runs one stage of the experiment and then the report. The stages:

| Stage | What it runs |
| --- | --- |
| `lomo` | leave-one-match-out of the selected core models (`cfg.models` ∩ rules, xgboost, tabpfn) on `cfg.variant` |
| `curve_rows`, `curve_matches` | the learning curve by training rows or by training matches, same models |
| `rawclock` | leave-one-match-out on the `rawclock` label variant |
| `tabpfn_full` | leave-one-match-out of TabPFN without the 3,000-row context cap, on `cfg.variant` |
| [`report`](#report) | only [`report`](#report); not timed |

Any other name raises `ValueError`. A stage whose data is missing (see [`_need`](#u-need)) is skipped,
not timed, and still followed by a report. A stage that ran records its wall time with
[`_record_stage_time`](#u-record-stage-time). Since all predictions are cached per fold and per curve point, running a
stage again only fits what is missing.

The example runs the `lomo` stage with the `rules` stand-in only, then runs it again.

```python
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

Output:

```text
INFO [lomo] start (smoke=False)
INFO [lomo] LOMO synced/rules (standin-rules): 0 of 4 folds cached, 4 to fit
INFO [lomo] rules fit 1/4 fold M1: n_train=120 n_test=40 <t>s
INFO [lomo] rules fit 2/4 fold M2: n_train=120 n_test=40 <t>s
INFO [lomo] rules fit 3/4 fold M3: n_train=120 n_test=40 <t>s
INFO [lomo] rules fit 4/4 fold M4: n_train=120 n_test=40 <t>s
INFO [lomo] done in <t>min
INFO [report] wrote <tmp>/results/{lomo_metrics,learning_curve,error_analysis,run_config}.json in <t>s;
    missing: 11 item(s)
--- again
INFO [lomo] start (smoke=False)
INFO [lomo] LOMO synced/rules (standin-rules): 4 of 4 folds cached, 0 to fit
INFO [lomo] done in <t>min
INFO [report] wrote <tmp>/results/{lomo_metrics,learning_curve,error_analysis,run_config}.json in <t>s;
    missing: 11 item(s)

stage_times: {'lomo': 2} (runs)
INFO [lmo] start (smoke=False)
ValueError: unknown stage 'lmo'; expected one of ('lomo', 'curve_rows', 'curve_matches', 'rawclock',
'tabpfn_full', 'report') or 'all'
```

The first call fits four folds (one per held-out match); the second finds all four cached and
fits nothing, but still counts as a run. Each call ends with a report that lists the other
models as missing.

**Used by:** [`run`](#run); called directly in the tests.

---

<a id="run"></a>

## `run`

*function* · [`run_experiments.py:1271`](../../src/tracking_events/run_experiments.py#L1271)

```python
def run(cfg: Config, stage: str = "all") -> None:
```

Runs one stage, or with `stage="all"` every stage except [`report`](#report) in the order of `STAGES`:
`lomo`, `curve_rows`, `curve_matches`, `rawclock`, `tabpfn_full`. The separate [`report`](#report) stage is
left out of `all` because each stage already ends with a report.

```python
cfg = replace(mini_config(), models=("rules",), n_boot=50)
show_log(cfg, only=("run:", "] start", "skipping"))
rx.run(cfg, "all")
print("\nstage_times:", list(rx._read_stage_times(cfg)))
print("written    :", sorted(p.name for p in cfg.results_dir.iterdir()))
```

Output:

```text
INFO run: stages ['lomo', 'curve_rows', 'curve_matches', 'rawclock', 'tabpfn_full'] (each ends with
    report)
INFO [lomo] start (smoke=False)
INFO [curve_rows] start (smoke=False)
INFO [curve_matches] start (smoke=False)
INFO [rawclock] start (smoke=False)
WARNING [rawclock] rawclock dataset files missing (['<tmp>/data/dataset_rawclock.parquet',
    '<tmp>/data/events_labelled_rawclock.parquet']): skipping stage rawclock
INFO [tabpfn_full] start (smoke=False)

stage_times: ['lomo', 'curve_rows', 'curve_matches', 'tabpfn_full']
written    : ['error_analysis.json', 'learning_curve.json', 'lomo_metrics.json', 'run_config.json']
```

`rawclock` is skipped because the miniature data has no rawclock files, so it gets no stage time.

**Used by:** [`main`](#main).

---

<a id="setup-logging"></a>

## `setup_logging`

*function* · [`run_experiments.py:1279`](../../src/tracking_events/run_experiments.py#L1279)

```python
def setup_logging(path: Path) -> None:
```

Sends the module's log messages (logger `tracking_events.run_experiments`) to two places: a file,
appended to, and standard error, both as `date time LEVEL message`. Existing handlers are
removed and closed first, so calling it twice does not print every line twice. The log level is
set to INFO.

```python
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

Output:

```text
handlers: ['FileHandler', 'StreamHandler']
file    : INFO [lomo] start (smoke=False)  (date and time cut off)
stderr  : INFO [lomo] start (smoke=False)
```

**Used by:** [`main`](#main); the tests call it directly.

---

<a id="parse-args"></a>

## `parse_args`

*function* · [`run_experiments.py:1294`](../../src/tracking_events/run_experiments.py#L1294)

```python
def parse_args(argv: Sequence[str] | None = None) -> tuple[Config, str]:
```

Reads the command line into a [`Config`](#Config) and a stage name. The options:

| Option | Default | Meaning |
| --- | --- | --- |
| `--stage` | `all` | one of `STAGES` or `all` |
| `--models` | `rules,xgboost,tabpfn` | comma-separated subset of the three core models |
| `--repeats` | 10 | learning-curve repeats, at least 1 |
| `--variant` | `synced` | label variant for `lomo`, the curves and `tabpfn_full` |
| `--smoke` | off | tiny plumbing test of every stage ([`smoke_config`](#smoke-config)) |
| `--data-dir` | `data` | where the dataset files are |
| `--results-dir`, `--cache-dir`, `--log` | `results`, `results/cache`, `logs/experiments.log` | with `--smoke`: `results/smoke`, `results/cache_smoke`, `logs/experiments_smoke.log` |

An unknown model or `--repeats 0` stops with a usage message (argparse exits with status 2).

```python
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

Output:

```text
(no arguments) -> stage all | models ('rules', 'xgboost', 'tabpfn') | repeats 10 | smoke False
     results results/cache logs/experiments.log | row_sizes (100, 300, 1000, 3000, None)
--smoke --stage report -> stage report | models ('rules', 'xgboost', 'tabpfn') | repeats 2 | smoke True
     results/smoke results/cache_smoke logs/experiments_smoke.log | row_sizes (50, 150)
--models tabpfn --repeats 3 -> stage all | models ('tabpfn',) | repeats 3 | smoke False
     results results/cache logs/experiments.log | row_sizes (100, 300, 1000, 3000, None)
exit status 2 : error: unknown models ['lightgbm']; choose from ('rules', 'xgboost', 'tabpfn')
```

With `--smoke` the directories change and [`smoke_config`](#smoke-config) shrinks the plan: 2 repeats and row
sizes 50 and 150.

**Used by:** [`main`](#main).

---

<a id="main"></a>

## `main`

*function* · [`run_experiments.py:1328`](../../src/tracking_events/run_experiments.py#L1328)

```python
def main(argv: Sequence[str] | None = None) -> int:
```

The command-line entry point, `python -m tracking_events.run_experiments` (`make experiments`
runs it with `--stage all`). It parses the arguments, sets up logging to the log file and
standard error, logs the configuration, runs the requested stage(s) with [`run`](#run), logs the total
time and returns 0.

The full run takes hours (the committed stage times add up to about 4.2 hours), so the example
runs only the `lomo` stage with the `rules` stand-in on the miniature data, with every directory
in a temporary location, and prints the log file without its timestamps and without the
missing-item lines.

```python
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

Output:

```text
return code: 0
INFO run_experiments: stage=lomo models=['rules'] variant=synced repeats=10 smoke=False results=<tmp>/res
    cache=<tmp>/cache
INFO [lomo] start (smoke=False)
INFO [lomo] LOMO synced/rules (standin-rules): 0 of 4 folds cached, 4 to fit
INFO [lomo] rules fit 1/4 fold M1: n_train=120 n_test=40 <t>s
INFO [lomo] rules fit 2/4 fold M2: n_train=120 n_test=40 <t>s
INFO [lomo] rules fit 3/4 fold M3: n_train=120 n_test=40 <t>s
INFO [lomo] rules fit 4/4 fold M4: n_train=120 n_test=40 <t>s
INFO [lomo] done in <t>min
INFO [report] wrote <tmp>/res/{lomo_metrics,learning_curve,error_analysis,run_config}.json in <t>s;
    missing: 11 item(s)
INFO run_experiments: finished in <t>min
```

**Used by:** the command line (`if __name__ == "__main__"`), `make experiments`, and
`tests/test_run_experiments.py::test_main_logs_to_file`.

---

<a id="tests"></a>

## Tests: `tests/test_run_experiments.py`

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
- `fake_models` — fixture: empties `FitLog` and replaces [`models.make_model`](models.md#make-model) by a factory of `FakeModel` for the duration of a test.
- `fake_models.make` — the replacement factory: same signature as [`make_model`](models.md#make-model), raises `ValueError` for an unknown model name.
- `make_cfg` — helper: a [`Config`](#Config) whose data, results, cache and log paths are all inside the test's temporary directory, with 2 repeats, small curve sizes and 200 bootstrap resamples.
- `read` — helper: loads one result JSON file from the configuration's results directory.
- `test_all_stages_write_documented_results` — after [`run(cfg, "all")`](#run) the four result files contain every documented key for both label variants, nothing is listed as missing, the paired differences equal the difference of the two models' scores, the learning curve has one point per model, repeat and size, and every fake fit received exactly the feature columns.
- `test_lomo_metrics_match_recomputation_from_cache` — the candidate-level and end-to-end numbers in `lomo_metrics.json` equal (to 4 decimals) what `evaluate` gives directly on the cached fold files, the confidence interval contains the point estimate, and [`load_lomo_predictions`](#load-lomo-predictions) returns the same rows in table order without the [`_fingerprint`](evaluate.md#u-fingerprint) column.
- `test_second_run_performs_no_fits` — the first full run fits exactly once per fold and per curve point; a second full run fits nothing and reports the same numbers.
- `test_more_repeats_only_fit_the_new_ones` — raising the repeats from 1 to 2 fits only repeat 1, and within a repeat the models run in the order rules, xgboost, tabpfn.
- `test_report_on_partial_caches_lists_missing` — with one model never run and one fold file deleted, [`report`](#report) fits nothing, marks the model with the deleted fold as incomplete and still reports it, lists everything that is absent under `missing`, and scores end to end only on events of the finished folds.
- `_direct_scores` — helper: recomputes one model's four pooled LOMO scores (candidate and end-to-end, macro and pass F1) straight from its cached fold files.
- `test_tabpfn_full_minus_xgboost_pair` — the paired block "tabpfn_full minus xgboost" holds both models' own scores and their difference with an interval around it, uses only the folds both models have, and is absent without error when either model has no fold.
- `test_summary_common_repeats_on_partial_run` — when two models have 3 repeats and one has 2, `summary` keeps each model's own count while `summary_common_repeats` uses only repeats 0 and 1 for all three, and a size that one model lacks completely is left out.
- `test_report_covers_only_planned_repeats_and_sizes` — a report asked for fewer repeats or fewer sizes than are cached leaves the extra points out and counts them in `repeats_cached_beyond_planned`.
- `test_report_with_nothing_cached` — [`report`](#report) on an empty cache fits nothing, still writes all four files and lists more than five missing items.
- `test_stale_cache_is_not_reported` — after one label in the dataset file changes, the previously cached folds are no longer reported.
- `test_rawclock_stage_skipped_with_warning` — without the `rawclock` files the stage fits nothing, logs a warning, and the report lists the variant as missing.
- `test_guard_rejects_forbidden_columns` — [`GuardedFitPredict`](#GuardedFitPredict) accepts the exact feature columns and raises `AssertionError` when a `cand_*` column, a key column or the label is added to the training or the test input.
- `test_model_table_has_only_keys_label_and_features` — the table returned by [`load_variant`](#load-variant) has exactly the key columns, `label` and the features, and no `cand_*` column.
- `test_smoke_subset` — in smoke mode the table has 3 matches with the requested number of rows each and all four classes present, both label variants contain the same candidates, and the events come only from those matches.
- `test_cli_parses_smoke_defaults` — `--smoke` switches the default results and cache directories to the smoke ones, no arguments give the full-run defaults, and an unknown model name exits with an error.
- `test_main_logs_to_file` — [`main`](#main) returns 0 and the log file contains the per-fit lines and the report line.
