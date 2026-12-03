# readme_tables

`src/tracking_events/readme_tables.py` · Regenerate the README numbers · 102 definitions explained · [back to the guide](README.md)

This module writes the results part of `README.md`. Every number, table and result sentence
there is rendered from the six JSON files under `results/` and placed between two marker
comments, so the README cannot drift away from the result files:

```text
<!-- BEGIN GENERATED: lomo_table -->
...generated markdown...
<!-- END GENERATED: lomo_table -->
```

`make readme` runs `python -m tracking_events.readme_tables`. It rewrites the body of every
region and leaves the text outside the markers byte for byte as it is. With `--check` it writes
nothing and exits with status 1 if a region is out of date. A block without a marker, or a
marker without a block, also gives status 1; unclosed or duplicated markers give status 2.

There are ten regions, one per entry of the dict `BLOCKS`:

| Region | Built by | Content |
| --- | --- | --- |
| `summary` | [`block_summary`](#block-summary) | the short version at the top: setup, one table, one-line takeaways |
| `headline` | [`block_headline`](#block-headline) | the bullets under "Key findings", with intervals |
| `lomo_table` | [`block_lomo_table`](#block-lomo-table) | F1 with 95% intervals per model |
| `paired_table` | [`block_paired_table`](#block-paired-table) | paired differences between two models |
| `learning_curve_table` | [`block_learning_curve_table`](#block-learning-curve-table) | mean ± std per training size, repeats won |
| `variants_table` | [`block_variants_table`](#block-variants-table) | both label variants, ranking sentence, candidate recall |
| `per_class_table` | [`block_per_class_table`](#block-per-class-table) | precision / recall / F1 per class |
| `data_table` | [`block_data_table`](#block-data-table) | counts per match |
| `error_analysis` | [`block_error_analysis`](#block-error-analysis) | where XGBoost and TabPFN disagree |
| `setup_table` | [`block_setup_table`](#block-setup-table) | versions, settings, wall times |

The module is layered. Each layer uses only the layers above it.

1. **Loading and validating**: [`load_results`](#load-results) gives a [`Results`](#Results); [`_get`](#u-get) and [`_num`](#u-num) read values
   that may be missing or not numeric.
2. **Formatting numbers**: [`fmt`](#fmt), [`fmt_signed`](#fmt-signed), [`fmt_ci`](#fmt-ci), [`fmt_val_ci`](#fmt-val-ci), [`pct`](#pct), [`fmt_int`](#fmt-int),
   [`fmt_seconds`](#fmt-seconds), [`table`](#table), [`model_label`](#model-label), [`size_label`](#size-label), [`_join`](#u-join).
3. **Comparison helpers**: [`model_state`](#model-state), [`_class_f1`](#u-class-f1), [`_paired_verdict`](#u-paired-verdict), [`intervals_overlap`](#intervals-overlap)
   for the leave-one-match-out results; [`curve_stats`](#curve-stats) (fills a [`CurveStats`](#CurveStats)),
   [`duplicate_repeats`](#duplicate-repeats), [`split_counts`](#split-counts), [`compare_sizes`](#compare-sizes), [`curve_pattern`](#curve-pattern) for the learning curves.
4. **Sentence builders**: [`paired_sentence`](#paired-sentence), [`pass_headline`](#pass-headline), [`other_headline`](#other-headline),
   [`data_efficiency_line`](#data-efficiency-line), [`ranking_sentence`](#ranking-sentence), [`heldout_offset_line`](#heldout-offset-line), assembled by
   [`headline_lines`](#headline-lines); the short [`summary_lines`](#summary-lines).
5. **Table builders**: the ten `block_*` functions, collected by [`render_blocks`](#render-blocks).
6. **Region replacement**: [`find_regions`](#find-regions), [`update_text`](#update-text), [`outside_regions`](#outside-regions).
7. **CLI**: [`run`](#run) and [`main`](#main).

A missing value never raises: it prints as `n/a`, "not yet run" or "running: k of 7 folds", so
a half-finished run gives a visibly partial README. Rendering is deterministic.

Constants: `RESULT_FILES` (short key to file name), `CORE_MODELS = ("rules", "xgboost",
"tabpfn")`, `LOMO_MODELS` (adds `"tabpfn_full"`), `N_MATCHES = 7`, `PLAN_REPEATS = 10`,
`DEFAULT_CAP = 3000` (most training rows the capped TabPFN is given), `CURVES = ("rows",
"matches")`.

## Contents

- [`Results`](#Results) · class
  - [`Results.get`](#Results--get) · method
- [`load_results`](#load-results) · function
- [`_get`](#u-get) · function
- [`_num`](#u-num) · function
- [`fmt`](#fmt) · function
- [`fmt_signed`](#fmt-signed) · function
- [`fmt_ci`](#fmt-ci) · function
- [`fmt_val_ci`](#fmt-val-ci) · function
- [`pct`](#pct) · function
- [`fmt_int`](#fmt-int) · function
- [`fmt_seconds`](#fmt-seconds) · function
- [`table`](#table) · function
- [`_missing_file`](#u-missing-file) · function
- [`_cap`](#u-cap) · function
- [`model_label`](#model-label) · function
- [`_join`](#u-join) · function
- [`lomo_variant`](#lomo-variant) · function
- [`model_state`](#model-state) · function
- [`_state_cell`](#u-state-cell) · function
- [`_class_f1`](#u-class-f1) · function
- [`_status_note`](#u-status-note) · function
- [`CurveStats`](#CurveStats) · class
- [`_record_identity`](#u-record-identity) · function
- [`duplicate_repeats`](#duplicate-repeats) · function
- [`_mean_std`](#u-mean-std) · function
- [`_row_size`](#u-row-size) · function
- [`curve_stats`](#curve-stats) · function
- [`_distinct_wins`](#u-distinct-wins) · function
- [`split_counts`](#split-counts) · function
- [`SplitCounts`](#SplitCounts) · class
- [`curve_split_counts`](#curve-split-counts) · function
- [`curve_coinciding_repeats`](#curve-coinciding-repeats) · function
- [`_int_list`](#u-int-list) · function
- [`duplicate_note`](#duplicate-note) · function
- [`size_label`](#size-label) · function
- [`reach_size`](#reach-size) · function
- [`compare_sizes`](#compare-sizes) · function
- [`_paired_verdict`](#u-paired-verdict) · function
- [`_oriented_ci`](#u-oriented-ci) · function
- [`_metric_group`](#u-metric-group) · function
- [`paired_sentence`](#paired-sentence) · function
  - [`paired_sentence.dci`](#paired-sentence--dci) · nested function
- [`_quality_word`](#u-quality-word) · function
- [`_best_model`](#u-best-model) · function
- [`_ci_pair`](#u-ci-pair) · function
- [`intervals_overlap`](#intervals-overlap) · function
- [`_paired_from`](#u-paired-from) · function
- [`_pass_f1`](#u-pass-f1) · function
- [`_pair_clause`](#u-pair-clause) · function
- [`pass_headline`](#pass-headline) · function
  - [`pass_headline.score`](#pass-headline--score) · nested function
- [`_size_group`](#u-size-group) · function
- [`_cap_matches`](#u-cap-matches) · function
- [`curve_pattern`](#curve-pattern) · function
- [`_start_phrase`](#u-start-phrase) · function
- [`_end_phrase`](#u-end-phrase) · function
- [`_merge_phrases`](#u-merge-phrases) · function
- [`_wins`](#u-wins) · function
- [`_distinct_clause`](#u-distinct-clause) · function
- [`_sizes_list`](#u-sizes-list) · function
- [`_macro_sentence`](#u-macro-sentence) · function
- [`_pass_sentence`](#u-pass-sentence) · function
- [`data_efficiency_line`](#data-efficiency-line) · function
- [`missing_items`](#missing-items) · function
- [`headline_lines`](#headline-lines) · function
- [`_range`](#u-range) · function
- [`other_headline`](#other-headline) · function
- [`block_headline`](#block-headline) · function
- [`_summary_takeaways`](#u-summary-takeaways) · function
  - [`_summary_takeaways.f1s`](#u-summary-takeaways--f1s) · nested function
- [`summary_lines`](#summary-lines) · function
- [`block_summary`](#block-summary) · function
- [`block_lomo_table`](#block-lomo-table) · function
- [`block_paired_table`](#block-paired-table) · function
- [`block_learning_curve_table`](#block-learning-curve-table) · function
- [`_recall_row`](#u-recall-row) · function
- [`_variant_row`](#u-variant-row) · function
- [`VariantLeads`](#VariantLeads) · class
  - [`VariantLeads.metrics`](#VariantLeads--metrics) · method
- [`_variant_leads`](#u-variant-leads) · function
- [`ranking_sentence`](#ranking-sentence) · function
  - [`ranking_sentence.who`](#ranking-sentence--who) · nested function
- [`_crossfit_row`](#u-crossfit-row) · function
- [`_offset_spread`](#u-offset-spread) · function
- [`block_variants_table`](#block-variants-table) · function
- [`_pass_count`](#u-pass-count) · function
- [`heldout_offset_line`](#heldout-offset-line) · function
- [`unsynced_matched`](#unsynced-matched) · function
- [`block_per_class_table`](#block-per-class-table) · function
- [`block_data_table`](#block-data-table) · function
- [`block_error_analysis`](#block-error-analysis) · function
- [`block_setup_table`](#block-setup-table) · function
- [`render_blocks`](#render-blocks) · function
- [`MarkerError`](#MarkerError) · class
- [`Region`](#Region) · class
- [`find_regions`](#find-regions) · function
- [`UpdateReport`](#UpdateReport) · class
- [`update_text`](#update-text) · function
- [`outside_regions`](#outside-regions) · function
- [`run`](#run) · function
- [`main`](#main) · function
- [Tests](#tests)

## Setup for the examples in this part of the module

The examples run on the committed result files of the full run, the same files that produced
the current `README.md`. `res` holds all six files, `synced` is the part of
`lomo_metrics.json` for the primary labels, and `wrap` prints a long generated sentence on
several lines.

```python
import json
import textwrap
from pathlib import Path

import tracking_events.readme_tables as rt

res = rt.load_results(Path("results"))    # the six result files, parsed
synced = rt.lomo_variant(res, "synced")   # leave-one-match-out results on the primary labels


def wrap(text):
    print(textwrap.fill(text, width=100, subsequent_indent="    "))
```

Words used in the entries:

- **LOMO** (leave-one-match-out): each of the 7 matches is predicted by a model trained on the
  other 6. One such train/test split is a *fold*.
- **F1** is the harmonic mean of precision and recall of one class; **macro F1** is the plain
  average of the per-class F1 values.
- **Candidate level** scores the classifier on the ball-touch moments the detector proposes
  (classes: no event, pass, shot, other). **End to end** scores labelled events found at the
  right time with the right class (classes: pass, shot, other).
- **Label variants**: `synced` (primary; passes and shots moved onto the kick in the tracking,
  tolerance 0.5 s) and `rawclock` (event clock with one offset per half, tolerance 1.0 s).
- **Models**: `rules` (rule baseline), `xgboost`, `tabpfn` (TabPFN fitted on at most 3,000
  training rows, the *context cap*), `tabpfn_full` (TabPFN without the cap).
- **Learning curve**: the models are trained on growing parts of the data (100, 300, 1,000,
  3,000 or all rows; 1 to 6 matches). A *repeat* is one run of this: it holds out one match
  for testing and draws the training subsets from the other six. Ten repeats are planned.

---

<a id="Results"></a>

## `Results`

*class* · [`readme_tables.py:110`](../../src/tracking_events/readme_tables.py#L110)

```python
@dataclass(frozen=True)
class Results:
```

The parsed result files in one object. Its only field, `files`, maps a short key to the
content of one JSON file as a `dict`, or to `None` when that file does not exist yet. Every
table and sentence builder takes a `Results` and nothing else, so they never touch the disk.

| Key | File | Holds |
| --- | --- | --- |
| `lomo` | `lomo_metrics.json` | leave-one-match-out scores per label variant and model |
| `curve` | `learning_curve.json` | one record per model, repeat and training size |
| `errors` | `error_analysis.json` | where XGBoost and TabPFN disagree |
| `config` | `run_config.json` | versions, settings, wall times, generation time |
| `recall` | `candidate_recall.json` | how many labelled events have a candidate nearby |
| `data` | `data_summary.json` | frames and events per match |

```python
print("keys:", list(res.files))
for key, name in rt.RESULT_FILES.items():
    print(f"{key:7} <- {name:22} first keys: {list(res.files[key])[:2]} ...")
```

Output:

```text
keys: ['lomo', 'curve', 'errors', 'config', 'recall', 'data']
lomo    <- lomo_metrics.json      first keys: ['description', 'class_names'] ...
curve   <- learning_curve.json    first keys: ['description', 'seed'] ...
errors  <- error_analysis.json    first keys: ['description', 'variant'] ...
config  <- run_config.json        first keys: ['generated_at', 'smoke'] ...
recall  <- candidate_recall.json  first keys: ['variant_tolerance_s', 'offset_tolerance_s'] ...
data    <- data_summary.json      first keys: ['matches', 'time_sync_pass'] ...
```

A `Results` can also be built by hand from a plain dict. Keys that are left out count as
missing files. The class is frozen: the field cannot be reassigned.

```python
small = rt.Results({"curve": {"sizes": {"rows": [100, None]}}})
print("curve :", small.get("curve"))
print("lomo  :", small.get("lomo"))
try:
    small.files = {}
except Exception as e:
    print("reassigning the field fails:", type(e).__name__)
```

Output:

```text
curve : {'sizes': {'rows': [100, None]}}
lomo  : None
reassigning the field fails: FrozenInstanceError
```

**Used by:** [`load_results`](#load-results) creates it for the CLI; [`curve_split_counts`](#curve-split-counts) and
[`curve_coinciding_repeats`](#curve-coinciding-repeats) wrap a single learning-curve dict in it; every `block_*` function
and most helpers take it as `res`.

---

<a id="Results--get"></a>

## `Results.get`

*method* · [`readme_tables.py:115`](../../src/tracking_events/readme_tables.py#L115)

```python
def get(self, key: str) -> Json | None:
```

Returns the parsed content of one result file by its short key (`"lomo"`, `"curve"`,
`"errors"`, `"config"`, `"recall"`, `"data"`), or `None`. `None` means either that the file
does not exist or that the key is not known; callers treat both as "not yet available".

```python
lomo = res.get("lomo")
print("res.get('lomo')     ->", type(lomo).__name__, "with", len(lomo), "keys, among them", list(lomo)[-2:])
print("res.get('nonsense') ->", res.get("nonsense"))

partial = rt.Results({"lomo": lomo, "curve": None})
print("file missing        ->", partial.get("curve"))
```

Output:

```text
res.get('lomo')     -> dict with 7 keys, among them ['variants', 'missing']
res.get('nonsense') -> None
file missing        -> None
```

**Used by:** [`_cap`](#u-cap), [`lomo_variant`](#lomo-variant), [`curve_stats`](#curve-stats), [`missing_items`](#missing-items), [`headline_lines`](#headline-lines) and all
`block_*` functions.

---

<a id="load-results"></a>

## `load_results`

*function* · [`readme_tables.py:119`](../../src/tracking_events/readme_tables.py#L119)

```python
def load_results(results_dir: Path) -> Results:
```

Reads the six result files from a directory and returns them as a [`Results`](#Results). A file that does
not exist becomes `None` instead of an error. This is what lets `make readme` run in the middle
of a long experiment: the regions whose file is missing render as "not yet available".

**Inputs** `results_dir`: a `Path`. The file names are fixed by `RESULT_FILES`.

The example copies two of the real files into a temporary directory and loads from there.

```python
import shutil
import tempfile

tmp = Path(tempfile.mkdtemp())
for name in ["lomo_metrics.json", "run_config.json"]:
    shutil.copy(Path("results") / name, tmp / name)

partial = rt.load_results(tmp)
for key, name in rt.RESULT_FILES.items():
    d = partial.get(key)
    print(f"{key:7} {name:22} ->", "None (file missing)" if d is None else f"dict, {len(d)} keys")

print()
print("learning-curve region:", rt.block_learning_curve_table(partial))
```

Output:

```text
lomo    lomo_metrics.json      -> dict, 7 keys
curve   learning_curve.json    -> None (file missing)
errors  error_analysis.json    -> None (file missing)
config  run_config.json        -> dict, 17 keys
recall  candidate_recall.json  -> None (file missing)
data    data_summary.json      -> None (file missing)

learning-curve region: *Not yet available: `results/learning_curve.json` does not exist.*
```

Only `lomo` and `config` are loaded. The learning-curve block then prints one italic line in
place of its tables.

**Used by:** [`run`](#run) (the CLI). `visualize.py` has its own function of the same name for the
figures.

**Watch out:** a file that exists but is not valid JSON raises `json.JSONDecodeError`. Only a
missing file is tolerated.

---

<a id="u-get"></a>

## `_get`

*function, internal helper* · [`readme_tables.py:127`](../../src/tracking_events/readme_tables.py#L127)

```python
def _get(d: Any, *keys: Any, default: Any = None) -> Any:
```

Walks down nested dicts and lists along a path of keys and returns the value at the end, or
`default` (normally `None`) as soon as one step does not exist. It replaces chains like
`d["variants"]["synced"]["models"]...` that would raise `KeyError` on a partial result file.

**How it works.** For each key in turn: if the current value is a mapping that has the key, or
a list and the key is an integer inside its range (negative indices count from the end), step
into it. Otherwise return `default` at once.

On the real `lomo_metrics.json`:

```python
lomo = res.get("lomo")
path = ("variants", "synced", "models", "xgboost", "end_to_end", "per_class", "pass", "f1")
print("existing path          ->", rt._get(lomo, *path))
print("unknown model          ->", rt._get(lomo, "variants", "synced", "models", "catboost", "end_to_end"))
print("unknown model, default ->", rt._get(lomo, "variants", "synced", "models", "catboost", default="?"))
```

Output:

```text
existing path          -> 0.8822
unknown model          -> None
unknown model, default -> ?
```

Edge cases on a hand-made input:

```python
d = {"sweep": [{"k": 1}, {"k": 2}], "cap": None}
print("list index 0        ->", rt._get(d, "sweep", 0, "k"))
print("list index -1       ->", rt._get(d, "sweep", -1, "k"))
print("index out of range  ->", rt._get(d, "sweep", 5, "k"))
print("string key in list  ->", rt._get(d, "sweep", "0"))
print("value is None       ->", rt._get(d, "cap", default=3000))
print("start is None       ->", rt._get(None, "a", "b"))
print("no keys             ->", rt._get(d) is d)
```

Output:

```text
list index 0        -> 1
list index -1       -> 2
index out of range  -> None
string key in list  -> None
value is None       -> None
start is None       -> None
no keys             -> True
```

**Used by:** almost every function below that reads a result file.

**Watch out:** `default` is returned only when a step is *missing*. A key that exists with the
value `None` gives `None` (see `"cap"` above), so callers that need a fallback check for `None`
themselves.

---

<a id="u-num"></a>

## `_num`

*function, internal helper* · [`readme_tables.py:138`](../../src/tracking_events/readme_tables.py#L138)

```python
def _num(x: Any) -> float | None:
```

Decides whether a value from a JSON file is a usable number. It returns the value as a `float`
if it is a finite `int` or `float`, and `None` for everything else: `None`, booleans, strings,
`NaN` and infinity. All formatters call it first, which is why a hole in the results prints as
`n/a` instead of raising.

```python
for x in [0.8822, 7, None, True, "0.88", float("nan"), float("inf"), [1]]:
    print(f"_num({x!r:8}) -> {rt._num(x)!r}")
```

Output:

```text
_num(0.8822  ) -> 0.8822
_num(7       ) -> 7.0
_num(None    ) -> None
_num(True    ) -> None
_num('0.88'  ) -> None
_num(nan     ) -> None
_num(inf     ) -> None
_num([1]     ) -> None
```

`True` is rejected on purpose. In Python `True` is an `int`, and without the check a flag
would be printed as `1.00`.

**Used by:** [`fmt`](#fmt), [`fmt_signed`](#fmt-signed), [`fmt_ci`](#fmt-ci), [`pct`](#pct), [`fmt_int`](#fmt-int), [`fmt_seconds`](#fmt-seconds), and every
comparison helper that must tell "no value" from 0.

---

<a id="fmt"></a>

## `fmt`

*function* · [`readme_tables.py:146`](../../src/tracking_events/readme_tables.py#L146)

```python
def fmt(x: Any, digits: int = 2) -> str:
```

Formats a number with a fixed number of decimals (2 unless `digits` says otherwise). Anything
that is not a finite number becomes the text `n/a`.

```python
f1 = rt._get(synced, "models", "xgboost", "end_to_end", "per_class", "pass", "f1")
print("stored value:", f1)
print("fmt(f1)     ->", rt.fmt(f1))
print("fmt(f1, 3)  ->", rt.fmt(f1, 3))
print("fmt(0.5, 1) ->", rt.fmt(0.5, 1), "  (a tolerance in seconds)")
for x in [None, float("nan"), "0.88", 0.125, -0.001]:
    print(f"fmt({x!r}) -> {rt.fmt(x)}")
```

Output:

```text
stored value: 0.8822
fmt(f1)     -> 0.88
fmt(f1, 3)  -> 0.882
fmt(0.5, 1) -> 0.5   (a tolerance in seconds)
fmt(None) -> n/a
fmt(nan) -> n/a
fmt('0.88') -> n/a
fmt(0.125) -> 0.12
fmt(-0.001) -> -0.00
```

**Used by:** the F1 cells of every table, [`fmt_ci`](#fmt-ci), [`fmt_val_ci`](#fmt-val-ci), and the sentence builders.

**Watch out:** rounding is Python's format rounding, so the exact half `0.125` gives `0.12`.
A small negative number gives `-0.00`; for differences the module uses [`fmt_signed`](#fmt-signed), which
prints a clean zero.

---

<a id="fmt-signed"></a>

## `fmt_signed`

*function* · [`readme_tables.py:151`](../../src/tracking_events/readme_tables.py#L151)

```python
def fmt_signed(x: Any, digits: int = 3) -> str:
```

Formats a difference with an explicit sign, 3 decimals by default: `+0.036`, `-0.009`. A value
that rounds to zero is printed as `0.000` without a sign, so the README never shows `+0.000`
or `-0.000`.

```python
for x in [0.0364, -0.0091, 0.0004, -0.0004, 0.0005001, 0, None]:
    print(f"fmt_signed({x!r:9}) -> {rt.fmt_signed(x)}")
print("fmt_signed(-0.2817, 2) ->", rt.fmt_signed(-0.2817, 2), "  (a clock offset in seconds)")
```

Output:

```text
fmt_signed(0.0364   ) -> +0.036
fmt_signed(-0.0091  ) -> -0.009
fmt_signed(0.0004   ) -> 0.000
fmt_signed(-0.0004  ) -> 0.000
fmt_signed(0.0005001) -> +0.001
fmt_signed(0        ) -> 0.000
fmt_signed(None     ) -> n/a
fmt_signed(-0.2817, 2) -> -0.28   (a clock offset in seconds)
```

`0.0004` and `-0.0004` both round to zero at 3 decimals and print as `0.000`.

**Used by:** [`fmt_ci`](#fmt-ci) (when `signed=True`), [`paired_sentence`](#paired-sentence), [`_pair_clause`](#u-pair-clause),
[`block_paired_table`](#block-paired-table), [`block_learning_curve_table`](#block-learning-curve-table), [`block_variants_table`](#block-variants-table) (clock offsets) and
[`block_error_analysis`](#block-error-analysis).

---

<a id="fmt-ci"></a>

## `fmt_ci`

*function* · [`readme_tables.py:160`](../../src/tracking_events/readme_tables.py#L160)

```python
def fmt_ci(ci: Any, digits: int = 2, signed: bool = False) -> str:
```

Formats an interval given as a pair `[low, high]` as `[0.87, 0.89]`. The intervals in the
result files are 95% bootstrap intervals. With `signed=True` both ends get a sign, which is
used for intervals of a *difference* between two models. If the input is not a pair of two
finite numbers, the result is the empty string.

```python
ci = rt._get(synced, "models", "xgboost", "end_to_end", "per_class", "pass", "f1_ci95")
print("stored interval:", ci)
print("fmt_ci(ci)     ->", rt.fmt_ci(ci))

dci = rt._get(synced, "paired", "tabpfn_minus_xgboost", "end_to_end_pass_f1", "ci95")
print("interval of a difference:", dci)
print("fmt_ci(dci, 3, signed=True) ->", rt.fmt_ci(dci, 3, signed=True))

for bad in [None, [0.1], [0.1, None], [0.1, 0.2, 0.3]]:
    print(f"fmt_ci({bad!r}) -> {rt.fmt_ci(bad)!r}")
```

Output:

```text
stored interval: [0.8709, 0.8922]
fmt_ci(ci)     -> [0.87, 0.89]
interval of a difference: [-0.0026, 0.0059]
fmt_ci(dci, 3, signed=True) -> [-0.003, +0.006]
fmt_ci(None) -> ''
fmt_ci([0.1]) -> ''
fmt_ci([0.1, None]) -> ''
fmt_ci([0.1, 0.2, 0.3]) -> ''
```

**Used by:** [`fmt_val_ci`](#fmt-val-ci), [`paired_sentence`](#paired-sentence), [`_pair_clause`](#u-pair-clause), [`block_paired_table`](#block-paired-table).

**Watch out:** a missing interval gives `''`, not `n/a`. That lets [`fmt_val_ci`](#fmt-val-ci) leave the
bracket out.

---

<a id="fmt-val-ci"></a>

## `fmt_val_ci`

*function* · [`readme_tables.py:167`](../../src/tracking_events/readme_tables.py#L167)

```python
def fmt_val_ci(x: Any, ci: Any, digits: int = 2) -> str:
```

Formats a score together with its interval, the standard cell of the leave-one-match-out
table: `0.88 [0.87, 0.89]`. If the interval is missing, only the value is printed. If the
value is missing, the cell starts with `n/a`.

```python
pass_rec = rt._get(synced, "models", "xgboost", "end_to_end", "per_class", "pass")
print("f1 =", pass_rec["f1"], " f1_ci95 =", pass_rec["f1_ci95"])
print("fmt_val_ci(f1, ci)       ->", rt.fmt_val_ci(pass_rec["f1"], pass_rec["f1_ci95"]))
print("fmt_val_ci(f1, None)     ->", rt.fmt_val_ci(pass_rec["f1"], None))
print("fmt_val_ci(None, None)   ->", rt.fmt_val_ci(None, None))
print("fmt_val_ci(f1, ci, 3)    ->", rt.fmt_val_ci(pass_rec["f1"], pass_rec["f1_ci95"], 3))
```

Output:

```text
f1 = 0.8822  f1_ci95 = [0.8709, 0.8922]
fmt_val_ci(f1, ci)       -> 0.88 [0.87, 0.89]
fmt_val_ci(f1, None)     -> 0.88
fmt_val_ci(None, None)   -> n/a
fmt_val_ci(f1, ci, 3)    -> 0.882 [0.871, 0.892]
```

**Used by:** [`block_lomo_table`](#block-lomo-table), [`pass_headline`](#pass-headline) and the shot bullet in [`headline_lines`](#headline-lines),
usually as `fmt_val_ci(*_class_f1(...))`.

---

<a id="pct"></a>

## `pct`

*function* · [`readme_tables.py:173`](../../src/tracking_events/readme_tables.py#L173)

```python
def pct(x: Any, digits: int = 1) -> str:
```

Formats a share between 0 and 1 as a percentage with one decimal, or `n/a` when there is no
number.

```python
rate = res.get("errors")["agreement_rate"]
print("agreement_rate in error_analysis.json:", rate)
print("pct(rate)     ->", rt.pct(rate))
print("pct(rate, 0)  ->", rt.pct(rate, 0))
print("pct(1)        ->", rt.pct(1))
print("pct(None)     ->", rt.pct(None))
```

Output:

```text
agreement_rate in error_analysis.json: 0.9522
pct(rate)     -> 95.2%
pct(rate, 0)  -> 95%
pct(1)        -> 100.0%
pct(None)     -> n/a
```

**Used by:** [`block_variants_table`](#block-variants-table) and [`heldout_offset_line`](#heldout-offset-line) (recall and matching rates),
[`block_data_table`](#block-data-table) (share of frames with the ball in play), [`block_error_analysis`](#block-error-analysis).

---

<a id="fmt-int"></a>

## `fmt_int`

*function* · [`readme_tables.py:178`](../../src/tracking_events/readme_tables.py#L178)

```python
def fmt_int(x: Any) -> str:
```

Formats a count with thousands separators. A float is rounded to the nearest whole number
first, which is needed for averages such as the mean number of training rows.

```python
n_rows = rt._get(synced, "dataset", "n_rows")
print("candidate rows in the dataset:", n_rows, "->", rt.fmt_int(n_rows))
print("mean training rows 13946.2   ->", rt.fmt_int(13946.2))
print("fmt_int(171)   ->", rt.fmt_int(171))
print("fmt_int(2.5)   ->", rt.fmt_int(2.5), "  (Python rounds an exact half to the even number)")
print("fmt_int(None)  ->", rt.fmt_int(None))
```

Output:

```text
candidate rows in the dataset: 16261 -> 16,261
mean training rows 13946.2   -> 13,946
fmt_int(171)   -> 171
fmt_int(2.5)   -> 2   (Python rounds an exact half to the even number)
fmt_int(None)  -> n/a
```

**Used by:** [`size_label`](#size-label) and every block that prints counts (events, rows, frames, resamples).

---

<a id="fmt-seconds"></a>

## `fmt_seconds`

*function* · [`readme_tables.py:183`](../../src/tracking_events/readme_tables.py#L183)

```python
def fmt_seconds(x: Any) -> str:
```

Formats a duration in a unit that fits its size: seconds below 2 minutes, whole minutes below
2 hours, hours with one decimal above that.

```python
times = res.get("config")["stage_wall_seconds"]
for stage, rec in times.items():
    print(f"{stage:14} {rec['total_seconds']:>10.1f} s  ->  {rt.fmt_seconds(rec['total_seconds'])}")
total = sum(rec["total_seconds"] for rec in times.values())
print(f"{'all stages':14} {total:>10.1f} s  ->  {rt.fmt_seconds(total)}")

for x in [45, 119.4, 120, 7199, 7200, None]:
    print(f"fmt_seconds({x}) -> {rt.fmt_seconds(x)}")
```

Output:

```text
lomo               1475.1 s  ->  25 min
curve_rows         3736.4 s  ->  62 min
curve_matches      6626.7 s  ->  110 min
rawclock            848.2 s  ->  14 min
tabpfn_full        2612.5 s  ->  44 min
all stages        15298.9 s  ->  4.2 h
fmt_seconds(45) -> 45 s
fmt_seconds(119.4) -> 119 s
fmt_seconds(120) -> 2 min
fmt_seconds(7199) -> 120 min
fmt_seconds(7200) -> 2.0 h
fmt_seconds(None) -> n/a
```

The upper lines are the measured wall times of the experiment stages from `run_config.json`.
The lower lines show the two switch points: 120 s becomes `2 min`, 7,200 s becomes `2.0 h`,
and a value just below 2 hours prints as `120 min`.

**Used by:** [`block_setup_table`](#block-setup-table) (wall time per stage and the total).

---

<a id="table"></a>

## `table`

*function* · [`readme_tables.py:194`](../../src/tracking_events/readme_tables.py#L194)

```python
def table(header: Sequence[str], rows: Sequence[Sequence[str]], align: str = "") -> list[str]:
```

Builds a markdown table as a list of text lines: the header line, the separator line that
carries the column alignment, and one line per row.

**Inputs**

- `header`: the column titles.
- `rows`: one list of cell texts per row. Cells must already be strings.
- `align`: one character per column, `"l"` for left or `"r"` for right. If left empty, the
  first column is left-aligned and all others right-aligned, which suits "name, then numbers".

```python
header = ["Model", "Pass F1", "Macro F1"]
rows = [["Rules", "0.78", "0.50"], ["XGBoost", "0.88", "0.53"]]

print("default alignment:")
for line in rt.table(header, rows):
    print("   ", line)

print('align="llr":')
for line in rt.table(header, rows, "llr"):
    print("   ", line)
```

Output:

```text
default alignment:
    | Model | Pass F1 | Macro F1 |
    | --- | ---: | ---: |
    | Rules | 0.78 | 0.50 |
    | XGBoost | 0.88 | 0.53 |
align="llr":
    | Model | Pass F1 | Macro F1 |
    | --- | --- | ---: |
    | Rules | 0.78 | 0.50 |
    | XGBoost | 0.88 | 0.53 |
```

In the separator line `---:` marks a right-aligned column and `---` a left-aligned one.

**Used by:** all `block_*` functions that contain a table. They add the returned lines to
their own list of lines and join everything with newlines at the end.

**Watch out:** nothing is checked. A row with fewer cells than the header, or an `align` string
shorter than the header, gives a table that markdown renders badly.

---

<a id="u-missing-file"></a>

## `_missing_file`

*function, internal helper* · [`readme_tables.py:204`](../../src/tracking_events/readme_tables.py#L204)

```python
def _missing_file(name: str) -> str:
```

Returns the one-line italic notice that a region shows when the result file it needs does not
exist yet.

```python
print(rt._missing_file("learning_curve.json"))
```

Output:

```text
*Not yet available: `results/learning_curve.json` does not exist.*
```

**Used by:** every `block_*` function, as its first check (for example
`if res.get("curve") is None: return _missing_file("learning_curve.json")`).

---

<a id="u-cap"></a>

## `_cap`

*function, internal helper* · [`readme_tables.py:208`](../../src/tracking_events/readme_tables.py#L208)

```python
def _cap(res: Results) -> int:
```

Looks up the TabPFN *context cap*: the largest number of training rows the capped TabPFN model
is fitted on (above it, a subsample is used). The cap appears in the model's display name,
"TabPFN (3,000-row context)", so nearly every block needs it.

**How it works.** It reads `tabpfn.context_cap` from `run_config.json`. If that is missing it
reads `tabpfn_context_cap` from `learning_curve.json`. If the value found is not an integer,
or nothing is found, it returns `DEFAULT_CAP = 3000`.

```python
print("run_config.json  tabpfn.context_cap :", res.get("config")["tabpfn"]["context_cap"])
print("_cap(res)                           ->", rt._cap(res))

only_curve = rt.Results({"curve": {"tabpfn_context_cap": 2000}})
print("no config, curve file says 2000     ->", rt._cap(only_curve))
print("no files at all                     ->", rt._cap(rt.Results({})))
print("config value is not an int ('3000') ->",
      rt._cap(rt.Results({"config": {"tabpfn": {"context_cap": "3000"}}})))
```

Output:

```text
run_config.json  tabpfn.context_cap : 3000
_cap(res)                           -> 3000
no config, curve file says 2000     -> 2000
no files at all                     -> 3000
config value is not an int ('3000') -> 3000
```

**Used by:** [`headline_lines`](#headline-lines), [`block_lomo_table`](#block-lomo-table), [`block_paired_table`](#block-paired-table),
[`block_learning_curve_table`](#block-learning-curve-table), [`ranking_sentence`](#ranking-sentence), [`block_variants_table`](#block-variants-table),
[`block_per_class_table`](#block-per-class-table), [`block_error_analysis`](#block-error-analysis).

---

<a id="model-label"></a>

## `model_label`

*function* · [`readme_tables.py:215`](../../src/tracking_events/readme_tables.py#L215)

```python
def model_label(name: str, cap: int = DEFAULT_CAP) -> str:
```

Turns an internal model name into the name printed in the README. The capped TabPFN gets its
context cap written into the name, so that a reader never mistakes it for the uncapped model.
Unknown names are returned unchanged.

```python
for name in rt.LOMO_MODELS:
    print(f"{name:12} -> {rt.model_label(name)}")
print(f"{'tabpfn':12} -> {rt.model_label('tabpfn', 10000)}   (cap=10000)")
print(f"{'catboost':12} -> {rt.model_label('catboost')}   (unknown name)")
```

Output:

```text
rules        -> Rules
xgboost      -> XGBoost
tabpfn       -> TabPFN (3,000-row context)
tabpfn_full  -> TabPFN (full context)
tabpfn       -> TabPFN (10,000-row context)   (cap=10000)
catboost     -> catboost   (unknown name)
```

**Used by:** every table and sentence that names a model, always as
`model_label(name, _cap(res))`. `visualize.py` keeps a copy of these names in its own
`MODEL_LABELS` for the figures.

---

<a id="u-join"></a>

## `_join`

*function, internal helper* · [`readme_tables.py:221`](../../src/tracking_events/readme_tables.py#L221)

```python
def _join(items: Sequence[str]) -> str:
```

Joins a list of text items into an English enumeration: commas between the items and "and"
before the last one.

```python
for items in [[], ["rows"], ["rows", "matches"], ["100 rows", "300 rows", "all rows"]]:
    print(f"{items!r:40} -> {rt._join(items)!r}")
```

Output:

```text
[]                                       -> ''
['rows']                                 -> 'rows'
['rows', 'matches']                      -> 'rows and matches'
['100 rows', '300 rows', 'all rows']     -> '100 rows, 300 rows and all rows'
```

**Used by:** [`_status_note`](#u-status-note), [`_int_list`](#u-int-list), and most sentence builders ([`paired_sentence`](#paired-sentence),
[`pass_headline`](#pass-headline), [`_macro_sentence`](#u-macro-sentence), [`ranking_sentence`](#ranking-sentence) and others).

---

<a id="lomo-variant"></a>

## `lomo_variant`

*function* · [`readme_tables.py:235`](../../src/tracking_events/readme_tables.py#L235)

```python
def lomo_variant(res: Results, variant: str) -> Json | None:
```

Returns the leave-one-match-out results of one label variant from `lomo_metrics.json`, or
`None` if the file or the variant is not there. The two variants are `"synced"` (primary
labels, tolerance 0.5 s) and `"rawclock"` (labels on the event clock, tolerance 1.0 s).

**Returns** a dict with three keys:

| Key | Holds |
| --- | --- |
| `dataset` | sizes of the evaluated data: rows, events per class, tolerance |
| `models` | one block per model with its scores (see [`model_state`](#model-state), [`_class_f1`](#u-class-f1)) |
| `paired` | paired differences between two models on the same held-out matches |

```python
vb = rt.lomo_variant(res, "synced")
print("keys   :", list(vb))
print("models :", list(vb["models"]))
print("paired :", list(vb["paired"]))
ds = vb["dataset"]
print("dataset:", {k: ds[k] for k in ["n_matches", "n_rows", "n_events", "tolerance_s"]})
print("         events_per_class:", ds["events_per_class"])

print("rawclock models :", list(rt.lomo_variant(res, "rawclock")["models"]))
print("unknown variant :", rt.lomo_variant(res, "perfect"))
print("no lomo file    :", rt.lomo_variant(rt.Results({}), "synced"))
```

Output:

```text
keys   : ['dataset', 'models', 'paired']
models : ['rules', 'xgboost', 'tabpfn', 'tabpfn_full']
paired : ['tabpfn_minus_xgboost', 'tabpfn_full_minus_tabpfn', 'tabpfn_full_minus_xgboost']
dataset: {'n_matches': 7, 'n_rows': 16261, 'n_events': 9316, 'tolerance_s': 0.5}
         events_per_class: {'pass': 6062, 'shot': 171, 'other': 3083}
rawclock models : ['rules', 'xgboost', 'tabpfn']
unknown variant : None
no lomo file    : None
```

The uncapped `tabpfn_full` was run on the `synced` labels only, so the `rawclock` variant has
three models.

**Used by:** [`headline_lines`](#headline-lines), [`block_lomo_table`](#block-lomo-table), [`block_paired_table`](#block-paired-table), [`_variant_leads`](#u-variant-leads),
[`block_variants_table`](#block-variants-table), [`block_per_class_table`](#block-per-class-table), [`block_data_table`](#block-data-table).

---

<a id="model-state"></a>

## `model_state`

*function* · [`readme_tables.py:240`](../../src/tracking_events/readme_tables.py#L240)

```python
def model_state(vblock: Json | None, name: str) -> tuple[str, Json | None]:
```

Says how far one model has got in the leave-one-match-out run of one label variant, and hands
back its block of scores. The tables use the state to decide between printing scores and
printing a status text.

**Inputs** `vblock`: a variant block from [`lomo_variant`](#lomo-variant) (may be `None`); `name`: the model.

**Returns** a pair `(state, block)`:

| State | Meaning | Block |
| --- | --- | --- |
| `"absent"` | the variant has no entry for this model | `None` |
| `"complete"` | the entry has `complete` set and its `folds_missing` list is empty | the entry |
| `"partial"` | anything else: some of the 7 folds are not done | the entry |

On the real files:

```python
for variant in ["synced", "rawclock"]:
    vb = rt.lomo_variant(res, variant)
    for name in rt.LOMO_MODELS:
        state, m = rt.model_state(vb, name)
        folds = "" if m is None else f"n_folds_done={m['n_folds_done']} folds_missing={m['folds_missing']}"
        print(f"{variant:9} {name:12} -> {state:9} {folds}")
```

Output:

```text
synced    rules        -> complete  n_folds_done=7 folds_missing=[]
synced    xgboost      -> complete  n_folds_done=7 folds_missing=[]
synced    tabpfn       -> complete  n_folds_done=7 folds_missing=[]
synced    tabpfn_full  -> complete  n_folds_done=7 folds_missing=[]
rawclock  rules        -> complete  n_folds_done=7 folds_missing=[]
rawclock  xgboost      -> complete  n_folds_done=7 folds_missing=[]
rawclock  tabpfn       -> complete  n_folds_done=7 folds_missing=[]
rawclock  tabpfn_full  -> absent
```

A model that is still running, built by hand:

```python
vb = {"models": {"tabpfn": {"complete": False, "n_folds_done": 4,
                            "folds_missing": ["J03WQQ", "J03WR9", "J03WPY"]}}}
state, m = rt.model_state(vb, "tabpfn")
print("state:", state, "| block returned:", m is vb["models"]["tabpfn"])
print("no variant block at all:", rt.model_state(None, "tabpfn"))
```

Output:

```text
state: partial | block returned: True
no variant block at all: ('absent', None)
```

**Used by:** [`_status_note`](#u-status-note), [`_best_model`](#u-best-model), [`pass_headline`](#pass-headline), [`headline_lines`](#headline-lines),
[`other_headline`](#other-headline), [`block_lomo_table`](#block-lomo-table), [`block_paired_table`](#block-paired-table), [`_variant_leads`](#u-variant-leads),
[`block_variants_table`](#block-variants-table), [`block_per_class_table`](#block-per-class-table). All of them use scores only from models in
state `"complete"`.

---

<a id="u-state-cell"></a>

## `_state_cell`

*function, internal helper* · [`readme_tables.py:250`](../../src/tracking_events/readme_tables.py#L250)

```python
def _state_cell(state: str, m: Json | None) -> str:
```

The text a table cell shows in place of a score when a model is not complete: "not yet run"
for an absent model, "running: k of n folds" for a partial one. A *fold* is one held-out
match; there are 7.

**Inputs** the `(state, block)` pair that [`model_state`](#model-state) returns.

**How it works.** For a partial model, `k` is the block's `n_folds_done` and `n` is `k` plus
the length of `folds_missing`. If both are missing, `n` falls back to `N_MATCHES = 7`.

```python
print("absent  ->", rt._state_cell("absent", None))

running = {"n_folds_done": 4, "folds_missing": ["J03WQQ", "J03WR9", "J03WPY"]}
print("partial ->", rt._state_cell("partial", running))
print("partial, block without counts ->", rt._state_cell("partial", {}))

state, m = rt.model_state(rt.lomo_variant(res, "rawclock"), "tabpfn_full")
print("real: tabpfn_full on rawclock ->", rt._state_cell(state, m))
```

Output:

```text
absent  -> not yet run
partial -> running: 4 of 7 folds
partial, block without counts -> running: 0 of 7 folds
real: tabpfn_full on rawclock -> not yet run
```

**Used by:** [`_status_note`](#u-status-note), [`block_lomo_table`](#block-lomo-table), [`block_variants_table`](#block-variants-table),
[`block_per_class_table`](#block-per-class-table).

**Watch out:** the function only distinguishes `"absent"` from everything else. Called with
`"complete"` it would answer "running: 7 of 7 folds"; the callers never do that.

---

<a id="u-class-f1"></a>

## `_class_f1`

*function, internal helper* · [`readme_tables.py:258`](../../src/tracking_events/readme_tables.py#L258)

```python
def _class_f1(m: Json, level: str, cls: str | None) -> tuple[Any, Any]:
```

Fetches one F1 score and its 95% interval from a model block: the F1 of one class, or the
macro F1 (the average over the classes) when `cls` is `None`.

**Inputs**

- `m`: a model block, the second item returned by `model_state`.
- `level`: `"end_to_end"` (labelled events found at the right time with the right class) or
  `"candidate"` (the classifier scored on the detector's candidate moments).
- `cls`: `"pass"`, `"shot"`, `"other"`, at candidate level also `"no_event"`; `None` for macro.

**Returns** `(value, interval)`. Either part is `None` when the file does not have it.

```python
_, xgb = rt.model_state(synced, "xgboost")
e2e = xgb["end_to_end"]
print("stored macro:", e2e["macro_f1"], e2e["macro_f1_ci95"])
print("stored pass :", e2e["per_class"]["pass"]["f1"], e2e["per_class"]["pass"]["f1_ci95"])
print()
print("_class_f1(xgb, 'end_to_end', None)   ->", rt._class_f1(xgb, "end_to_end", None))
print("_class_f1(xgb, 'end_to_end', 'pass') ->", rt._class_f1(xgb, "end_to_end", "pass"))
print("_class_f1(xgb, 'candidate', 'shot')  ->", rt._class_f1(xgb, "candidate", "shot"))
print("_class_f1(xgb, 'end_to_end', 'goal') ->", rt._class_f1(xgb, "end_to_end", "goal"))
print("as a table cell:", rt.fmt_val_ci(*rt._class_f1(xgb, "end_to_end", "pass")))
```

Output:

```text
stored macro: 0.5287 [0.5094, 0.5506]
stored pass : 0.8822 [0.8709, 0.8922]

_class_f1(xgb, 'end_to_end', None)   -> (0.5287, [0.5094, 0.5506])
_class_f1(xgb, 'end_to_end', 'pass') -> (0.8822, [0.8709, 0.8922])
_class_f1(xgb, 'candidate', 'shot')  -> (0.6667, [0.6129, 0.725])
_class_f1(xgb, 'end_to_end', 'goal') -> (None, None)
as a table cell: 0.88 [0.87, 0.89]
```

**Used by:** [`_best_model`](#u-best-model), [`_pass_f1`](#u-pass-f1), [`pass_headline`](#pass-headline), [`headline_lines`](#headline-lines), [`other_headline`](#other-headline),
[`block_lomo_table`](#block-lomo-table), [`_variant_leads`](#u-variant-leads), [`block_variants_table`](#block-variants-table).

---

<a id="u-status-note"></a>

## `_status_note`

*function, internal helper* · [`readme_tables.py:264`](../../src/tracking_events/readme_tables.py#L264)

```python
def _status_note(vblock: Json | None, models: Sequence[str], cap: int) -> str:
```

Writes the italic line under a leave-one-match-out table that says whether the table is
complete. If some models have not run or are still running, it names them, so a partial table
cannot be mistaken for a final one.

**Inputs** `vblock`: a variant block from [`lomo_variant`](#lomo-variant); `models`: the models the table
lists; `cap`: the TabPFN context cap, needed for the model names.

**How it works.** It asks [`model_state`](#model-state) for every model, collects the absent ones and the
partial ones (with their fold count from [`_state_cell`](#u-state-cell)), and builds one of two sentences.

```python
wrap(rt._status_note(synced, rt.LOMO_MODELS, 3000))
print()
# the rawclock variant has no uncapped TabPFN
wrap(rt._status_note(rt.lomo_variant(res, "rawclock"), rt.LOMO_MODELS, 3000))
print()
# a hand-made run in progress: rules done, XGBoost at 4 of 7 folds, TabPFN not started
vb = {"models": {
    "rules": {"complete": True, "folds_missing": []},
    "xgboost": {"complete": False, "n_folds_done": 4, "folds_missing": ["a", "b", "c"]},
}}
wrap(rt._status_note(vb, rt.CORE_MODELS, 3000))
```

Output:

```text
*Complete: every model listed has all 7 folds.*

*Partial results; not yet run: TabPFN (full context).*

*Partial results; not yet run: TabPFN (3,000-row context); incomplete: XGBoost (running: 4 of 7
    folds).*
```

**Used by:** [`block_lomo_table`](#block-lomo-table) and [`block_per_class_table`](#block-per-class-table) (with `LOMO_MODELS` on `synced`),
[`block_variants_table`](#block-variants-table) (with `CORE_MODELS` on `rawclock`, which is why the README shows
"Complete" there although the uncapped TabPFN did not run on those labels).

---

<a id="CurveStats"></a>

## `CurveStats`

*class* · [`readme_tables.py:288`](../../src/tracking_events/readme_tables.py#L288)

```python
@dataclass
class CurveStats:
```

Everything the README says about one learning curve, computed once by [`curve_stats`](#curve-stats) and then
read by the table and the sentence builders. A learning curve shows how the score grows with
the amount of training data. There are two: `"rows"` (100, 300, 1,000, 3,000 or all training
rows) and `"matches"` (1 to 6 training matches). Each is run several times (*repeats*); every
repeat holds out one match for testing.

The statistics use only the repeats that are finished at every size for every compared model,
so all models are compared on the same splits.

| Field | Meaning |
| --- | --- |
| `curve` | `"rows"` or `"matches"` |
| `sizes` | the training sizes; on the rows curve `None` stands for "all rows" |
| `planned` | number of planned repeats (at least 10) |
| `models` | models with at least one complete repeat |
| `repeats` | numbers of the repeats that are complete for all of `models` |
| `notes` | texts such as "TabPFN: not yet run" for models left out |
| `macro` | `(model, size)` → `(mean, std)` of the candidate-level macro F1 over `repeats`; `std` is `None` with one repeat |
| `pass_f1` | the same for the F1 of the pass class |
| `rows_mean` | size → mean number of training rows actually used |
| `paired` | size → `(mean of TabPFN minus XGBoost macro F1, repeats TabPFN wins, number of repeats, std of the difference)` |
| `paired_pass` | the same for pass F1 |
| `sources` | texts saying whether numbers were quoted from the file's own summary or computed here |
| `duplicates` | size → list of `(repeat, earlier repeat it coincides with)`; only sizes that have such repeats |
| `paired_distinct` | size → `(TabPFN wins on the distinct splits, or None if not decidable; number of distinct splits)`; only sizes in `duplicates` |

```python
st = rt.curve_stats(res, "rows")
print("curve   :", st.curve, "| planned:", st.planned, "| models:", st.models)
print("sizes   :", st.sizes)
print("repeats :", st.repeats, "| notes:", st.notes)
print("macro[('tabpfn', 100)]   :", st.macro[("tabpfn", 100)])
print("pass_f1[('tabpfn', 100)] :", tuple(round(v, 4) for v in st.pass_f1[("tabpfn", 100)]))
print("rows_mean       :", st.rows_mean)
print("paired[100]     :", st.paired[100])
print("paired_pass[100]:", tuple(round(v, 4) for v in st.paired_pass[100]))
print("duplicates      :", st.duplicates)
print("paired_distinct :", st.paired_distinct)
for s in st.sources:
    wrap("source: " + s)
```

Output:

```text
curve   : rows | planned: 10 | models: ['rules', 'xgboost', 'tabpfn']
sizes   : [100, 300, 1000, 3000, None]
repeats : [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] | notes: []
macro[('tabpfn', 100)]   : (0.5005, 0.0622)
pass_f1[('tabpfn', 100)] : (0.8574, 0.0194)
rows_mean       : {100: 100.0, 300: 300.0, 1000: 1000.0, 3000: 3000.0, None: 13946.2}
paired[100]     : (0.0364, 8, 10, 0.0344)
paired_pass[100]: (0.0367, 9, 10, 0.0312)
duplicates      : {None: [(7, 0), (8, 1), (9, 2)]}
paired_distinct : {None: (3, 7)}
source: macro F1 from the file's `summary` / `paired_tabpfn_minus_xgboost` entries, which cover
    exactly these repeats
source: pass F1 computed from the per-repeat `rows`
```

Read `paired[100]` as: with 100 training rows TabPFN's macro F1 is on average 0.0364 above
XGBoost's, TabPFN is ahead in 8 of the 10 repeats, and the difference has a standard deviation
of 0.0344 across repeats. At "all rows" (`None`) repeats 7, 8 and 9 are exact copies of
repeats 0, 1 and 2, which leaves 7 distinct splits, of which TabPFN wins 3.

All fields except the first three have empty defaults, so a `CurveStats` can be built by hand
for tests and examples:

```python
empty = rt.CurveStats(curve="matches", sizes=[1, 2], planned=10)
print(empty.models, empty.repeats, empty.macro, empty.paired)
```

Output:

```text
[] [] {} {}
```

**Used by:** created by [`curve_stats`](#curve-stats); read by [`split_counts`](#split-counts), [`duplicate_note`](#duplicate-note), [`reach_size`](#reach-size),
[`compare_sizes`](#compare-sizes), [`curve_pattern`](#curve-pattern), [`_cap_matches`](#u-cap-matches), [`_wins`](#u-wins), [`_distinct_clause`](#u-distinct-clause),
[`_macro_sentence`](#u-macro-sentence), [`_pass_sentence`](#u-pass-sentence), [`data_efficiency_line`](#data-efficiency-line), [`block_learning_curve_table`](#block-learning-curve-table).

---

<a id="u-record-identity"></a>

## `_record_identity`

*function, internal helper* · [`readme_tables.py:324`](../../src/tracking_events/readme_tables.py#L324)

```python
def _record_identity(row: Json) -> tuple[tuple[str, str], ...]:
```

Turns one learning-curve record (one model, one repeat, one training size) into a value that
can be compared and used as a dict key, leaving out the two fields that only describe the run:
`repeat` and `fit_seconds` (the set `RUN_ONLY_FIELDS`). Two records with the same identity
have the same held-out match, the same training size, the same seed and exactly the same
stored scores.

**Returns** a tuple of `(field name, value as JSON text)` pairs, sorted by field name.

```python
a = {"repeat": 0, "test_match": "J03WR9", "n_train_rows": 13923, "macro_f1": 0.6638, "fit_seconds": 30.4}
b = {"repeat": 7, "test_match": "J03WR9", "n_train_rows": 13923, "macro_f1": 0.6638, "fit_seconds": 34.0}
c = {"repeat": 8, "test_match": "J03WQQ", "n_train_rows": 13835, "macro_f1": 0.6797, "fit_seconds": 27.0}

print("identity of a:", rt._record_identity(a))
print("a and b identical:", rt._record_identity(a) == rt._record_identity(b))
print("a and c identical:", rt._record_identity(a) == rt._record_identity(c))
```

Output:

```text
identity of a: (('macro_f1', '0.6638'), ('n_train_rows', '13923'), ('test_match', '"J03WR9"'))
a and b identical: True
a and c identical: False
```

`a` and `b` differ only in the repeat number and the fit time, so they count as the same.

**Used by:** [`duplicate_repeats`](#duplicate-repeats).

---

<a id="duplicate-repeats"></a>

## `duplicate_repeats`

*function* · [`readme_tables.py:330`](../../src/tracking_events/readme_tables.py#L330)

```python
def duplicate_repeats(
    records: Mapping[str, Mapping[int, Json]], repeats: Sequence[int]
) -> list[tuple[int, int]]:
```

Finds repeats of a learning curve that are exact copies of an earlier repeat. This happens
because there are only 7 matches. A repeat that trains on all six other matches is
fully determined by the match it holds out, so of 10 repeats at least three must redo an
earlier split at the full-data size. In the committed results repeats 7, 8 and 9 hold out the
same matches as repeats 0, 1 and 2. Counting them as extra evidence would overstate how often
one model beats the other, so the README discloses them and counts each distinct split once.

**Inputs**

- `records`: `records[model][repeat]` is the record of that model and repeat, for one curve
  and one training size.
- `repeats`: the repeat numbers to look at.

**Returns** a list of `(repeat, earlier repeat)` pairs, in order of the later repeat.

**How it works.** It goes through the repeats in ascending order. For each one it builds a key
from the identities of the records of *all* models ([`_record_identity`](#u-record-identity), which ignores `repeat`
and `fit_seconds`). If the key was seen before, the repeat is paired with the first repeat
that had it. A repeat that some model does not have is skipped.

By hand, with one model `m`:

```python
rec = {"test_match": "A", "n_train_rows": 10, "macro_f1": 0.5, "fit_seconds": 1.0}
records = {"m": {
    0: rec,
    1: dict(rec, test_match="B"),     # another held-out match
    2: dict(rec, macro_f1=0.6),       # another score
    3: dict(rec, fit_seconds=9.0),    # only the wall time differs
}}
print("one model :", rt.duplicate_repeats(records, [0, 1, 2, 3]))

two = {"a": {0: rec, 1: dict(rec)}, "b": {0: rec, 1: dict(rec, macro_f1=0.7)}}
print("two models:", rt.duplicate_repeats(two, [0, 1]))
```

Output:

```text
one model : [(3, 0)]
two models: []
```

Repeat 3 equals repeat 0 apart from the wall time, so it is reported. In the second call model
`a` is identical in both repeats but model `b` is not, and one differing model is enough to
keep the repeat.

On the real file, for the curve by matches at 5 training matches:

```python
rows = res.get("curve")["variants"]["synced"]["rows"]
records = {}
for r in rows:
    if r["curve"] == "matches" and r["size"] == 5:
        records.setdefault(r["model"], {})[r["repeat"]] = r

print("repeat  held-out  train rows  XGBoost F1  TabPFN F1")
for rep in [0, 1, 2, 7, 8, 9]:
    x, t = records["xgboost"][rep], records["tabpfn"][rep]
    print(f"{rep:>6}  {x['test_match']:>8}  {x['n_train_rows']:>10}  {x['macro_f1']:>10}  {t['macro_f1']:>9}")

print("duplicate_repeats ->", rt.duplicate_repeats(records, range(10)))
```

Output:

```text
repeat  held-out  train rows  XGBoost F1  TabPFN F1
     0    J03WR9       11800      0.6726     0.6416
     1    J03WQQ       11497      0.6727     0.6763
     2    J03WN1       11798      0.6382     0.6299
     7    J03WR9       11800      0.6726     0.6416
     8    J03WQQ       11712      0.6748     0.6737
     9    J03WN1       11800      0.6381     0.6027
duplicate_repeats -> [(7, 0)]
```

Repeats 7, 8 and 9 hold out the same matches as 0, 1 and 2. Repeat 7 has the same number of
training rows (11,800) and the same scores as repeat 0 for every model: it evidently drew the
same five training matches, and is reported. Repeats 8 and 9 have other row counts and other
scores than repeats 1 and 2, so they are different splits and stay.

**Used by:** [`curve_stats`](#curve-stats), once per training size.

**Watch out:** the records do not list the training matches. Equality of every stored field is
the strongest test the file allows.

---

<a id="u-mean-std"></a>

## `_mean_std`

*function, internal helper* · [`readme_tables.py:352`](../../src/tracking_events/readme_tables.py#L352)

```python
def _mean_std(values: Sequence[float]) -> tuple[float, float | None]:
```

Returns the mean and the sample standard deviation (divisor n − 1) of a list of numbers. With
a single value there is no spread to measure, and the standard deviation is `None`; the table
then prints the mean without "± ...".

```python
mean, std = rt._mean_std([0.60, 0.62, 0.67])
print("three values:", round(mean, 4), round(std, 4))
print("one value   :", rt._mean_std([0.60]))
```

Output:

```text
three values: 0.63 0.0361
one value   : (0.6, None)
```

For the three values the mean is 0.63 and the deviations are −0.03, −0.01 and +0.04, so the
standard deviation is sqrt((0.0009 + 0.0001 + 0.0016) / 2) = 0.0361.

**Used by:** [`curve_stats`](#curve-stats) (per-size means of macro F1 and pass F1, and of the differences
between TabPFN and XGBoost).

**Watch out:** an empty list raises `statistics.StatisticsError`. [`curve_stats`](#curve-stats) only calls it
with at least one repeat.

---

<a id="u-row-size"></a>

## `_row_size`

*function, internal helper* · [`readme_tables.py:358`](../../src/tracking_events/readme_tables.py#L358)

```python
def _row_size(row: Json, curve: str) -> int | None:
```

Reads the training size a learning-curve record belongs to. Records written by the current
code carry it in the field `size`. For records without that field the size is taken from
`n_train_matches` on the matches curve and from `n_train_rows_requested` on the rows curve.
On the rows curve the size `None` means "all rows".

```python
row = res.get("curve")["variants"]["synced"]["rows"][0]
print({k: row[k] for k in ["curve", "size", "n_train_rows_requested", "n_train_matches"]})
print("real record              ->", rt._row_size(row, "rows"))

print("no 'size', matches curve ->", rt._row_size({"n_train_matches": 4}, "matches"))
print("no 'size', rows curve    ->", rt._row_size({"n_train_rows_requested": 300.0}, "rows"))
print("all rows                 ->", rt._row_size({"n_train_rows_requested": None}, "rows"))
```

Output:

```text
{'curve': 'rows', 'size': 100, 'n_train_rows_requested': 100, 'n_train_matches': 6}
real record              -> 100
no 'size', matches curve -> 4
no 'size', rows curve    -> 300
all rows                 -> None
```

**Used by:** [`curve_stats`](#curve-stats), to index the records by size.

---

<a id="curve-stats"></a>

## `curve_stats`

*function* · [`readme_tables.py:368`](../../src/tracking_events/readme_tables.py#L368)

```python
def curve_stats(res: Results, curve: str, variant: str = "synced") -> CurveStats | None:
```

Computes the per-size statistics of one learning curve from `learning_curve.json` and returns
them as a [`CurveStats`](#CurveStats). This is the single place where learning-curve numbers are derived: the
learning-curve table, the "data efficiency" headline bullet and the repeats-won labels in the
figures all read its result, so they cannot disagree.

**Inputs** `res`: the result files; `curve`: `"rows"` or `"matches"`; `variant`: the label
variant, `"synced"` by default.

**Returns** `None` if there is no `learning_curve.json`. Otherwise a [`CurveStats`](#CurveStats); if no
repeat is usable, its `repeats` list is empty and the statistics dicts are empty.

**How it works.**

1. Read the planned sizes of the curve and the number of planned repeats (never less than
   `PLAN_REPEATS = 10`).
2. Take the per-repeat records (`rows`) of this curve and index them by model, repeat and
   size.
3. For each of the three core models, find its *complete* repeats: those with a record at
   every planned size. A model with none is left out and noted ("TabPFN: no complete repeat
   yet" or "TabPFN: not yet run").
4. `repeats` = the repeats complete for *every* model that is left. Only these are used.
5. For every size and model: mean and std of the macro F1 over those repeats. The file has
   its own `summary` entries; one is quoted only if its count `n` equals the number of repeats
   used here, otherwise the mean is computed from the records. Pass F1 is always computed from
   the records.
6. For every size: the mean number of training rows, and the repeats that coincide with an
   earlier one ([`duplicate_repeats`](#duplicate-repeats)).
7. If both TabPFN and XGBoost are present: the difference TabPFN minus XGBoost per repeat, its
   mean and std, and in how many repeats TabPFN is ahead. The file's own
   `paired_tabpfn_minus_xgboost` entry is quoted under the same count rule. Where repeats
   coincide, [`_distinct_wins`](#u-distinct-wins) also counts the wins on the distinct splits.

**The input.** The real file has 330 records: 3 models × 10 repeats × (5 + 6) sizes.

```python
lc = res.get("curve")
rows = lc["variants"]["synced"]["rows"]
print("sizes          :", lc["sizes"])
print("repeats_planned:", lc["repeats_planned"], "| records:", len(rows))
print("one record     :", {k: rows[0][k] for k in ["model", "curve", "repeat", "size", "test_match"]})
print("                ", {k: rows[0][k] for k in ["n_train_rows", "macro_f1", "f1_pass", "fit_seconds"]})
```

Output:

```text
sizes          : {'rows': [100, 300, 1000, 3000, None], 'matches': [1, 2, 3, 4, 5, 6]}
repeats_planned: 10 | records: 330
one record     : {'model': 'rules', 'curve': 'rows', 'repeat': 0, 'size': 100, 'test_match': 'J03WR9'}
                 {'n_train_rows': 100, 'macro_f1': 0.5891, 'f1_pass': 0.8146, 'fit_seconds': 0.0213}
```

**One size by hand.** The ten macro F1 values of XGBoost and TabPFN at 100 training rows, and
their differences:

```python
def per_repeat(model, size):   # macro F1 of one model at one size, ordered by repeat
    return [r["macro_f1"] for r in sorted(rows, key=lambda r: r["repeat"])
            if r["curve"] == "rows" and r["model"] == model and r["size"] == size]

xgb, tab = per_repeat("xgboost", 100), per_repeat("tabpfn", 100)
diff = [t - x for t, x in zip(tab, xgb)]
print("XGBoost:", " ".join(f"{v:.4f}" for v in xgb))
print("TabPFN :", " ".join(f"{v:.4f}" for v in tab))
print("diff   :", " ".join(f"{v:+.3f}" for v in diff))
print("mean XGBoost:", round(sum(xgb) / 10, 4), "| mean TabPFN:", round(sum(tab) / 10, 4))
print("mean diff   :", round(sum(diff) / 10, 4), "| TabPFN ahead in", sum(d > 0 for d in diff), "of 10")
```

Output:

```text
XGBoost: 0.4610 0.5696 0.4252 0.4246 0.4722 0.4515 0.4596 0.4742 0.4678 0.4362
TabPFN : 0.5115 0.6369 0.4357 0.4506 0.5245 0.4338 0.5503 0.5104 0.4580 0.4936
diff   : +0.050 +0.067 +0.010 +0.026 +0.052 -0.018 +0.091 +0.036 -0.010 +0.057
mean XGBoost: 0.4642 | mean TabPFN: 0.5005
mean diff   : 0.0363 | TabPFN ahead in 8 of 10
```

The mean difference computed from these records is 0.0363. The records are stored with 4
decimals; the file's own paired entry was computed before rounding and says 0.0364.

**The result** holds the same numbers:

```python
st = rt.curve_stats(res, "rows")
print("models:", st.models, "| repeats:", st.repeats)
print("macro[('xgboost', 100)]:", st.macro[("xgboost", 100)])
print("macro[('tabpfn', 100)] :", st.macro[("tabpfn", 100)])
print("paired[100]            :", st.paired[100], " (mean diff, wins, repeats, std)")
print("rows_mean              :", st.rows_mean)
print("duplicates             :", st.duplicates)
print("paired_distinct        :", st.paired_distinct)
print("paired[None]           :", st.paired[None])
```

Output:

```text
models: ['rules', 'xgboost', 'tabpfn'] | repeats: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
macro[('xgboost', 100)]: (0.4642, 0.0413)
macro[('tabpfn', 100)] : (0.5005, 0.0622)
paired[100]            : (0.0364, 8, 10, 0.0344)  (mean diff, wins, repeats, std)
rows_mean              : {100: 100.0, 300: 300.0, 1000: 1000.0, 3000: 3000.0, None: 13946.2}
duplicates             : {None: [(7, 0), (8, 1), (9, 2)]}
paired_distinct        : {None: (3, 7)}
paired[None]           : (-0.0091, 3, 10, 0.0178)
```

All ten repeats are complete for all three models, so the file's own `summary` and paired
entries cover exactly the repeats used and are quoted. At all rows (`None`) TabPFN is on
average 0.0091 below XGBoost and wins 3 of 10 repeats; repeats 7, 8 and 9 are copies of 0, 1
and 2, and on the 7 distinct splits TabPFN still wins 3.

**A partial run**, built by hand with two sizes. TabPFN's third repeat stopped after the first
size:

```python
def tiny_curve(f1, sizes=(100, 300)):
    """A miniature learning_curve.json for the rows curve. f1[model] has one list per repeat
    with one macro F1 per size; a shorter list is an unfinished repeat."""
    recs = [{"model": m, "curve": "rows", "repeat": rep, "size": s, "n_train_rows": s,
             "test_match": f"M{rep}", "macro_f1": v, "f1_pass": v}
            for m, reps in f1.items() for rep, vals in enumerate(reps) for s, v in zip(sizes, vals)]
    return {"repeats_planned": 3, "sizes": {"rows": list(sizes)},
            "variants": {"synced": {"rows": recs, "summary": []}}}

small = tiny_curve({
    "rules":   [[0.58, 0.58], [0.59, 0.59], [0.57, 0.57]],
    "xgboost": [[0.50, 0.60], [0.52, 0.62], [0.54, 0.64]],
    "tabpfn":  [[0.55, 0.59], [0.56, 0.63], [0.60]],
})
st = rt.curve_stats(rt.Results({"curve": small}), "rows")
r4 = lambda t: tuple(None if v is None else round(v, 4) for v in t)
print("repeats used:", st.repeats, "of", st.planned, "planned")
print("xgboost at 100:", r4(st.macro[("xgboost", 100)]), " (0.50 and 0.52; 0.54 is not used)")
print("paired[100]   :", r4(st.paired[100]))
print("paired[300]   :", r4(st.paired[300]))
for s in st.sources:
    print("source        :", s)
```

Output:

```text
repeats used: [0, 1] of 10 planned
xgboost at 100: (0.51, 0.0141)  (0.50 and 0.52; 0.54 is not used)
paired[100]   : (0.045, 2, 2, 0.0071)
paired[300]   : (0.0, 1, 2, 0.0141)
source        : macro F1 computed from the per-repeat `rows`
source        : pass F1 computed from the per-repeat `rows`
```

Repeat 2 is dropped for all models because TabPFN did not finish it. At 300 rows the two
differences are −0.01 and +0.01: the mean is 0 and TabPFN wins 1 of 2. The planned count is
10 although the file says 3, because the project's plan asks for 10.

The file's own summary is quoted only when it covers the same number of repeats:

```python
vb = small["variants"]["synced"]
vb["summary"] = [{"model": "xgboost", "curve": "rows", "size": 100,
                  "macro_f1_mean": 0.9, "macro_f1_std": 0.0, "n": 3}]
st = rt.curve_stats(rt.Results({"curve": small}), "rows")
print("summary over 3 repeats, 2 used -> computed:", r4(st.macro[("xgboost", 100)]))

vb["summary"][0]["n"] = 2
st = rt.curve_stats(rt.Results({"curve": small}), "rows")
print("summary over 2 repeats, 2 used -> quoted  :", r4(st.macro[("xgboost", 100)]))
```

Output:

```text
summary over 3 repeats, 2 used -> computed: (0.51, 0.0141)
summary over 2 repeats, 2 used -> quoted  : (0.9, 0.0)
```

Models that cannot be compared are left out and named:

```python
one = tiny_curve({"rules": [[0.58, 0.58]], "xgboost": [[0.50, 0.60]], "tabpfn": [[0.55]]})
st = rt.curve_stats(rt.Results({"curve": one}), "rows")
print("models:", st.models, "| repeats:", st.repeats, "| notes:", st.notes)
print("paired:", st.paired, " (no TabPFN, so no TabPFN minus XGBoost)")

nothing = tiny_curve({"rules": [[0.58]]})
st = rt.curve_stats(rt.Results({"curve": nothing}), "rows")
print("models:", st.models, "| repeats:", st.repeats)
print("notes :", st.notes)

print("no learning_curve.json ->", rt.curve_stats(rt.Results({}), "rows"))
```

Output:

```text
models: ['rules', 'xgboost'] | repeats: [0] | notes: ['TabPFN: no complete repeat yet']
paired: {}  (no TabPFN, so no TabPFN minus XGBoost)
models: [] | repeats: []
notes : ['Rules: no complete repeat yet', 'XGBoost: not yet run', 'TabPFN: not yet run']
no learning_curve.json -> None
```

**Used by:** [`headline_lines`](#headline-lines), [`block_learning_curve_table`](#block-learning-curve-table), [`curve_split_counts`](#curve-split-counts),
[`curve_coinciding_repeats`](#curve-coinciding-repeats).

**Watch out:** a model without any complete repeat is removed from the comparison; it does not
empty the set of repeats for the others. The file's summary is matched by its *count* of
repeats, not by the list of repeat numbers.

---

<a id="u-distinct-wins"></a>

## `_distinct_wins`

*function, internal helper* · [`readme_tables.py:478`](../../src/tracking_events/readme_tables.py#L478)

```python
def _distinct_wins(
    by_model: Mapping[str, Mapping[int, Mapping[int | None, Json]]],
    size: int | None,
    wins: int,
    n: int,
    dropped: Sequence[int],
    wins_from_json: bool,
) -> tuple[int | None, int]:
```

Counts in how many *distinct* train/test splits TabPFN beats XGBoost at one training size,
when some repeats are exact copies of earlier ones. It starts from the count over all repeats
and subtracts the wins among the copies.

**Inputs**

- `by_model`: `by_model[model][repeat][size]` is the record of that point (only its `macro_f1`
  is read).
- `size`: the training size looked at.
- `wins`, `n`: TabPFN's wins and the number of repeats, counted over all repeats.
- `dropped`: the repeats that copy an earlier one (from [`duplicate_repeats`](#duplicate-repeats)).
- `wins_from_json`: `True` if `wins` was quoted from the file's own paired entry, which was
  counted on full-precision scores; `False` if it was counted here from the stored records.

**Returns** `(wins on distinct splits, number of distinct splits)`. The first item is `None`
when it cannot be derived.

**How it works.** For each dropped repeat it compares the two stored macro F1 values. If
TabPFN's is larger, one win is subtracted. The records store 4 decimals. A strict difference
at 4 decimals is also a strict difference at full precision, so that case is safe. A *tie* at
4 decimals is not: the file's full-precision count may or may not have counted that repeat as
a win. So with `wins_from_json=True` a tie makes the answer `None`. With
`wins_from_json=False` the count itself treated the tie as "no win", and nothing is
subtracted.

```python
def by_model(tab, xgb):   # one size (None = all rows); list position = repeat number
    return {"tabpfn": {r: {None: {"macro_f1": v}} for r, v in enumerate(tab)},
            "xgboost": {r: {None: {"macro_f1": v}} for r, v in enumerate(xgb)}}

# Repeat 3 is a copy of repeat 0. TabPFN wins repeats 0, 2 and 3: 3 of 4.
bm = by_model(tab=[0.66, 0.60, 0.64, 0.66], xgb=[0.65, 0.63, 0.62, 0.65])
print("copy is a TabPFN win  ->", rt._distinct_wins(bm, None, 3, 4, [3], True))

# The copy is an XGBoost win: nothing to subtract.
bm = by_model(tab=[0.64, 0.60, 0.64, 0.64], xgb=[0.65, 0.63, 0.62, 0.65])
print("copy is an XGBoost win->", rt._distinct_wins(bm, None, 1, 4, [3], True))

# The copy is a tie at 4 decimals.
bm = by_model(tab=[0.65, 0.60, 0.64, 0.65], xgb=[0.65, 0.63, 0.62, 0.65])
print("tie, count from file  ->", rt._distinct_wins(bm, None, 3, 4, [3], True))
print("tie, count from rows  ->", rt._distinct_wins(bm, None, 1, 4, [3], False))
```

Output:

```text
copy is a TabPFN win  -> (2, 3)
copy is an XGBoost win-> (1, 3)
tie, count from file  -> (None, 3)
tie, count from rows  -> (1, 3)
```

In the first call 3 wins of 4 repeats become 2 wins of 3 distinct splits. In the third call
the stored scores of the copied repeat are equal. The file's count was made on unrounded
scores, where that repeat may or may not have been a narrow TabPFN win, so the function does
not know whether to subtract it and answers `None`.

On the real file at all rows, repeats 7, 8 and 9 are copies and XGBoost is ahead in each of
them, so the 3 wins of 10 repeats stay 3 wins of 7 distinct splits:

```python
rows = res.get("curve")["variants"]["synced"]["rows"]
for rep in [7, 8, 9]:
    f1 = {r["model"]: r["macro_f1"] for r in rows
          if r["curve"] == "rows" and r["size"] is None and r["repeat"] == rep}
    print(f"repeat {rep}: TabPFN {f1['tabpfn']}  XGBoost {f1['xgboost']}")
st = rt.curve_stats(res, "rows")
print("paired[None]:", st.paired[None], "-> paired_distinct[None]:", st.paired_distinct[None])
```

Output:

```text
repeat 7: TabPFN 0.6468  XGBoost 0.6638
repeat 8: TabPFN 0.65  XGBoost 0.6797
repeat 9: TabPFN 0.6287  XGBoost 0.6331
paired[None]: (-0.0091, 3, 10, 0.0178) -> paired_distinct[None]: (3, 7)
```

**Used by:** [`curve_stats`](#curve-stats), which stores the result in `CurveStats.paired_distinct`.

---

<a id="split-counts"></a>

## `split_counts`

*function* · [`readme_tables.py:507`](../../src/tracking_events/readme_tables.py#L507)

```python
def split_counts(st: CurveStats, size: int | None) -> tuple[int, int]:
```

Answers "in how many splits does TabPFN beat XGBoost at this training size, out of how many?"
in the way the README counts it. Where repeats coincide and the outcome is known, each distinct
split is counted once. Everywhere else every repeat is counted.

**Inputs** `st`: a [`CurveStats`](#CurveStats); `size`: one of its sizes (`None` = all rows).

**Returns** `(TabPFN wins, number of splits counted)`.

**How it works.** If `st.paired_distinct` has an entry for the size and its win count is not
`None`, that entry is returned. Otherwise the wins and the number of repeats from
`st.paired[size]`.

```python
st = rt.curve_stats(res, "rows")
for size in st.sizes:
    print(f"{rt.size_label('rows', size):>10}: all repeats {st.paired[size][1]} of {st.paired[size][2]}"
          f" | distinct {st.paired_distinct.get(size)} | split_counts -> {rt.split_counts(st, size)}")
```

Output:

```text
  100 rows: all repeats 8 of 10 | distinct None | split_counts -> (8, 10)
  300 rows: all repeats 8 of 10 | distinct None | split_counts -> (8, 10)
1,000 rows: all repeats 6 of 10 | distinct None | split_counts -> (6, 10)
3,000 rows: all repeats 7 of 10 | distinct None | split_counts -> (7, 10)
  all rows: all repeats 3 of 10 | distinct (3, 7) | split_counts -> (3, 7)
```

Only "all rows" has coinciding repeats, so only there the answer changes from "3 of 10" to
"3 of 7".

When the stored scores cannot decide the outcome of a copied repeat (see [`_distinct_wins`](#u-distinct-wins)),
the function falls back to counting every repeat:

```python
undecided = rt.CurveStats(curve="rows", sizes=[None], planned=10)
undecided.paired[None] = (-0.001, 4, 10, 0.02)
undecided.paired_distinct[None] = (None, 7)
print(rt.split_counts(undecided, None))
```

Output:

```text
(4, 10)
```

**Used by:** [`curve_split_counts`](#curve-split-counts) and [`_wins`](#u-wins) (the "29 of 40 repeats won" counts of the
data-efficiency bullet).

**Watch out:** raises `KeyError` for a size that is not in `st.paired`, which is the case
whenever TabPFN or XGBoost has no complete repeat.

---

<a id="SplitCounts"></a>

## `SplitCounts`

*class* · [`readme_tables.py:517`](../../src/tracking_events/readme_tables.py#L517)

```python
@dataclass(frozen=True)
class SplitCounts:
```

The repeats-won count of one learning-curve size in a form made for other modules: how often
TabPFN beat XGBoost, out of how many splits, and how that count treats repeated splits. It is
a frozen dataclass, a plain record.

| Field | Meaning |
| --- | --- |
| `wins` | splits in which TabPFN's macro F1 is above XGBoost's, as [`split_counts`](#split-counts) counts them |
| `n` | number of splits counted in `wins` |
| `n_repeats` | number of repeats behind the stored means (copies included) |
| `n_coinciding` | repeats that are a copy of an earlier repeat (0 if none) |
| `decided` | `False` if there are copies whose outcome the stored scores do not decide; then `wins` and `n` count every repeat |

```python
counts = rt.curve_split_counts(res.get("curve"), "matches")
print("5 matches:", counts[5])
print("1 match  :", counts[1])
c = counts[5]
print(f"label for a figure: '{c.wins} of {c.n}" + (" distinct'" if c.n_coinciding else "'"))
```

Output:

```text
5 matches: SplitCounts(wins=4, n=9, n_repeats=10, n_coinciding=1, decided=True)
1 match  : SplitCounts(wins=9, n=10, n_repeats=10, n_coinciding=0, decided=True)
label for a figure: '4 of 9 distinct'
```

At 5 matches one of the 10 repeats is a copy, so 9 splits are counted and TabPFN wins 4.

**Used by:** built by [`curve_split_counts`](#curve-split-counts); read by [`visualize.curve_split_counts`](visualize.md#curve-split-counts), which
feeds the "repeats won" labels of the paired-difference figure.

---

<a id="curve-split-counts"></a>

## `curve_split_counts`

*function* · [`readme_tables.py:527`](../../src/tracking_events/readme_tables.py#L527)

```python
def curve_split_counts(
    curve_json: Json | None, curve: str, variant: str = "synced"
) -> dict[int | None, SplitCounts]:
```

Gives, for every training size of one learning curve, the repeats-won counts exactly as the
README's learning-curve table shows them. It exists so that the figures can print the same
counts without repeating the rules about complete repeats and repeated splits.

**Inputs** `curve_json`: the parsed `learning_curve.json` (or `None`); `curve`: `"rows"` or
`"matches"`; `variant`: label variant, `"synced"` by default.

**Returns** a dict from size to [`SplitCounts`](#SplitCounts). It is empty when there is no file or when
TabPFN and XGBoost have no common complete repeat.

**How it works.** It wraps the dict in a [`Results`](#Results), calls [`curve_stats`](#curve-stats), and for every size in
`st.paired` combines [`split_counts`](#split-counts) with the number of coinciding repeats.

```python
counts = rt.curve_split_counts(res.get("curve"), "matches")
print("size  wins  n  n_repeats  n_coinciding  decided")
for size, c in counts.items():
    print(f"{size:>4}  {c.wins:>4} {c.n:>2}  {c.n_repeats:>9}  {c.n_coinciding:>12}  {c.decided}")

print("no file ->", rt.curve_split_counts(None, "matches"))
```

Output:

```text
size  wins  n  n_repeats  n_coinciding  decided
   1     9 10         10             0  True
   2     3 10         10             0  True
   3     2 10         10             0  True
   4     3 10         10             0  True
   5     4  9         10             1  True
   6     3  7         10             3  True
no file -> {}
```

Compare with the README column "Repeats won by TabPFN": 9 of 10, 3 of 10, 2 of 10, 3 of 10,
4 of 9 distinct, 3 of 7 distinct.

**Used by:** [`visualize.curve_split_counts`](visualize.md#curve-split-counts).

---

<a id="curve-coinciding-repeats"></a>

## `curve_coinciding_repeats`

*function* · [`readme_tables.py:546`](../../src/tracking_events/readme_tables.py#L546)

```python
def curve_coinciding_repeats(
    curve_json: Json | None, curve: str, variant: str = "synced"
) -> dict[int | None, list[tuple[int, int]]]:
```

Lists, for one learning curve, the repeats that are exact copies of an earlier repeat, per
training size. Sizes without such repeats are left out. It is the public way for other modules
to get `CurveStats.duplicates` from the parsed `learning_curve.json`.

**Returns** a dict from size to a list of `(repeat, earlier repeat it coincides with)`.

```python
lc = res.get("curve")
print("rows    ->", rt.curve_coinciding_repeats(lc, "rows"))
print("matches ->", rt.curve_coinciding_repeats(lc, "matches"))
print("no file ->", rt.curve_coinciding_repeats(None, "rows"))
```

Output:

```text
rows    -> {None: [(7, 0), (8, 1), (9, 2)]}
matches -> {5: [(7, 0)], 6: [(7, 0), (8, 1), (9, 2)]}
no file -> {}
```

On the rows curve only the "all rows" size (`None`) has copies. On the matches curve, 6
matches is the same full-data situation, and at 5 matches repeat 7 happened to draw the same
five training matches as repeat 0.

**Used by:** [`visualize.coinciding_sizes`](visualize.md#coinciding-sizes), which turns the sizes into labels for a figure note.

---

<a id="u-int-list"></a>

## `_int_list`

*function, internal helper* · [`readme_tables.py:555`](../../src/tracking_events/readme_tables.py#L555)

```python
def _int_list(values: Sequence[int]) -> str:
```

Writes a list of integers as an English enumeration, by converting each to text and handing
them to [`_join`](#u-join).

```python
print(rt._int_list([7, 8, 9]))
print(rt._int_list([7, 0]))
print(rt._int_list([7]))
```

Output:

```text
7, 8 and 9
7 and 0
7
```

**Used by:** [`duplicate_note`](#duplicate-note) ("repeats 7, 8 and 9 coincide with repeats 0, 1 and 2").

---

<a id="duplicate-note"></a>

## `duplicate_note`

*function* · [`readme_tables.py:559`](../../src/tracking_events/readme_tables.py#L559)

```python
def duplicate_note(st: CurveStats, size: int | None, tab: str) -> str:
```

Writes the footnote sentence that discloses repeated splits at one training size of a learning
curve: which repeats are copies of which, how many distinct splits remain, how many of those
TabPFN wins, and that the means in the table still include the copies.

**Inputs** `st`: a [`CurveStats`](#CurveStats); `size`: a size that has an entry in `st.duplicates`; `tab`:
the display name of TabPFN for the sentence.

**How it works.**

1. Take the `(repeat, earlier repeat)` pairs of the size and choose singular or plural wording.
2. State the number of distinct splits: repeats used minus copies.
3. If `st.paired_distinct` has the size: add either "TabPFN wins k of the d distinct splits"
   or, when the stored scores tie on a copy, that the outcome is not decided and all repeats
   are counted.
4. End with the reminder that mean ± std are over all repeats.

On the real results, a size with one copy and a size with three:

```python
st = rt.curve_stats(res, "matches")
print("duplicates     :", st.duplicates)
print("paired_distinct:", st.paired_distinct)
print()
wrap(rt.duplicate_note(st, 5, "TabPFN (3,000-row context)"))
print()
wrap(rt.duplicate_note(st, 6, "TabPFN (3,000-row context)"))
```

Output:

```text
duplicates     : {5: [(7, 0)], 6: [(7, 0), (8, 1), (9, 2)]}
paired_distinct: {5: (4, 9), 6: (3, 7)}

At 5 matches, repeat 7 coincides with repeat 0 (identical held-out match, training size and stored
    scores for every model), so this size has 9 distinct splits; TabPFN (3,000-row context) wins 4
    of the 9 distinct splits. The means ± std in that row are over all 10 repeats and so include the
    repeated split.

At 6 matches, repeats 7, 8 and 9 coincide with repeats 0, 1 and 2 respectively (identical held-out
    match, training size and stored scores for every model), so this size has 7 distinct splits;
    TabPFN (3,000-row context) wins 3 of the 7 distinct splits. The means ± std in that row are over
    all 10 repeats and so include the 3 repeated splits.
```

The undecided case, built by hand:

```python
st2 = rt.CurveStats(curve="rows", sizes=[100, None], planned=10, repeats=list(range(10)))
st2.duplicates[None] = [(7, 0)]
st2.paired_distinct[None] = (None, 9)
wrap(rt.duplicate_note(st2, None, "TabPFN"))
```

Output:

```text
At all rows, repeat 7 coincides with repeat 0 (identical held-out match, training size and stored
    scores for every model), so this size has 9 distinct splits; whether TabPFN wins the repeated
    split is not decided by the stored scores (the rounded scores tie), so repeats won count all 10
    repeats. The means ± std in that row are over all 10 repeats and so include the repeated split.
```

**Used by:** [`block_learning_curve_table`](#block-learning-curve-table), which joins the notes of all affected sizes into
the "*Repeated splits. ...*" line under each table.

**Watch out:** raises `KeyError` for a size without coinciding repeats.

---

<a id="size-label"></a>

## `size_label`

*function* · [`readme_tables.py:589`](../../src/tracking_events/readme_tables.py#L589)

```python
def size_label(curve: str, size: int | None, rows_mean: float | None = None) -> str:
```

Turns a training size of a learning curve into words. On the matches curve it is "1 match" or
"n matches". On the rows curve it is "1,000 rows", and the size `None` is "all rows", or
"all (13,946 rows)" when the mean number of rows is passed as `rows_mean`.

```python
print(rt.size_label("matches", 1))
print(rt.size_label("matches", 6))
print(rt.size_label("rows", 100))
print(rt.size_label("rows", 3000))
print(rt.size_label("rows", None))
print(rt.size_label("rows", None, rows_mean=13946.2))
print(rt.size_label("rows", 3000, rows_mean=3000.0), " <- rows_mean is ignored unless size is None")
```

Output:

```text
1 match
6 matches
100 rows
3,000 rows
all rows
all (13,946 rows)
3,000 rows  <- rows_mean is ignored unless size is None
```

**Used by:** [`duplicate_note`](#duplicate-note), [`_size_group`](#u-size-group), [`_start_phrase`](#u-start-phrase), [`_end_phrase`](#u-end-phrase),
[`_distinct_clause`](#u-distinct-clause), [`_sizes_list`](#u-sizes-list), [`data_efficiency_line`](#data-efficiency-line), [`block_learning_curve_table`](#block-learning-curve-table), and in
`visualize.py` by [`coinciding_sizes`](visualize.md#coinciding-sizes) and [`_paired_difference_figure`](visualize.md#u-paired-difference-figure).

---

<a id="reach-size"></a>

## `reach_size`

*function* · [`readme_tables.py:597`](../../src/tracking_events/readme_tables.py#L597)

```python
def reach_size(st: CurveStats, model: str, share: float = REACH_SHARE) -> int | None | str:
```

Finds the smallest training size at which a model already gets close to its own best score:
the first size whose mean macro F1 is at least `share` (95% by default, `REACH_SHARE`) of the
model's highest mean over all sizes. It is a simple measure of data efficiency.

**Returns** the size. On the rows curve this can be `None`, which means "all rows". The
*string* `"none"` means the model has no statistics.

```python
st = rt.curve_stats(res, "rows")
for model in ["xgboost", "tabpfn"]:
    means = [st.macro[(model, s)][0] for s in st.sizes]
    print(f"{model:8} means by size {means}")
    print(f"{'':8} 95% of the best = {0.95 * max(means):.4f}  -> reach_size = {rt.reach_size(st, model)}")
print("rules    ->", rt.reach_size(st, "rules"), "(flat curve: within 95% of its best from the start)")
print("catboost ->", repr(rt.reach_size(st, "catboost")))
```

Output:

```text
xgboost  means by size [0.4642, 0.5586, 0.576, 0.6233, 0.6523]
         95% of the best = 0.6197  -> reach_size = 3000
tabpfn   means by size [0.5005, 0.5922, 0.6011, 0.6304, 0.6431]
         95% of the best = 0.6109  -> reach_size = 3000
rules    -> 100 (flat curve: within 95% of its best from the start)
catboost -> 'none'
```

XGBoost's best mean is 0.6523, 95% of it is 0.6197, and the first size at or above that is
3,000 rows (0.6233). TabPFN needs 0.6109 and also first passes it at 3,000 rows (0.6304); at
1,000 rows it has 0.6011.

A hand-made curve that only gets there with all rows:

```python
late = rt.CurveStats(curve="rows", sizes=[100, None], planned=10)
late.macro = {("xgboost", 100): (0.50, None), ("xgboost", None): (0.70, None)}
print(repr(rt.reach_size(late, "xgboost")))
```

Output:

```text
None
```

**Used by:** only the tests (`test_reach_size_rule`). No README block calls it at present.

**Watch out:** `None` (all rows) and `"none"` (no data) are different answers.

---

<a id="compare-sizes"></a>

## `compare_sizes`

*function* · [`readme_tables.py:609`](../../src/tracking_events/readme_tables.py#L609)

```python
def compare_sizes(st: CurveStats, metric: str = "macro") -> dict[str, list[int | None]]:
```

Sorts the training sizes of one learning curve into three groups: sizes where TabPFN's mean
score is above XGBoost's, below it, or level with it. The data-efficiency bullet of the README
is worded from these groups.

**Inputs** `st`: a [`CurveStats`](#CurveStats); `metric`: `"macro"` (macro F1, the default) or anything else
for the F1 of the pass class.

**Returns** a dict with the keys `"above"`, `"below"` and `"level"`, each a list of sizes in
curve order.

**How it works.** For every size it takes the mean difference TabPFN minus XGBoost from
`st.paired` (or `st.paired_pass`) and rounds it to 3 decimals. Positive is "above", negative
is "below", and a difference that rounds to 0.000 is "level". Sizes without a paired entry
are skipped.

```python
st = rt.curve_stats(res, "rows")
print("size       macro diff   pass diff")
for s in st.sizes:
    print(f"{rt.size_label('rows', s):>10} {st.paired[s][0]:>+11.4f} {st.paired_pass[s][0]:>+11.4f}")
print()
print("macro:", rt.compare_sizes(st))
print("pass :", rt.compare_sizes(st, "pass"))
```

Output:

```text
size       macro diff   pass diff
  100 rows     +0.0364     +0.0367
  300 rows     +0.0336     +0.0222
1,000 rows     +0.0251     +0.0152
3,000 rows     +0.0071     +0.0098
  all rows     -0.0091     +0.0005

macro: {'above': [100, 300, 1000, 3000], 'below': [None], 'level': []}
pass : {'above': [100, 300, 1000, 3000], 'below': [], 'level': [None]}
```

In macro F1 TabPFN is above XGBoost up to 3,000 rows and below with all rows (−0.0091). In
pass F1 the difference with all rows is +0.0005, which rounds to 0.000, so that size is
"level". This is why the README says "In pass F1 TabPFN is above or level at every size".

The curve by matches gives a pattern without a clean switch:

```python
print(rt.compare_sizes(rt.curve_stats(res, "matches")))
```

Output:

```text
{'above': [1, 5], 'below': [2, 3, 4, 6], 'level': []}
```

**Used by:** [`_macro_sentence`](#u-macro-sentence) and [`_pass_sentence`](#u-pass-sentence), the two halves of [`data_efficiency_line`](#data-efficiency-line).

## Setup for the examples in this part of the module

**Terms used in every entry below.**

- *Models.* `rules` is a hand-written rule baseline. `xgboost` and `tabpfn` are learned
  classifiers. `tabpfn` is fitted on at most 3,000 training rows (the *context cap*);
  `tabpfn_full` is the same model without the cap.
- *Leave-one-match-out (LOMO).* Each of the 7 matches is held out once. The models are trained on
  the other six and scored on the held-out one. These results are in `results/lomo_metrics.json`,
  under `variants.synced` (the main label variant).
- *F1* is a score from 0 to 1 that combines precision and recall. *Pass F1* is the F1 of the class
  "pass". *Macro F1* is the plain average of the F1 of every class.
- *End to end* scores the detected events against the labelled events of the match. *Candidate
  level* scores the classifier on the candidate rows only (a candidate is a moment the detector
  flagged as a possible ball touch).
- *95% interval.* A bootstrap interval `[low, high]`: the 14 halves of the 7 matches are resampled
  with replacement 1,000 times and the middle 95% of the recomputed values is kept. A *marginal* interval belongs to one
  model's score. A *paired* interval belongs to the **difference** between two models, computed on
  the same resampled halves. If a paired interval contains 0, the data do not show which of the
  two models is better.
- *Learning curve.* XGBoost and TabPFN are trained on growing amounts of data: by `rows`
  (100, 300, 1,000, 3,000, all rows) and by `matches` (1 to 6 training matches). Each size is
  run in 10 *repeats* with different random draws. TabPFN "wins" a repeat when its macro F1 is
  higher than XGBoost's in that repeat. The statistics per size are held in a [`CurveStats`](#CurveStats)
  object (built by [`curve_stats`](#curve-stats), described in the first part).

**Module constants defined in this part.**

| Constant | Content |
| --- | --- |
| `PAIRED_METRICS` | The four metrics of a paired comparison as `(JSON key, label)`, in the order the sentences list them: `end_to_end_pass_f1`, `end_to_end_macro_f1`, `candidate_pass_f1`, `candidate_macro_f1` |
| `PAIRED_MODELS` | The three pairs stored in the JSON: `tabpfn_minus_xgboost`, `tabpfn_full_minus_tabpfn`, `tabpfn_full_minus_xgboost`, each mapped to `(first model, second model)`. A stored difference is always first minus second |
| `PAIR_SHORT` | Short names of the two sides of each pair, used by the paired table |

The examples use the committed result files (read only) and four small builders for hand-made
inputs.

```python
import textwrap
from pathlib import Path
from tracking_events import readme_tables as rt

res = rt.load_results(Path("results"))       # the committed result files, parsed
vb = rt.lomo_variant(res, "synced")          # the leave-one-match-out block of the main labels
cap = rt._cap(res)                           # the TabPFN context cap of the run: 3000
real_rows = rt.curve_stats(res, "rows")      # learning-curve statistics, curve by rows
real_matches = rt.curve_stats(res, "matches")
README = Path("README.md").read_text(encoding="utf-8")


def show(label, text):
    """Print a long sentence wrapped at 100 characters."""
    print(textwrap.fill(f"{label}: {text}", width=100, subsequent_indent="    ",
                        break_on_hyphens=False))


def rec(difference, low, high):
    """One paired record as the JSON stores it: a difference and its 95% interval."""
    return {"difference": difference, "ci95": [low, high]}


def block(e2e_pass, e2e_macro, cand_pass, cand_macro, n_folds=7):
    """A paired block: one record per metric, and the held-out matches both models have."""
    return {"folds": [f"match {i + 1}" for i in range(n_folds)],
            "end_to_end_pass_f1": e2e_pass, "end_to_end_macro_f1": e2e_macro,
            "candidate_pass_f1": cand_pass, "candidate_macro_f1": cand_macro}


def toy_vb(scores, paired=None):
    """A minimal LOMO block. scores: {model: (end-to-end pass F1, [low, high])}.
    paired: {key of PAIRED_MODELS: record for end-to-end pass F1}."""
    models = {name: {"complete": True, "folds_missing": [],
                     "end_to_end": {"per_class": {"pass": {"f1": f1, "f1_ci95": ci}}}}
              for name, (f1, ci) in scores.items()}
    pairs = {key: {"end_to_end_pass_f1": r} for key, r in (paired or {}).items()}
    return {"dataset": {"tolerance_s": 0.5}, "models": models, "paired": pairs}


def toy_stats(curve, diffs, repeats=3):
    """Learning-curve statistics with a chosen mean difference (TabPFN minus XGBoost) per size,
    used for macro F1 and pass F1 alike. TabPFN wins every repeat where the difference is
    positive and no repeat elsewhere."""
    sizes = [100, 300, 1000, 3000, None] if curve == "rows" else [1, 2, 3, 4, 5, 6]
    st = rt.CurveStats(curve=curve, sizes=sizes, planned=10,
                       models=["rules", "xgboost", "tabpfn"], repeats=list(range(repeats)))
    for s, d in zip(sizes, diffs):
        st.paired[s] = (d, repeats if d > 0 else 0, repeats, 0.01)   # (mean, wins, n, std)
        st.paired_pass[s] = st.paired[s]
        st.rows_mean[s] = float(s or 13900) if curve == "rows" else 2300.0 * s
    return st
```

---

<a id="u-paired-verdict"></a>

## `_paired_verdict`

*function, internal helper* · [`readme_tables.py:626`](../../src/tracking_events/readme_tables.py#L626)

```python
def _paired_verdict(rec: Any) -> str | None:
```

Reads one paired record and says which of the two compared models, if any, is ahead. A *paired
record* holds the difference between two models' scores (first model minus second model) and the
95% bootstrap interval of that difference. This is the single place where the rule "an interval
that contains 0 means no clear difference" is applied; every sentence and table cell about a pair
goes through it.

**Inputs.** `rec` is a mapping with the keys `difference` (a number) and `ci95` (`[low, high]`).
Other keys are ignored.

**Returns** one of four values:

| Result | Meaning |
| --- | --- |
| `"none"` | `low <= 0 <= high`: the interval contains 0, no clear difference |
| `"a"` | the interval excludes 0 and the difference is positive: the first model is ahead |
| `"b"` | the interval excludes 0 and the difference is not positive: the second model is ahead |
| `None` | no usable record: not a mapping, no difference, or an interval that is not two finite numbers |

```python
cases = {
    "interval spans 0":     rec(0.002, -0.003, 0.006),
    "interval above 0":     rec(0.004, 0.002, 0.006),
    "interval below 0":     rec(-0.010, -0.016, -0.004),
    "low end exactly 0":    rec(0.005, 0.0, 0.010),
    "no interval stored":   {"difference": 0.004},
    "NaN in the interval":  rec(0.004, float("nan"), 0.006),
    "no record":            None,
}
for label, r in cases.items():
    print(f"{label:20} {str(r):50} -> {rt._paired_verdict(r)!r}")
```

Output:

```text
interval spans 0     {'difference': 0.002, 'ci95': [-0.003, 0.006]}     -> 'none'
interval above 0     {'difference': 0.004, 'ci95': [0.002, 0.006]}      -> 'a'
interval below 0     {'difference': -0.01, 'ci95': [-0.016, -0.004]}    -> 'b'
low end exactly 0    {'difference': 0.005, 'ci95': [0.0, 0.01]}         -> 'none'
no interval stored   {'difference': 0.004}                              -> None
NaN in the interval  {'difference': 0.004, 'ci95': [nan, 0.006]}        -> None
no record            None                                               -> None
```

The bounds are inclusive: an interval that starts exactly at 0 still counts as containing 0.

The same rule on the twelve real records of the committed run (three pairs, four metrics):

```python
for key, (first, second) in rt.PAIRED_MODELS.items():
    print(f"{first} minus {second}")
    for metric, label in rt.PAIRED_METRICS:
        r = vb["paired"][key][metric]
        verdict = rt._paired_verdict(r)
        print(f"   {label:25} {r['difference']:+.4f} {str(r['ci95']):20} -> {verdict!r}")
```

Output:

```text
tabpfn minus xgboost
   end-to-end pass F1        +0.0017 [-0.0026, 0.0059]    -> 'none'
   end-to-end macro F1       +0.0019 [-0.0214, 0.0278]    -> 'none'
   candidate-level pass F1   +0.0015 [-0.0029, 0.0061]    -> 'none'
   candidate-level macro F1  -0.0025 [-0.0255, 0.0217]    -> 'none'
tabpfn_full minus tabpfn
   end-to-end pass F1        +0.0039 [0.0016, 0.0064]     -> 'a'
   end-to-end macro F1       +0.0068 [-0.0098, 0.0228]    -> 'none'
   candidate-level pass F1   +0.0039 [0.0012, 0.0066]     -> 'a'
   candidate-level macro F1  +0.0065 [-0.0101, 0.0233]    -> 'none'
tabpfn_full minus xgboost
   end-to-end pass F1        +0.0056 [0.0022, 0.0092]     -> 'a'
   end-to-end macro F1       +0.0087 [-0.0074, 0.0275]    -> 'none'
   candidate-level pass F1   +0.0054 [0.0017, 0.0091]     -> 'a'
   candidate-level macro F1  +0.0041 [-0.0097, 0.0193]    -> 'none'
```

TabPFN with the cap and XGBoost cannot be told apart on any metric. TabPFN without the cap is
ahead of both on the two pass metrics, by about 0.004 to 0.006, and not on macro F1.

**Used by:** [`paired_sentence`](#paired-sentence), [`_paired_from`](#u-paired-from) and [`block_paired_table`](#block-paired-table) (the "Reading" column of
the paired table).

**Watch out:** once the interval excludes 0, only the sign of `difference` decides between `"a"`
and `"b"`; the interval is not consulted again. A record whose difference is exactly 0 with an
interval that excludes 0 (which a consistent bootstrap does not produce) gives `"b"`.

---

<a id="u-oriented-ci"></a>

## `_oriented_ci`

*function, internal helper* · [`readme_tables.py:662`](../../src/tracking_events/readme_tables.py#L662)

```python
def _oriented_ci(ci: Any, flip: bool) -> Any:
```

Rewrites the interval of "A minus B" as the interval of "B minus A". The JSON always stores a
pair in one fixed direction, for example full-context TabPFN minus XGBoost. When a sentence names
XGBoost as the model ahead, the reader expects a positive lead with a positive interval, so the
interval is mirrored: both ends change sign and swap places.

With `flip=False`, or when `ci` is not a pair of two finite numbers, the input is returned
unchanged.

```python
stored = [-0.016, -0.004]   # A minus B: B is ahead by 0.004 to 0.016
print("as stored          :", rt._oriented_ci(stored, flip=False))
print("read as B minus A  :", rt._oriented_ci(stored, flip=True))
print("an interval over 0 :", rt._oriented_ci([-0.003, 0.006], flip=True))
print("malformed, flip    :", rt._oriented_ci("n/a", flip=True), rt._oriented_ci([0.1], flip=True))
```

Output:

```text
as stored          : [-0.016, -0.004]
read as B minus A  : [0.004, 0.016]
an interval over 0 : [-0.006, 0.003]
malformed, flip    : n/a [0.1]
```

`[-0.016, -0.004]` becomes `[0.004, 0.016]`: the same statement seen from the other model.

**Used by:** [`paired_sentence`](#paired-sentence) (for metrics where the second model is ahead) and [`_pair_clause`](#u-pair-clause).

---

<a id="u-metric-group"></a>

## `_metric_group`

*function, internal helper* · [`readme_tables.py:670`](../../src/tracking_events/readme_tables.py#L670)

```python
def _metric_group(labels: Sequence[str]) -> str:
```

Words the list of metrics that follows "no clear difference on ...". The four metrics of a paired
comparison are two versions of pass F1 and two versions of macro F1 (end to end and candidate
level). When the list is exactly the two versions of one metric, the phrase is shortened to
"either macro F1" or "either pass F1". Any other list is written out with commas and "and".

```python
groups = [
    ["end-to-end macro F1", "candidate-level macro F1"],
    ["candidate-level pass F1", "end-to-end pass F1"],
    ["end-to-end macro F1"],
    ["end-to-end macro F1", "candidate-level pass F1"],
    ["end-to-end pass F1", "end-to-end macro F1", "candidate-level macro F1"],
]
for labels in groups:
    print(labels)
    print("   ->", repr(rt._metric_group(labels)))
```

Output:

```text
['end-to-end macro F1', 'candidate-level macro F1']
   -> 'either macro F1'
['candidate-level pass F1', 'end-to-end pass F1']
   -> 'either pass F1'
['end-to-end macro F1']
   -> 'end-to-end macro F1'
['end-to-end macro F1', 'candidate-level pass F1']
   -> 'end-to-end macro F1 and candidate-level pass F1'
['end-to-end pass F1', 'end-to-end macro F1', 'candidate-level macro F1']
   -> 'end-to-end pass F1, end-to-end macro F1 and candidate-level macro F1'
```

The order of the labels does not matter for the "either" form (second case). One macro metric
alone, or one macro and one pass metric, is listed by name.

**Used by:** [`paired_sentence`](#paired-sentence).

---

<a id="paired-sentence"></a>

## `paired_sentence`

*function* · [`readme_tables.py:679`](../../src/tracking_events/readme_tables.py#L679)

```python
def paired_sentence(
    block: Json,
    a_label: str,
    b_label: str,
    a_short: str,
    b_short: str,
    brief: bool = False,
    show_folds: bool = True,
) -> str:
```

Writes one English sentence about a paired comparison of two models, and lets the 95% intervals
decide the wording. A *paired block* holds, for each of four metrics, the difference "model A
minus model B" on the same held-out matches and the bootstrap interval of that difference. The
sentence may say "no clear difference" only where an interval contains 0, and "ahead" only where
it does not. Nothing in the wording depends on the size of the difference alone.

**Inputs**

- `block`: the paired block, for example `variants.synced.paired.tabpfn_minus_xgboost` of
  `lomo_metrics.json`. Keys: the four metric keys of `PAIRED_METRICS`, each a record with
  `difference` and `ci95`, and `folds` (the held-out matches both models have).
- `a_label`, `b_label`: full names of the two models, used in the lead-in.
- `a_short`, `b_short`: short names, used inside the sentence ("TabPFN ahead on ...").
- `brief=True`: no lead-in, and "is ahead" as the verb. For a second sentence about a pair that
  the text has already introduced.
- `show_folds=False`: leaves out how many held-out matches the pair shares.

**How it works.**

1. Each metric gets a verdict from [`_paired_verdict`](#u-paired-verdict): `"none"` (interval contains 0), `"a"`,
   `"b"`, or `None` when the record is missing. Missing metrics are dropped.
2. No metric left: the sentence is "A vs B: no paired comparison available yet."
3. Every remaining verdict is `"none"`: one sentence "A and B show no clear difference", which
   quotes the difference and interval of the first and the last metric present as evidence
   (written by the nested `dci`, in the stored direction A minus B).
4. Otherwise the metrics are grouped by verdict, in this order: those where A is ahead, those
   where B is ahead, those with no clear difference (worded by [`_metric_group`](#u-metric-group)). For a metric
   with a model ahead, the size of the lead is printed as a positive number and the interval is
   turned to the side of the model named ([`_oriented_ci`](#u-oriented-ci)), so a lead never appears with a
   negative interval.
5. The groups are joined with "; ". Without `brief`, the lead-in "A minus B, paired on the N
   held-out matches both have:" is put in front. If the block has no `folds` list it says "on the
   shared folds".

**Example on the committed results.** These are the calls [`headline_lines`](#headline-lines) makes for the bullet
"Trained on the six other matches". The four verdicts are printed first, in the order end-to-end
pass, end-to-end macro, candidate pass, candidate macro.

```python
tab = rt.model_label("tabpfn", cap)          # 'TabPFN (3,000-row context)'

pair = vb["paired"]["tabpfn_minus_xgboost"]
print("verdicts:", [rt._paired_verdict(pair[k]) for k, _ in rt.PAIRED_METRICS])
s1 = rt.paired_sentence(pair, tab, "XGBoost", "TabPFN", "XGBoost", show_folds=False)
show("sentence", s1)

full = vb["paired"]["tabpfn_full_minus_tabpfn"]
print("verdicts:", [rt._paired_verdict(full[k]) for k, _ in rt.PAIRED_METRICS])
s2 = rt.paired_sentence(full, "TabPFN (full context)", tab,
                        "the uncapped model", "the capped model", brief=True)
show("sentence", s2)
print("both sentences are in README.md:", s1 in README and s2 in README)
```

Output:

```text
verdicts: ['none', 'none', 'none', 'none']
sentence: TabPFN (3,000-row context) and XGBoost show no clear difference: the paired 95% interval
    of TabPFN minus XGBoost contains 0 for every metric (end-to-end pass F1 +0.002 [-0.003, +0.006];
    candidate-level macro F1 -0.003 [-0.025, +0.022]).
verdicts: ['a', 'none', 'a', 'none']
sentence: the uncapped model is ahead on end-to-end pass F1 by 0.004 [+0.002, +0.006] and
    candidate-level pass F1 by 0.004 [+0.001, +0.007]; no clear difference on either macro F1.
both sentences are in README.md: True
```

For the first pair all four intervals contain 0, so step 3 applies and two of the four records
are quoted. For the second pair the two pass metrics have a model ahead and the two macro metrics
do not, so step 4 produces one "ahead" group and "no clear difference on either macro F1".

**Hand-made inputs for each wording.** `none` is a record whose interval contains 0, `a_up` one
where A is ahead, `b_up` one where B is ahead (negative difference, interval below 0).

```python
none = rec(0.002, -0.003, 0.006)
a_up = rec(0.010, 0.004, 0.016)
b_up = rec(-0.010, -0.016, -0.004)

show("all contain 0", rt.paired_sentence(block(none, none, none, none), "A", "B", "a", "b"))
show("A ahead on all", rt.paired_sentence(block(a_up, a_up, a_up, a_up), "A", "B", "a", "b"))
show("mixed", rt.paired_sentence(block(a_up, none, b_up, none), "A", "B", "a", "b"))
```

Output:

```text
all contain 0: A and B show no clear difference on the 7 held-out matches both have: the paired 95%
    interval of a minus b contains 0 for every metric (end-to-end pass F1 +0.002 [-0.003, +0.006];
    candidate-level macro F1 +0.002 [-0.003, +0.006]).
A ahead on all: A minus B, paired on the 7 held-out matches both have: a ahead on end-to-end pass F1
    by 0.010 [+0.004, +0.016], end-to-end macro F1 by 0.010 [+0.004, +0.016], candidate-level pass
    F1 by 0.010 [+0.004, +0.016] and candidate-level macro F1 by 0.010 [+0.004, +0.016].
mixed: A minus B, paired on the 7 held-out matches both have: a ahead on end-to-end pass F1 by 0.010
    [+0.004, +0.016]; b ahead on candidate-level pass F1 by 0.010 [+0.004, +0.016]; no clear
    difference on either macro F1.
```

In the mixed case B is ahead on candidate-level pass F1. The stored record is
`-0.010 [-0.016, -0.004]`; the sentence prints it from B's side as `0.010 [+0.004, +0.016]`.

**Options and missing data.**

```python
blk = block(b_up, none, b_up, none)
show("default", rt.paired_sentence(blk, "A", "B", "a", "b"))
show("show_folds=False", rt.paired_sentence(blk, "A", "B", "a", "b", show_folds=False))
show("brief=True", rt.paired_sentence(blk, "A", "B", "a", "b", brief=True))
blk3 = block(b_up, none, b_up, none, n_folds=3)
show("3 shared matches", rt.paired_sentence(blk3, "A", "B", "a", "b"))
show("one metric only", rt.paired_sentence({"end_to_end_pass_f1": none}, "A", "B", "a", "b"))
show("no record at all", rt.paired_sentence({}, "A", "B", "a", "b"))
```

Output:

```text
default: A minus B, paired on the 7 held-out matches both have: b ahead on end-to-end pass F1 by
    0.010 [+0.004, +0.016] and candidate-level pass F1 by 0.010 [+0.004, +0.016]; no clear
    difference on either macro F1.
show_folds=False: A minus B, paired: b ahead on end-to-end pass F1 by 0.010 [+0.004, +0.016] and
    candidate-level pass F1 by 0.010 [+0.004, +0.016]; no clear difference on either macro F1.
brief=True: b is ahead on end-to-end pass F1 by 0.010 [+0.004, +0.016] and candidate-level pass F1
    by 0.010 [+0.004, +0.016]; no clear difference on either macro F1.
3 shared matches: A minus B, paired on the 3 held-out matches both have: b ahead on end-to-end pass
    F1 by 0.010 [+0.004, +0.016] and candidate-level pass F1 by 0.010 [+0.004, +0.016]; no clear
    difference on either macro F1.
one metric only: A and B show no clear difference on the shared folds: the paired 95% interval of a
    minus b contains 0 for every metric (end-to-end pass F1 +0.002 [-0.003, +0.006]).
no record at all: A vs B: no paired comparison available yet.
```

**Used by:** [`headline_lines`](#headline-lines), three times: capped TabPFN against XGBoost, then (with
`brief=True`) uncapped against capped TabPFN and uncapped TabPFN against XGBoost.

**Watch out:** `brief` only changes the "ahead" wording of step 4. When every interval contains 0
(step 3), or no record exists (step 2), the full sentence with both labels is returned even with
`brief=True`. In step 3 only the first and the last metric are quoted, the other two are covered
by the words "for every metric".

---

<a id="paired-sentence--dci"></a>

## `paired_sentence.dci`

*nested function* · [`readme_tables.py:702`](../../src/tracking_events/readme_tables.py#L702)

```python
def dci(k: str) -> str:
```

A two-line helper inside [`paired_sentence`](#paired-sentence) that formats the **d**ifference and its **c**onfidence
**i**nterval of one metric, both with a sign and three decimals, for example
`+0.002 [-0.003, +0.006]`. It reads the record of metric key `k` from the paired block of the
enclosing call and returns a string. It does not turn the numbers round: they stay in the stored direction, first
model minus second model. It is only used in the "no clear difference for every metric"
sentence, where no model is named as ahead.

It cannot be imported, so the example copies its body, with the block passed as an argument.

```python
def dci(block, k):   # copy of the nested function
    r = block[k]
    return f"{rt.fmt_signed(r['difference'])} {rt.fmt_ci(r['ci95'], 3, signed=True)}"

pair = vb["paired"]["tabpfn_minus_xgboost"]      # real: capped TabPFN minus XGBoost
for k, label in rt.PAIRED_METRICS:
    print(f"{label:25} stored {pair[k]['difference']:+.4f} {str(pair[k]['ci95']):20} -> {dci(pair, k)}")

print("a value that rounds to zero:", dci({"m": rec(0.0002, -0.0100, 0.0004)}, "m"))
```

Output:

```text
end-to-end pass F1        stored +0.0017 [-0.0026, 0.0059]    -> +0.002 [-0.003, +0.006]
end-to-end macro F1       stored +0.0019 [-0.0214, 0.0278]    -> +0.002 [-0.021, +0.028]
candidate-level pass F1   stored +0.0015 [-0.0029, 0.0061]    -> +0.002 [-0.003, +0.006]
candidate-level macro F1  stored -0.0025 [-0.0255, 0.0217]    -> -0.003 [-0.025, +0.022]
a value that rounds to zero: 0.000 [-0.010, 0.000]
```

The first and the last line of the loop are the two quotes in the real README sentence
("end-to-end pass F1 +0.002 [-0.003, +0.006]; candidate-level macro F1 -0.003 [-0.025, +0.022]").
A value that rounds to 0.000 is printed without a sign.

**Used by:** [`paired_sentence`](#paired-sentence) only.

---

<a id="u-quality-word"></a>

## `_quality_word`

*function, internal helper* · [`readme_tables.py:734`](../../src/tracking_events/readme_tables.py#L734)

```python
def _quality_word(f1: float) -> str:
```

Picks the adverb for the opening of the pass bullet, "Passes are detected ...", from the best
end-to-end pass F1 of any model. F1 runs from 0 (nothing right) to 1 (everything right). The
thresholds are fixed in the code: 0.8 and above is "well", 0.6 and above is "moderately well",
anything lower is "poorly".

```python
for f1 in [0.888, 0.80, 0.799, 0.60, 0.59, 0.0]:
    print(f"best pass F1 {f1:.3f} -> Passes are detected {rt._quality_word(f1)}.")
```

Output:

```text
best pass F1 0.888 -> Passes are detected well.
best pass F1 0.800 -> Passes are detected well.
best pass F1 0.799 -> Passes are detected moderately well.
best pass F1 0.600 -> Passes are detected moderately well.
best pass F1 0.590 -> Passes are detected poorly.
best pass F1 0.000 -> Passes are detected poorly.
```

The committed run has a best pass F1 of 0.888, so the README says "well".

**Used by:** [`pass_headline`](#pass-headline).

---

<a id="u-best-model"></a>

## `_best_model`

*function, internal helper* · [`readme_tables.py:742`](../../src/tracking_events/readme_tables.py#L742)

```python
def _best_model(vblock: Json, level: str, cls: str) -> tuple[str, Json] | None:
```

Finds the model with the highest F1 for one class, among the models that have finished every
fold of the leave-one-match-out run. A model with missing folds is skipped, because its score
covers fewer matches and is not comparable.

**Inputs.** `vblock` is one variant block of `lomo_metrics.json` (it has a `models` mapping).
`level` is `"end_to_end"` or `"candidate"`. `cls` is the class name: `"pass"`, `"shot"` or
`"other"`.

**Returns** `(model name, that model's block)`, or `None` when no model is complete with a score
for the class. The models are tried in the order of `LOMO_MODELS` (`rules`, `xgboost`, `tabpfn`,
`tabpfn_full`) and a later model must be strictly higher to take the lead, so on an exact tie the
earlier one is returned.

```python
for cls in ("pass", "shot", "other"):
    scores = {n: vb["models"][n]["end_to_end"]["per_class"][cls]["f1"] for n in rt.LOMO_MODELS}
    name, _block = rt._best_model(vb, "end_to_end", cls)
    print(f"{cls:5} {scores} -> {name}")
```

Output:

```text
pass  {'rules': 0.7754, 'xgboost': 0.8822, 'tabpfn': 0.8839, 'tabpfn_full': 0.8879} -> tabpfn_full
shot  {'rules': 0.4369, 'xgboost': 0.6099, 'tabpfn': 0.6554, 'tabpfn_full': 0.6688} -> tabpfn_full
other {'rules': 0.2388, 'xgboost': 0.0941, 'tabpfn': 0.0526, 'tabpfn_full': 0.0557} -> rules
```

On the real results the uncapped TabPFN is best on passes and shots, and the rule baseline is
best on "other" events.

```python
toy = toy_vb({"xgboost": (0.88, [0.87, 0.89]), "tabpfn": (0.88, [0.86, 0.90]),
              "tabpfn_full": (0.91, [0.90, 0.92])})
print("all three complete        ->", rt._best_model(toy, "end_to_end", "pass")[0])

toy["models"]["tabpfn_full"]["folds_missing"] = ["J03WR9"]   # one fold still to run
print("tabpfn_full has a gap     ->", rt._best_model(toy, "end_to_end", "pass")[0])
print("no model in the file      ->", rt._best_model(toy_vb({}), "end_to_end", "pass"))
```

Output:

```text
all three complete        -> tabpfn_full
tabpfn_full has a gap     -> xgboost
no model in the file      -> None
```

With `tabpfn_full` incomplete, `xgboost` and `tabpfn` tie at 0.88 and `xgboost` is returned
because it comes first in `LOMO_MODELS`.

**Used by:** [`pass_headline`](#pass-headline) (only to check that at least one model is complete) and
[`other_headline`](#other-headline) (the best model on "other" events).

---

<a id="u-ci-pair"></a>

## `_ci_pair`

*function, internal helper* · [`readme_tables.py:755`](../../src/tracking_events/readme_tables.py#L755)

```python
def _ci_pair(ci: Any) -> tuple[float, float] | None:
```

Checks that a value is a usable interval and returns it as a tuple `(low, high)` of floats.
Anything else gives `None`: a missing value, a list of the wrong length, or an end that is not a
finite number. The callers can then test one thing (`is None`) before doing arithmetic on the
two ends.

```python
for ci in ([0.8762, 0.8981], (1, 2), [0.5], [0.1, None], [0.1, float("nan")], None, "ab"):
    print(f"{str(ci):20} -> {rt._ci_pair(ci)}")
```

Output:

```text
[0.8762, 0.8981]     -> (0.8762, 0.8981)
(1, 2)               -> (1.0, 2.0)
[0.5]                -> None
[0.1, None]          -> None
[0.1, nan]           -> None
None                 -> None
ab                   -> None
```

Integers are converted to floats. The string `"ab"` has length 2 but its items are not numbers,
so it is rejected as well.

**Used by:** [`_oriented_ci`](#u-oriented-ci), [`intervals_overlap`](#intervals-overlap), and [`headline_lines`](#headline-lines) (width and overlap of the
shot intervals).

---

<a id="intervals-overlap"></a>

## `intervals_overlap`

*function* · [`readme_tables.py:762`](../../src/tracking_events/readme_tables.py#L762)

```python
def intervals_overlap(a: Any, b: Any) -> bool | None:
```

Tells whether two 95% intervals share at least one value. It is used on *marginal* intervals,
that is the interval around each model's own score. Overlapping marginal intervals are only a
rough hint that two models are close; the pass bullet uses the answer to decide whether a model
is listed together with the best one or named as "below".

**Returns** `True` or `False`, or `None` when either interval is missing or malformed. The
intervals are treated as closed: two intervals that only touch at one end do overlap.

```python
print("apart       :", rt.intervals_overlap([0.68, 0.72], [0.87, 0.90]))
print("overlapping :", rt.intervals_overlap([0.86, 0.89], [0.88, 0.90]))
print("touching    :", rt.intervals_overlap([0.86, 0.88], [0.88, 0.90]))
print("one missing :", rt.intervals_overlap(None, [0.88, 0.90]))

print("real intervals of end-to-end pass F1:")
ci = {n: vb["models"][n]["end_to_end"]["per_class"]["pass"]["f1_ci95"] for n in rt.LOMO_MODELS}
for n in ("tabpfn_full", "tabpfn", "xgboost", "rules"):
    print(f"   {n:12} {str(ci[n]):18} overlaps tabpfn_full:",
          rt.intervals_overlap(ci[n], ci["tabpfn_full"]))
```

Output:

```text
apart       : False
overlapping : True
touching    : True
one missing : None
real intervals of end-to-end pass F1:
   tabpfn_full  [0.8762, 0.8981]   overlaps tabpfn_full: True
   tabpfn       [0.8729, 0.8941]   overlaps tabpfn_full: True
   xgboost      [0.8709, 0.8922]   overlaps tabpfn_full: True
   rules        [0.7594, 0.7901]   overlaps tabpfn_full: False
```

In the committed run the three learned models overlap each other and the rule baseline lies
clearly below.

**Used by:** [`pass_headline`](#pass-headline).

**Watch out:** the `None` answer is falsy. [`pass_headline`](#pass-headline) uses the result in an `if`, so a model
without a stored interval is treated like a model whose interval does not overlap.

---

<a id="u-paired-from"></a>

## `_paired_from`

*function, internal helper* · [`readme_tables.py:770`](../../src/tracking_events/readme_tables.py#L770)

```python
def _paired_from(vb: Json, first: str, other: str) -> tuple[str, Json] | None:
```

Looks up the paired comparison of two named models on **end-to-end pass F1** and returns it as
seen from the first model. The JSON stores each pair in one fixed direction (for example
`tabpfn_full_minus_xgboost`). The caller, the pass bullet, wants to talk from the side of the
best model, which may be either of the two, so the record is mirrored when needed.

**Inputs.** `vb` is the LOMO block of one label variant. `first` and `other` are model names.

**Returns** `None` when `PAIRED_MODELS` has no pair for these two models, or the JSON has no
usable record for it. Otherwise a tuple `(verdict, record)`:

- `verdict` is `"none"` (the paired interval contains 0), `"ahead"` (`first` is ahead) or
  `"behind"` (`other` is ahead).
- `record` is a copy of the stored record in which `difference` and `ci95` read as `first` minus
  `other`. The stored JSON is not changed.

```python
stored = vb["paired"]["tabpfn_full_minus_xgboost"]["end_to_end_pass_f1"]
print("stored as tabpfn_full minus xgboost: difference", stored["difference"],
      "interval", stored["ci95"])
print()
pairs = [("tabpfn_full", "xgboost"), ("xgboost", "tabpfn_full"),
         ("tabpfn", "xgboost"), ("rules", "xgboost")]
for first, other in pairs:
    out = rt._paired_from(vb, first, other)
    if out is None:
        print(f"{first:11} vs {other:11} -> None")
    else:
        verdict, r = out
        print(f"{first:11} vs {other:11} -> {verdict:6} difference {r['difference']:+.4f}, "
              f"interval {r['ci95']}")
```

Output:

```text
stored as tabpfn_full minus xgboost: difference 0.0056 interval [0.0022, 0.0092]

tabpfn_full vs xgboost     -> ahead  difference +0.0056, interval [0.0022, 0.0092]
xgboost     vs tabpfn_full -> behind difference -0.0056, interval [-0.0092, -0.0022]
tabpfn      vs xgboost     -> none   difference +0.0017, interval [-0.0026, 0.0059]
rules       vs xgboost     -> None
```

Asked from XGBoost's side, the same record comes back as "behind" with the difference and the
interval negated and the two ends swapped. The rule baseline is in no stored pair, so the last
call returns `None`.

**Used by:** [`_pair_clause`](#u-pair-clause).

---

<a id="u-pass-f1"></a>

## `_pass_f1`

*function, internal helper* · [`readme_tables.py:793`](../../src/tracking_events/readme_tables.py#L793)

```python
def _pass_f1(m: Json) -> float:
```

Returns one model's end-to-end F1 for the class "pass" as a plain float. It is a shortcut for the
lookup `m["end_to_end"]["per_class"]["pass"]["f1"]` in a model block of `lomo_metrics.json`, used
wherever the pass bullet sorts or compares models.

```python
for name in rt.LOMO_MODELS:
    print(f"{name:12} {rt._pass_f1(vb['models'][name])}")
print("a block without the score:", rt._pass_f1({"end_to_end": {}}))
```

Output:

```text
rules        0.7754
xgboost      0.8822
tabpfn       0.8839
tabpfn_full  0.8879
a block without the score: 0.0
```

**Used by:** [`pass_headline`](#pass-headline) (sorting the learned models, the gap to the second-best model, the
tie check).

**Watch out:** a missing score is returned as `0.0`, the same value as a score of exactly 0.

---

<a id="u-pair-clause"></a>

## `_pair_clause`

*function, internal helper* · [`readme_tables.py:797`](../../src/tracking_events/readme_tables.py#L797)

```python
def _pair_clause(vb: Json, best: str, other: str, overlap: bool, cap: int) -> str | None:
```

Writes the short clause that says how the best model compares with one other model on end-to-end
pass F1, for the second sentence of the pass bullet. The words "no clear difference" and "lead"
are only ever produced from a paired record (the bootstrap interval of the difference between the
two models). When the JSON has no paired record for the two models, the clause says so.

**Inputs.** `vb`: LOMO block. `best`, `other`: model names. `overlap`: whether the two models'
marginal intervals overlap (decided by the caller). `cap`: the TabPFN context cap, needed for the
model label.

**Returns** one of five things, decided by [`_paired_from(vb, best, other)`](#u-paired-from):

| Paired record | Clause |
| --- | --- |
| interval contains 0 | "no clear difference from X (paired difference d [low, high])" |
| `best` is ahead | "paired lead over X +d [low, high]" |
| `other` is ahead | "X ahead when paired, by +d [low, high]", turned to X's side |
| none, `overlap=True` | "not compared as a pair with X (marginal intervals overlap)" |
| none, `overlap=False` | `None`: the bullet's first sentence already says X is below |

Every printed interval belongs to the model named as ahead, so a lead is always positive.

```python
print("real, best = tabpfn_full:")
print("  ", rt._pair_clause(vb, "tabpfn_full", "tabpfn", True, cap))
print("  ", rt._pair_clause(vb, "tabpfn_full", "xgboost", True, cap))

print("hand-made, best = tabpfn, other = xgboost, record stored as tabpfn minus xgboost:")
cases = {"contains 0":  rec(0.002, -0.003, 0.006),
         "best ahead":  rec(0.010, 0.004, 0.016),
         "other ahead": rec(-0.010, -0.016, -0.004)}
for label, r in cases.items():
    toy = toy_vb({}, {"tabpfn_minus_xgboost": r})
    print(f"   {label:11} -> {rt._pair_clause(toy, 'tabpfn', 'xgboost', True, 3000)}")

empty = toy_vb({})
print("   no record, overlap    ->", rt._pair_clause(empty, "tabpfn", "xgboost", True, 3000))
print("   no record, no overlap ->", rt._pair_clause(empty, "tabpfn", "xgboost", False, 3000))
```

Output:

```text
real, best = tabpfn_full:
   paired lead over TabPFN (3,000-row context) +0.004 [+0.002, +0.006]
   paired lead over XGBoost +0.006 [+0.002, +0.009]
hand-made, best = tabpfn, other = xgboost, record stored as tabpfn minus xgboost:
   contains 0  -> no clear difference from XGBoost (paired difference +0.002 [-0.003, +0.006])
   best ahead  -> paired lead over XGBoost +0.010 [+0.004, +0.016]
   other ahead -> XGBoost ahead when paired, by +0.010 [+0.004, +0.016]
   no record, overlap    -> not compared as a pair with XGBoost (marginal intervals overlap)
   no record, no overlap -> None
```

The "other ahead" case can only arise when the point estimates and the paired record disagree:
the caller chose `best` by its score over all events, yet the paired comparison finds the other
model ahead.

The same stored record read from the other model's side gives a positive lead:

```python
toy = toy_vb({}, {"tabpfn_minus_xgboost": rec(-0.010, -0.016, -0.004)})
print(rt._pair_clause(toy, "xgboost", "tabpfn", True, 3000))
```

Output:

```text
paired lead over TabPFN (3,000-row context) +0.010 [+0.004, +0.016]
```

**Used by:** [`pass_headline`](#pass-headline), once per learned model other than the best one.

**Watch out:** `overlap` only matters when there is no paired record. A model named as "below"
still gets a paired clause when the JSON has the pair.

---

<a id="pass-headline"></a>

## `pass_headline`

*function* · [`readme_tables.py:823`](../../src/tracking_events/readme_tables.py#L823)

```python
def pass_headline(vb: Json, cap: int) -> str:
```

Writes the first findings bullet of the README, the one about passes: how well passes are
detected, which model has the highest end-to-end pass F1, how far it is ahead of the next model,
and what the paired comparisons say. All inputs come from one LOMO block of `lomo_metrics.json`;
`cap` is the TabPFN context cap used in the model label.

**How it works.**

1. If no model has finished all folds, return "- Passes: no model has finished all folds yet."
2. Collect the complete learned models (`xgboost`, `tabpfn`, `tabpfn_full`) and sort them by
   end-to-end pass F1, highest first. Note whether the rule baseline is complete.
3. The opening words come from the highest F1 of any model: "Passes are detected well" (0.8 or
   more), "moderately well" (0.6 or more) or "poorly" ([`_quality_word`](#u-quality-word)). The lead-in then names
   the label variant and the matching tolerance in seconds.
4. **Rule baseline on top.** If the rules' F1 exceeds the best learned model's by a difference
   that does not round to 0.000, the bullet says "the rule baseline scores highest" and still
   lists every learned model with its score. It ends here.
5. Otherwise the best learned model leads. With no other learned model, the bullet is "X reaches
   end-to-end F1 ..." and ends here.
6. Each other learned model is put in one of two groups by its *marginal* interval
   ([`intervals_overlap`](#intervals-overlap)): it overlaps the best model's interval, or it does not ("below").
   - Nobody below: "all learned models reach end-to-end F1 lo–hi (each model with score and
     interval)". `lo` and `hi` are the lowest and highest score, to two decimals.
   - Somebody below: "X reaches ..., Y overlaps with it, and Z is below (the marginal intervals
     do not overlap)".
   The rules' score is appended as "; the rules reach ...".
7. A second sentence follows if [`_pair_clause`](#u-pair-clause) returns a clause for at least one other model. It
   starts with the gap between the best and the **second-best** model by point estimate: "X is
   highest, 0.004 above the next model, Y". If any other model is within 0.0005 of the best
   (difference rounds to 0.000), it says instead "X and Y are level on the point estimate". Then
   come the pair clauses, one per other model, separated by "; ".

**Example on the committed results**, with the intermediate values of steps 2, 6 and 7.

```python
print("end-to-end pass F1 and marginal 95% interval")
for n in rt.LOMO_MODELS:
    f1, ci = rt._class_f1(vb["models"][n], "end_to_end", "pass")
    print(f"   {n:12} {f1:.4f} {ci}")

best_ci = rt._class_f1(vb["models"]["tabpfn_full"], "end_to_end", "pass")[1]
for n in ("tabpfn", "xgboost"):
    ci = rt._class_f1(vb["models"][n], "end_to_end", "pass")[1]
    print(f"{n}: marginal interval overlaps the best model's: {rt.intervals_overlap(ci, best_ci)}")
    print(f"   pair clause: {rt._pair_clause(vb, 'tabpfn_full', n, True, cap)}")
gap = rt._pass_f1(vb["models"]["tabpfn_full"]) - rt._pass_f1(vb["models"]["tabpfn"])
print("gap to the second-best model:", round(gap, 3))
print()
line = rt.pass_headline(vb, cap)
show("bullet", line)
print("this bullet is in README.md:", line in README)
```

Output:

```text
end-to-end pass F1 and marginal 95% interval
   rules        0.7754 [0.7594, 0.7901]
   xgboost      0.8822 [0.8709, 0.8922]
   tabpfn       0.8839 [0.8729, 0.8941]
   tabpfn_full  0.8879 [0.8762, 0.8981]
tabpfn: marginal interval overlaps the best model's: True
   pair clause: paired lead over TabPFN (3,000-row context) +0.004 [+0.002, +0.006]
xgboost: marginal interval overlaps the best model's: True
   pair clause: paired lead over XGBoost +0.006 [+0.002, +0.009]
gap to the second-best model: 0.004

bullet: - **Passes are detected well.** On labelled passes (`synced` labels: event-feed passes moved
    onto the named player's kick in the tracking; tolerance 0.5 s), all learned models reach
    end-to-end F1 0.88–0.89 (TabPFN (full context) 0.89 [0.88, 0.90], TabPFN (3,000-row context)
    0.88 [0.87, 0.89], XGBoost 0.88 [0.87, 0.89]); the rules reach 0.78. TabPFN (full context) is
    highest, 0.004 above the next model, TabPFN (3,000-row context): paired lead over TabPFN
    (3,000-row context) +0.004 [+0.002, +0.006]; paired lead over XGBoost +0.006 [+0.002, +0.009].
this bullet is in README.md: True
```

`tabpfn_full` is best with 0.8879. Both other learned models overlap its interval, so step 6
writes "all learned models reach end-to-end F1 0.88–0.89". The second-best model is the capped
TabPFN at 0.8839, which gives the gap 0.004. Both paired intervals exclude 0, so both clauses are
"paired lead over ...".

**Hand-made inputs for the other wordings.** The lead-in is the same in every bullet, so the
helper `core` cuts it out and keeps the opening words and the part that changes.

```python
def core(text):
    return text.split("**")[1] + " [...] " + text.split("s), ", 1)[1]

toy = toy_vb({"rules": (0.78, [0.76, 0.79]), "xgboost": (0.70, [0.68, 0.72]),
              "tabpfn": (0.884, [0.87, 0.90]), "tabpfn_full": (0.89, [0.88, 0.90])},
             {"tabpfn_full_minus_tabpfn": rec(0.006, -0.001, 0.013)})
show("one model below", core(rt.pass_headline(toy, 3000)))

toy = toy_vb({"xgboost": (0.86, [0.85, 0.87]), "tabpfn": (0.8900, [0.88, 0.90]),
              "tabpfn_full": (0.8903, [0.88, 0.90])},
             {"tabpfn_full_minus_tabpfn": rec(0.0003, -0.004, 0.005)})
show("tie", core(rt.pass_headline(toy, 3000)))

toy = toy_vb({"rules": (0.95, [0.93, 0.97]), "xgboost": (0.88, [0.86, 0.90]),
              "tabpfn": (0.89, [0.87, 0.91])})
show("rules on top", core(rt.pass_headline(toy, 3000)))
```

Output:

```text
one model below: Passes are detected well. [...] TabPFN (full context) reaches end-to-end F1 0.89
    [0.88, 0.90], TabPFN (3,000-row context) 0.88 [0.87, 0.90] overlaps with it, and XGBoost 0.70
    [0.68, 0.72] is below (the marginal intervals do not overlap); the rules reach 0.78. TabPFN
    (full context) is highest, 0.006 above the next model, TabPFN (3,000-row context): no clear
    difference from TabPFN (3,000-row context) (paired difference +0.006 [-0.001, +0.013]).
tie: Passes are detected well. [...] TabPFN (full context) reaches end-to-end F1 0.89 [0.88, 0.90],
    TabPFN (3,000-row context) 0.89 [0.88, 0.90] overlaps with it, and XGBoost 0.86 [0.85, 0.87] is
    below (the marginal intervals do not overlap). TabPFN (full context) and TabPFN (3,000-row
    context) are level on the point estimate (difference below 0.0005): no clear difference from
    TabPFN (3,000-row context) (paired difference 0.000 [-0.004, +0.005]).
rules on top: Passes are detected well. [...] the rule baseline scores highest, end-to-end F1 0.95
    [0.93, 0.97]; the learned models reach TabPFN (3,000-row context) 0.89 [0.87, 0.91] and XGBoost
    0.88 [0.86, 0.90].
```

In the first case XGBoost's interval `[0.68, 0.72]` lies below the best model's `[0.88, 0.90]`,
so it is named as below, and it gets no clause because the toy input has no paired record for it.
In the tie case the two TabPFN variants differ by 0.0003, which rounds to 0.000, so the bullet
says "level" and never "highest by 0.000".

```python
toy = toy_vb({"rules": (0.50, [0.47, 0.53]), "xgboost": (0.55, [0.50, 0.60])})
show("one learned model", core(rt.pass_headline(toy, 3000)))

toy = toy_vb({"xgboost": (0.70, [0.66, 0.74]), "tabpfn": (0.72, [0.68, 0.76])})
show("no paired record", core(rt.pass_headline(toy, 3000)))

toy = toy_vb({"xgboost": (0.70, [0.68, 0.72]), "tabpfn": (0.88, [0.86, 0.90])})
show("below, no record", core(rt.pass_headline(toy, 3000)))

print("nothing complete:", rt.pass_headline(toy_vb({}), 3000))
```

Output:

```text
one learned model: Passes are detected poorly. [...] XGBoost reaches end-to-end F1 0.55 [0.50,
    0.60]; the rules reach 0.50.
no paired record: Passes are detected moderately well. [...] all learned models reach end-to-end F1
    0.70–0.72 (TabPFN (3,000-row context) 0.72 [0.68, 0.76], XGBoost 0.70 [0.66, 0.74]). TabPFN
    (3,000-row context) is highest, 0.020 above the next model, XGBoost: not compared as a pair with
    XGBoost (marginal intervals overlap).
below, no record: Passes are detected well. [...] TabPFN (3,000-row context) reaches end-to-end F1
    0.88 [0.86, 0.90], and XGBoost 0.70 [0.68, 0.72] is below (the marginal intervals do not
    overlap).
nothing complete: - Passes: no model has finished all folds yet.
```

Without a paired record the bullet does not claim "no clear difference"; it says the two were
"not compared as a pair". In the third case no pair clause exists, so the second sentence,
including the gap, is left out.

**Used by:** [`headline_lines`](#headline-lines), which puts this bullet first in the `headline` block of the README.

**Watch out:**

- A learned model with a missing marginal interval is put in the "below" group and described with
  "the marginal intervals do not overlap", although nothing was compared.
- The gap to the second-best model is only stated when at least one pair clause exists (last
  example but one).
- The rule baseline is never part of a pair clause. When it is on top, no paired comparison is
  mentioned at all.

---

<a id="pass-headline--score"></a>

## `pass_headline.score`

*nested function* · [`readme_tables.py:857`](../../src/tracking_events/readme_tables.py#L857)

```python
def score(n: str, mm: Json) -> str:
```

A helper inside [`pass_headline`](#pass-headline) that formats one model for the lists in the bullet: the model's
display name, its end-to-end pass F1 to two decimals, and the marginal 95% interval in square
brackets. If the interval is missing, only the name and the score are printed. It uses the
`cap` argument of the enclosing call for the name of the capped TabPFN.

It cannot be imported, so the example copies its one line, with `cap` passed in.

```python
def score(n, mm, cap):   # copy of the nested function
    return f"{rt.model_label(n, cap)} {rt.fmt_val_ci(*rt._class_f1(mm, 'end_to_end', 'pass'))}"

for n in ("tabpfn_full", "tabpfn", "xgboost"):
    stored = rt._class_f1(vb["models"][n], "end_to_end", "pass")
    print(f"{n:12} stored {stored} -> {score(n, vb['models'][n], cap)}")

no_ci = {"end_to_end": {"per_class": {"pass": {"f1": 0.87}}}}
print("without an interval ->", score("xgboost", no_ci, cap))
```

Output:

```text
tabpfn_full  stored (0.8879, [0.8762, 0.8981]) -> TabPFN (full context) 0.89 [0.88, 0.90]
tabpfn       stored (0.8839, [0.8729, 0.8941]) -> TabPFN (3,000-row context) 0.88 [0.87, 0.89]
xgboost      stored (0.8822, [0.8709, 0.8922]) -> XGBoost 0.88 [0.87, 0.89]
without an interval -> XGBoost 0.87
```

These three strings are the list in brackets in the real bullet: "(TabPFN (full context) 0.89
[0.88, 0.90], TabPFN (3,000-row context) 0.88 [0.87, 0.89], XGBoost 0.88 [0.87, 0.89])".

**Used by:** [`pass_headline`](#pass-headline) only (the "all learned models reach ..." list, the "overlaps with
it" and "is below" lists, and the list of learned models when the rule baseline is on top).

---

<a id="u-size-group"></a>

## `_size_group`

*function, internal helper* · [`readme_tables.py:921`](../../src/tracking_events/readme_tables.py#L921)

```python
def _size_group(curve: str, sizes: Sequence[int | None], all_sizes: Sequence[int | None]) -> str:
```

Describes a group of learning-curve training sizes in words. A learning curve has an ordered list
of sizes, for example 100, 300, 1,000, 3,000 and all rows, and a statement such as "TabPFN is
ahead at these sizes" reads better as "up to 300 rows" than as a list.

**Inputs.** `curve` is `"rows"` or `"matches"`. `sizes` is the group to describe. `all_sizes` is
the complete ordered list of the curve. The size `None` stands for "all rows".

**How it works.** The group is looked up by position in `all_sizes`:

1. the group is every size (two or more): "at every size by rows";
2. a run of neighbouring sizes that reaches the largest size: "from X on";
3. a run of neighbouring sizes that starts at the smallest size: "up to X";
4. anything else (a single size, or sizes with a hole): "at X, Y and Z".

```python
rows = [100, 300, 1000, 3000, None]
matches = [1, 2, 3, 4, 5, 6]
print(repr(rt._size_group("rows", [100, 300], rows)))
print(repr(rt._size_group("rows", [1000, 3000, None], rows)))
print(repr(rt._size_group("rows", [300], rows)))
print(repr(rt._size_group("rows", [100, 1000], rows)))
print(repr(rt._size_group("rows", rows, rows)))
print(repr(rt._size_group("matches", [2, 3, 4, 5, 6], matches)))
print(repr(rt._size_group("matches", [1], matches)))
```

Output:

```text
'up to 300 rows'
'from 1,000 rows on'
'at 300 rows'
'at 100 rows and 1,000 rows'
'at every size by rows'
'from 2 matches on'
'at 1 match'
```

**Used by:** nothing in the package at present. Only `test_size_group_wording` calls it. The
learning-curve bullet builds the same kind of phrase with [`_start_phrase`](#u-start-phrase), [`_end_phrase`](#u-end-phrase) and
[`_sizes_list`](#u-sizes-list).

---

<a id="u-cap-matches"></a>

## `_cap_matches`

*function, internal helper* · [`readme_tables.py:936`](../../src/tracking_events/readme_tables.py#L936)

```python
def _cap_matches(st: CurveStats | None, cap: int) -> int | None:
```

Finds the first size of the by-matches learning curve at which TabPFN no longer sees all training
data. TabPFN is fitted on at most `cap` rows (3,000 in the committed run). One training match
has about 2,300 candidate rows, so from some number of matches on TabPFN works on a subsample
while XGBoost still sees every row. The README states that size next to every comparison.

**Inputs.** `st`: the [`CurveStats`](#CurveStats) of the by-matches curve (or `None`). Its `rows_mean` maps each
size to the mean number of training rows over the repeats. `cap`: the context cap in rows.

**Returns** the smallest size whose mean row count is strictly greater than `cap`, or `None` when
there is no such size or `st` is `None`.

```python
for s in real_matches.sizes:
    rows = real_matches.rows_mean[s]
    print(f"{rt.size_label('matches', s):9} {rows:>9,.1f} rows on average"
          f"{'   > 3,000' if rows > 3000 else ''}")
print("first size above a cap of 3,000 :", rt._cap_matches(real_matches, 3000))
print("first size above a cap of 10,000:", rt._cap_matches(real_matches, 10000))
print("cap of 20,000                   :", rt._cap_matches(real_matches, 20000))
print("no by-matches curve             :", rt._cap_matches(None, 3000))
```

Output:

```text
1 match     2,371.6 rows on average
2 matches   4,666.2 rows on average   > 3,000
3 matches   7,111.2 rows on average   > 3,000
4 matches   9,420.2 rows on average   > 3,000
5 matches  11,709.7 rows on average   > 3,000
6 matches  13,946.2 rows on average   > 3,000
first size above a cap of 3,000 : 2
first size above a cap of 10,000: 5
cap of 20,000                   : None
no by-matches curve             : None
```

One match gives 2,372 rows on average, which fits under the cap. Two matches give 4,666, so the
README says "From 2 matches on (more than 3,000 training rows) TabPFN sees only a 3,000-row
subsample".

**Used by:** [`data_efficiency_line`](#data-efficiency-line) (last sentence of the learning-curve bullet) and
[`block_learning_curve_table`](#block-learning-curve-table) (the note under the by-matches table).

---

<a id="curve-pattern"></a>

## `curve_pattern`

*function* · [`readme_tables.py:946`](../../src/tracking_events/readme_tables.py#L946)

```python
def curve_pattern(st: CurveStats, metric: str = "macro") -> tuple[str, list[int | None],
                                                                   list[int | None]]:
```

Classifies the shape of one learning curve: going through the training sizes from smallest to
largest, it records where TabPFN's mean F1 is above XGBoost's and where it is below. The result
decides how the learning-curve bullet is worded. Only a simple shape may be told as a simple story ("with little
data TabPFN is ahead, with more data XGBoost is").

**Inputs.** `st` is a [`CurveStats`](#CurveStats). `st.paired[size]` holds, as its first item, the mean
difference "TabPFN minus XGBoost" in macro F1 over the repeats (`st.paired_pass` holds the same
for pass F1). `metric` is `"macro"` or `"pass"`.

**How it works.**

1. Each size is classed by the sign of its mean difference **rounded to 3 decimals**: `above`
   (positive), `below` (negative) or `level` (rounds to 0.000). Sizes without a paired entry are
   skipped.
2. The sequence of classes is matched against five shapes:

| Returned kind | Shape | 2nd and 3rd item |
| --- | --- | --- |
| `"above"` | TabPFN above at every size | all sizes, `[]` |
| `"below"` | TabPFN below at every size | all sizes, `[]` |
| `"tabpfn_first"` | above, then one switch to below, no level size | sizes before the switch, sizes after |
| `"xgboost_first"` | below, then one switch to above, no level size | sizes before the switch, sizes after |
| `"mixed"` | anything else: a level size, more than one switch, or no data | `[]`, `[]` |

```python
shapes = {   # mean difference TabPFN minus XGBoost at 1, 2, 3, 4, 5, 6 training matches
    "above everywhere":        [0.02, 0.01, 0.01, 0.02, 0.01, 0.01],
    "below everywhere":        [-0.02, -0.01, -0.01, -0.02, -0.01, -0.01],
    "one switch, TabPFN 1st":  [0.01, -0.01, -0.02, -0.01, -0.03, -0.01],
    "one switch, XGBoost 1st": [-0.01, -0.02, 0.01, 0.02, 0.01, 0.03],
    "two switches":            [0.01, -0.01, 0.01, 0.01, 0.01, 0.01],
    "a level size":            [0.01, 0.0002, -0.01, -0.01, -0.01, -0.01],
}
for label, diffs in shapes.items():
    print(f"{label:24} {rt.curve_pattern(toy_stats('matches', diffs))}")
```

Output:

```text
above everywhere         ('above', [1, 2, 3, 4, 5, 6], [])
below everywhere         ('below', [1, 2, 3, 4, 5, 6], [])
one switch, TabPFN 1st   ('tabpfn_first', [1], [2, 3, 4, 5, 6])
one switch, XGBoost 1st  ('xgboost_first', [1, 2], [3, 4, 5, 6])
two switches             ('mixed', [], [])
a level size             ('mixed', [], [])
```

The difference 0.0002 rounds to 0.000, so that size is level and the curve is "mixed", even
though it otherwise looks like one switch.

**The committed results.**

```python
for st in (real_rows, real_matches):
    print(f"by {st.curve}: mean macro F1 difference, TabPFN minus XGBoost")
    for s in st.sizes:
        print(f"   {rt.size_label(st.curve, s):10} {st.paired[s][0]:+.4f}")
    print("   macro F1 pattern:", rt.curve_pattern(st))
    print("   pass F1 pattern :", rt.curve_pattern(st, "pass"))
```

Output:

```text
by rows: mean macro F1 difference, TabPFN minus XGBoost
   100 rows   +0.0364
   300 rows   +0.0336
   1,000 rows +0.0251
   3,000 rows +0.0071
   all rows   -0.0091
   macro F1 pattern: ('tabpfn_first', [100, 300, 1000, 3000], [None])
   pass F1 pattern : ('mixed', [], [])
by matches: mean macro F1 difference, TabPFN minus XGBoost
   1 match    +0.0111
   2 matches  -0.0177
   3 matches  -0.0182
   4 matches  -0.0018
   5 matches  +0.0014
   6 matches  -0.0091
   macro F1 pattern: ('mixed', [], [])
   pass F1 pattern : ('mixed', [], [])
```

By rows the curve switches once, at the full data size. By matches TabPFN is above with 1 match,
below from 2 to 4, above again at 5 by 0.0014 and below at 6, so the curve is "mixed". This is
why the README lists the sizes one by one. For pass F1 both curves are "mixed" because one size
is level in each.

**Used by:** [`_macro_sentence`](#u-macro-sentence) and [`_pass_sentence`](#u-pass-sentence).

---

<a id="u-start-phrase"></a>

## `_start_phrase`

*function, internal helper* · [`readme_tables.py:974`](../../src/tracking_events/readme_tables.py#L974)

```python
def _start_phrase(curve: str, sizes: Sequence[int | None]) -> str:
```

Names the small-data side of a learning curve that switches once. It receives the training sizes
before the switch (smallest first) and returns "up to X", with X the largest of them. For a
single size it returns the plain size label, because "up to 1 match" would be odd. The caller
puts "With" in front: "With up to 1,000 rows, TabPFN has the higher mean macro F1".

```python
print(repr(rt._start_phrase("rows", [100, 300, 1000])))
print(repr(rt._start_phrase("rows", [100])))
print(repr(rt._start_phrase("matches", [1, 2, 3])))
print(repr(rt._start_phrase("matches", [1])))
```

Output:

```text
'up to 1,000 rows'
'100 rows'
'up to 3 matches'
'1 match'
```

**Used by:** [`_macro_sentence`](#u-macro-sentence) and [`_pass_sentence`](#u-pass-sentence), for the first group returned by
[`curve_pattern`](#curve-pattern).

---

<a id="u-end-phrase"></a>

## `_end_phrase`

*function, internal helper* · [`readme_tables.py:978`](../../src/tracking_events/readme_tables.py#L978)

```python
def _end_phrase(curve: str, sizes: Sequence[int | None]) -> str:
```

Names the large-data side of a learning curve that switches once. It receives the training sizes
after the switch and returns "from X on", with X the smallest of them. For a single size it
returns "with X". The size `None` of the by-rows curve is written "all rows".

```python
print(repr(rt._end_phrase("rows", [3000, None])))
print(repr(rt._end_phrase("rows", [None])))
print(repr(rt._end_phrase("matches", [4, 5, 6])))
print(repr(rt._end_phrase("matches", [6])))
```

Output:

```text
'from 3,000 rows on'
'with all rows'
'from 4 matches on'
'with 6 matches'
```

**Used by:** [`_macro_sentence`](#u-macro-sentence) and [`_pass_sentence`](#u-pass-sentence), for the second group returned by
[`curve_pattern`](#curve-pattern).

---

<a id="u-merge-phrases"></a>

## `_merge_phrases`

*function, internal helper* · [`readme_tables.py:984`](../../src/tracking_events/readme_tables.py#L984)

```python
def _merge_phrases(phrases: Sequence[str]) -> str:
```

Joins the size phrases of several learning curves into one phrase without repeating the shared
words. The bullet talks about the by-rows and the by-matches curve at once, so "up to 300 rows"
and "up to 3 matches" become "up to 300 rows or 3 matches".

**How it works.** Three frames are tried in turn: "up to ...", "from ... on" and "with ...". If
there are at least two phrases and all of them fit the same frame, the frame is written once
around the inner parts joined with " or ". If they do not share a frame, the whole phrases are
joined with " or ". A single phrase is returned as it is.

```python
cases = [
    ["up to 300 rows", "up to 3 matches"],
    ["from 1,000 rows on", "from 2 matches on"],
    ["with all rows", "with 6 matches"],
    ["up to 1,000 rows", "1 match"],
    ["with all rows", "from 2 matches on"],
    ["up to 300 rows"],
]
for phrases in cases:
    print(f"{str(phrases):45} -> {rt._merge_phrases(phrases)!r}")
```

Output:

```text
['up to 300 rows', 'up to 3 matches']         -> 'up to 300 rows or 3 matches'
['from 1,000 rows on', 'from 2 matches on']   -> 'from 1,000 rows or 2 matches on'
['with all rows', 'with 6 matches']           -> 'with all rows or 6 matches'
['up to 1,000 rows', '1 match']               -> 'up to 1,000 rows or 1 match'
['with all rows', 'from 2 matches on']        -> 'with all rows or from 2 matches on'
['up to 300 rows']                            -> 'up to 300 rows'
```

In the fourth and fifth case the phrases have different frames, so nothing is factored out.

**Used by:** [`_macro_sentence`](#u-macro-sentence) and [`_pass_sentence`](#u-pass-sentence), on the outputs of [`_start_phrase`](#u-start-phrase) and
[`_end_phrase`](#u-end-phrase).

---

<a id="u-wins"></a>

## `_wins`

*function, internal helper* · [`readme_tables.py:994`](../../src/tracking_events/readme_tables.py#L994)

```python
def _wins(st: CurveStats, sizes: Sequence[int | None]) -> str:
```

Adds up, over a group of training sizes, how many learning-curve repeats TabPFN won against
XGBoost, and returns the count as text: "29 of 40". A repeat is one training run with its own
random draw of data; TabPFN wins it when its macro F1 is higher than XGBoost's.

The per-size numbers come from [`split_counts`](#split-counts) (first part of this module). That function counts
a repeat that is an exact copy of an earlier one only once, wherever the stored scores allow it. Such copies arise at the full-data
size: with all rows of six matches there are only 7 different ways to choose the held-out match,
so 10 repeats cannot all be different.

```python
for s in real_rows.sizes:
    stored = real_rows.paired[s][1:3]
    print(f"{rt.size_label('rows', s):10} stored (wins, repeats) {stored}  "
          f"counted {rt.split_counts(real_rows, s)}")
print("100 to 3,000 rows:", rt._wins(real_rows, [100, 300, 1000, 3000]))
print("all rows         :", rt._wins(real_rows, [None]))
```

Output:

```text
100 rows   stored (wins, repeats) (8, 10)  counted (8, 10)
300 rows   stored (wins, repeats) (8, 10)  counted (8, 10)
1,000 rows stored (wins, repeats) (6, 10)  counted (6, 10)
3,000 rows stored (wins, repeats) (7, 10)  counted (7, 10)
all rows   stored (wins, repeats) (3, 10)  counted (3, 7)
100 to 3,000 rows: 29 of 40
all rows         : 3 of 7
```

8 + 8 + 6 + 7 = 29 wins of 4 x 10 = 40 repeats. At all rows the file has 10 repeats, of which 3
copy earlier ones; on the 7 distinct ones TabPFN wins 3. Both counts appear in the README
bullet.

**Used by:** [`_macro_sentence`](#u-macro-sentence).

---

<a id="u-distinct-clause"></a>

## `_distinct_clause`

*function, internal helper* · [`readme_tables.py:1000`](../../src/tracking_events/readme_tables.py#L1000)

```python
def _distinct_clause(usable: Sequence[CurveStats]) -> str:
```

Writes the sentence of the learning-curve bullet that tells the reader where repeats coincide and
how the "repeats won" counts deal with it. Two repeats *coincide* when their stored records are
identical for every model (same held-out match, same training size, same scores). Counting such
a pair twice would overstate the evidence.

**Input.** A list of [`CurveStats`](#CurveStats). For each size with coinciding repeats, `paired_distinct[size]`
is `(wins on the distinct splits, number of distinct splits)`. The first item is `None` when the
stored (rounded) scores tie on a repeated split, so that the wins on the distinct splits cannot
be derived.

**Returns** an empty string when no size has coinciding repeats. Otherwise a sentence that
starts with a space (the examples strip it) and has up to two parts: the sizes where each distinct split is counted once, and
the sizes where the outcome is undecided and every repeat is counted.

```python
print("real, by rows   :", real_rows.paired_distinct)
print("real, by matches:", real_matches.paired_distinct)
show("real clause", rt._distinct_clause([real_rows, real_matches]).strip())

st = toy_stats("rows", [0.01] * 5, repeats=10)
print("no coinciding repeats:", repr(rt._distinct_clause([st])))

st.paired_distinct[None] = (None, 7)          # all rows: the stored scores do not decide it
show("undecided", rt._distinct_clause([st]).strip())

st2 = toy_stats("matches", [0.01] * 6, repeats=10)
st2.paired_distinct[6] = (3, 7)               # 6 matches: 3 wins on 7 distinct splits
show("both kinds", rt._distinct_clause([st, st2]).strip())
```

Output:

```text
real, by rows   : {None: (3, 7)}
real, by matches: {5: (4, 9), 6: (3, 7)}
real clause: At all rows, 5 matches and 6 matches some repeats coincide, and repeats won count each
    distinct split once (see the learning-curve table).
no coinciding repeats: ''
undecided: At all rows repeats coincide, and repeats won count every repeat (see the learning-curve
    table).
both kinds: At 6 matches some repeats coincide, and repeats won count each distinct split once; at
    all rows repeats coincide, and repeats won count every repeat (see the learning-curve table).
```

**Used by:** [`data_efficiency_line`](#data-efficiency-line), which inserts the clause right after the macro F1 sentence.

---

<a id="u-sizes-list"></a>

## `_sizes_list`

*function, internal helper* · [`readme_tables.py:1018`](../../src/tracking_events/readme_tables.py#L1018)

```python
def _sizes_list(curve: str, sizes: Sequence[int | None], all_sizes: Sequence[int | None]) -> str:
```

Lists training sizes by name for the learning-curve bullet: "100 rows, 300 rows and 1,000 rows".
When the list is the complete list of the curve (and has more than one size) it returns "every
size" instead.

```python
rows = [100, 300, 1000, 3000, None]
print(repr(rt._sizes_list("rows", [100, 300, 1000], rows)))
print(repr(rt._sizes_list("rows", [None], rows)))
print(repr(rt._sizes_list("rows", rows, rows)))
print(repr(rt._sizes_list("matches", [1, 5], [1, 2, 3, 4, 5, 6])))
```

Output:

```text
'100 rows, 300 rows and 1,000 rows'
'all rows'
'every size'
'1 match and 5 matches'
```

**Used by:** [`_macro_sentence`](#u-macro-sentence) and [`_pass_sentence`](#u-pass-sentence), in the wording that lists the sizes on each
side.

---

<a id="u-macro-sentence"></a>

## `_macro_sentence`

*function, internal helper* · [`readme_tables.py:1024`](../../src/tracking_events/readme_tables.py#L1024)

```python
def _macro_sentence(usable: Sequence[CurveStats], tab: str) -> str:
```

Writes the sentence of the learning-curve bullet that compares TabPFN with XGBoost on
candidate-level macro F1 across the training sizes. It tells a simple story only when the numbers
have a simple shape, and it always states how many repeats TabPFN won, so that a small mean
difference is not read as a consistent advantage.

**Inputs.** `usable`: the [`CurveStats`](#CurveStats) of the curves that have results for both models (normally
by rows and by matches). `tab`: the display name of the capped TabPFN.

**How it works.**

1. [`curve_pattern`](#curve-pattern) gives the shape of each curve.
2. If **all curves have the same shape** and it is a simple one:
   - `above`: "At every training size TabPFN has the higher mean macro F1 (W repeats won)."
   - `below`: "At every training size XGBoost has the higher mean macro F1 (TabPFN wins W)."
   - `tabpfn_first`: "With up to X, TabPFN has the higher mean macro F1 (W1 repeats won); from Y
     on, XGBoost does (TabPFN wins W2)."
   - `xgboost_first`: the same with the two models exchanged.
   X and Y come from [`_start_phrase`](#u-start-phrase) and [`_end_phrase`](#u-end-phrase), merged over the curves by
   [`_merge_phrases`](#u-merge-phrases). The win counts come from [`_wins`](#u-wins), one per curve, joined with "and".
3. Otherwise (a `mixed` curve, or curves with different shapes) each curve is described on its
   own: "by rows, TabPFN has the higher mean macro F1 at ... (W repeats won), XGBoost at ...
   (TabPFN wins W) and the two are level at ... (TabPFN wins W)". The sizes are grouped by
   [`compare_sizes`](#compare-sizes): sign of the mean difference rounded to 3 decimals.

```python
tab = "TabPFN (3,000-row context)"
up, down = 0.01, -0.01

both = [toy_stats("rows", [up] * 5), toy_stats("matches", [up] * 6)]
show("above everywhere", rt._macro_sentence(both, tab))

both = [toy_stats("rows", [down] * 5), toy_stats("matches", [down] * 6)]
show("below everywhere", rt._macro_sentence(both, tab))

both = [toy_stats("rows", [up, up, up, down, down]),
        toy_stats("matches", [up, up, up, down, down, down])]
show("TabPFN first", rt._macro_sentence(both, tab))

both = [toy_stats("rows", [down, down, up, up, up]),
        toy_stats("matches", [down, up, up, up, up, up])]
show("XGBoost first", rt._macro_sentence(both, tab))
```

Output:

```text
above everywhere: At every training size TabPFN (3,000-row context) has the higher mean macro F1 (15
    of 15 and 18 of 18 repeats won).
below everywhere: At every training size XGBoost has the higher mean macro F1 (TabPFN wins 0 of 15
    and 0 of 18).
TabPFN first: With up to 1,000 rows or 3 matches, TabPFN (3,000-row context) has the higher mean
    macro F1 (9 of 9 and 9 of 9 repeats won); from 3,000 rows or 4 matches on, XGBoost does (TabPFN
    wins 0 of 6 and 0 of 9).
XGBoost first: With up to 300 rows or 1 match, XGBoost has the higher mean macro F1 (TabPFN wins 0
    of 6 and 0 of 3); from 1,000 rows or 2 matches on, TabPFN (3,000-row context) does (9 of 9 and
    15 of 15 repeats won).
```

The toy statistics have 3 repeats per size, and TabPFN wins all 3 where the difference is
positive. "9 of 9 and 9 of 9" therefore means 3 sizes x 3 repeats on each curve.

When the shapes differ, or one is not simple, the sizes are listed. The third call uses the
committed results:

```python
both = [toy_stats("rows", [up, up, 0.0002, down, down]),
        toy_stats("matches", [up, down, down, down, down, down])]
show("a level size", rt._macro_sentence(both, tab))

show("one curve, two switches", rt._macro_sentence([toy_stats("rows", [up, down, up, down, down])], tab))

print("real shapes:", rt.curve_pattern(real_rows)[0], "and", rt.curve_pattern(real_matches)[0])
real = rt._macro_sentence([real_rows, real_matches], tab)
show("real", real)
print("this sentence is in README.md:", real in README)
```

Output:

```text
a level size: By rows, TabPFN (3,000-row context) has the higher mean macro F1 at 100 rows and 300
    rows (6 of 6 repeats won), XGBoost at 3,000 rows and all rows (TabPFN wins 0 of 6) and the two
    are level at 1,000 rows (TabPFN wins 3 of 3); by matches, TabPFN (3,000-row context) has the
    higher mean macro F1 at 1 match (3 of 3 repeats won) and XGBoost at 2 matches, 3 matches, 4
    matches, 5 matches and 6 matches (TabPFN wins 0 of 15).
one curve, two switches: By rows, TabPFN (3,000-row context) has the higher mean macro F1 at 100
    rows and 1,000 rows (6 of 6 repeats won) and XGBoost at 300 rows, 3,000 rows and all rows
    (TabPFN wins 0 of 9).
real shapes: tabpfn_first and mixed
real: By rows, TabPFN (3,000-row context) has the higher mean macro F1 at 100 rows, 300 rows, 1,000
    rows and 3,000 rows (29 of 40 repeats won) and XGBoost at all rows (TabPFN wins 3 of 7); by
    matches, TabPFN (3,000-row context) has the higher mean macro F1 at 1 match and 5 matches (13 of
    19 repeats won) and XGBoost at 2 matches, 3 matches, 4 matches and 6 matches (TabPFN wins 11 of
    37).
this sentence is in README.md: True
```

On the real data the by-rows curve switches once but the by-matches curve does not (TabPFN is
above at 1 and at 5 matches), so the shapes differ and both curves are listed size by size.

**Used by:** [`data_efficiency_line`](#data-efficiency-line).

---

<a id="u-pass-sentence"></a>

## `_pass_sentence`

*function, internal helper* · [`readme_tables.py:1067`](../../src/tracking_events/readme_tables.py#L1067)

```python
def _pass_sentence(usable: Sequence[CurveStats]) -> str:
```

Writes the sentence of the learning-curve bullet about **pass F1**: at which training sizes
TabPFN's mean pass F1 is above, below or level with XGBoost's. It follows the same idea as
[`_macro_sentence`](#u-macro-sentence) but is shorter and gives no repeat counts.

**How it works.** Each size of each curve is classed as above, below or level by the sign of the
mean difference (TabPFN minus XGBoost) rounded to 3 decimals. Then, over all curves together:

1. neither above nor below anywhere: "In pass F1 the two are level at every size."
2. never below: "In pass F1 TabPFN is above at every size.", with "above or level" if some size
   is level.
3. never above: the same with "below".
4. both occur, and every curve shows the same single switch ([`curve_pattern`](#curve-pattern) gives
   `tabpfn_first` for all, or `xgboost_first` for all): "In pass F1 TabPFN is above with up to X
   and below from Y on." (or below first, then above).
5. anything else: the sizes are listed per curve.

**The committed results.** The mean pass F1 differences per size, then the sentence:

```python
for st in (real_rows, real_matches):
    diffs = ", ".join(f"{rt.size_label(st.curve, s)} {st.paired_pass[s][0]:+.5f}" for s in st.sizes)
    show(f"by {st.curve}", diffs)
    print("   classes:", rt.compare_sizes(st, "pass"))
show("sentence", rt._pass_sentence([real_rows, real_matches]))
```

Output:

```text
by rows: 100 rows +0.03669, 300 rows +0.02222, 1,000 rows +0.01516, 3,000 rows +0.00984, all rows
    +0.00049
   classes: {'above': [100, 300, 1000, 3000], 'below': [], 'level': [None]}
by matches: 1 match +0.01201, 2 matches +0.00512, 3 matches +0.00635, 4 matches +0.00293, 5 matches
    +0.00128, 6 matches +0.00049
   classes: {'above': [1, 2, 3, 4, 5], 'below': [], 'level': [6]}
sentence: In pass F1 TabPFN is above or level at every size.
```

TabPFN is above at every size except the full data size, where the difference of +0.00049
rounds to 0.000 and counts as level. ("All rows" and "6 matches" are the same training set, all
six other matches, so the two curves share this value.) Rule 2 applies with "above or level".

**Hand-made inputs for the other wordings.**

```python
up, down = 0.01, -0.01
show("level", rt._pass_sentence([toy_stats("rows", [0.0001] * 5)]))
show("above", rt._pass_sentence([toy_stats("rows", [up] * 5), toy_stats("matches", [up] * 6)]))
show("below or level", rt._pass_sentence([toy_stats("rows", [down, down, down, down, 0.0])]))
show("one switch", rt._pass_sentence([toy_stats("rows", [up, up, up, down, down]),
                                      toy_stats("matches", [up, up, up, down, down, down])]))
show("listed", rt._pass_sentence([toy_stats("rows", [up, down, up, down, down])]))
show("curves disagree", rt._pass_sentence([toy_stats("rows", [up] * 5),
                                           toy_stats("matches", [down] * 6)]))
```

Output:

```text
level: In pass F1 the two are level at every size.
above: In pass F1 TabPFN is above at every size.
below or level: In pass F1 TabPFN is below or level at every size.
one switch: In pass F1 TabPFN is above with up to 1,000 rows or 3 matches and below from 3,000 rows
    or 4 matches on.
listed: In pass F1, by rows, TabPFN is above at 100 rows and 1,000 rows and below at 300 rows, 3,000
    rows and all rows.
curves disagree: In pass F1, by rows, TabPFN is above at every size; by matches, TabPFN is below at
    every size.
```

**Used by:** [`data_efficiency_line`](#data-efficiency-line).

---

<a id="data-efficiency-line"></a>

## `data_efficiency_line`

*function* · [`readme_tables.py:1092`](../../src/tracking_events/readme_tables.py#L1092)

```python
def data_efficiency_line(stats: Sequence[CurveStats], cap: int) -> str:
```

Writes the last findings bullet of the README, "Data efficiency (learning curves ...)". It
answers whether TabPFN needs less training data than XGBoost, using the learning curves: both
models trained on growing amounts of data, 10 repeats per size. The bullet is assembled from
four parts, each written by its own function.

**Inputs.** `stats`: one [`CurveStats`](#CurveStats) per curve, normally by rows and by matches (from
[`curve_stats`](#curve-stats)). `cap`: the TabPFN context cap in rows.

**How it works.**

1. Keep the *usable* curves: those with at least one complete repeat and results for both
   `tabpfn` and `xgboost`. If none is usable, return "- **Data efficiency (learning curves):**
   not yet available for both TabPFN and XGBoost."
2. Title: "(learning curves, candidate level, N of P planned repeats)". If the curves have
   different numbers of complete repeats, each curve is named with its own count.
3. [`_macro_sentence`](#u-macro-sentence): macro F1, TabPFN against XGBoost, with repeats won.
4. [`_distinct_clause`](#u-distinct-clause): where repeats coincide and how they are counted (often empty).
5. [`_pass_sentence`](#u-pass-sentence): the same comparison for pass F1.
6. Context cap: [`_cap_matches`](#u-cap-matches) gives the first number of training matches with more rows than
   the cap, and the bullet ends "From K matches on (more than 3,000 training rows) TabPFN sees
   only a 3,000-row subsample, while XGBoost sees every row." If there is no such size, or no
   by-matches curve, it says "Beyond 3,000 training rows ..." instead. This sentence is always
   present, because a comparison at large sizes is a comparison with a subsampled TabPFN.

**The committed results**, part by part and then as a whole:

```python
stats = [real_rows, real_matches]
tab = rt.model_label("tabpfn", cap)
print("complete repeats:", {s.curve: len(s.repeats) for s in stats}, " planned:", real_rows.planned)
show("macro", rt._macro_sentence(stats, tab))
show("coinciding", rt._distinct_clause(stats).strip())
show("pass", rt._pass_sentence(stats))
print("first size above the cap:", rt._cap_matches(real_matches, cap), "matches")
print()
line = rt.data_efficiency_line(stats, cap)
show("bullet", line)
print("this bullet is in README.md:", line in README)
```

Output:

```text
complete repeats: {'rows': 10, 'matches': 10}  planned: 10
macro: By rows, TabPFN (3,000-row context) has the higher mean macro F1 at 100 rows, 300 rows, 1,000
    rows and 3,000 rows (29 of 40 repeats won) and XGBoost at all rows (TabPFN wins 3 of 7); by
    matches, TabPFN (3,000-row context) has the higher mean macro F1 at 1 match and 5 matches (13 of
    19 repeats won) and XGBoost at 2 matches, 3 matches, 4 matches and 6 matches (TabPFN wins 11 of
    37).
coinciding: At all rows, 5 matches and 6 matches some repeats coincide, and repeats won count each
    distinct split once (see the learning-curve table).
pass: In pass F1 TabPFN is above or level at every size.
first size above the cap: 2 matches

bullet: - **Data efficiency (learning curves, candidate level, 10 of 10 planned repeats):** By rows,
    TabPFN (3,000-row context) has the higher mean macro F1 at 100 rows, 300 rows, 1,000 rows and
    3,000 rows (29 of 40 repeats won) and XGBoost at all rows (TabPFN wins 3 of 7); by matches,
    TabPFN (3,000-row context) has the higher mean macro F1 at 1 match and 5 matches (13 of 19
    repeats won) and XGBoost at 2 matches, 3 matches, 4 matches and 6 matches (TabPFN wins 11 of
    37). At all rows, 5 matches and 6 matches some repeats coincide, and repeats won count each
    distinct split once (see the learning-curve table). In pass F1 TabPFN is above or level at every
    size. From 2 matches on (more than 3,000 training rows) TabPFN sees only a 3,000-row subsample,
    while XGBoost sees every row.
this bullet is in README.md: True
```

The bullet claims no general advantage for either model: TabPFN has the higher mean macro F1 with
few rows, XGBoost with all rows, and the picture by matches is not monotone, so the sizes are
listed.

**Hand-made inputs.** A clean switch on both curves, a run in which the curves have different
numbers of repeats, a by-rows curve alone, and a curve without TabPFN:

```python
up, down = 0.01, -0.01
rows = toy_stats("rows", [up, up, up, down, down])
matches = toy_stats("matches", [up, up, up, down, down, down])
show("clean switch", rt.data_efficiency_line([rows, matches], 3000))

fewer = toy_stats("matches", [up, up, up, down, down, down], repeats=2)
title = rt.data_efficiency_line([rows, fewer], 3000).split(":**")[0]
show("different repeat counts", title)

alone = rt.data_efficiency_line([toy_stats("rows", [up] * 5)], 3000)
show("by rows only", alone.split(":** ")[1])

no_tabpfn = toy_stats("rows", [up] * 5)
no_tabpfn.models = ["rules", "xgboost"]
show("TabPFN missing", rt.data_efficiency_line([no_tabpfn], 3000))
```

Output:

```text
clean switch: - **Data efficiency (learning curves, candidate level, 3 of 10 planned repeats):**
    With up to 1,000 rows or 3 matches, TabPFN (3,000-row context) has the higher mean macro F1 (9
    of 9 and 9 of 9 repeats won); from 3,000 rows or 4 matches on, XGBoost does (TabPFN wins 0 of 6
    and 0 of 9). In pass F1 TabPFN is above with up to 1,000 rows or 3 matches and below from 3,000
    rows or 4 matches on. From 2 matches on (more than 3,000 training rows) TabPFN sees only a
    3,000-row subsample, while XGBoost sees every row.
different repeat counts: - **Data efficiency (learning curves, candidate level, 3 of 10 planned
    repeats by rows, 2 of 10 planned repeats by matches)
by rows only: At every training size TabPFN (3,000-row context) has the higher mean macro F1 (15 of
    15 repeats won). In pass F1 TabPFN is above at every size. Beyond 3,000 training rows TabPFN
    sees only a 3,000-row subsample, while XGBoost sees every row.
TabPFN missing: - **Data efficiency (learning curves):** not yet available for both TabPFN and
    XGBoost.
```

**Used by:** [`headline_lines`](#headline-lines), which calls it when `learning_curve.json` exists and at least one
curve has a complete repeat.

## Setup for the examples in this part of the module

The examples read the six committed result files and the committed `README.md`, which holds the
real output of this code. Nothing is written to the repository: every example that writes works on
a copy of the README in a temporary directory.

The generated markdown has very long lines (one bullet or one table row per line), so `show`
prints it wrapped to 100 columns; a continuation line is indented by six spaces. `call` runs a
function that prints (the command line) and shows what it printed together with its return value.

```python
import contextlib
import copy
import io
import tempfile
import textwrap
from pathlib import Path

from tracking_events import readme_tables as rt
from tracking_events.readme_tables import Results, load_results

res = load_results(Path("results"))   # the six committed result files, parsed from JSON


def show(text, first=None, skip=0):
    """Print markdown wrapped to 100 columns; `skip` lines are left out, then `first` lines shown."""
    lines = text.splitlines()[skip:]
    for line in lines[:first]:
        print(textwrap.fill(line, 100, subsequent_indent="      ", break_on_hyphens=False))
    if first is not None and len(lines) > first:
        print(f"... ({len(lines) - first} more lines)")


def edited(key):
    """A deep copy of one real result file ('lomo', 'curve', 'recall', ...), safe to change."""
    return copy.deepcopy(res.get(key))


def with_files(**files):
    """The real results with some files replaced; None stands for a file that does not exist."""
    return Results({**res.files, **files})


def call(fn, *args, **kwargs):
    """Run fn, then print what it wrote to stdout and stderr (wrapped) and its return value."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        code = fn(*args, **kwargs)
    show(buf.getvalue())
    print("-> returns", code)


def scores(e2e_pass, e2e_macro, cand_pass, cand_macro):
    """A minimal finished model: only the four F1 values that the label-variants table reads."""
    return {"complete": True, "folds_missing": [],
            "end_to_end": {"macro_f1": e2e_macro, "per_class": {"pass": {"f1": e2e_pass}}},
            "candidate": {"macro_f1": cand_macro, "per_class": {"pass": {"f1": cand_pass}}}}


def mini_lomo(synced, rawclock):
    """A tiny lomo_metrics.json: {model name: scores(...)} for each of the two label variants."""
    return Results({"lomo": {"variants": {"synced": {"models": synced},
                                          "rawclock": {"models": rawclock}}}})
```

---

<a id="missing-items"></a>

## `missing_items`

*function* · [`readme_tables.py:1132`](../../src/tracking_events/readme_tables.py#L1132)

```python
def missing_items(res: Results) -> list[Any]:
```

Returns the list of things the planned experiment run has not produced yet, as the result files
themselves report it. The experiment scripts write a `missing` list (for example "TabPFN without
the cap: no fold cached") into `run_config.json` and into `lomo_metrics.json`. An empty list
means the run is complete.

**How it works.** The list in `run_config.json` wins whenever that file has a `missing` key, even
an empty one. Only when the key (or the whole file) is absent is the list of `lomo_metrics.json`
used. With neither, the result is an empty list.

```python
print("real result files       :", rt.missing_items(res))

cfg = {"missing": ["lomo/synced/tabpfn_full: no fold cached"]}
lomo = {"missing": ["curve/rows: 3 of 10 repeats"]}
print("config lists one item   :", rt.missing_items(Results({"config": cfg, "lomo": lomo})))
print("config without the key  :", rt.missing_items(Results({"config": {}, "lomo": lomo})))
print("config says nothing left:", rt.missing_items(Results({"config": {"missing": []}, "lomo": lomo})))
print("no result files at all  :", rt.missing_items(Results({})))
```

Output:

```text
real result files       : []
config lists one item   : ['lomo/synced/tabpfn_full: no fold cached']
config without the key  : ['curve/rows: 3 of 10 repeats']
config says nothing left: []
no result files at all  : []
```

In the fourth call the config's empty list is taken at its word, so the item in the other file is
not consulted.

**Used by:** [`headline_lines`](#headline-lines) (the status line says "Still missing: N item(s)" or "Nothing listed
as missing") and [`block_setup_table`](#block-setup-table) (the wall-time total is labelled "Total so far" while
something is missing).

---

<a id="headline-lines"></a>

## `headline_lines`

*function* · [`readme_tables.py:1141`](../../src/tracking_events/readme_tables.py#L1141)

```python
def headline_lines(res: Results) -> list[str]:
```

Builds the summary at the top of the README: one status line and up to five bullets that answer
the two questions of the project (how well are events detected, and how does TabPFN compare with
XGBoost when labelled data is scarce). Every word that states a result is chosen by a fixed rule
from the numbers in the result files, so the summary cannot drift away from the tables.

Terms used in the bullets:

- *Leave-one-match-out*: each of the 7 matches is predicted by models trained on the other six.
  One held-out match is a *fold*. A model counts as finished when it has all 7 folds.
- *End-to-end F1*: labelled events found at the right time with the right class. Brackets are
  bootstrap 95% intervals.
- *Learned models*: XGBoost, TabPFN with a 3,000-row *context cap* (it is fitted on at most 3,000
  training rows) and TabPFN with the full context. The fourth model is a hand-written rule
  baseline.
- *Paired difference*: the difference between two models scored on the same resampled data. If
  its 95% interval contains 0, the text says "no clear difference".

**Returns** a list of markdown lines. [`block_headline`](#block-headline) joins them.

**How it works.**

1. Status line: what the brackets mean, and whether [`missing_items`](#missing-items) lists anything. It starts
   with a note if `run_config.json` does not exist. No time stamp of the run is shown. Then one
   empty line.
2. If `lomo_metrics.json` has no `synced` label variant, one bullet "Leave-one-match-out results:
   not yet run." is added and the function stops.
3. Pass bullet, written by [`pass_headline`](#pass-headline).
4. Shot bullet, built here. It lists the end-to-end shot F1 with interval of every finished
   learned model, best first, and the number of labelled shots. Two words depend on the
   intervals: "wide" is added when even the narrowest interval is at least 0.1 wide, and the
   sentence ends with "the intervals overlap, so the ranking is not settled" when all intervals
   share a common value (the largest lower bound is at most the smallest upper bound), otherwise
   with "do not all overlap".
5. "Other" bullet, written by [`other_headline`](#other-headline).
6. Leave-one-match-out bullet: [`paired_sentence`](#paired-sentence) for TabPFN (capped) minus XGBoost, then the
   uncapped model against the capped one and against XGBoost. A comparison that is absent is
   named as "not yet run" or "not compared as a pair yet".
7. Learning-curve bullet: [`curve_stats`](#curve-stats) for the curve by rows and the curve by matches, then
   [`data_efficiency_line`](#data-efficiency-line). Without the file, or without a repeat that every model has finished,
   the bullet says "not yet run".

The first example shows the structure on the real result files: seven lines, of which the bullets
are several hundred characters long.

```python
lines = rt.headline_lines(res)
for i, line in enumerate(lines):
    print(i, f"({len(line):3d} chars)", line[:78] + ("..." if len(line) > 78 else ""))
```

Output:

```text
0 ( 81 chars) *Brackets: bootstrap 95% intervals over match halves. Nothing listed as missin...
1 (  0 chars) 
2 (552 chars) - **Passes are detected well.** On labelled passes (`synced` labels: event-fee...
3 (274 chars) - **Shots are uncertain:** only 171 labelled shots in 7 matches; end-to-end sh...
4 (319 chars) - **"Other" on-ball events (duels, tackles, clearances, recoveries, deflection...
5 (717 chars) - **Trained on the six other matches (leave-one-match-out):** TabPFN (3,000-ro...
6 (777 chars) - **Data efficiency (learning curves, candidate level, 10 of 10 planned repeat...
```

The shot bullet is the one assembled inside this function. The block below prints its inputs and
the two interval tests, then the finished line.

```python
vb = rt.lomo_variant(res, "synced")
print("labelled shots:", vb["dataset"]["events_per_class"]["shot"])
intervals = []
for name in ("xgboost", "tabpfn", "tabpfn_full"):
    f1, ci = rt._class_f1(vb["models"][name], "end_to_end", "shot")
    intervals.append(ci)
    print(f"{name:12s} shot F1 {f1:.4f}  interval {ci}  width {ci[1] - ci[0]:.3f}")
print("narrowest interval >= 0.1 wide ->", min(hi - lo for lo, hi in intervals) >= 0.1)
print("largest lower bound", max(lo for lo, _ in intervals),
      "<= smallest upper bound", min(hi for _, hi in intervals), "-> they overlap")
print()
show(rt.headline_lines(res)[3])
```

Output:

```text
labelled shots: 171
xgboost      shot F1 0.6099  interval [0.552, 0.6719]  width 0.120
tabpfn       shot F1 0.6554  interval [0.5981, 0.7152]  width 0.117
tabpfn_full  shot F1 0.6688  interval [0.6031, 0.7362]  width 0.133
narrowest interval >= 0.1 wide -> True
largest lower bound 0.6031 <= smallest upper bound 0.6719 -> they overlap

- **Shots are uncertain:** only 171 labelled shots in 7 matches; end-to-end shot F1 is 0.67 [0.60,
      0.74] for TabPFN (full context), 0.66 [0.60, 0.72] for TabPFN (3,000-row context) and 0.61
      [0.55, 0.67] for XGBoost; the wide intervals overlap, so the ranking is not settled.
```

All three intervals are about 0.12 to 0.13 wide and share the range 0.60 to 0.67, so the bullet
says "the wide intervals overlap, so the ranking is not settled".

Partial results are stated as partial. Here the uncapped TabPFN is removed from a copy of the
real file, two items are reported as missing and the learning-curve file does not exist:

```python
lomo = edited("lomo")
synced = lomo["variants"]["synced"]
del synced["models"]["tabpfn_full"]
del synced["paired"]["tabpfn_full_minus_tabpfn"], synced["paired"]["tabpfn_full_minus_xgboost"]
cfg = edited("config")
cfg["missing"] = ["lomo/synced/tabpfn_full: no fold cached", "learning curves"]

partial = rt.headline_lines(with_files(lomo=lomo, config=cfg, curve=None))
show(partial[0])
show("... " + partial[5][partial[5].index("TabPFN without"):])
show(partial[6])
print()
show("\n".join(rt.headline_lines(Results({}))))
```

Output:

```text
*Brackets: bootstrap 95% intervals over match halves. Still missing: 2 item(s) of the planned run;
      see the notes under each table.*
... TabPFN without the context cap: not yet run.
- **Data efficiency (learning curves):** not yet run.

*Result files: no `run_config.json` yet. Brackets: bootstrap 95% intervals over match halves.
      Nothing listed as missing.*

- Leave-one-match-out results: not yet run.
```

The first four printed lines are the status line, the end of the leave-one-match-out bullet and
the learning-curve bullet of the partial run. The part after the empty line is the complete
output for no result files at all.

**Used by:** [`block_headline`](#block-headline).

**Watch out:** the docstring calls the bullets "each short". On the real results the longest one
has 777 characters.

---

<a id="u-range"></a>

## `_range`

*function, internal helper* · [`readme_tables.py:1232`](../../src/tracking_events/readme_tables.py#L1232)

```python
def _range(values: Sequence[float]) -> str:
```

Formats the smallest and largest of some numbers as a range with two decimals, such as
`0.03–0.05` (with an en dash). When both ends print the same, only one number is returned.

```python
print(rt._range([0.0529, 0.0279, 0.0295]))
print(rt._range([0.051, 0.054]))
print(rt._range([0.2]))
```

Output:

```text
0.03–0.05
0.05
0.20
```

**Used by:** [`other_headline`](#other-headline), for the recall range and the F1 range of the learned models.

---

<a id="other-headline"></a>

## `other_headline`

*function* · [`readme_tables.py:1237`](../../src/tracking_events/readme_tables.py#L1237)

```python
def other_headline(vb: Json, cap: int) -> str:
```

Writes the headline bullet about the class "other" (duels, tackles, clearances and similar ball
contacts that are neither pass nor shot). A fixed rule picks one of three wordings: "essentially
undetected by the learned models", "weak" or "moderate".

**Inputs**

- `vb`: the block of one label variant from `lomo_metrics.json` (the headline passes the `synced`
  variant). The function reads, per model, the end-to-end recall and F1 of the class `other`.
  *Recall* is the share of labelled "other" events that a model found.
- `cap`: the TabPFN context cap, used only to print the model name "TabPFN (3,000-row context)".

**How it works.**

1. Find the model with the best end-to-end F1 for "other" among the finished models, the rule
   baseline included ([`_best_model`](#u-best-model)). If no model has finished: "no model has finished all folds
   yet".
2. Collect recall and F1 of every finished *learned* model (all models except the rules).
3. If the highest of those recalls is below `UNDETECTED_RECALL = 0.1`, the bullet says
   "essentially undetected by the learned models" and gives the recall range and F1 range
   ([`_range`](#u-range)), followed by the rule baseline's recall and F1 when the rules have finished.
4. Otherwise the best F1 from step 1 decides: below 0.4 is "weak", from 0.4 on "moderate", and
   the model that reaches it is named.
5. Every version ends with the same sentence about the noisy event clock.

```python
vb = edited("lomo")["variants"]["synced"]
for name in ("rules", "xgboost", "tabpfn", "tabpfn_full"):
    rec = vb["models"][name]["end_to_end"]["per_class"]["other"]
    print(f"{name:12s} recall {rec['recall']:.4f}  F1 {rec['f1']:.4f}")
print()
show(rt.other_headline(vb, 3000))
```

Output:

```text
rules        recall 0.2112  F1 0.2388
xgboost      recall 0.0529  F1 0.0941
tabpfn       recall 0.0279  F1 0.0526
tabpfn_full  recall 0.0295  F1 0.0557

- **"Other" on-ball events (duels, tackles, clearances, recoveries, deflections and other ball
      contacts) are essentially undetected by the learned models:** end-to-end recall 0.03–0.05 (F1
      0.05–0.09); the rule baseline reaches recall 0.21 (F1 0.24). This class keeps the noisy event
      clock and pulls every macro F1 down.
```

The learned models find 3% to 5% of the "other" events, all below the 0.1 limit, so the first
wording applies. The rules reach recall 0.21, which is reported but does not change the wording.

Now the same data with XGBoost changed by hand, first to recall 0.30 and F1 0.35, then to F1 0.45:

```python
vb = edited("lomo")["variants"]["synced"]
other = vb["models"]["xgboost"]["end_to_end"]["per_class"]["other"]

other.update(recall=0.30, f1=0.35)
show(rt.other_headline(vb, 3000))
other.update(f1=0.45)
show(rt.other_headline(vb, 3000))
```

Output:

```text
- **"Other" on-ball events (duels, tackles, clearances, recoveries, deflections and other ball
      contacts) are weak:** the best end-to-end F1 is 0.35, from XGBoost. This class keeps the noisy
      event clock and pulls every macro F1 down.
- **"Other" on-ball events (duels, tackles, clearances, recoveries, deflections and other ball
      contacts) are moderate:** the best end-to-end F1 is 0.45, from XGBoost. This class keeps the
      noisy event clock and pulls every macro F1 down.
```

**Used by:** [`headline_lines`](#headline-lines).

---

<a id="block-headline"></a>

## `block_headline`

*function* · [`readme_tables.py:1278`](../../src/tracking_events/readme_tables.py#L1278)

```python
def block_headline(res: Results) -> str:
```

Returns the `headline` region of the README as one string: the lines of [`headline_lines`](#headline-lines) joined
with newlines. Every generated region has one such builder that takes the parsed result files
and returns markdown.

```python
block = rt.block_headline(res)
print("same as the joined lines:", block == "\n".join(rt.headline_lines(res)))

readme = Path("README.md").read_text(encoding="utf-8")
region = next(r for r in rt.find_regions(readme) if r.name == "headline")
print("same as the text between the markers in README.md:",
      readme[region.start:region.end].strip() == block)
show(block, first=3)
```

Output:

```text
same as the joined lines: True
same as the text between the markers in README.md: True
*Brackets: bootstrap 95% intervals over match halves. Nothing listed as missing.*

- **Passes are detected well.** On labelled passes (`synced` labels: event-feed passes moved onto
      the named player's kick in the tracking; tolerance 0.5 s), all learned models reach end-to-end
      F1 0.88–0.89 (TabPFN (full context) 0.89 [0.88, 0.90], TabPFN (3,000-row context) 0.88 [0.87,
      0.89], XGBoost 0.88 [0.87, 0.89]); the rules reach 0.78. TabPFN (full context) is highest,
      0.004 above the next model, TabPFN (3,000-row context): paired lead over TabPFN (3,000-row
      context) +0.004 [+0.002, +0.006]; paired lead over XGBoost +0.006 [+0.002, +0.009].
... (4 more lines)
```

**Used by:** [`render_blocks`](#render-blocks), through the registry `BLOCKS` (name `headline`).

---

<a id="u-summary-takeaways"></a>

## `_summary_takeaways`

*function, internal helper* · [`readme_tables.py:1282`](../../src/tracking_events/readme_tables.py#L1282)

```python
def _summary_takeaways(res: Results, vb: Json, cap: int) -> list[str]:
```

Writes the one-line takeaways under the table of the `summary` region. Each line is worded by a
rule, so that it stays true when the result files change.

**Parameters**

- `res`: the parsed result files (the learning-curve file is read for the last line).
- `vb`: the `synced` variant of `lomo_metrics.json`.
- `cap`: the TabPFN context cap, for the model label.

**Returns** a list of markdown bullets. A bullet whose inputs are missing is left out.

**How it works.**

1. Passes: the word after "detected" comes from [`_quality_word`](#u-quality-word) applied to the best learned
   model's end-to-end pass F1. The bullet gives the range over the learned models ([`_range`](#u-range)) and
   the F1 of the rule baseline.
2. Shots: the learned model with the highest end-to-end shot F1, with its bootstrap interval, and
   the number of labelled shots.
3. "Other": the same rule as [`other_headline`](#other-headline). If every learned model's end-to-end recall is
   below `UNDETECTED_RECALL`, the class is "essentially undetected"; otherwise only the F1 range
   is stated.
4. TabPFN against XGBoost: "level with all training data" only if [`_paired_verdict`](#u-paired-verdict) is "none" for
   every metric of the paired record (each paired 95% interval contains 0). Otherwise the bullet
   says the two differ on some metrics and links to the paired table.
5. Data efficiency: [`compare_sizes`](#compare-sizes) on the curve by rows gives the sizes where TabPFN's mean
   macro F1 is above and below XGBoost's; [`_size_group`](#u-size-group) words them.

```python
vb = rt.lomo_variant(res, "synced")
for line in rt._summary_takeaways(res, vb, 3000):
    show(line)
```

Output:

```text
- **Passes are detected well:** the learned models reach F1 0.88–0.89, the rule baseline 0.78.
- **Shots are uncertain:** only 171 labelled shots; the best model, TabPFN (full context), reaches
      F1 0.67 [0.60, 0.74] (bootstrap 95% interval).
- **"Other" events are essentially undetected by the learned models** (F1 0.05–0.09): duels,
      tackles, clearances, recoveries, deflections and other ball contacts.
- **TabPFN and XGBoost are level with all training data:** no clear difference between TabPFN
      (3,000-row context) and XGBoost on any metric (paired 95% intervals contain 0).
- **Data efficiency:** in the learning curve by training rows (candidate level), TabPFN (3,000-row
      context) has the higher mean macro F1 up to 3,000 rows and XGBoost with all training rows.
```

The fourth bullet changes when one paired interval no longer contains 0:

```python
lomo = edited("lomo")
rec = lomo["variants"]["synced"]["paired"]["tabpfn_minus_xgboost"]["end_to_end_pass_f1"]
rec["difference"], rec["ci95"] = 0.02, [0.01, 0.03]
show(rt._summary_takeaways(with_files(lomo=lomo), lomo["variants"]["synced"], 3000)[3])
```

Output:

```text
- **TabPFN and XGBoost differ on some metrics with all training data:** see the [paired
      differences](#paired-differences) of TabPFN (3,000-row context) and XGBoost.
```

**Used by:** [`summary_lines`](#summary-lines).

---

<a id="u-summary-takeaways--f1s"></a>

## `_summary_takeaways.f1s`

*nested function* · [`readme_tables.py:1301`](../../src/tracking_events/readme_tables.py#L1301)

```python
def f1s(cls: str) -> list[float]:
```

Returns the end-to-end F1 of one class (`"pass"`, `"shot"` or `"other"`) for every learned model
that has finished all folds, leaving out values that are missing. It is defined inside
[`_summary_takeaways`](#u-summary-takeaways) because it reads the list of learned models collected there.

A nested function cannot be imported, so the example reaches it through its parent: the range
in the pass bullet is the smallest and the largest of these values.

```python
vb = rt.lomo_variant(res, "synced")
for name in ("xgboost", "tabpfn", "tabpfn_full"):
    print(f"{name:12s} end-to-end pass F1 {rt._class_f1(vb['models'][name], 'end_to_end', 'pass')[0]}")
print()
show(rt._summary_takeaways(res, vb, 3000)[0])
```

Output:

```text
xgboost      end-to-end pass F1 0.8822
tabpfn       end-to-end pass F1 0.8839
tabpfn_full  end-to-end pass F1 0.8879

- **Passes are detected well:** the learned models reach F1 0.88–0.89, the rule baseline 0.78.
```

**Used by:** [`_summary_takeaways`](#u-summary-takeaways) only.

---

<a id="summary-lines"></a>

## `summary_lines`

*function* · [`readme_tables.py:1367`](../../src/tracking_events/readme_tables.py#L1367)

```python
def summary_lines(res: Results) -> list[str]:
```

Builds the lines of the `summary` region, the short version at the top of the README. A reader
who stops after this region knows the setup and the main results.

**Returns** a list of markdown lines. [`block_summary`](#block-summary) joins them.

**How it works.**

1. Without a `synced` variant in `lomo_metrics.json` the result is one line, "Leave-one-match-out
   results: not yet run."
2. Five setup bullets: task, data, pipeline, models, evaluation. The counts of labelled events
   and candidates and the tolerance come from the `dataset` part of `lomo_metrics.json`, the
   number of features and the context cap from `run_config.json`.
3. One table of end-to-end F1 for pass, shot and "other", one row per model. It shows point
   estimates only; the intervals are in the `headline` and `lomo_table` regions. A model that has
   not finished every fold shows its state instead ([`_state_cell`](#u-state-cell)).
4. The takeaways of [`_summary_takeaways`](#u-summary-takeaways), then one fixed caveat line that links to the README
   section on what to take from the results.

```python
lines = rt.summary_lines(res)
for i, line in enumerate(lines):
    print(f"{i:2d}", line[:90] + ("..." if len(line) > 90 else ""))
```

Output:

```text
 0 **Setup**
 1 
 2 - **Task:** detect passes, shots and other on-ball events from player and ball tracking al...
 3 - **Data:** 7 open Bundesliga and 2. Bundesliga matches with 25 fps tracking; 9,316 labell...
 4 - **Pipeline:** physics rules propose ball-touch moments (16,261 candidates); 33 features ...
 5 - **Models:** a rule baseline, XGBoost, and TabPFN on CPU with a 3,000-row context and wit...
 6 - **Evaluation:** leave-one-match-out. End-to-end F1: a labelled event counts as found whe...
 7 
 8 **Main results** (end-to-end F1, each match predicted by models trained on the others):
 9 
10 | Model | Pass | Shot | Other |
11 | --- | ---: | ---: | ---: |
12 | Rules | 0.78 | 0.44 | 0.24 |
13 | XGBoost | 0.88 | 0.61 | 0.09 |
14 | TabPFN (3,000-row context) | 0.88 | 0.66 | 0.05 |
15 | TabPFN (full context) | 0.89 | 0.67 | 0.06 |
16 
17 - **Passes are detected well:** the learned models reach F1 0.88–0.89, the rule baseline 0...
18 - **Shots are uncertain:** only 171 labelled shots; the best model, TabPFN (full context),...
19 - **"Other" events are essentially undetected by the learned models** (F1 0.05–0.09): duel...
20 - **TabPFN and XGBoost are level with all training data:** no clear difference between Tab...
21 - **Data efficiency:** in the learning curve by training rows (candidate level), TabPFN (3...
22 - **Caveat:** these scores use labels moved onto the kick in the tracking; see [what to ta...
```

Partial results are stated as partial. Here the uncapped TabPFN is removed from a copy of the
real file; with no result files at all there is a single line.

```python
lomo = edited("lomo")
del lomo["variants"]["synced"]["models"]["tabpfn_full"]
show(rt.summary_lines(with_files(lomo=lomo))[15])
print()
show("\n".join(rt.summary_lines(Results({}))))
```

Output:

```text
| TabPFN (full context) | not yet run | not yet run | not yet run |

*Leave-one-match-out results: not yet run.*
```

**Used by:** [`block_summary`](#block-summary).

---

<a id="block-summary"></a>

## `block_summary`

*function* · [`readme_tables.py:1421`](../../src/tracking_events/readme_tables.py#L1421)

```python
def block_summary(res: Results) -> str:
```

Returns the `summary` region of the README as one string: the lines of [`summary_lines`](#summary-lines) joined
with newlines.

```python
block = rt.block_summary(res)
readme = Path("README.md").read_text(encoding="utf-8")
region = next(r for r in rt.find_regions(readme) if r.name == "summary")
print("same as the text between the markers in README.md:",
      readme[region.start:region.end].strip() == block)
print("first region of the README:", rt.find_regions(readme)[0].name)
```

Output:

```text
same as the text between the markers in README.md: True
first region of the README: summary
```

**Used by:** [`render_blocks`](#render-blocks), through the registry `BLOCKS` (name `summary`).

---

<a id="block-lomo-table"></a>

## `block_lomo_table`

*function* · [`readme_tables.py:1425`](../../src/tracking_events/readme_tables.py#L1425)

```python
def block_lomo_table(res: Results) -> str:
```

Builds the main results table of the README (region `lomo_table`): F1 per class and macro F1 for
the four models under leave-one-match-out, where each of the 7 matches is predicted by models
trained on the other six.

The block contains two tables. *End to end* scores labelled events found at the right time with
the right class. *Candidate level* scores the classifier on the candidate rows only (a candidate
is a moment where the ball's movement changes abruptly near a player). *Macro F1* is the plain
average of the per-class F1 values.

**How it works.**

1. Without `lomo_metrics.json`, or without its `synced` label variant, a one-line "not yet"
   message is returned.
2. An intro line states the number of matches, the tolerance (how far in time a detection may be
   from the label) and the number of bootstrap resamples.
3. For each of the two levels: a title with the number of events or rows, then a table with one
   row per model in `LOMO_MODELS` (rules, XGBoost, TabPFN capped, TabPFN full context). The
   column headers carry the class sizes. Each cell is "F1 [lower, upper]" with two decimals
   ([`fmt_val_ci`](#fmt-val-ci)). A model without all 7 folds gets "not yet run" or "running: k of 7 folds" in
   all four cells instead of numbers.
4. A closing note says whether every model is complete ([`_status_note`](#u-status-note)).

```python
show(rt.block_lomo_table(res), first=10)
```

Output:

```text
Leave-one-match-out over 7 matches, `synced` labels (tolerance 0.5 s). Each cell: F1 [percentile
      bootstrap 95% interval, 1,000 resamples of match halves].

**End to end** (9,316 labelled events, matched one-to-one; macro F1 over pass, shot and other):

| Model | Pass F1 (6,062 events) | Shot F1 (171 events) | Other F1 (3,083 events) | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Rules | 0.78 [0.76, 0.79] | 0.44 [0.39, 0.48] | 0.24 [0.22, 0.26] | 0.48 [0.46, 0.50] |
| XGBoost | 0.88 [0.87, 0.89] | 0.61 [0.55, 0.67] | 0.09 [0.08, 0.11] | 0.53 [0.51, 0.55] |
| TabPFN (3,000-row context) | 0.88 [0.87, 0.89] | 0.66 [0.60, 0.72] | 0.05 [0.03, 0.07] | 0.53
      [0.51, 0.55] |
| TabPFN (full context) | 0.89 [0.88, 0.90] | 0.67 [0.60, 0.74] | 0.06 [0.05, 0.07] | 0.54 [0.51,
      0.56] |
... (11 more lines)
```

A model that is still running never shows half-finished numbers. Here TabPFN has 5 of 7 folds
and the uncapped TabPFN is absent (a copy of the real file, changed by hand):

```python
lomo = edited("lomo")
models = lomo["variants"]["synced"]["models"]
del models["tabpfn_full"]
models["tabpfn"].update(complete=False, n_folds_done=5, folds_missing=["J03WQQ", "J03WR9"])

text = rt.block_lomo_table(with_files(lomo=lomo))
show("\n".join(line for line in text.splitlines()[4:10] if "TabPFN" in line or "Model" in line))
show(text.splitlines()[-1])
print()
print(rt.block_lomo_table(with_files(lomo=None)))
```

Output:

```text
| Model | Pass F1 (6,062 events) | Shot F1 (171 events) | Other F1 (3,083 events) | Macro F1 |
| TabPFN (3,000-row context) | running: 5 of 7 folds | running: 5 of 7 folds | running: 5 of 7 folds
      | running: 5 of 7 folds |
| TabPFN (full context) | not yet run | not yet run | not yet run | not yet run |
*Partial results; not yet run: TabPFN (full context); incomplete: TabPFN (3,000-row context)
      (running: 5 of 7 folds).*

*Not yet available: `results/lomo_metrics.json` does not exist.*
```

**Used by:** [`render_blocks`](#render-blocks), through `BLOCKS` (name `lomo_table`).

---

<a id="block-paired-table"></a>

## `block_paired_table`

*function* · [`readme_tables.py:1479`](../../src/tracking_events/readme_tables.py#L1479)

```python
def block_paired_table(res: Results) -> str:
```

Builds the table of paired model differences (region `paired_table`). A *paired difference* is
"first model minus second model" on the same held-out matches, with a bootstrap 95% interval for
which both models are scored on the same resampled match halves. The reading rule is in the last
column: an interval that contains 0 means "no clear difference", otherwise the model on the
positive side is "ahead".

**How it works.**

1. Three comparisons are listed, in the order of `PAIRED_MODELS`: TabPFN (capped) minus XGBoost,
   TabPFN (full context) minus TabPFN (capped), TabPFN (full context) minus XGBoost.
2. Each comparison has four rows, one per metric in `PAIRED_METRICS` (end-to-end pass F1,
   end-to-end macro F1, candidate-level pass F1, candidate-level macro F1). The cells are the two
   scores with three decimals, the signed difference, the signed interval and the reading from
   [`_paired_verdict`](#u-paired-verdict).
3. A comparison that is absent from the file gets a single row: "not yet computed" when both
   models have all folds, "not yet run" otherwise. A comparison on fewer than 7 folds is named in
   the closing note.

```python
lines = rt.block_paired_table(res).splitlines()
print(len(lines), "lines; the intro, the header, four of the twelve rows and the closing note:")
show("\n".join([lines[0], "", lines[2], lines[4], lines[8], lines[9], lines[12], "", lines[-1]]))
```

Output:

```text
18 lines; the intro, the header, four of the twelve rows and the closing note:
Paired differences on the same held-out matches (`synced` labels); the bootstrap resamples match
      halves and uses the same draws for both models. Difference: first minus second. A 95% interval
      that contains 0 means no clear difference.

| Comparison | Metric | First | Second | Difference | 95% interval | Reading |
| TabPFN (3,000-row context) minus XGBoost | end-to-end pass F1 | 0.884 | 0.882 | +0.002 | [-0.003,
      +0.006] | no clear difference |
| TabPFN (full context) minus TabPFN (3,000-row context) | end-to-end pass F1 | 0.888 | 0.884 |
      +0.004 | [+0.002, +0.006] | full context ahead |
| TabPFN (full context) minus TabPFN (3,000-row context) | end-to-end macro F1 | 0.537 | 0.531 |
      +0.007 | [-0.010, +0.023] | no clear difference |
| TabPFN (full context) minus XGBoost | end-to-end pass F1 | 0.888 | 0.882 | +0.006 | [+0.002,
      +0.009] | full context ahead |

*Based on the folds listed in `results/lomo_metrics.json` (`paired.*.folds`).*
```

First row: TabPFN (capped) 0.884 against XGBoost 0.882, interval from -0.003 to +0.006, which
contains 0. Second row: the uncapped TabPFN is ahead of the capped one by 0.004 with an interval
that stays above 0. On macro F1 (third row) the same pair shows no clear difference.

With the third comparison deleted from a copy of the file and the second one reduced to 5 folds:

```python
lomo = edited("lomo")
paired = lomo["variants"]["synced"]["paired"]
del paired["tabpfn_full_minus_xgboost"]
paired["tabpfn_full_minus_tabpfn"]["folds"] = paired["tabpfn_full_minus_tabpfn"]["folds"][:5]

text = rt.block_paired_table(with_files(lomo=lomo))
show("\n".join(text.splitlines()[-3:]))
```

Output:

```text
| TabPFN (full context) minus XGBoost | all | not yet computed |  |  |  |  |

*Partial: TabPFN (full context) minus TabPFN (3,000-row context): 5 of 7 folds; TabPFN (full
      context) minus XGBoost: not yet computed (no `paired.tabpfn_full_minus_xgboost` in
      `results/lomo_metrics.json`).*
```

**Used by:** [`render_blocks`](#render-blocks), through `BLOCKS` (name `paired_table`).

---

<a id="block-learning-curve-table"></a>

## `block_learning_curve_table`

*function* · [`readme_tables.py:1542`](../../src/tracking_events/readme_tables.py#L1542)

```python
def block_learning_curve_table(res: Results) -> str:
```

Builds the learning-curve tables (region `learning_curve_table`): how the scores grow with the
amount of training data. There are two curves, one by number of training rows (100, 300, 1,000,
3,000, all) and one by number of training matches (1 to 6). Each size is measured in several
*repeats*: a repeat holds out one match and draws training subsets from the other six. Ten
repeats are planned.

**How it works**, for each curve:

1. [`curve_stats`](#curve-stats) selects the repeats that every model has finished for every size and computes
   mean and standard deviation per model and size. Without such a repeat the curve gets one line
   "not yet run (0 of 10 planned repeats ...)".
2. A title line says how many of the planned repeats are used.
3. One table row per size: the mean ± std macro F1 of each model, the mean difference TabPFN
   minus XGBoost, the number of repeats TabPFN won, and the mean ± std pass F1 of each model.
   For the curve by matches the size label also gives the mean number of rows.
4. Notes below the table: which repeats were used and where the numbers come from, then a
   "Repeated splits" footnote when two repeats of one size are identical ([`duplicate_note`](#duplicate-note)), then
   a reminder that TabPFN sees only a 3,000-row subsample of larger training sets.

In the "repeats won" column a size with identical repeats counts each distinct split once
("3 of 7 distinct"). If the stored scores cannot decide that count, the cell reads
"k of n, incl. repeated splits".

A table row has nine cells and is about 300 characters long, so the example prints two rows of
the real table as header and cell side by side, and then the notes.

```python
text = rt.block_learning_curve_table(res)
lines = text.splitlines()
show(lines[0])


def cells(line):
    return [c.strip() for c in line.strip("|").split("|")]


header, first_row, last_row = cells(lines[2]), cells(lines[4]), cells(lines[8])
for h, a, b in zip(header, first_row, last_row):
    print(f"  {h:50s} {a:15s} {b}")
print()
show("\n".join(lines[10:15]))
```

Output:

```text
**By training rows** (10 of 10 planned repeats, the repeats complete for every model shown;
      candidate level, `synced` labels; mean ± std over repeats):
  Training size                                      100 rows        all (13,946 rows)
  Rules macro F1                                     0.582 ± 0.024   0.588 ± 0.019
  XGBoost macro F1                                   0.464 ± 0.041   0.652 ± 0.025
  TabPFN (3,000-row context) macro F1                0.500 ± 0.062   0.643 ± 0.011
  TabPFN (3,000-row context) minus XGBoost (macro)   +0.036 ± 0.034  -0.009 ± 0.018
  Repeats won by TabPFN (3,000-row context)          8 of 10         3 of 7 distinct
  Rules pass F1                                      0.791 ± 0.030   0.788 ± 0.020
  XGBoost pass F1                                    0.821 ± 0.039   0.906 ± 0.017
  TabPFN (3,000-row context) pass F1                 0.857 ± 0.019   0.907 ± 0.015

*Repeats used: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 (macro F1 from the file's `summary` /
      `paired_tabpfn_minus_xgboost` entries, which cover exactly these repeats; pass F1 computed
      from the per-repeat `rows`).*

*Repeated splits. At all rows, repeats 7, 8 and 9 coincide with repeats 0, 1 and 2 respectively
      (identical held-out match, training size and stored scores for every model), so this size has
      7 distinct splits; TabPFN (3,000-row context) wins 3 of the 7 distinct splits. The means ± std
      in that row are over all 10 repeats and so include the 3 repeated splits.*

*Beyond 3,000 training rows TabPFN is fitted on a class-stratified 3,000-row subsample, while
      XGBoost and the rules see every row.*
```

With 100 training rows TabPFN is 0.036 above XGBoost on average and wins 8 of 10 repeats. With
all rows it is 0.009 below. At that size repeats 7, 8 and 9 are identical to repeats 0, 1 and 2,
so only 7 distinct splits exist and TabPFN wins 3 of them.

Partial results: a copy of the file in which TabPFN has finished only repeats 0 to 2.

```python
curve = edited("curve")
block = curve["variants"]["synced"]
block["rows"] = [r for r in block["rows"] if not (r["model"] == "tabpfn" and r["repeat"] >= 3)]

lines = rt.block_learning_curve_table(with_files(curve=curve)).splitlines()
show(lines[0])
print("first row:", cells(lines[4])[:6])
show(lines[10])
print()
print(rt.block_learning_curve_table(with_files(curve=None)))
```

Output:

```text
**By training rows** (3 of 10 planned repeats, the repeats complete for every model shown; candidate
      level, `synced` labels; mean ± std over repeats):
first row: ['100 rows', '0.597 ± 0.016', '0.485 ± 0.075', '0.528 ± 0.102', '+0.043 ± 0.029', '3 of 3']
*Repeats used: 0, 1, 2 (macro F1 computed from the per-repeat `rows`; pass F1 computed from the
      per-repeat `rows`); partial: 3 of 10 planned repeats.*

*Not yet available: `results/learning_curve.json` does not exist.*
```

Only the three repeats common to all models are used, and the means are now computed from the
per-repeat rows because the file's own summary covers ten repeats.

**Used by:** [`render_blocks`](#render-blocks), through `BLOCKS` (name `learning_curve_table`).

---

<a id="u-recall-row"></a>

## `_recall_row`

*function, internal helper* · [`readme_tables.py:1630`](../../src/tracking_events/readme_tables.py#L1630)

```python
def _recall_row(rows: Any, label: str, tol: float, match: str = "ALL") -> Any:
```

Looks up one recall value in a list of records from `candidate_recall.json`. Each record there
holds the share of labelled events that have a candidate nearby, for one match (or `"ALL"`
matches pooled), one group of labels and one time tolerance in seconds.

**Returns** the `recall` of the first record that matches the label name, the tolerance and the
match (default `"ALL"`), or `None` if there is none or `rows` is `None`.

```python
rows = [
    {"match_id": "J03WPY", "label_name": "pass+shot", "tolerance_s": 0.5, "recall": 0.70},
    {"match_id": "ALL", "label_name": "pass+shot", "tolerance_s": 0.5, "recall": 0.68},
    {"match_id": "ALL", "label_name": "pass+shot", "tolerance_s": 1.0, "recall": 0.89},
    {"match_id": "ALL", "label_name": "shot", "tolerance_s": 0.5, "recall": 0.49},
]
print(rt._recall_row(rows, "pass+shot", 0.5))
print(rt._recall_row(rows, "pass+shot", 1.0))
print(rt._recall_row(rows, "pass+shot", 0.5, match="J03WPY"))
print(rt._recall_row(rows, "shot", 1.0), rt._recall_row(None, "shot", 0.5))

real = res.get("recall")["recall"]
print("real file, raw event clock, passes and shots within 0.5 s:",
      rt._recall_row(real["raw"], "pass+shot", 0.5))
```

Output:

```text
0.68
0.89
0.7
None None
real file, raw event clock, passes and shots within 0.5 s: 0.651693
```

**Used by:** [`block_variants_table`](#block-variants-table) (all twelve cells of the recall table) and
[`heldout_offset_line`](#heldout-offset-line).

---

<a id="u-variant-row"></a>

## `_variant_row`

*function, internal helper* · [`readme_tables.py:1642`](../../src/tracking_events/readme_tables.py#L1642)

```python
def _variant_row(rows: Any, measure: str, label: str) -> Any:
```

Looks up one pooled value in the `variants.<name>.rows` list of `candidate_recall.json`. Those
records carry a `measure` field, either [`candidate_recall`](labels.md#candidate-recall) (the event has some candidate nearby)
or [`matching_rate`](labels.md#matching-rate) (the event receives a candidate of its own in the one-to-one matching), next
to the label name. Returns the `recall` field of the first `"ALL"` record with the given measure
and label, or `None`.

```python
rows = [
    {"measure": "candidate_recall", "label_name": "other", "match_id": "ALL", "recall": 0.60},
    {"measure": "matching_rate", "label_name": "other", "match_id": "J03WPY", "recall": 0.47},
    {"measure": "matching_rate", "label_name": "other", "match_id": "ALL", "recall": 0.44},
]
print(rt._variant_row(rows, "matching_rate", "other"))
print(rt._variant_row(rows, "candidate_recall", "other"))
print(rt._variant_row(rows, "matching_rate", "pass"))

real = res.get("recall")["variants"]["synced"]["rows"]
print("real file:", rt._variant_row(real, "matching_rate", "other"))
```

Output:

```text
0.44
0.6
None
real file: 0.442102
```

**Used by:** [`block_variants_table`](#block-variants-table), for its last bullet (the share of "other" events that
receive their own candidate, 44.2% on the real data).

---

<a id="VariantLeads"></a>

## `VariantLeads`

*class* · [`readme_tables.py:1658`](../../src/tracking_events/readme_tables.py#L1658)

```python
@dataclass
class VariantLeads:
```

A small record that answers, for one label variant, "who scores highest on each of the four
metrics of the label-variants table: the rule baseline or a learned model?". A *label variant* is
one of the two ways the event labels are placed in time (`synced` and `rawclock`). The four
metrics are those of `VARIANT_METRICS`: end-to-end pass F1, end-to-end macro F1, candidate pass
F1 and candidate macro F1.

| Field | Meaning |
| --- | --- |
| `status` | One tuple per metric: (metric label, status, best learned models). The status is `'rules'` (rule baseline above every learned model), `'level'` (rule baseline equal to the best learned model) or `'learned'` (a learned model above the rule baseline). The third item lists the learned model or models with the highest value. |
| `n_learned` | How many learned models were compared (1 or 2). |

All comparisons use the scores rounded to three decimals.

```python
leads = rt.VariantLeads(
    status=[("end-to-end pass F1", "learned", ["tabpfn"]),
            ("end-to-end macro F1", "level", ["xgboost"]),
            ("candidate pass F1", "learned", ["xgboost", "tabpfn"]),
            ("candidate macro F1", "rules", ["xgboost"])],
    n_learned=2,
)
for row in leads.status:
    print(row)
print("metrics led by a learned model:", leads.metrics("learned"))
```

Output:

```text
('end-to-end pass F1', 'learned', ['tabpfn'])
('end-to-end macro F1', 'level', ['xgboost'])
('candidate pass F1', 'learned', ['xgboost', 'tabpfn'])
('candidate macro F1', 'rules', ['xgboost'])
metrics led by a learned model: ['end-to-end pass F1', 'candidate pass F1']
```

**Used by:** [`_variant_leads`](#u-variant-leads) creates it; [`ranking_sentence`](#ranking-sentence) turns it into words.

---

<a id="VariantLeads--metrics"></a>

## `VariantLeads.metrics`

*method* · [`readme_tables.py:1667`](../../src/tracking_events/readme_tables.py#L1667)

```python
def metrics(self, status: str) -> list[str]:
```

Returns the labels of the metrics that have the given status (`'rules'`, `'level'` or
`'learned'`), in table order.

```python
leads = rt._variant_leads(res, "rawclock")     # the real results on the rawclock labels
print("rule baseline leads on:")
show(", ".join(leads.metrics("rules")))
print("level on:", leads.metrics("level"), " a learned model leads on:", leads.metrics("learned"))
```

Output:

```text
rule baseline leads on:
end-to-end pass F1, end-to-end macro F1, candidate pass F1, candidate macro F1
level on: []  a learned model leads on: []
```

On the real `rawclock` results the rule baseline leads on all four metrics.

**Used by:** [`ranking_sentence`](#ranking-sentence), which counts the metrics per status and lists their names.

---

<a id="u-variant-leads"></a>

## `_variant_leads`

*function, internal helper* · [`readme_tables.py:1671`](../../src/tracking_events/readme_tables.py#L1671)

```python
def _variant_leads(res: Results, variant: str) -> VariantLeads | None:
```

Compares the rule baseline with the learned models on one label variant and records the leader
of each of the four table metrics as a [`VariantLeads`](#VariantLeads).

**How it works.**

1. Take the models of `CORE_MODELS` (rules, XGBoost, capped TabPFN) that have all folds on this
   variant. Return `None` unless the rules and at least one learned model are among them.
2. For each metric, read every model's score and round it to three decimals. Return `None` if a
   score is absent.
3. `top` is the best learned score, `tops` the learned model or models that reach it. The status
   is `'rules'` if the rule baseline is above `top`, `'level'` if equal, `'learned'` if below.

```python
synced = {"rules":   scores(0.78, 0.48, 0.79, 0.66),
          "xgboost": scores(0.88, 0.48, 0.90, 0.65),
          "tabpfn":  scores(0.89, 0.47, 0.90, 0.64)}
mini = mini_lomo(synced, rawclock={"xgboost": scores(0.50, 0.31, 0.42, 0.37)})

print("metric order: end-to-end pass, end-to-end macro, candidate pass, candidate macro")
for name, m in synced.items():
    print(f"{name:8s}", [rt._class_f1(m, level, cls)[0] for level, cls, _ in rt.VARIANT_METRICS])
leads = rt._variant_leads(mini, "synced")
for row in leads.status:
    print(row)
print("n_learned:", leads.n_learned)
print("rawclock (no rule baseline there):", rt._variant_leads(mini, "rawclock"))
```

Output:

```text
metric order: end-to-end pass, end-to-end macro, candidate pass, candidate macro
rules    [0.78, 0.48, 0.79, 0.66]
xgboost  [0.88, 0.48, 0.9, 0.65]
tabpfn   [0.89, 0.47, 0.9, 0.64]
('end-to-end pass F1', 'learned', ['tabpfn'])
('end-to-end macro F1', 'level', ['xgboost'])
('candidate pass F1', 'learned', ['xgboost', 'tabpfn'])
('candidate macro F1', 'rules', ['xgboost'])
n_learned: 2
rawclock (no rule baseline there): None
```

Metric by metric: TabPFN leads on end-to-end pass F1 (0.89). On end-to-end macro F1 the rules
equal the best learned model (0.48), so the status is `'level'`. On candidate pass F1 both
learned models share the top value. On candidate macro F1 the rules are ahead (0.66).

**Used by:** [`ranking_sentence`](#ranking-sentence).

**Watch out:** the uncapped TabPFN (`tabpfn_full`) is not part of this comparison, because it is
not run on the `rawclock` labels.

---

<a id="ranking-sentence"></a>

## `ranking_sentence`

*function* · [`readme_tables.py:1692`](../../src/tracking_events/readme_tables.py#L1692)

```python
def ranking_sentence(res: Results) -> str:
```

Writes the sentences under the label-variants table that say which model scores highest on each
label variant, and whether the ranking changes between the two variants. This is one of the main
findings of the project: on the `synced` labels (passes and shots moved onto the kick in the
tracking) the learned models lead, on the noisier `rawclock` labels (event times corrected only
by one clock offset per half) the rule baseline leads.

**How it works.**

1. [`_variant_leads`](#u-variant-leads) gives, for `synced` and for `rawclock`, the leader of each of the four
   metrics (point estimates rounded to three decimals).
2. For each variant up to three clauses are written, joined by semicolons:
   "the rule baseline scores above both learned models on k of 4 metrics" (the metrics are named
   when k is less than 4), "the rule baseline is level with the best learned model on ...", and
   "a learned model scores highest on ... (who on what)". The last parenthesis comes from the
   nested function `who`.
3. The `rawclock` sentence gets a verdict in front, but only when a learned model leads on all
   four metrics of `synced`: "the ranking reverses" if the rules lead on all four `rawclock`
   metrics, "the ranking partly reverses" if they lead on some, "the ranking is the same" if a
   learned model leads on all four there too.
4. A variant without the rules or without a learned model gives "ranking not yet available".

The real results, first as numbers and then as the sentence:

```python
for v in ("synced", "rawclock"):
    for name in rt.CORE_MODELS:
        m = rt.lomo_variant(res, v)["models"][name]
        vals = [rt._class_f1(m, level, cls)[0] for level, cls, _ in rt.VARIANT_METRICS]
        print(f"{v:8s} {name:8s}", "  ".join(f"{x:.3f}" for x in vals))
print()
show(rt.ranking_sentence(res))
```

Output:

```text
synced   rules    0.775  0.484  0.787  0.588
synced   xgboost  0.882  0.529  0.902  0.655
synced   tabpfn   0.884  0.531  0.904  0.652
rawclock rules    0.551  0.397  0.434  0.381
rawclock xgboost  0.501  0.313  0.420  0.371
rawclock tabpfn   0.496  0.303  0.412  0.367

Ranking by point estimate (to 3 decimals). On the `synced` labels a learned model scores highest on
      all 4 metrics (TabPFN (3,000-row context) on end-to-end pass F1, end-to-end macro F1 and
      candidate pass F1; XGBoost on candidate macro F1). On the `rawclock` labels the ranking
      reverses: the rule baseline scores above both learned models on 4 of 4 metrics.
```

On `synced` the rules (first row) are below both learned models in every column. TabPFN has the
highest value in the first three columns and XGBoost in the fourth (0.655 against 0.652). On
`rawclock` the rules are highest in all four columns, so "the ranking reverses".

Three hand-made cases show the other wordings. `scores` takes the four metrics in table order.

```python
synced = {"rules":   scores(0.78, 0.48, 0.79, 0.59),
          "xgboost": scores(0.88, 0.53, 0.90, 0.66),
          "tabpfn":  scores(0.89, 0.53, 0.90, 0.65)}

same = dict(synced)
partly = {"rules":   scores(0.55, 0.40, 0.41, 0.37),
          "xgboost": scores(0.50, 0.31, 0.42, 0.37),
          "tabpfn":  scores(0.50, 0.30, 0.41, 0.36)}
for name, rawclock in (("same", same), ("partly", partly), ("no rules", {"xgboost": synced["xgboost"]})):
    sentence = rt.ranking_sentence(mini_lomo(synced, rawclock))
    print(f"[{name}]")
    show(sentence[sentence.index("On the `rawclock`"):])
```

Output:

```text
[same]
On the `rawclock` labels the ranking is the same: a learned model scores highest on all 4 metrics
      (TabPFN (3,000-row context) on end-to-end pass F1; XGBoost and TabPFN (3,000-row context)
      (level) on end-to-end macro F1 and candidate pass F1; XGBoost on candidate macro F1).
[partly]
On the `rawclock` labels the ranking partly reverses: the rule baseline scores above both learned
      models on 2 of 4 metrics (end-to-end pass F1 and end-to-end macro F1); the rule baseline is
      level with the best learned model on candidate macro F1; a learned model scores highest on 1
      of 4 metrics (XGBoost on candidate pass F1).
[no rules]
On the `rawclock` labels: ranking not yet available.
```

In the second case the rules lead on the two end-to-end metrics, a learned model (XGBoost, 0.42)
leads on candidate pass F1, and candidate macro F1 is level at 0.37.

**Used by:** [`block_variants_table`](#block-variants-table).

**Watch out:** the ranking uses point estimates only. It says nothing about whether a lead is
larger than the bootstrap uncertainty; the sentence itself starts with "Ranking by point
estimate (to 3 decimals)" for that reason.

---

<a id="ranking-sentence--who"></a>

## `ranking_sentence.who`

*nested function* · [`readme_tables.py:1707`](../../src/tracking_events/readme_tables.py#L1707)

```python
def who(g: VariantLeads) -> str:
```

Produces the parenthesis that names the leading learned models, such as "TabPFN (3,000-row
context) on end-to-end pass F1; XGBoost on candidate macro F1". It is defined inside
[`ranking_sentence`](#ranking-sentence) because it needs the context cap for the model names.

It goes through the metrics of one [`VariantLeads`](#VariantLeads) whose status is `'learned'` and groups the
metric labels by leader. When two learned models share the top value, the leader is written as
"XGBoost and TabPFN (3,000-row context) (level)". The groups are joined by semicolons, in the
order in which each leader first appears.

A nested function cannot be imported, so the example reaches it through its parent.

```python
synced = {"rules":   scores(0.78, 0.48, 0.79, 0.59),
          "xgboost": scores(0.88, 0.53, 0.90, 0.66),
          "tabpfn":  scores(0.89, 0.53, 0.90, 0.65)}
for row in rt._variant_leads(mini_lomo(synced, {}), "synced").status:
    print(row)

sentence = rt.ranking_sentence(mini_lomo(synced, {}))
start, end = sentence.index("metrics (") + 9, sentence.index("). On the `rawclock`")
print()
show(sentence[start:end])
```

Output:

```text
('end-to-end pass F1', 'learned', ['tabpfn'])
('end-to-end macro F1', 'learned', ['xgboost', 'tabpfn'])
('candidate pass F1', 'learned', ['xgboost', 'tabpfn'])
('candidate macro F1', 'learned', ['xgboost'])

TabPFN (3,000-row context) on end-to-end pass F1; XGBoost and TabPFN (3,000-row context) (level) on
      end-to-end macro F1 and candidate pass F1; XGBoost on candidate macro F1
```

End-to-end macro F1 and candidate pass F1 are both tied between the two learned models, so they
form one group marked "(level)".

**Used by:** [`ranking_sentence`](#ranking-sentence) only.

---

<a id="u-crossfit-row"></a>

## `_crossfit_row`

*function, internal helper* · [`readme_tables.py:1749`](../../src/tracking_events/readme_tables.py#L1749)

```python
def _crossfit_row(rows: Any, predicate: Callable[[str], bool]) -> Json | None:
```

Picks one record out of the `clock_crossfit` list of `candidate_recall.json`. That list holds
one record per way of correcting the event clock (`"none"`, `"per match"`,
`"per period (chosen)"`, ...), each with the recall of passes measured on passes that were not
used to fit the correction. The caller passes a test on the `clock` name; the first record that
passes is returned as a copy, or `None`.

```python
rows = res.get("recall")["clock_crossfit"]
print("clocks in the file:", [r["clock"] for r in rows])
print(rt._crossfit_row(rows, lambda c: "chosen" in c))
print(rt._crossfit_row(rows, lambda c: c == "none"))
print(rt._crossfit_row(rows, lambda c: c == "per week"), rt._crossfit_row(None, lambda c: True))
```

Output:

```text
clocks in the file: ['none', 'per match', 'per period (chosen)', 'per period, time only', 'slowly varying']
{'clock': 'per period (chosen)', 'n_events': 6062, 'recall_0.5': 0.665457, 'recall_1.0': 0.892775}
{'clock': 'none', 'n_events': 6062, 'recall_0.5': 0.656549, 'recall_1.0': 0.888486}
None None
```

**Used by:** [`heldout_offset_line`](#heldout-offset-line), with exactly the two tests shown.

---

<a id="u-offset-spread"></a>

## `_offset_spread`

*function, internal helper* · [`readme_tables.py:1756`](../../src/tracking_events/readme_tables.py#L1756)

```python
def _offset_spread(rec: Json) -> tuple[float, float, float] | None:
```

Summarises how far the event clock is off the tracking clock. For every match,
`candidate_recall.json` stores one estimated clock offset in seconds per half
(`per_match[i].offsets_s`, keyed by half `"1"` and `"2"`).

**Returns** `(smallest offset, largest offset, largest difference between the two halves of one
match)`, or `None` when no offsets are stored.

```python
rec = {"per_match": [
    {"match_id": "A", "offsets_s": {"1": -0.08, "2": -0.88}},
    {"match_id": "B", "offsets_s": {"1": 0.40, "2": 0.52}},
    {"match_id": "C", "offsets_s": {"1": 1.20}},
]}
print(rt._offset_spread(rec))
print(rt._offset_spread({"per_match": [{"match_id": "A"}]}))
print("real file:", rt._offset_spread(res.get("recall")))
```

Output:

```text
(-0.88, 1.2, 0.8)
None
real file: (-0.88, 1.2, 1.6)
```

In the hand-made input the offsets run from -0.88 s to 1.20 s. Match A has the largest gap
between its halves (0.80 s); match C has one half only and does not enter the gap.

**Used by:** [`block_variants_table`](#block-variants-table) ("Per-half clock offsets range from -0.88 s to +1.20 s; the
two halves of one match differ by up to 1.60 s").

---

<a id="block-variants-table"></a>

## `block_variants_table`

*function* · [`readme_tables.py:1770`](../../src/tracking_events/readme_tables.py#L1770)

```python
def block_variants_table(res: Results) -> str:
```

Builds the README region `variants_table`, which documents the label-clock problem: the time
stamps of the event feed scatter around the real touch, so the project scores every model on two
*label variants*. `synced` moves each pass and shot onto the kick of the named player in the
tracking and uses a tolerance of 0.5 s. `rawclock` only shifts the event clock by one offset per
half and uses 1.0 s.

**How it works.** The block has two halves that depend on different files.

From `lomo_metrics.json`:

1. A table with one row per core model (rules, XGBoost, capped TabPFN) and variant, showing
   end-to-end and candidate-level pass F1 and macro F1 with two decimals. A model without all
   folds shows its state instead.
2. The sentences of [`ranking_sentence`](#ranking-sentence).
3. A status note for the `rawclock` variant.

From `candidate_recall.json` (if it is absent, a "not yet available" line ends the block):

4. A table of six rows at tolerances 0.5 s and 1.0 s, all 7 matches pooled. *Candidate recall*
   is the share of labelled passes and shots with a candidate within the tolerance, on the raw
   event clock, after the per-half offset and after synchronisation. The *one-to-one matching
   rate* is the share that receive a candidate of their own.
5. Bullets: the held-out check of the offset ([`heldout_offset_line`](#heldout-offset-line)), the spread of the offsets
   ([`_offset_spread`](#u-offset-spread)), how many passes and shots were synchronised, how many unsynchronised ones
   are still matched ([`unsynced_matched`](#unsynced-matched)), the kick recall, and the matching rate of "other"
   events ([`_variant_row`](#u-variant-row)). A bullet whose inputs are absent is left out.

The first half on the real files:

```python
text = rt.block_variants_table(res)
show(text, first=14)
```

Output:

```text
Leave-one-match-out F1 on both label variants. The variants use different labels and tolerances, so
      compare the ranking of the models, not the values across variants.

| Model | Labels (tolerance) | End-to-end pass F1 | End-to-end macro F1 | Candidate pass F1 |
      Candidate macro F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| Rules | `synced` (0.5 s) | 0.78 | 0.48 | 0.79 | 0.59 |
| Rules | `rawclock` (1.0 s) | 0.55 | 0.40 | 0.43 | 0.38 |
| XGBoost | `synced` (0.5 s) | 0.88 | 0.53 | 0.90 | 0.65 |
| XGBoost | `rawclock` (1.0 s) | 0.50 | 0.31 | 0.42 | 0.37 |
| TabPFN (3,000-row context) | `synced` (0.5 s) | 0.88 | 0.53 | 0.90 | 0.65 |
| TabPFN (3,000-row context) | `rawclock` (1.0 s) | 0.50 | 0.30 | 0.41 | 0.37 |

Ranking by point estimate (to 3 decimals). On the `synced` labels a learned model scores highest on
      all 4 metrics (TabPFN (3,000-row context) on end-to-end pass F1, end-to-end macro F1 and
      candidate pass F1; XGBoost on candidate macro F1). On the `rawclock` labels the ranking
      reverses: the rule baseline scores above both learned models on 4 of 4 metrics.

*Complete (`rawclock`): every model listed has all 7 folds.*
... (18 more lines)
```

The second half:

```python
show(text, skip=15)
```

Output:

```text
Why two variants: how many labelled passes and shots have a candidate nearby, on each label clock
      (all 7 matches pooled; `results/candidate_recall.json`).

| Passes and shots | within 0.5 s | within 1.0 s |
| --- | ---: | ---: |
| Candidate recall, raw event clock (detector-independent) | 65.2% | 88.2% |
| Candidate recall, per-half offset (`rawclock` labels; offset fitted to candidates) | 67.8% | 88.8%
      |
| Candidate recall, synchronised (`synced` labels; high partly by construction) | 95.1% | 97.0% |
| Candidate recall, shots only, synchronised | 81.3% | 85.4% |
| One-to-one label matching rate, per-half offset | 66.4% | 86.3% |
| One-to-one label matching rate, synchronised | 93.9% | 95.7% |

- Held-out check of the per-half offset, passes only so that the three numbers are comparable (each
      of the 6,062 passes scored once): with the offset fitted on every other pass and scored on the
      rest, both ways round, 66.5% / 89.3% of passes have a candidate within 0.5 s / 1.0 s; with the
      offset fitted on all passes (in sample) 68.4% / 89.4%; with no offset 65.7% / 88.8%. Fitting
      the offset to the candidates adds little, so the per-half-offset recall is nearly, but not
      strictly, detector-independent.
- Per-half clock offsets range from -0.88 s to +1.20 s; the two halves of one match differ by up to
      1.60 s.
- Synchronised onto their own player's kick: 5,555 of 6,062 passes (91.6%) and 127 of 171 shots
      (74.3%); the rest keep the per-half-offset time.
- Of the 551 passes and shots that could not be synchronised, 216 are still matched to a candidate
      by time in the `synced` variant, probably often on a wrong touch (derived from `matching` and
      `variants.agreement`).
- Kick recall (a candidate within 0.12 s / 0.25 s of a kick the synchronisation found; only those
      kicks are in the denominator): 96.2% / 98.8%.
- "Other" events stay on the per-half-offset clock: in the `synced` variant only 44.2% of them
      receive their own candidate at 0.5 s.
```

Only 65.2% of the labelled passes and shots have a candidate within 0.5 s on the raw event
clock, 67.8% after the per-half offset, and 95.1% after synchronisation.

```python
print(rt.block_variants_table(Results({})))
```

Output:

```text
*Not yet available: `results/lomo_metrics.json` does not exist.*
*Not yet available: `results/candidate_recall.json` does not exist.*
```

**Used by:** [`render_blocks`](#render-blocks), through `BLOCKS` (name `variants_table`).

---

<a id="u-pass-count"></a>

## `_pass_count`

*function, internal helper* · [`readme_tables.py:1889`](../../src/tracking_events/readme_tables.py#L1889)

```python
def _pass_count(rows: Any, tol: float) -> Any:
```

Returns how many passes a pooled recall record covers: the `n_events` field of the record with
`match_id == "ALL"`, `label_name == "pass"` and the given tolerance, or `None`.

```python
aligned = res.get("recall")["recall"]["aligned"]
print(rt._pass_count(aligned, 0.5), rt._pass_count(aligned, 1.0), rt._pass_count(aligned, 2.0))
```

Output:

```text
6062 6062 None
```

**Used by:** [`heldout_offset_line`](#heldout-offset-line), to check that the in-sample recall is measured on the same
6,062 passes as the held-out recall before the two are compared.

---

<a id="heldout-offset-line"></a>

## `heldout_offset_line`

*function* · [`readme_tables.py:1898`](../../src/tracking_events/readme_tables.py#L1898)

```python
def heldout_offset_line(rec: Json) -> str | None:
```

Writes the bullet that checks whether the per-half clock offset flatters the candidate recall.

Background: the event feed's clock is off the tracking clock by a different constant in each
half. The project estimates that offset as the shift that lines up most passes with candidates.
The recall measured afterwards could therefore be too good, because the offset was fitted to the
same passes it is scored on. The held-out check fits the offset on every other pass and scores
the rest, both ways round, so each pass is scored once with an offset it did not help to fit.

**Input** `rec`: the parsed `candidate_recall.json`. **Returns** one markdown bullet, or `None`
when the file has no `clock_crossfit` records for the chosen clock and for no offset.

**How it works.**

1. Held-out recall: the `clock_crossfit` record whose name contains "chosen" ([`_crossfit_row`](#u-crossfit-row)).
   No offset: the record named `"none"`.
2. In-sample recall: the pooled pass recall of `recall.aligned` at 0.5 s and 1.0 s
   ([`_recall_row`](#u-recall-row)). It is used only if it covers the same number of passes ([`_pass_count`](#u-pass-count)).
3. The bullet states held-out, in-sample (if usable) and no-offset recall at 0.5 s / 1.0 s.
4. Verdict, only with a usable in-sample value: the gain is the larger of "in sample minus held
   out" at the two tolerances. Up to `LITTLE_GAIN = 0.03` (3 percentage points) the text says
   fitting "adds little" and the recall is "nearly, but not strictly, detector-independent".
   Above it, the gain is printed and the recall is called "not detector-independent".

```python
rec = edited("recall")
aligned = rec["recall"]["aligned"]
held = rt._crossfit_row(rec["clock_crossfit"], lambda c: "chosen" in c)
none = rt._crossfit_row(rec["clock_crossfit"], lambda c: c == "none")
ins = [rt._recall_row(aligned, "pass", t) for t in (0.5, 1.0)]
print("held out :", held["recall_0.5"], held["recall_1.0"], "on", held["n_events"], "passes")
print("in sample:", ins[0], ins[1], "on", rt._pass_count(aligned, 0.5), "passes")
print("no offset:", none["recall_0.5"], none["recall_1.0"])
print("gain     :", round(ins[0] - held["recall_0.5"], 4), round(ins[1] - held["recall_1.0"], 4))
print()
show(rt.heldout_offset_line(rec))
```

Output:

```text
held out : 0.665457 0.892775 on 6062 passes
in sample: 0.683768 0.893764 on 6062 passes
no offset: 0.656549 0.888486
gain     : 0.0183 0.001

- Held-out check of the per-half offset, passes only so that the three numbers are comparable (each
      of the 6,062 passes scored once): with the offset fitted on every other pass and scored on the
      rest, both ways round, 66.5% / 89.3% of passes have a candidate within 0.5 s / 1.0 s; with the
      offset fitted on all passes (in sample) 68.4% / 89.4%; with no offset 65.7% / 88.8%. Fitting
      the offset to the candidates adds little, so the per-half-offset recall is nearly, but not
      strictly, detector-independent.
```

The larger gain is 0.018, below 0.03, so the bullet ends with "adds little".

Two changed copies show the other outcomes: an in-sample recall of 75% at 0.5 s, and an
in-sample record that covers a different number of passes.

```python
for row in aligned:
    if row["match_id"] == "ALL" and row["label_name"] == "pass" and row["tolerance_s"] == 0.5:
        row["recall"] = 0.75
show("... " + rt.heldout_offset_line(rec)[-175:])

for row in aligned:
    if row["label_name"] == "pass":
        row["n_events"] = 6000
show("... " + rt.heldout_offset_line(rec)[-120:])
print(rt.heldout_offset_line({"clock_crossfit": []}))
```

Output:

```text
...  75.0% / 89.4%; with no offset 65.7% / 88.8%. Fitting the offset to the candidates adds up to
      8.5 percentage points, so the per-half-offset recall is not detector-independent.
...  the rest, both ways round, 66.5% / 89.3% of passes have a candidate within 0.5 s / 1.0 s; with
      no offset 65.7% / 88.8%.
None
```

In the second case no in-sample value is printed and no conclusion is drawn.

**Used by:** [`block_variants_table`](#block-variants-table).

---

<a id="unsynced-matched"></a>

## `unsynced_matched`

*function* · [`readme_tables.py:1941`](../../src/tracking_events/readme_tables.py#L1941)

```python
def unsynced_matched(rec: Json) -> tuple[int, int] | None:
```

Derives two counts that no result file stores directly: how many passes and shots could *not* be
synchronised onto a kick in the tracking, and how many of those are nevertheless matched to a
candidate in the `synced` label variant. Such an event keeps its imprecise event-feed time, so
the candidate it is matched to is often a different touch.

**Input** `rec`: the parsed `candidate_recall.json`. **Returns** `(not synchronised, of those
still matched)`, or `None` when a number is absent or the result would be inconsistent
(negative, or more matched than there are).

**How it works.** Two subtractions at the `synced` tolerance (0.5 s):

- not synchronised = all passes and shots (`matching.synced`, record `pass+shot`, `n_events`)
  minus the synchronised ones (`variants.agreement.n_synced_pass_shot`);
- still matched = all matched passes and shots (same record, `n_matched`) minus the matched
  synchronised ones (`variants.agreement.n_matched_synced`).

```python
rec = edited("recall")
row = next(r for r in rec["matching"]["synced"] if r["match_id"] == "ALL"
           and r["label_name"] == "pass+shot" and r["tolerance_s"] == 0.5)
agree = rec["variants"]["agreement"]
print("passes and shots:", row["n_events"], " matched one-to-one:", row["n_matched"])
print("synchronised    :", agree["n_synced_pass_shot"], " of those matched :", agree["n_matched_synced"])
print("result          :", rt.unsynced_matched(rec))

agree["n_matched_synced"] = 5900      # more than all matched events: inconsistent
print("inconsistent    :", rt.unsynced_matched(rec))
```

Output:

```text
passes and shots: 6233  matched one-to-one: 5851
synchronised    : 5682  of those matched : 5635
result          : (551, 216)
inconsistent    : None
```

6,233 − 5,682 = 551 passes and shots were not synchronised, and 5,851 − 5,635 = 216 of them are
matched anyway.

**Used by:** [`block_variants_table`](#block-variants-table) ("Of the 551 passes and shots that could not be
synchronised, 216 are still matched to a candidate by time ...").

---

<a id="block-per-class-table"></a>

## `block_per_class_table`

*function* · [`readme_tables.py:1971`](../../src/tracking_events/readme_tables.py#L1971)

```python
def block_per_class_table(res: Results) -> str:
```

Builds the region `per_class_table`: precision, recall and F1 for every class and model under
leave-one-match-out on the primary `synced` labels. *Precision* is the share of a model's
detections of a class that are correct, *recall* the share of the labelled items of that class
that it found, and F1 combines the two.

**How it works.**

1. Without the file or its `synced` variant, a one-line message is returned.
2. Two tables: end to end (classes pass, shot, other) and candidate level (no event, pass, shot,
   other). One row per class, one column per model of `LOMO_MODELS`.
3. Each cell is "precision / recall / F1" with two decimals. A model without all folds shows its
   state ("not yet run", "running: k of 7 folds").
4. The row label carries the *support*: the number of labelled events (end to end) or candidate
   rows (candidate level) of that class, taken from the first finished model.
5. The closing status note is the same as under the main table.

```python
show(rt.block_per_class_table(res))
```

Output:

```text
Per class, primary `synced` labels (tolerance 0.5 s), pooled over the held-out matches. Each cell:
      precision / recall / F1. Support: labelled events (end to end) or candidate rows (candidate
      level).

**End to end:**

| Class (support) | Rules | XGBoost | TabPFN (3,000-row context) | TabPFN (full context) |
| --- | ---: | ---: | ---: | ---: |
| pass (6,062) | 0.79 / 0.76 / 0.78 | 0.89 / 0.88 / 0.88 | 0.89 / 0.88 / 0.88 | 0.89 / 0.88 / 0.89 |
| shot (171) | 0.46 / 0.42 / 0.44 | 0.77 / 0.50 / 0.61 | 0.78 / 0.57 / 0.66 | 0.73 / 0.61 / 0.67 |
| other (3,083) | 0.27 / 0.21 / 0.24 | 0.43 / 0.05 / 0.09 | 0.47 / 0.03 / 0.05 | 0.50 / 0.03 / 0.06
      |

**Candidate level:**

| Class (support) | Rules | XGBoost | TabPFN (3,000-row context) | TabPFN (full context) |
| --- | ---: | ---: | ---: | ---: |
| no event (9,047) | 0.90 / 0.78 / 0.84 | 0.86 / 0.92 / 0.89 | 0.85 / 0.93 / 0.89 | 0.86 / 0.94 /
      0.89 |
| pass (5,713) | 0.78 / 0.80 / 0.79 | 0.88 / 0.93 / 0.90 | 0.88 / 0.93 / 0.90 | 0.88 / 0.93 / 0.91 |
| shot (138) | 0.45 / 0.50 / 0.47 | 0.75 / 0.60 / 0.67 | 0.75 / 0.68 / 0.71 | 0.71 / 0.74 / 0.73 |
| other (1,363) | 0.20 / 0.35 / 0.25 | 0.37 / 0.10 / 0.16 | 0.41 / 0.06 / 0.10 | 0.45 / 0.06 / 0.11
      |

*Complete: every model listed has all 7 folds.*
```

The row "other (3,083)" shows why that class is called undetected: the learned models reach a
recall of 0.03 to 0.05.

**Used by:** [`render_blocks`](#render-blocks), through `BLOCKS` (name `per_class_table`).

---

<a id="block-data-table"></a>

## `block_data_table`

*function* · [`readme_tables.py:2014`](../../src/tracking_events/readme_tables.py#L2014)

```python
def block_data_table(res: Results) -> str:
```

Builds the region `data_table`: one row per match with its teams, the number of tracking frames
(25 per second), the number of events of every type in the event feed, the number of candidate
ball-touch moments, and the number of labelled passes, shots and "other" events.

**How it works.** The numbers come from three files:

| Column | Source |
| --- | --- |
| Match, Home, Away, Frames, Events | `data_summary.json`, list `matches` |
| Candidates | `lomo_metrics.json` (`rows_per_match` of the `synced` variant); if absent, `n_candidates` in `candidate_recall.json` |
| Passes, Shots, Other | `candidate_recall.json`, `per_match[i].events_per_class` |
| Row "All" | totals of `data_summary.json`; candidates and classes from the `synced` dataset block of `lomo_metrics.json` |

Three bullets follow: the class counts of the candidate rows for each label variant, and the
share of frames in which the ball is in play. Without `data_summary.json` the block is a
"not yet available" line.

```python
show(rt.block_data_table(res))
```

Output:

```text
Per match: tracking frames (25 fps), events of every type in the feed, candidate ball-touch moments,
      and the labelled scoring events per class (co-timed events of one touch merged). Sources:
      `data_summary.json`, `candidate_recall.json`, `lomo_metrics.json`.

| Match | Home | Away | Frames | Events (all types) | Candidates | Passes | Shots | Other |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `J03WPY` | Fortuna Düsseldorf | 1. FC Nürnberg | 146,211 | 1,572 | 2,340 | 891 | 26 | 444 |
| `J03WMX` | 1. FC Köln | FC Bayern München | 145,967 | 1,789 | 2,906 | 984 | 21 | 515 |
| `J03WN1` | VfL Bochum 1848 | Bayer 04 Leverkusen | 141,561 | 1,429 | 2,123 | 728 | 21 | 436 |
| `J03WOH` | Fortuna Düsseldorf | SSV Jahn Regensburg | 137,214 | 1,446 | 1,981 | 764 | 27 | 425 |
| `J03WOY` | Fortuna Düsseldorf | F.C. Hansa Rostock | 142,536 | 1,562 | 2,147 | 867 | 22 | 445 |
| `J03WQQ` | Fortuna Düsseldorf | FC St. Pauli | 142,345 | 1,658 | 2,426 | 925 | 27 | 477 |
| `J03WR9` | Fortuna Düsseldorf | 1. FC Kaiserslautern | 146,810 | 1,508 | 2,338 | 903 | 27 | 341 |
| **All** |  |  | 1,002,644 | 10,964 | 16,261 | 6,062 | 171 | 3,083 |

- Candidate labels, `synced` (0.5 s): no event 9,047, pass 5,713, shot 138, other 1,363.
- Candidate labels, `rawclock` (1.0 s): no event 8,640, pass 5,273, shot 108, other 2,240.
- Ball in play in 55.2% of all frames (tracking feed flag).
```

```python
text = rt.block_data_table(with_files(lomo=None))
show("\n".join(text.splitlines()[4:5] + text.splitlines()[11:]))
```

Output:

```text
| `J03WPY` | Fortuna Düsseldorf | 1. FC Nürnberg | 146,211 | 1,572 | 2,340 | 891 | 26 | 444 |
| **All** |  |  | 1,002,644 | 10,964 | n/a | n/a | n/a | n/a |

- Ball in play in 55.2% of all frames (tracking feed flag).
```

**Watch out:** as the second block shows, without `lomo_metrics.json` the per-match rows are
still filled from the other two files, but the "All" row shows `n/a` for candidates and classes,
and the two bullets with class counts disappear.

**Used by:** [`render_blocks`](#render-blocks), through `BLOCKS` (name `data_table`).

---

<a id="block-error-analysis"></a>

## `block_error_analysis`

*function* · [`readme_tables.py:2082`](../../src/tracking_events/readme_tables.py#L2082)

```python
def block_error_analysis(res: Results) -> str:
```

Builds the region `error_analysis`: where XGBoost and the capped TabPFN disagree on the same
candidate rows. All numbers are read from `error_analysis.json`.

**How it works.**

1. Without the file a "not yet available" line is returned; likewise when the file says
   `"available": false` (the analysis needs the predictions of both models).
2. A sentence with the number of rows and folds, the share of rows on which both models predict
   the same class, and each model's accuracy.
3. A 2×2 table: rows where both are right, only XGBoost, only TabPFN, both wrong.
4. The same split per true class (if the file has it).
5. The five most frequent disagreements as "true class: XGBoost's prediction / TabPFN's
   prediction, number of rows".
6. For the rows that only one model gets right: up to four features whose mean differs most
   from the mean over all candidates, in standard deviations (sd).

```python
show(rt.block_error_analysis(res))
```

Output:

```text
XGBoost vs TabPFN (3,000-row context) on the 16,261 candidate rows of the 7 held-out matches both
      have (`synced` labels). They predict the same class for 95.2% of the rows; accuracy 85.3%
      (XGBoost) and 85.7% (TabPFN).

|  | TabPFN right | TabPFN wrong |
| --- | ---: | ---: |
| XGBoost right | 13,582 | 289 |
| XGBoost wrong | 352 | 2,038 |

| True class | Only XGBoost right | Only TabPFN right | Both wrong |
| --- | ---: | ---: | ---: |
| no event | 108 | 206 | 482 |
| pass | 71 | 89 | 335 |
| shot | 9 | 20 | 35 |
| other | 101 | 37 | 1,186 |

Most frequent disagreements (true class: XGBoost / TabPFN, rows):

- no event: other / no event, 132
- other: other / no event, 90
- no event: pass / no event, 73
- no event: no event / pass, 70
- pass: no event / pass, 64

Rows only one model gets right, compared with all candidates (group mean minus overall mean, in
      overall standard deviations, sd):

- Only XGBoost right: `ball_z` (+1.18 sd), `n_players_within_3m` (+1.06 sd), `n_opponents_within_5m`
      (+0.88 sd), `nearest_opponent_dist` (-0.71 sd).
- Only TabPFN right: `n_players_within_3m` (+0.86 sd), `ball_z` (+0.86 sd), `n_opponents_within_5m`
      (+0.77 sd), `same_team_nearest_1s` (-0.70 sd).
```

The models agree on 95.2% of the rows. 289 rows are right only for XGBoost and 352 only for
TabPFN; 2,038 are wrong for both.

```python
print(rt.block_error_analysis(with_files(errors={"available": False})))
print(rt.block_error_analysis(with_files(errors=None)))
```

Output:

```text
*Not yet available: needs the `synced` LOMO predictions of XGBoost and TabPFN.*
*Not yet available: `results/error_analysis.json` does not exist.*
```

**Used by:** [`render_blocks`](#render-blocks), through `BLOCKS` (name `error_analysis`).

---

<a id="block-setup-table"></a>

## `block_setup_table`

*function* · [`readme_tables.py:2145`](../../src/tracking_events/readme_tables.py#L2145)

```python
def block_setup_table(res: Results) -> str:
```

Builds the region `setup_table`: the configuration of the run that produced the results, read
from `run_config.json`. It is the part of the README a reader needs to reproduce the numbers.

**How it works.**

1. A two-column table "Setting / Value": package versions, the TabPFN weights, constructor and
   context cap, the XGBoost grid and how a configuration is selected, the rule baseline (number
   of rules, number of thresholds and the size of the threshold grid, which is the product of
   the number of values per threshold), seeds, bootstrap, tolerances, learning-curve sizes,
   number of features and platform.
2. A table of measured wall time per stage of the experiment script (`lomo`, `curve_rows`,
   `curve_matches`, `rawclock`, `tabpfn_full`), formatted by [`fmt_seconds`](#fmt-seconds). A stage without a
   record shows "not yet run".
3. A total line. It starts with "Total so far" while [`missing_items`](#missing-items) lists something, else with
   "Total".

```python
text = rt.block_setup_table(res)
show(text, first=9)
```

Output:

```text
| Setting | Value |
| --- | --- |
| Python and packages | python 3.13.18, numpy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1, xgboost
      3.4.1, tabpfn 10.3.0, torch 2.15.0, scipy 1.18.1 |
| TabPFN | package 10.3.0, weights `tabpfn-v3.5-20260909` (model v3.5), device cpu |
| TabPFN constructor | `TabPFNClassifier(device='cpu', random_state=seed,
      ignore_pretraining_limits=True); everything else library defaults` |
| TabPFN context cap | 3,000 rows (class-stratified subsample of the training rows
      (models.stratified_subsample, seeded), >= 1 row per class); `tabpfn_full`: no cap |
| XGBoost grid | depth 3, 300 trees at 0.1; depth 6, 300 trees at 0.1; depth 3, 600 trees at 0.05;
      depth 6, 600 trees at 0.05; fixed {'tree_method': 'hist', 'n_jobs': 4} |
| XGBoost selection | 3-fold stratified CV on the training rows (not grouped by match), pooled
      out-of-fold macro F1; default grid[0] without CV when a class has < 3 rows or the training set
      < 30 rows |
| Rule baseline | 4 ordered rules, 5 thresholds on a 432-point grid; exhaustive grid search
      maximising training macro F1 (4 classes) |
... (18 more lines)
```

```python
show(text, skip=16)
```

Output:

```text
Measured wall time per stage of `scripts/run_full.sh` on this machine (summed over runs of the
      stage; a stage run twice, e.g. learning curves extended from 3 to 10 repeats, adds up):

| Stage | Wall time | Runs |
| --- | ---: | ---: |
| `lomo` | 25 min | 1 |
| `curve_rows` | 62 min | 2 |
| `curve_matches` | 110 min | 2 |
| `rawclock` | 14 min | 1 |
| `tabpfn_full` | 44 min | 1 |

*Total: 4.2 h.*
```

`curve_rows` ran twice (first with 3 repeats, later extended to 10), and its 62 minutes are the
sum of both runs.

**Used by:** [`render_blocks`](#render-blocks), through `BLOCKS` (name `setup_table`).

---

<a id="render-blocks"></a>

## `render_blocks`

*function* · [`readme_tables.py:2221`](../../src/tracking_events/readme_tables.py#L2221)

```python
def render_blocks(res: Results) -> dict[str, str]:
```

Renders all generated regions at once. `BLOCKS` is the registry that maps a region name to its
builder function; `render_blocks` calls every builder with the parsed result files and returns
`{region name: markdown}`, with trailing whitespace removed.

| Region name | Builder |
| --- | --- |
| `summary` | [`block_summary`](#block-summary) |
| `headline` | [`block_headline`](#block-headline) |
| `lomo_table` | [`block_lomo_table`](#block-lomo-table) |
| `paired_table` | [`block_paired_table`](#block-paired-table) |
| `learning_curve_table` | [`block_learning_curve_table`](#block-learning-curve-table) |
| `variants_table` | [`block_variants_table`](#block-variants-table) |
| `per_class_table` | [`block_per_class_table`](#block-per-class-table) |
| `data_table` | [`block_data_table`](#block-data-table) |
| `error_analysis` | [`block_error_analysis`](#block-error-analysis) |
| `setup_table` | [`block_setup_table`](#block-setup-table) |

Rendering reads no clock and uses no randomness, so the same files always give the same text.

```python
blocks = rt.render_blocks(res)
for name, text in blocks.items():
    print(f"{name:21s} {len(text.splitlines()):3d} lines  {text.splitlines()[0][:58]}")
print("same text on a second call:", rt.render_blocks(res) == blocks)

print()
for name, text in rt.render_blocks(Results({})).items():
    print(f"{name:21s} {text.splitlines()[0][:75]}")
```

Output:

```text
summary                23 lines  **Setup**
headline                7 lines  *Brackets: bootstrap 95% intervals over match halves. Noth
lomo_table             21 lines  Leave-one-match-out over 7 matches, `synced` labels (toler
paired_table           18 lines  Paired differences on the same held-out matches (`synced` 
learning_curve_table   32 lines  **By training rows** (10 of 10 planned repeats, the repeat
variants_table         32 lines  Leave-one-match-out F1 on both label variants. The variant
per_class_table        20 lines  Per class, primary `synced` labels (tolerance 0.5 s), pool
data_table             16 lines  Per match: tracking frames (25 fps), events of every type 
error_analysis         26 lines  XGBoost vs TabPFN (3,000-row context) on the 16,261 candid
setup_table            27 lines  | Setting | Value |
same text on a second call: True

summary               *Leave-one-match-out results: not yet run.*
headline              *Result files: no `run_config.json` yet. Brackets: bootstrap 95% intervals 
lomo_table            *Not yet available: `results/lomo_metrics.json` does not exist.*
paired_table          *Not yet available: `results/lomo_metrics.json` does not exist.*
learning_curve_table  *Not yet available: `results/learning_curve.json` does not exist.*
variants_table        *Not yet available: `results/lomo_metrics.json` does not exist.*
per_class_table       *Not yet available: `results/lomo_metrics.json` does not exist.*
data_table            *Not yet available: `results/data_summary.json` does not exist.*
error_analysis        *Not yet available: `results/error_analysis.json` does not exist.*
setup_table           *Not yet available: `results/run_config.json` does not exist.*
```

The second list is the output for no result files at all: every block still renders and says
what is not there yet.

**Used by:** [`run`](#run).

---

<a id="MarkerError"></a>

## `MarkerError`

*class* · [`readme_tables.py:2230`](../../src/tracking_events/readme_tables.py#L2230)

```python
class MarkerError(ValueError):
```

The error raised when the region markers of a README are malformed: a `BEGIN` marker without its
`END` marker, or the same region name twice. It is a `ValueError` with no extra behaviour; having
its own class lets [`run`](#run) catch exactly this problem and turn it into exit code 2.

```python
try:
    rt.find_regions("<!-- BEGIN GENERATED: headline -->\nno end marker\n")
except rt.MarkerError as exc:
    print(type(exc).__name__, "-", exc)
print("is a ValueError:", issubclass(rt.MarkerError, ValueError))
```

Output:

```text
MarkerError - region 'headline' has no matching '<!-- END GENERATED: headline -->'
is a ValueError: True
```

**Used by:** raised by [`find_regions`](#find-regions); caught by [`run`](#run).

---

<a id="Region"></a>

## `Region`

*class* · [`readme_tables.py:2235`](../../src/tracking_events/readme_tables.py#L2235)

```python
@dataclass
class Region:
```

One generated region found in a README text: its name and where its body sits in the string.

| Field | Meaning |
| --- | --- |
| `name` | The name in the marker, for example `lomo_table` |
| `start` | Index of the first character after the `BEGIN` marker |
| `end` | Index of the first character of the `END` marker |

So `text[start:end]` is the body between the two markers, including the newlines around it.

```python
text = "Intro.\n<!-- BEGIN GENERATED: demo -->\nold body\n<!-- END GENERATED: demo -->\nOutro.\n"
region = rt.find_regions(text)[0]
print(region)
print("body:", repr(text[region.start:region.end]))
```

Output:

```text
Region(name='demo', start=37, end=47)
body: '\nold body\n'
```

**Used by:** [`find_regions`](#find-regions) creates them; [`update_text`](#update-text) and [`outside_regions`](#outside-regions) cut the text with
them.

---

<a id="find-regions"></a>

## `find_regions`

*function* · [`readme_tables.py:2241`](../../src/tracking_events/readme_tables.py#L2241)

```python
def find_regions(text: str) -> list[Region]:
```

Finds all generated regions in a README text. A region starts with the HTML comment
`<!-- BEGIN GENERATED: name -->` and ends with `<!-- END GENERATED: name -->`. HTML comments are
invisible in rendered markdown, so the markers do not show on the page.

**Returns** a list of [`Region`](#Region) in the order of the text.

**How it works.**

1. Search for the next `BEGIN` marker (regular expression `BEGIN_RE`; a name consists of
   letters, digits and underscores).
2. A name seen before raises [`MarkerError("duplicate region ...")`](#MarkerError).
3. Find the `END` marker with the same name after it. If there is none, or if another `BEGIN`
   marker comes first (a nested or overlapping region), raise `MarkerError("region ... has no
   matching ...")`.
4. Record the region and continue after its `END` marker.

```python
text = """# Title
<!-- BEGIN GENERATED: headline -->
old headline
<!-- END GENERATED: headline -->
Prose that a person wrote.
<!-- BEGIN GENERATED: lomo_table -->
<!-- END GENERATED: lomo_table -->
"""
for r in rt.find_regions(text):
    print(r, "body:", repr(text[r.start:r.end]))

bad = {
    "unclosed": "<!-- BEGIN GENERATED: a -->\ntext\n",
    "duplicate": text + text,
    "nested": "<!-- BEGIN GENERATED: a -->\n<!-- BEGIN GENERATED: b -->\n"
              "<!-- END GENERATED: a -->\n<!-- END GENERATED: b -->\n",
}
for name, t in bad.items():
    try:
        rt.find_regions(t)
    except rt.MarkerError as exc:
        print(f"{name:9s} -> MarkerError: {exc}")
```

Output:

```text
Region(name='headline', start=42, end=56) body: '\nold headline\n'
Region(name='lomo_table', start=152, end=153) body: '\n'
unclosed  -> MarkerError: region 'a' has no matching '<!-- END GENERATED: a -->'
duplicate -> MarkerError: duplicate region 'headline'
nested    -> MarkerError: region 'a' has no matching '<!-- END GENERATED: a -->'
```

On the real README:

```python
readme = Path("README.md").read_text(encoding="utf-8")
names = [r.name for r in rt.find_regions(readme)]
print(len(names), "regions, in the order of the file:")
show(", ".join(names))
print("same names as the registry BLOCKS:", sorted(names) == sorted(rt.BLOCKS))
```

Output:

```text
10 regions, in the order of the file:
summary, headline, lomo_table, data_table, variants_table, per_class_table, paired_table,
      learning_curve_table, error_analysis, setup_table
same names as the registry BLOCKS: True
```

**Used by:** [`update_text`](#update-text), [`outside_regions`](#outside-regions), and a test that checks the real README has exactly
the ten regions of `BLOCKS`.

**Watch out:** an `END` marker without a `BEGIN` marker is not an error; it stays in the text as
it is. A `BEGIN` marker whose name contains another character (a hyphen, say) is not recognised
as a marker at all.

---

<a id="UpdateReport"></a>

## `UpdateReport`

*class* · [`readme_tables.py:2264`](../../src/tracking_events/readme_tables.py#L2264)

```python
@dataclass
class UpdateReport:
```

The result of one pass of [`update_text`](#update-text) over a README: the new text and four lists of region
names that say what happened.

| Field | Meaning |
| --- | --- |
| `text` | The README text with every known region rewritten |
| `changed` | Regions whose body is different now (they were out of date) |
| `unchanged` | Regions whose body was already up to date |
| `missing_markers` | Block names that have no region in the README, so their text could not be placed |
| `unknown_markers` | Regions in the README for which no block exists; their body is left as it was |

```python
text = ("<!-- BEGIN GENERATED: a -->\nstale\n<!-- END GENERATED: a -->\n"
        "<!-- BEGIN GENERATED: b -->\n\nfresh b\n\n<!-- END GENERATED: b -->\n"
        "<!-- BEGIN GENERATED: old -->\nkept\n<!-- END GENERATED: old -->\n")
report = rt.update_text(text, {"a": "fresh a", "b": "fresh b", "c": "fresh c"})
print("changed        :", report.changed)
print("unchanged      :", report.unchanged)
print("missing_markers:", report.missing_markers)
print("unknown_markers:", report.unknown_markers)
```

Output:

```text
changed        : ['a']
unchanged      : ['b']
missing_markers: ['c']
unknown_markers: ['old']
```

**Used by:** [`update_text`](#update-text) returns it; [`run`](#run) reads the lists to decide what to print and which
exit code to return.

---

<a id="update-text"></a>

## `update_text`

*function* · [`readme_tables.py:2272`](../../src/tracking_events/readme_tables.py#L2272)

```python
def update_text(text: str, blocks: Mapping[str, str]) -> UpdateReport:
```

Replaces the body of every generated region in a README text with freshly rendered markdown and
leaves every character outside the markers as it is. This is the core of `make readme`.

**Inputs**

- `text`: the whole README as one string.
- `blocks`: `{region name: markdown}`, normally from [`render_blocks`](#render-blocks).

**Returns** an [`UpdateReport`](#UpdateReport). Nothing is written to disk.

**How it works.**

1. [`find_regions`](#find-regions) locates the regions (and raises [`MarkerError`](#MarkerError) on malformed markers).
2. The text is copied piece by piece. Everything up to and including a `BEGIN` marker is copied
   unchanged. If the region's name is in `blocks`, its old body is replaced by an empty line, the
   block with leading and trailing newlines stripped, and another empty line. The region is
   listed as `changed` if that new body differs from the old one, else as `unchanged`.
3. A region without a block keeps its body and is listed in `unknown_markers`.
4. Block names without a region are listed in `missing_markers`.

A fake README of five lines with one region:

```python
readme = """# My project
Hand-written intro, 0.5 s.
<!-- BEGIN GENERATED: headline -->
F1 is 0.71 (stale)
<!-- END GENERATED: headline -->
Hand-written outro.
"""
report = rt.update_text(readme, {"headline": "- Passes: F1 0.88.\n- Shots: F1 0.66.\n"})
print(report.text)
print("changed:", report.changed, " unchanged:", report.unchanged)

again = rt.update_text(report.text, {"headline": "- Passes: F1 0.88.\n- Shots: F1 0.66.\n"})
print("second pass -> changed:", again.changed, " unchanged:", again.unchanged,
      " same text:", again.text == report.text)
```

Output:

```text
# My project
Hand-written intro, 0.5 s.
<!-- BEGIN GENERATED: headline -->

- Passes: F1 0.88.
- Shots: F1 0.66.

<!-- END GENERATED: headline -->
Hand-written outro.

changed: ['headline']  unchanged: []
second pass -> changed: []  unchanged: ['headline']  same text: True
```

The stale line is gone, the two new bullets sit between the markers with one empty line on each
side, and the title, intro and outro are untouched. A second pass with the same blocks changes
nothing, which is what `--check` relies on.

The same on the real README and the real result files, in memory only:

```python
real = Path("README.md").read_text(encoding="utf-8")
report = rt.update_text(real, rt.render_blocks(res))
print("changed:", report.changed)
print("unchanged:", len(report.unchanged), "regions;  text identical:", report.text == real)

lomo = edited("lomo")
lomo["variants"]["synced"]["models"]["rules"]["candidate"]["macro_f1"] = 0.123
report = rt.update_text(real, rt.render_blocks(with_files(lomo=lomo)))
print("after changing one number in a copy of lomo_metrics.json, changed:", report.changed)
```

Output:

```text
changed: []
unchanged: 10 regions;  text identical: True
after changing one number in a copy of lomo_metrics.json, changed: ['lomo_table', 'variants_table']
```

The committed README is up to date. Changing the candidate-level macro F1 of the rule baseline
makes two regions stale, the main table and the label-variants table, which are the two places
that print this number.

**Used by:** [`run`](#run).

---

<a id="outside-regions"></a>

## `outside_regions`

*function* · [`readme_tables.py:2295`](../../src/tracking_events/readme_tables.py#L2295)

```python
def outside_regions(text: str) -> str:
```

Returns the README text with the body of every generated region removed. The markers stay, so
the result is everything a person wrote by hand.

```python
readme = """# My project
Hand-written intro.
<!-- BEGIN GENERATED: headline -->

- Passes: F1 0.88.

<!-- END GENERATED: headline -->
Hand-written outro.
"""
print(rt.outside_regions(readme))

before = rt.outside_regions(readme)
after = rt.outside_regions(rt.update_text(readme, {"headline": "something new"}).text)
print("hand-written part unchanged by an update:", before == after)
```

Output:

```text
# My project
Hand-written intro.
<!-- BEGIN GENERATED: headline --><!-- END GENERATED: headline -->
Hand-written outro.

hand-written part unchanged by an update: True
```

**Used by:** the tests only. One test checks that an update leaves this part byte for byte the
same. Another scans this part of the real README for result-like numbers (decimals, percentages,
large counts) and fails if it finds one, which enforces that every result number lives inside a
generated region.

---

<a id="run"></a>

## `run`

*function* · [`readme_tables.py:2310`](../../src/tracking_events/readme_tables.py#L2310)

```python
def run(readme: Path, results_dir: Path, check: bool = False) -> int:
```

Does the whole job for one README file: read it, render all blocks from the result files,
replace the regions and write the file back, or with `check=True` only report whether the file
is up to date.

**Inputs**: the path of the README, the directory with the result JSON files, and `check`.

**Returns** an exit code:

| Code | Meaning |
| --- | --- |
| 0 | Regions written (or, with `check`, all up to date) and the markers match the blocks |
| 1 | A block has no region in the README, a region has no block, or (with `check`) a region is out of date |
| 2 | The README does not exist, or its markers are malformed ([`MarkerError`](#MarkerError)) |

**How it works.**

1. If the README does not exist: message on stderr, return 2.
2. [`load_results`](#load-results), [`render_blocks`](#render-blocks), then [`update_text`](#update-text). A [`MarkerError`](#MarkerError) gives a message on
   stderr and return 2.
3. Missing or unknown markers are printed and set the code to 1.
4. With `check`: print "out of date: ..." and return 1 if any region changed; print "all N
   generated regions are up to date" if everything is fine. The file is never written.
5. Without `check`: write the file only if the text changed, print which regions were updated
   and which were unchanged, and return the code from step 3.

The example works on a copy of the real README in a temporary directory. It changes into that
directory so that the printed path is the short `README.md`.

```python
import os
import shutil

results_dir = Path("results").resolve()
tmp = Path(tempfile.mkdtemp())
shutil.copy("README.md", tmp / "README.md")
os.chdir(tmp)                       # from here on "README.md" is the copy
readme = Path("README.md")
original = readme.read_text(encoding="utf-8")

call(rt.run, readme, results_dir, check=True)

readme.write_text(original.replace("| Rules | 0.78 [0.76, 0.79]", "| Rules | 0.99 [0.76, 0.79]"),
                  encoding="utf-8")
call(rt.run, readme, results_dir, check=True)
print("check wrote nothing:", "0.99 [0.76, 0.79]" in readme.read_text(encoding="utf-8"))

call(rt.run, readme, results_dir)
print("file restored:", readme.read_text(encoding="utf-8") == original)
```

Output:

```text
README.md: all 10 generated regions are up to date
-> returns 0
out of date: lomo_table (run `make readme`)
-> returns 1
check wrote nothing: True
updated: lomo_table; unchanged: summary, headline, data_table, variants_table, per_class_table,
      paired_table, learning_curve_table, error_analysis, setup_table
-> returns 0
file restored: True
```

First call: the committed README is up to date. Then one number in the main table of the copy is
edited by hand; `check` names the stale region and returns 1 without touching the file. The
plain call rewrites that region and the copy equals the original again.

The other exit codes, again in the temporary directory:

```python
call(rt.run, Path("nope.md"), results_dir)

readme.write_text("<!-- BEGIN GENERATED: headline -->\nno end marker\n", encoding="utf-8")
call(rt.run, readme, results_dir)

readme.write_text("<!-- BEGIN GENERATED: headline -->\n<!-- END GENERATED: headline -->\n"
                  "<!-- BEGIN GENERATED: bogus -->\n<!-- END GENERATED: bogus -->\n", encoding="utf-8")
call(rt.run, readme, results_dir, check=True)
```

Output:

```text
error: nope.md does not exist
-> returns 2
error: README.md: region 'headline' has no matching '<!-- END GENERATED: headline -->'
-> returns 2
README.md has no marker for block(s): summary, lomo_table, paired_table, learning_curve_table,
      variants_table, per_class_table, data_table, error_analysis, setup_table (add '<!-- BEGIN
      GENERATED: NAME -->' ... '<!-- END GENERATED: NAME -->')
README.md has marker(s) for unknown block(s): bogus
out of date: headline (run `make readme`)
-> returns 1
```

A file that does not exist and an unclosed region both return 2. The third README has only the
`headline` region, empty, and a region `bogus` that no block fills: eight blocks have no marker,
one marker is unknown and the one known region is stale, so three messages are printed and the
code is 1.

**Used by:** [`main`](#main).

**Watch out:** without `check`, a README with a missing or unknown marker is still written (the
regions that exist are updated) and the function returns 1.

---

<a id="main"></a>

## `main`

*function* · [`readme_tables.py:2342`](../../src/tracking_events/readme_tables.py#L2342)

```python
def main(argv: Sequence[str] | None = None) -> int:
```

The command-line entry point. It parses three options and calls [`run`](#run):

| Option | Default | Meaning |
| --- | --- | --- |
| `--readme` | `README.md` | The file to update |
| `--results-dir` | `results` | The directory with the result JSON files |
| `--check` | off | Write nothing; exit 1 if any region is out of date |

`make readme` runs `python -m tracking_events.readme_tables`, which calls `main()` with the
defaults and so rewrites `README.md` in the repository root. The return value becomes the exit
code of the process.

```bash
python -m tracking_events.readme_tables            # rewrite the generated regions of README.md
python -m tracking_events.readme_tables --check    # write nothing, exit 1 if a region is stale
```

The example passes the arguments as a list and works on a copy of the README in a temporary
directory.

```python
import os
import shutil

results_dir = str(Path("results").resolve())
tmp = Path(tempfile.mkdtemp())
shutil.copy("README.md", tmp / "README.md")
os.chdir(tmp)                       # "README.md" now means the copy

call(rt.main, ["--readme", "README.md", "--results-dir", results_dir, "--check"])
call(rt.main, ["--readme", "README.md", "--results-dir", results_dir])
```

Output:

```text
README.md: all 10 generated regions are up to date
-> returns 0
updated: none; unchanged: summary, headline, lomo_table, data_table, variants_table,
      per_class_table, paired_table, learning_curve_table, error_analysis, setup_table
-> returns 0
```

Both calls find the ten regions of the copy up to date, so the second one writes nothing.

**Used by:** the `if __name__ == "__main__"` line of the module, and so `make readme`. The tests
call it with argument lists as above.

---

<a id="tests"></a>

## Tests: `tests/test_readme_tables.py`

The tests build synthetic result files with the same structure as the real `results/*.json`
(helpers `make_lomo`, `make_curve`, `make_recall` and others), render the README blocks from them
and check the exact wording. They pin down three things: partial results are shown as partial,
every headline sentence follows its stated rule, and the README is rewritten only inside its
markers. The last test reads the real `README.md` and fails if a result number is typed outside a
generated region.

- `_cls` — helper: one per-class record in which precision, recall and F1 are the same number, with a support count and an interval of F1 ± 0.02.
- `model_block` — helper: the LOMO record of one model, built from one base number (end-to-end pass F1 is base + 0.23); it is complete unless a shorter list of finished folds is passed.
- `paired_block` — helper: a paired block whose four metrics all carry the same difference and interval, for a chosen pair of models and list of folds.
- `dataset_block` — helper: the `dataset` part of a LOMO variant (7 matches, row and event counts) with a given matching tolerance.
- `make_lomo` — helper: a full `lomo_metrics.json` with a `synced` and a `rawclock` variant; the models present and the TabPFN minus XGBoost difference and interval are parameters, and the full-context against XGBoost pair is never included.
- `curve_rows` — helper: per-repeat learning-curve rows in which TabPFN starts higher and XGBoost gains more per size, so TabPFN leads at small sizes and XGBoost at large ones; an optional shift moves TabPFN up or down.
- `make_curve` — helper: a `learning_curve.json` for both curves with a chosen number of complete repeats per model and empty `summary` and paired lists.
- `make_config` — helper: a `run_config.json` with versions, the TabPFN settings (cap 3,000), grids, seeds, one stage time and one item listed as missing.
- [`_recall_rows`](build_dataset.md#u-recall-rows) — helper: pooled recall rows (`match_id` "ALL") from a dict of (label, tolerance) to recall.
- `make_recall` — helper: a `candidate_recall.json` with recall and matching rates per label clock, synchronisation counts, the held-out clock check and per-match clock offsets.
- `make_data` — helper: a `data_summary.json` with seven matches and totals.
- `make_errors` — helper: an `error_analysis.json` with the 2x2 right/wrong table, disagreement triples and feature shifts.
- `full_files` — helper: all six parsed result files in one dict; keyword arguments replace single files.
- `results` — helper: the same files wrapped in a [`Results`](#Results) object, ready for the block functions.
- `write_results` — helper: writes the files into a directory under their real file names, leaving out those set to `None`.
- `skeleton` — helper: a small README text with one stale generated region per block name and ordinary prose around each.
- `test_every_block_renders_from_complete_inputs` — with complete inputs every block renders non-empty text without "n/a", the LOMO table has no "not yet run" and prints scores with their interval, and the learning-curve block reports 3 of 10 planned repeats.
- `test_rendering_is_deterministic` — rendering the same inputs twice (the second time from a deep copy) gives identical text.
- `test_missing_files_render_not_yet_available` — with no result file at all, every block says "not yet" in place of numbers and nothing raises.
- `test_missing_model_and_tabpfn_full_absent` — with only the rules and XGBoost in the file, both TabPFN rows read "not yet run", the note names them, and the paired table and the headline say the paired comparison has not run.
- `test_partial_folds_are_marked_running` — a model with 3 of 7 folds shows "running: 3 of 7 folds" in its table cells and is listed as incomplete in the note.
- `test_rawclock_missing_renders_not_yet_run` — without `rawclock` models the variants table shows "not yet run" in those rows and a partial note, while the `synced` rows keep their numbers.
- `test_learning_curve_zero_repeats` — with no learning-curve rows the table and the headline both say "not yet run (0 of 10 planned repeats ...)".
- `test_learning_curve_one_repeat_has_no_std` — with a single repeat no "±" is printed anywhere and the wins column reads "1 of 1".
- `test_learning_curve_three_repeats_and_plan_target` — the denominator of "planned repeats" is the plan's 10 even when the file says 3 were planned, and with three repeats a spread is shown.
- `test_repeat_finished_by_only_some_models_is_left_out` — a fourth repeat that TabPFN finished at two sizes only is excluded for every model, so the means use repeats 0 to 2.
- `test_model_without_complete_repeat_is_named` — a model with only a partial repeat gets no table column, is named in a note ("TabPFN: no complete repeat yet"), and the headline says the comparison is not yet available.
- `test_json_summary_used_only_when_it_covers_the_same_repeats` — the file's own summary and paired entries are ignored when they cover 4 repeats while 3 are used, and quoted verbatim once their count matches.
- `_six_line` — helper: cuts the text of the "Trained on the six other matches" bullet out of a rendered headline.
- `test_headline_interval_containing_zero_says_no_clear_difference` — a TabPFN minus XGBoost interval of [-0.003, +0.006] yields "show no clear difference" with the numbers quoted and no "ahead"; the complete full-context model without a stored pair against XGBoost is "not compared as a pair yet".
- `test_headline_interval_excluding_zero_names_the_model_ahead` — an interval that excludes 0 names TabPFN or XGBoost as ahead, and the interval is printed positive for whichever model is named.
- `test_paired_sentence_groups_metrics_and_brief_mode` — [`paired_sentence`](#paired-sentence) groups the metrics by verdict, says "either macro F1" for the two macro metrics, drops the lead-in with `brief=True`, drops the fold count with `show_folds=False`, and mirrors the interval when the second model is ahead.
- `test_paired_sentence_either_wording_for_every_level_group` — "either pass F1" appears for the two pass metrics; a single metric, or one pass and one macro metric, are listed by name without "either".
- `_set_pass` — helper: overwrites one model's end-to-end pass F1 and its interval in a synthetic LOMO file.
- `_with_full_vs_xgboost` — helper: the default synthetic LOMO file plus a `tabpfn_full_minus_xgboost` paired block with a given difference and interval.
- `_pass_line` — helper: the pass bullet of the headline rendered from a synthetic LOMO file.
- `test_headline_pass_lists_every_overlapping_model` — when all marginal intervals overlap, the bullet lists all learned models with scores, states the gap to the next model, gives a "paired lead" where a pair is stored and "not compared as a pair" where none is.
- `test_headline_pass_full_vs_xgboost_pair_contains_zero` — a stored pair whose interval contains 0 yields "no clear difference from XGBoost" with the paired difference, and no longer "not compared as a pair".
- `test_headline_pass_full_vs_xgboost_pair_excludes_zero_full_ahead` — a stored pair with the full-context model ahead yields "paired lead over XGBoost" in the pass bullet and "the uncapped model is ahead" in the six-matches bullet.
- `test_headline_pass_full_vs_xgboost_pair_excludes_zero_xgboost_ahead` — when XGBoost is best, the pair stored as full context minus XGBoost is read from XGBoost's side with a positive interval; when the point ranking and the pair disagree, the bullet says "XGBoost ahead when paired".
- `test_headline_pass_paired_interval_with_zero_says_no_clear_difference` — with two learned models and a paired interval containing 0, the bullet names the higher one and adds "no clear difference from XGBoost".
- `test_headline_pass_non_overlapping_model_is_below` — a model whose marginal interval lies apart is named as "below (the marginal intervals do not overlap)" and gets neither a "no clear difference" nor a "not compared" clause.
- `test_headline_pass_gap_is_to_the_second_best_model` — the stated gap is to the second-best model by point estimate (0.010), even when that model's interval does not overlap and the third model's does.
- `test_headline_pass_exact_tie_is_level` — two models with the same pass F1 are reported as "level on the point estimate", never as "highest" or "by 0.000".
- `test_headline_pass_rules_best_still_lists_the_learned_models` — when the rule baseline has the highest pass F1 it is named as highest and the three learned models are still listed with their scores.
- `test_headline_pass_paired_difference_is_read_from_the_best_models_side` — with the capped TabPFN as best model, a pair stored as full minus capped with a negative difference is printed as a positive lead of the capped model.
- `_eff_line` — helper: the "Data efficiency" bullet of a rendered headline.
- `test_headline_data_efficiency_clean_switch` — when both curves switch once from TabPFN to XGBoost, the bullet says "With up to 1,000 rows or 3 matches ... from 3,000 rows or 4 matches on" with the repeats won on each side, the same form for pass F1, and the context-cap sentence.
- `test_headline_data_efficiency_above_everywhere_and_below_everywhere` — a TabPFN shifted up by 0.2 gives "At every training size TabPFN has the higher mean macro F1", shifted down the same sentence for XGBoost, each with win counts and a matching pass sentence.
- `_stats` — helper: a [`CurveStats`](#CurveStats) with a chosen mean difference per size and 3 repeats, all won by TabPFN where the difference is positive.
- `test_headline_data_efficiency_non_monotone_lists_sizes` — a curve that changes side more than once is described by listing the sizes on each side, without "up to" or "from ... on", and a by-rows curve alone ends with "Beyond 3,000 training rows".
- `test_headline_data_efficiency_level_and_different_patterns_per_curve` — a size whose difference rounds to 0.000 is reported as level, and curves with different shapes are described one by one.
- `test_curve_pattern` — [`curve_pattern`](#curve-pattern) returns `tabpfn_first`, `xgboost_first`, `above` or `below` for the simple shapes and `mixed` for two switches or a level size.
- `test_headline_data_efficiency_xgboost_first_switch` — when XGBoost leads at small sizes and TabPFN from some size on, the sentence names XGBoost first and merges the phrases of both curves ("up to 300 rows or 1 match").
- `test_compare_sizes_above_and_below` — on the default synthetic curve TabPFN is above at 100, 300 and 1,000 rows and below at 3,000 and all rows; shifted down by 0.2 it is above nowhere.
- `test_size_group_wording` — [`_size_group`](#u-size-group) gives "up to X" for a run from the smallest size, "from X on" for a run to the largest, "at ..." for single or scattered sizes and "at every size by rows" for all of them.
- `test_reach_size_rule` — [`reach_size`](#reach-size) returns the smallest size whose mean macro F1 reaches 95% of the model's best mean: 3,000 rows for the synthetic TabPFN, only the full data size for XGBoost.
- `_set_other` — helper: sets the end-to-end F1 of the class "other" per model, and its recall (equal to the F1 unless given).
- `_other_line` — helper: the "Other" bullet of the headline rendered from a synthetic LOMO file.
- `test_headline_other_class_essentially_undetected` — when every learned model's recall for "other" is below 0.1, the bullet says "essentially undetected by the learned models" and gives the recall and F1 ranges and the rule baseline's values.
- `test_headline_other_class_is_decided_by_recall_not_f1` — a learned model with F1 0.25 but recall 0.08 still counts as undetected, and one with F1 0.15 but recall 0.12 does not.
- `test_headline_other_class_weak_or_moderate` — when the class is detected, a best F1 below 0.4 is "weak" and one from 0.4 is "moderate", and the best model is named, the rule baseline included.
- `test_ranking_learned_models_lead_on_both_variants` — when a learned model leads on all four metrics of both label variants, the `rawclock` sentence says "the ranking is the same" and "reverses" does not appear.
- `test_ranking_reverses_only_when_rules_lead_on_every_rawclock_metric` — "the ranking reverses" needs the rule baseline ahead on 4 of 4 `rawclock` metrics; ahead on 2 of 4 gives "partly reverses" with both groups of metrics listed.
- `test_ranking_without_reversal_when_rules_lead_on_both` — when the rule baseline leads on both variants, neither "reverses" nor "the same" is written.
- `test_ranking_ties_never_name_the_rules_as_a_learned_leader` — a rule baseline exactly level with the best learned model is reported as "level", never as a leader, and two learned models with the same value are both named as "(level)".
- `test_ranking_not_available_without_rawclock` — without complete `rawclock` models the sentence says "ranking not yet available" for that variant.
- `test_variants_block_clock_lines` — the variants block labels only the raw event clock as detector-independent, prints the held-out offset check, the range of the per-half clock offsets and the count of unsynchronised passes and shots that are still matched.
- `test_heldout_offset_line_rules` — an in-sample recall 8.5 points above the held-out one yields "not detector-independent" with the gain stated; an in-sample value over a different number of passes is not shown and no conclusion is drawn.
- `test_variants_block_omits_lines_whose_inputs_are_missing` — without the held-out check, the agreement counts and the offsets, those three lines are left out and no "n/a" appears.
- `test_paired_table_full_vs_xgboost_present_and_absent` — the paired table prints a row with scores, difference, interval and reading when the pair is stored, "not yet computed" when both models are complete but the pair is missing, and "not yet run" when the model is missing.
- `test_unsynced_matched_derivation` — [`unsynced_matched`](#unsynced-matched) derives (20 unsynchronised, 15 of them matched) from the counts and returns `None` when the counts contradict each other.
- `test_per_class_block` — the per-class block prints precision / recall / F1 per class with its support for both levels, end to end first, and shows "running: 3 of 7 folds" for a partial model.
- `test_learning_curve_tables_name_the_capped_model_and_the_cap` — every TabPFN column header carries "(3,000-row context)", and each table has a note saying from where TabPFN is fitted on a 3,000-row subsample.
- `curve_with_duplicates` — helper: a 10-repeat learning curve in which, at all rows and at 6 matches, repeats 7, 8 and 9 are exact copies of repeats 0, 1 and 2; it can also add the file's own win counts.
- `test_duplicate_repeats_detected_only_where_records_are_identical` — repeats count as coinciding only when the records of every model are identical apart from the repeat number and the fit time, and wins are then counted as 3 of 7 distinct splits.
- `test_duplicate_repeats_table_footnote_and_cells` — the learning-curve table shows "3 of 7 distinct" at the affected sizes and a footnote that names the coinciding repeats and says the means include them.
- `test_duplicate_repeats_headline_counts_distinct_splits` — the data-efficiency bullet adds up distinct splits ("3 of 17") and names the sizes where repeats coincide.
- `test_no_duplicate_footnote_without_duplicates` — ten distinct repeats produce no footnote, no "distinct" and no "coincide" anywhere.
- `test_duplicate_wins_from_the_json_and_undecidable_ties` — the file's own win count is used with the copied repeats' wins subtracted; if a copied repeat ties at 4 decimals the distinct count is undecided and every repeat is counted, with wording that says so.
- `test_setup_total_so_far_only_while_items_are_missing` — the setup block says "Total so far" while the run lists missing items (from `run_config.json`, else from `lomo_metrics.json`) and "Total" once nothing is missing.
- `test_text_outside_markers_is_preserved_byte_for_byte` — [`update_text`](#update-text) changes only the region bodies, keeps everything else byte for byte including trailing whitespace, and a second pass changes nothing.
- `test_check_detects_stale_region_and_passes_after_regeneration` — `--check` exits 1 and writes nothing when a region is stale, exits 0 after a normal run, and exits 1 again once a result file changes.
- `test_missing_marker_is_reported` — a block without markers in the README is reported with exit code 1, and the other regions are still written.
- `test_unknown_and_malformed_markers` — a marker for an unknown block gives exit code 1; an unclosed or duplicated region, or a README that does not exist, gives exit code 2.
- `result_like_tokens` — helper: lists the result-like numbers in README text outside the generated regions (percentages, decimals, counts from 100, small counts followed by a result noun) after removing links and an allow-list of fixed facts.
- `test_result_number_scan_catches_numbers` — the scan finds scores, percentages, event counts and "3 repeats won" in a sample sentence and lets "0.5 s", "the 95% interval" and "3,000-row context" pass.
- `test_result_number_scan_allows_design_integers_only` — the fixed design numbers of the study (7 matches, 14 halves, 33 features, 10 repeats, 25 fps) pass, other small counts such as "8 matches" are caught.
- `test_real_readme_has_no_result_numbers_outside_generated_regions` — the real `README.md` has exactly one region per block and no result number outside those regions.
- `test_no_block_shows_a_run_timestamp` — no block shows `generated_at` or a stage's `last_finished`; the headline status line starts with the bracket note, or with "no `run_config.json` yet" when that file is absent.
- `test_summary_has_setup_table_and_takeaways` — the summary block has the setup bullets, a table with one row per model and no intervals, and the caveat line.
- `test_summary_without_lomo_results_says_not_yet_run` — without `lomo_metrics.json` the summary is the single line "not yet run".
- `test_summary_partial_model_shows_its_state_in_the_table` — a model that has not run shows "not yet run" in its table row.
- `test_summary_paired_takeaway_follows_the_interval_rule` — TabPFN and XGBoost are called level only if every paired interval contains 0; otherwise the takeaway points to the paired table.
