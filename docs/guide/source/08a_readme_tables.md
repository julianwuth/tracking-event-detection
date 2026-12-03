# MODULE src/tracking_events/readme_tables.py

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
| `summary` | `block_summary` | the short version at the top: setup, one table, one-line takeaways |
| `headline` | `block_headline` | the bullets under "Key findings", with intervals |
| `lomo_table` | `block_lomo_table` | F1 with 95% intervals per model |
| `paired_table` | `block_paired_table` | paired differences between two models |
| `learning_curve_table` | `block_learning_curve_table` | mean ± std per training size, repeats won |
| `variants_table` | `block_variants_table` | both label variants, ranking sentence, candidate recall |
| `per_class_table` | `block_per_class_table` | precision / recall / F1 per class |
| `data_table` | `block_data_table` | counts per match |
| `error_analysis` | `block_error_analysis` | where XGBoost and TabPFN disagree |
| `setup_table` | `block_setup_table` | versions, settings, wall times |

The module is layered. Each layer uses only the layers above it.

1. **Loading and validating**: `load_results` gives a `Results`; `_get` and `_num` read values
   that may be missing or not numeric.
2. **Formatting numbers**: `fmt`, `fmt_signed`, `fmt_ci`, `fmt_val_ci`, `pct`, `fmt_int`,
   `fmt_seconds`, `table`, `model_label`, `size_label`, `_join`.
3. **Comparison helpers**: `model_state`, `_class_f1`, `_paired_verdict`, `intervals_overlap`
   for the leave-one-match-out results; `curve_stats` (fills a `CurveStats`),
   `duplicate_repeats`, `split_counts`, `compare_sizes`, `curve_pattern` for the learning curves.
4. **Sentence builders**: `paired_sentence`, `pass_headline`, `other_headline`,
   `data_efficiency_line`, `ranking_sentence`, `heldout_offset_line`, assembled by
   `headline_lines`; the short `summary_lines`.
5. **Table builders**: the ten `block_*` functions, collected by `render_blocks`.
6. **Region replacement**: `find_regions`, `update_text`, `outside_regions`.
7. **CLI**: `run` and `main`.

A missing value never raises: it prints as `n/a`, "not yet run" or "running: k of 7 folds", so
a half-finished run gives a visibly partial README. Rendering is deterministic.

Constants: `RESULT_FILES` (short key to file name), `CORE_MODELS = ("rules", "xgboost",
"tabpfn")`, `LOMO_MODELS` (adds `"tabpfn_full"`), `N_MATCHES = 7`, `PLAN_REPEATS = 10`,
`DEFAULT_CAP = 3000` (most training rows the capped TabPFN is given), `CURVES = ("rows",
"matches")`.

## SETUP

The examples run on the committed result files of the full run, the same files that produced
the current `README.md`. `res` holds all six files, `synced` is the part of
`lomo_metrics.json` for the primary labels, and `wrap` prints a long generated sentence on
several lines.

```python run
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

## ENTRY Results
line: 110
kind: class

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

```python run
print("keys:", list(res.files))
for key, name in rt.RESULT_FILES.items():
    print(f"{key:7} <- {name:22} first keys: {list(res.files[key])[:2]} ...")
```

A `Results` can also be built by hand from a plain dict. Keys that are left out count as
missing files. The class is frozen: the field cannot be reassigned.

```python run
small = rt.Results({"curve": {"sizes": {"rows": [100, None]}}})
print("curve :", small.get("curve"))
print("lomo  :", small.get("lomo"))
try:
    small.files = {}
except Exception as e:
    print("reassigning the field fails:", type(e).__name__)
```

**Used by:** `load_results` creates it for the CLI; `curve_split_counts` and
`curve_coinciding_repeats` wrap a single learning-curve dict in it; every `block_*` function
and most helpers take it as `res`.

## ENTRY Results.get
line: 115
kind: method

Returns the parsed content of one result file by its short key (`"lomo"`, `"curve"`,
`"errors"`, `"config"`, `"recall"`, `"data"`), or `None`. `None` means either that the file
does not exist or that the key is not known; callers treat both as "not yet available".

```python run
lomo = res.get("lomo")
print("res.get('lomo')     ->", type(lomo).__name__, "with", len(lomo), "keys, among them", list(lomo)[-2:])
print("res.get('nonsense') ->", res.get("nonsense"))

partial = rt.Results({"lomo": lomo, "curve": None})
print("file missing        ->", partial.get("curve"))
```

**Used by:** `_cap`, `lomo_variant`, `curve_stats`, `missing_items`, `headline_lines` and all
`block_*` functions.

## ENTRY load_results
line: 119
kind: function

Reads the six result files from a directory and returns them as a `Results`. A file that does
not exist becomes `None` instead of an error. This is what lets `make readme` run in the middle
of a long experiment: the regions whose file is missing render as "not yet available".

**Inputs** `results_dir`: a `Path`. The file names are fixed by `RESULT_FILES`.

The example copies two of the real files into a temporary directory and loads from there.

```python run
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

Only `lomo` and `config` are loaded. The learning-curve block then prints one italic line in
place of its tables.

**Used by:** `run` (the CLI). `visualize.py` has its own function of the same name for the
figures.

**Watch out:** a file that exists but is not valid JSON raises `json.JSONDecodeError`. Only a
missing file is tolerated.

## ENTRY _get
line: 127
kind: function

Walks down nested dicts and lists along a path of keys and returns the value at the end, or
`default` (normally `None`) as soon as one step does not exist. It replaces chains like
`d["variants"]["synced"]["models"]...` that would raise `KeyError` on a partial result file.

**How it works.** For each key in turn: if the current value is a mapping that has the key, or
a list and the key is an integer inside its range (negative indices count from the end), step
into it. Otherwise return `default` at once.

On the real `lomo_metrics.json`:

```python run
lomo = res.get("lomo")
path = ("variants", "synced", "models", "xgboost", "end_to_end", "per_class", "pass", "f1")
print("existing path          ->", rt._get(lomo, *path))
print("unknown model          ->", rt._get(lomo, "variants", "synced", "models", "catboost", "end_to_end"))
print("unknown model, default ->", rt._get(lomo, "variants", "synced", "models", "catboost", default="?"))
```

Edge cases on a hand-made input:

```python run
d = {"sweep": [{"k": 1}, {"k": 2}], "cap": None}
print("list index 0        ->", rt._get(d, "sweep", 0, "k"))
print("list index -1       ->", rt._get(d, "sweep", -1, "k"))
print("index out of range  ->", rt._get(d, "sweep", 5, "k"))
print("string key in list  ->", rt._get(d, "sweep", "0"))
print("value is None       ->", rt._get(d, "cap", default=3000))
print("start is None       ->", rt._get(None, "a", "b"))
print("no keys             ->", rt._get(d) is d)
```

**Used by:** almost every function below that reads a result file.

**Watch out:** `default` is returned only when a step is *missing*. A key that exists with the
value `None` gives `None` (see `"cap"` above), so callers that need a fallback check for `None`
themselves.

## ENTRY _num
line: 138
kind: function

Decides whether a value from a JSON file is a usable number. It returns the value as a `float`
if it is a finite `int` or `float`, and `None` for everything else: `None`, booleans, strings,
`NaN` and infinity. All formatters call it first, which is why a hole in the results prints as
`n/a` instead of raising.

```python run
for x in [0.8822, 7, None, True, "0.88", float("nan"), float("inf"), [1]]:
    print(f"_num({x!r:8}) -> {rt._num(x)!r}")
```

`True` is rejected on purpose. In Python `True` is an `int`, and without the check a flag
would be printed as `1.00`.

**Used by:** `fmt`, `fmt_signed`, `fmt_ci`, `pct`, `fmt_int`, `fmt_seconds`, and every
comparison helper that must tell "no value" from 0.

## ENTRY fmt
line: 146
kind: function

Formats a number with a fixed number of decimals (2 unless `digits` says otherwise). Anything
that is not a finite number becomes the text `n/a`.

```python run
f1 = rt._get(synced, "models", "xgboost", "end_to_end", "per_class", "pass", "f1")
print("stored value:", f1)
print("fmt(f1)     ->", rt.fmt(f1))
print("fmt(f1, 3)  ->", rt.fmt(f1, 3))
print("fmt(0.5, 1) ->", rt.fmt(0.5, 1), "  (a tolerance in seconds)")
for x in [None, float("nan"), "0.88", 0.125, -0.001]:
    print(f"fmt({x!r}) -> {rt.fmt(x)}")
```

**Used by:** the F1 cells of every table, `fmt_ci`, `fmt_val_ci`, and the sentence builders.

**Watch out:** rounding is Python's format rounding, so the exact half `0.125` gives `0.12`.
A small negative number gives `-0.00`; for differences the module uses `fmt_signed`, which
prints a clean zero.

## ENTRY fmt_signed
line: 151
kind: function

Formats a difference with an explicit sign, 3 decimals by default: `+0.036`, `-0.009`. A value
that rounds to zero is printed as `0.000` without a sign, so the README never shows `+0.000`
or `-0.000`.

```python run
for x in [0.0364, -0.0091, 0.0004, -0.0004, 0.0005001, 0, None]:
    print(f"fmt_signed({x!r:9}) -> {rt.fmt_signed(x)}")
print("fmt_signed(-0.2817, 2) ->", rt.fmt_signed(-0.2817, 2), "  (a clock offset in seconds)")
```

`0.0004` and `-0.0004` both round to zero at 3 decimals and print as `0.000`.

**Used by:** `fmt_ci` (when `signed=True`), `paired_sentence`, `_pair_clause`,
`block_paired_table`, `block_learning_curve_table`, `block_variants_table` (clock offsets) and
`block_error_analysis`.

## ENTRY fmt_ci
line: 160
kind: function

Formats an interval given as a pair `[low, high]` as `[0.87, 0.89]`. The intervals in the
result files are 95% bootstrap intervals. With `signed=True` both ends get a sign, which is
used for intervals of a *difference* between two models. If the input is not a pair of two
finite numbers, the result is the empty string.

```python run
ci = rt._get(synced, "models", "xgboost", "end_to_end", "per_class", "pass", "f1_ci95")
print("stored interval:", ci)
print("fmt_ci(ci)     ->", rt.fmt_ci(ci))

dci = rt._get(synced, "paired", "tabpfn_minus_xgboost", "end_to_end_pass_f1", "ci95")
print("interval of a difference:", dci)
print("fmt_ci(dci, 3, signed=True) ->", rt.fmt_ci(dci, 3, signed=True))

for bad in [None, [0.1], [0.1, None], [0.1, 0.2, 0.3]]:
    print(f"fmt_ci({bad!r}) -> {rt.fmt_ci(bad)!r}")
```

**Used by:** `fmt_val_ci`, `paired_sentence`, `_pair_clause`, `block_paired_table`.

**Watch out:** a missing interval gives `''`, not `n/a`. That lets `fmt_val_ci` leave the
bracket out.

## ENTRY fmt_val_ci
line: 167
kind: function

Formats a score together with its interval, the standard cell of the leave-one-match-out
table: `0.88 [0.87, 0.89]`. If the interval is missing, only the value is printed. If the
value is missing, the cell starts with `n/a`.

```python run
pass_rec = rt._get(synced, "models", "xgboost", "end_to_end", "per_class", "pass")
print("f1 =", pass_rec["f1"], " f1_ci95 =", pass_rec["f1_ci95"])
print("fmt_val_ci(f1, ci)       ->", rt.fmt_val_ci(pass_rec["f1"], pass_rec["f1_ci95"]))
print("fmt_val_ci(f1, None)     ->", rt.fmt_val_ci(pass_rec["f1"], None))
print("fmt_val_ci(None, None)   ->", rt.fmt_val_ci(None, None))
print("fmt_val_ci(f1, ci, 3)    ->", rt.fmt_val_ci(pass_rec["f1"], pass_rec["f1_ci95"], 3))
```

**Used by:** `block_lomo_table`, `pass_headline` and the shot bullet in `headline_lines`,
usually as `fmt_val_ci(*_class_f1(...))`.

## ENTRY pct
line: 173
kind: function

Formats a share between 0 and 1 as a percentage with one decimal, or `n/a` when there is no
number.

```python run
rate = res.get("errors")["agreement_rate"]
print("agreement_rate in error_analysis.json:", rate)
print("pct(rate)     ->", rt.pct(rate))
print("pct(rate, 0)  ->", rt.pct(rate, 0))
print("pct(1)        ->", rt.pct(1))
print("pct(None)     ->", rt.pct(None))
```

**Used by:** `block_variants_table` and `heldout_offset_line` (recall and matching rates),
`block_data_table` (share of frames with the ball in play), `block_error_analysis`.

## ENTRY fmt_int
line: 178
kind: function

Formats a count with thousands separators. A float is rounded to the nearest whole number
first, which is needed for averages such as the mean number of training rows.

```python run
n_rows = rt._get(synced, "dataset", "n_rows")
print("candidate rows in the dataset:", n_rows, "->", rt.fmt_int(n_rows))
print("mean training rows 13946.2   ->", rt.fmt_int(13946.2))
print("fmt_int(171)   ->", rt.fmt_int(171))
print("fmt_int(2.5)   ->", rt.fmt_int(2.5), "  (Python rounds an exact half to the even number)")
print("fmt_int(None)  ->", rt.fmt_int(None))
```

**Used by:** `size_label` and every block that prints counts (events, rows, frames, resamples).

## ENTRY fmt_seconds
line: 183
kind: function

Formats a duration in a unit that fits its size: seconds below 2 minutes, whole minutes below
2 hours, hours with one decimal above that.

```python run
times = res.get("config")["stage_wall_seconds"]
for stage, rec in times.items():
    print(f"{stage:14} {rec['total_seconds']:>10.1f} s  ->  {rt.fmt_seconds(rec['total_seconds'])}")
total = sum(rec["total_seconds"] for rec in times.values())
print(f"{'all stages':14} {total:>10.1f} s  ->  {rt.fmt_seconds(total)}")

for x in [45, 119.4, 120, 7199, 7200, None]:
    print(f"fmt_seconds({x}) -> {rt.fmt_seconds(x)}")
```

The upper lines are the measured wall times of the experiment stages from `run_config.json`.
The lower lines show the two switch points: 120 s becomes `2 min`, 7,200 s becomes `2.0 h`,
and a value just below 2 hours prints as `120 min`.

**Used by:** `block_setup_table` (wall time per stage and the total).

## ENTRY table
line: 194
kind: function

Builds a markdown table as a list of text lines: the header line, the separator line that
carries the column alignment, and one line per row.

**Inputs**

- `header`: the column titles.
- `rows`: one list of cell texts per row. Cells must already be strings.
- `align`: one character per column, `"l"` for left or `"r"` for right. If left empty, the
  first column is left-aligned and all others right-aligned, which suits "name, then numbers".

```python run
header = ["Model", "Pass F1", "Macro F1"]
rows = [["Rules", "0.78", "0.50"], ["XGBoost", "0.88", "0.53"]]

print("default alignment:")
for line in rt.table(header, rows):
    print("   ", line)

print('align="llr":')
for line in rt.table(header, rows, "llr"):
    print("   ", line)
```

In the separator line `---:` marks a right-aligned column and `---` a left-aligned one.

**Used by:** all `block_*` functions that contain a table. They add the returned lines to
their own list of lines and join everything with newlines at the end.

**Watch out:** nothing is checked. A row with fewer cells than the header, or an `align` string
shorter than the header, gives a table that markdown renders badly.

## ENTRY _missing_file
line: 204
kind: function

Returns the one-line italic notice that a region shows when the result file it needs does not
exist yet.

```python run
print(rt._missing_file("learning_curve.json"))
```

**Used by:** every `block_*` function, as its first check (for example
`if res.get("curve") is None: return _missing_file("learning_curve.json")`).

## ENTRY _cap
line: 208
kind: function

Looks up the TabPFN *context cap*: the largest number of training rows the capped TabPFN model
is fitted on (above it, a subsample is used). The cap appears in the model's display name,
"TabPFN (3,000-row context)", so nearly every block needs it.

**How it works.** It reads `tabpfn.context_cap` from `run_config.json`. If that is missing it
reads `tabpfn_context_cap` from `learning_curve.json`. If the value found is not an integer,
or nothing is found, it returns `DEFAULT_CAP = 3000`.

```python run
print("run_config.json  tabpfn.context_cap :", res.get("config")["tabpfn"]["context_cap"])
print("_cap(res)                           ->", rt._cap(res))

only_curve = rt.Results({"curve": {"tabpfn_context_cap": 2000}})
print("no config, curve file says 2000     ->", rt._cap(only_curve))
print("no files at all                     ->", rt._cap(rt.Results({})))
print("config value is not an int ('3000') ->",
      rt._cap(rt.Results({"config": {"tabpfn": {"context_cap": "3000"}}})))
```

**Used by:** `headline_lines`, `block_lomo_table`, `block_paired_table`,
`block_learning_curve_table`, `ranking_sentence`, `block_variants_table`,
`block_per_class_table`, `block_error_analysis`.

## ENTRY model_label
line: 215
kind: function

Turns an internal model name into the name printed in the README. The capped TabPFN gets its
context cap written into the name, so that a reader never mistakes it for the uncapped model.
Unknown names are returned unchanged.

```python run
for name in rt.LOMO_MODELS:
    print(f"{name:12} -> {rt.model_label(name)}")
print(f"{'tabpfn':12} -> {rt.model_label('tabpfn', 10000)}   (cap=10000)")
print(f"{'catboost':12} -> {rt.model_label('catboost')}   (unknown name)")
```

**Used by:** every table and sentence that names a model, always as
`model_label(name, _cap(res))`. `visualize.py` keeps a copy of these names in its own
`MODEL_LABELS` for the figures.

## ENTRY _join
line: 221
kind: function

Joins a list of text items into an English enumeration: commas between the items and "and"
before the last one.

```python run
for items in [[], ["rows"], ["rows", "matches"], ["100 rows", "300 rows", "all rows"]]:
    print(f"{items!r:40} -> {rt._join(items)!r}")
```

**Used by:** `_status_note`, `_int_list`, and most sentence builders (`paired_sentence`,
`pass_headline`, `_macro_sentence`, `ranking_sentence` and others).

## ENTRY lomo_variant
line: 235
kind: function

Returns the leave-one-match-out results of one label variant from `lomo_metrics.json`, or
`None` if the file or the variant is not there. The two variants are `"synced"` (primary
labels, tolerance 0.5 s) and `"rawclock"` (labels on the event clock, tolerance 1.0 s).

**Returns** a dict with three keys:

| Key | Holds |
| --- | --- |
| `dataset` | sizes of the evaluated data: rows, events per class, tolerance |
| `models` | one block per model with its scores (see `model_state`, `_class_f1`) |
| `paired` | paired differences between two models on the same held-out matches |

```python run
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

The uncapped `tabpfn_full` was run on the `synced` labels only, so the `rawclock` variant has
three models.

**Used by:** `headline_lines`, `block_lomo_table`, `block_paired_table`, `_variant_leads`,
`block_variants_table`, `block_per_class_table`, `block_data_table`.

## ENTRY model_state
line: 240
kind: function

Says how far one model has got in the leave-one-match-out run of one label variant, and hands
back its block of scores. The tables use the state to decide between printing scores and
printing a status text.

**Inputs** `vblock`: a variant block from `lomo_variant` (may be `None`); `name`: the model.

**Returns** a pair `(state, block)`:

| State | Meaning | Block |
| --- | --- | --- |
| `"absent"` | the variant has no entry for this model | `None` |
| `"complete"` | the entry has `complete` set and its `folds_missing` list is empty | the entry |
| `"partial"` | anything else: some of the 7 folds are not done | the entry |

On the real files:

```python run
for variant in ["synced", "rawclock"]:
    vb = rt.lomo_variant(res, variant)
    for name in rt.LOMO_MODELS:
        state, m = rt.model_state(vb, name)
        folds = "" if m is None else f"n_folds_done={m['n_folds_done']} folds_missing={m['folds_missing']}"
        print(f"{variant:9} {name:12} -> {state:9} {folds}")
```

A model that is still running, built by hand:

```python run
vb = {"models": {"tabpfn": {"complete": False, "n_folds_done": 4,
                            "folds_missing": ["J03WQQ", "J03WR9", "J03WPY"]}}}
state, m = rt.model_state(vb, "tabpfn")
print("state:", state, "| block returned:", m is vb["models"]["tabpfn"])
print("no variant block at all:", rt.model_state(None, "tabpfn"))
```

**Used by:** `_status_note`, `_best_model`, `pass_headline`, `headline_lines`,
`other_headline`, `block_lomo_table`, `block_paired_table`, `_variant_leads`,
`block_variants_table`, `block_per_class_table`. All of them use scores only from models in
state `"complete"`.

## ENTRY _state_cell
line: 250
kind: function

The text a table cell shows in place of a score when a model is not complete: "not yet run"
for an absent model, "running: k of n folds" for a partial one. A *fold* is one held-out
match; there are 7.

**Inputs** the `(state, block)` pair that `model_state` returns.

**How it works.** For a partial model, `k` is the block's `n_folds_done` and `n` is `k` plus
the length of `folds_missing`. If both are missing, `n` falls back to `N_MATCHES = 7`.

```python run
print("absent  ->", rt._state_cell("absent", None))

running = {"n_folds_done": 4, "folds_missing": ["J03WQQ", "J03WR9", "J03WPY"]}
print("partial ->", rt._state_cell("partial", running))
print("partial, block without counts ->", rt._state_cell("partial", {}))

state, m = rt.model_state(rt.lomo_variant(res, "rawclock"), "tabpfn_full")
print("real: tabpfn_full on rawclock ->", rt._state_cell(state, m))
```

**Used by:** `_status_note`, `block_lomo_table`, `block_variants_table`,
`block_per_class_table`.

**Watch out:** the function only distinguishes `"absent"` from everything else. Called with
`"complete"` it would answer "running: 7 of 7 folds"; the callers never do that.

## ENTRY _class_f1
line: 258
kind: function

Fetches one F1 score and its 95% interval from a model block: the F1 of one class, or the
macro F1 (the average over the classes) when `cls` is `None`.

**Inputs**

- `m`: a model block, the second item returned by `model_state`.
- `level`: `"end_to_end"` (labelled events found at the right time with the right class) or
  `"candidate"` (the classifier scored on the detector's candidate moments).
- `cls`: `"pass"`, `"shot"`, `"other"`, at candidate level also `"no_event"`; `None` for macro.

**Returns** `(value, interval)`. Either part is `None` when the file does not have it.

```python run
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

**Used by:** `_best_model`, `_pass_f1`, `pass_headline`, `headline_lines`, `other_headline`,
`block_lomo_table`, `_variant_leads`, `block_variants_table`.

## ENTRY _status_note
line: 264
kind: function

Writes the italic line under a leave-one-match-out table that says whether the table is
complete. If some models have not run or are still running, it names them, so a partial table
cannot be mistaken for a final one.

**Inputs** `vblock`: a variant block from `lomo_variant`; `models`: the models the table
lists; `cap`: the TabPFN context cap, needed for the model names.

**How it works.** It asks `model_state` for every model, collects the absent ones and the
partial ones (with their fold count from `_state_cell`), and builds one of two sentences.

```python run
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

**Used by:** `block_lomo_table` and `block_per_class_table` (with `LOMO_MODELS` on `synced`),
`block_variants_table` (with `CORE_MODELS` on `rawclock`, which is why the README shows
"Complete" there although the uncapped TabPFN did not run on those labels).

## ENTRY CurveStats
line: 288
kind: class

Everything the README says about one learning curve, computed once by `curve_stats` and then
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

```python run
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

Read `paired[100]` as: with 100 training rows TabPFN's macro F1 is on average 0.0364 above
XGBoost's, TabPFN is ahead in 8 of the 10 repeats, and the difference has a standard deviation
of 0.0344 across repeats. At "all rows" (`None`) repeats 7, 8 and 9 are exact copies of
repeats 0, 1 and 2, which leaves 7 distinct splits, of which TabPFN wins 3.

All fields except the first three have empty defaults, so a `CurveStats` can be built by hand
for tests and examples:

```python run
empty = rt.CurveStats(curve="matches", sizes=[1, 2], planned=10)
print(empty.models, empty.repeats, empty.macro, empty.paired)
```

**Used by:** created by `curve_stats`; read by `split_counts`, `duplicate_note`, `reach_size`,
`compare_sizes`, `curve_pattern`, `_cap_matches`, `_wins`, `_distinct_clause`,
`_macro_sentence`, `_pass_sentence`, `data_efficiency_line`, `block_learning_curve_table`.

## ENTRY _record_identity
line: 324
kind: function

Turns one learning-curve record (one model, one repeat, one training size) into a value that
can be compared and used as a dict key, leaving out the two fields that only describe the run:
`repeat` and `fit_seconds` (the set `RUN_ONLY_FIELDS`). Two records with the same identity
have the same held-out match, the same training size, the same seed and exactly the same
stored scores.

**Returns** a tuple of `(field name, value as JSON text)` pairs, sorted by field name.

```python run
a = {"repeat": 0, "test_match": "J03WR9", "n_train_rows": 13923, "macro_f1": 0.6638, "fit_seconds": 30.4}
b = {"repeat": 7, "test_match": "J03WR9", "n_train_rows": 13923, "macro_f1": 0.6638, "fit_seconds": 34.0}
c = {"repeat": 8, "test_match": "J03WQQ", "n_train_rows": 13835, "macro_f1": 0.6797, "fit_seconds": 27.0}

print("identity of a:", rt._record_identity(a))
print("a and b identical:", rt._record_identity(a) == rt._record_identity(b))
print("a and c identical:", rt._record_identity(a) == rt._record_identity(c))
```

`a` and `b` differ only in the repeat number and the fit time, so they count as the same.

**Used by:** `duplicate_repeats`.

## ENTRY duplicate_repeats
line: 330
kind: function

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
from the identities of the records of *all* models (`_record_identity`, which ignores `repeat`
and `fit_seconds`). If the key was seen before, the repeat is paired with the first repeat
that had it. A repeat that some model does not have is skipped.

By hand, with one model `m`:

```python run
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

Repeat 3 equals repeat 0 apart from the wall time, so it is reported. In the second call model
`a` is identical in both repeats but model `b` is not, and one differing model is enough to
keep the repeat.

On the real file, for the curve by matches at 5 training matches:

```python run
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

Repeats 7, 8 and 9 hold out the same matches as 0, 1 and 2. Repeat 7 has the same number of
training rows (11,800) and the same scores as repeat 0 for every model: it evidently drew the
same five training matches, and is reported. Repeats 8 and 9 have other row counts and other
scores than repeats 1 and 2, so they are different splits and stay.

**Used by:** `curve_stats`, once per training size.

**Watch out:** the records do not list the training matches. Equality of every stored field is
the strongest test the file allows.

## ENTRY _mean_std
line: 352
kind: function

Returns the mean and the sample standard deviation (divisor n − 1) of a list of numbers. With
a single value there is no spread to measure, and the standard deviation is `None`; the table
then prints the mean without "± ...".

```python run
mean, std = rt._mean_std([0.60, 0.62, 0.67])
print("three values:", round(mean, 4), round(std, 4))
print("one value   :", rt._mean_std([0.60]))
```

For the three values the mean is 0.63 and the deviations are −0.03, −0.01 and +0.04, so the
standard deviation is sqrt((0.0009 + 0.0001 + 0.0016) / 2) = 0.0361.

**Used by:** `curve_stats` (per-size means of macro F1 and pass F1, and of the differences
between TabPFN and XGBoost).

**Watch out:** an empty list raises `statistics.StatisticsError`. `curve_stats` only calls it
with at least one repeat.

## ENTRY _row_size
line: 358
kind: function

Reads the training size a learning-curve record belongs to. Records written by the current
code carry it in the field `size`. For records without that field the size is taken from
`n_train_matches` on the matches curve and from `n_train_rows_requested` on the rows curve.
On the rows curve the size `None` means "all rows".

```python run
row = res.get("curve")["variants"]["synced"]["rows"][0]
print({k: row[k] for k in ["curve", "size", "n_train_rows_requested", "n_train_matches"]})
print("real record              ->", rt._row_size(row, "rows"))

print("no 'size', matches curve ->", rt._row_size({"n_train_matches": 4}, "matches"))
print("no 'size', rows curve    ->", rt._row_size({"n_train_rows_requested": 300.0}, "rows"))
print("all rows                 ->", rt._row_size({"n_train_rows_requested": None}, "rows"))
```

**Used by:** `curve_stats`, to index the records by size.

## ENTRY curve_stats
line: 368
kind: function

Computes the per-size statistics of one learning curve from `learning_curve.json` and returns
them as a `CurveStats`. This is the single place where learning-curve numbers are derived: the
learning-curve table, the "data efficiency" headline bullet and the repeats-won labels in the
figures all read its result, so they cannot disagree.

**Inputs** `res`: the result files; `curve`: `"rows"` or `"matches"`; `variant`: the label
variant, `"synced"` by default.

**Returns** `None` if there is no `learning_curve.json`. Otherwise a `CurveStats`; if no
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
   earlier one (`duplicate_repeats`).
7. If both TabPFN and XGBoost are present: the difference TabPFN minus XGBoost per repeat, its
   mean and std, and in how many repeats TabPFN is ahead. The file's own
   `paired_tabpfn_minus_xgboost` entry is quoted under the same count rule. Where repeats
   coincide, `_distinct_wins` also counts the wins on the distinct splits.

**The input.** The real file has 330 records: 3 models × 10 repeats × (5 + 6) sizes.

```python run
lc = res.get("curve")
rows = lc["variants"]["synced"]["rows"]
print("sizes          :", lc["sizes"])
print("repeats_planned:", lc["repeats_planned"], "| records:", len(rows))
print("one record     :", {k: rows[0][k] for k in ["model", "curve", "repeat", "size", "test_match"]})
print("                ", {k: rows[0][k] for k in ["n_train_rows", "macro_f1", "f1_pass", "fit_seconds"]})
```

**One size by hand.** The ten macro F1 values of XGBoost and TabPFN at 100 training rows, and
their differences:

```python run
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

The mean difference computed from these records is 0.0363. The records are stored with 4
decimals; the file's own paired entry was computed before rounding and says 0.0364.

**The result** holds the same numbers:

```python run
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

All ten repeats are complete for all three models, so the file's own `summary` and paired
entries cover exactly the repeats used and are quoted. At all rows (`None`) TabPFN is on
average 0.0091 below XGBoost and wins 3 of 10 repeats; repeats 7, 8 and 9 are copies of 0, 1
and 2, and on the 7 distinct splits TabPFN still wins 3.

**A partial run**, built by hand with two sizes. TabPFN's third repeat stopped after the first
size:

```python run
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

Repeat 2 is dropped for all models because TabPFN did not finish it. At 300 rows the two
differences are −0.01 and +0.01: the mean is 0 and TabPFN wins 1 of 2. The planned count is
10 although the file says 3, because the project's plan asks for 10.

The file's own summary is quoted only when it covers the same number of repeats:

```python run
vb = small["variants"]["synced"]
vb["summary"] = [{"model": "xgboost", "curve": "rows", "size": 100,
                  "macro_f1_mean": 0.9, "macro_f1_std": 0.0, "n": 3}]
st = rt.curve_stats(rt.Results({"curve": small}), "rows")
print("summary over 3 repeats, 2 used -> computed:", r4(st.macro[("xgboost", 100)]))

vb["summary"][0]["n"] = 2
st = rt.curve_stats(rt.Results({"curve": small}), "rows")
print("summary over 2 repeats, 2 used -> quoted  :", r4(st.macro[("xgboost", 100)]))
```

Models that cannot be compared are left out and named:

```python run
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

**Used by:** `headline_lines`, `block_learning_curve_table`, `curve_split_counts`,
`curve_coinciding_repeats`.

**Watch out:** a model without any complete repeat is removed from the comparison; it does not
empty the set of repeats for the others. The file's summary is matched by its *count* of
repeats, not by the list of repeat numbers.

## ENTRY _distinct_wins
line: 478
kind: function

Counts in how many *distinct* train/test splits TabPFN beats XGBoost at one training size,
when some repeats are exact copies of earlier ones. It starts from the count over all repeats
and subtracts the wins among the copies.

**Inputs**

- `by_model`: `by_model[model][repeat][size]` is the record of that point (only its `macro_f1`
  is read).
- `size`: the training size looked at.
- `wins`, `n`: TabPFN's wins and the number of repeats, counted over all repeats.
- `dropped`: the repeats that copy an earlier one (from `duplicate_repeats`).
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

```python run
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

In the first call 3 wins of 4 repeats become 2 wins of 3 distinct splits. In the third call
the stored scores of the copied repeat are equal. The file's count was made on unrounded
scores, where that repeat may or may not have been a narrow TabPFN win, so the function does
not know whether to subtract it and answers `None`.

On the real file at all rows, repeats 7, 8 and 9 are copies and XGBoost is ahead in each of
them, so the 3 wins of 10 repeats stay 3 wins of 7 distinct splits:

```python run
rows = res.get("curve")["variants"]["synced"]["rows"]
for rep in [7, 8, 9]:
    f1 = {r["model"]: r["macro_f1"] for r in rows
          if r["curve"] == "rows" and r["size"] is None and r["repeat"] == rep}
    print(f"repeat {rep}: TabPFN {f1['tabpfn']}  XGBoost {f1['xgboost']}")
st = rt.curve_stats(res, "rows")
print("paired[None]:", st.paired[None], "-> paired_distinct[None]:", st.paired_distinct[None])
```

**Used by:** `curve_stats`, which stores the result in `CurveStats.paired_distinct`.

## ENTRY split_counts
line: 507
kind: function

Answers "in how many splits does TabPFN beat XGBoost at this training size, out of how many?"
in the way the README counts it. Where repeats coincide and the outcome is known, each distinct
split is counted once. Everywhere else every repeat is counted.

**Inputs** `st`: a `CurveStats`; `size`: one of its sizes (`None` = all rows).

**Returns** `(TabPFN wins, number of splits counted)`.

**How it works.** If `st.paired_distinct` has an entry for the size and its win count is not
`None`, that entry is returned. Otherwise the wins and the number of repeats from
`st.paired[size]`.

```python run
st = rt.curve_stats(res, "rows")
for size in st.sizes:
    print(f"{rt.size_label('rows', size):>10}: all repeats {st.paired[size][1]} of {st.paired[size][2]}"
          f" | distinct {st.paired_distinct.get(size)} | split_counts -> {rt.split_counts(st, size)}")
```

Only "all rows" has coinciding repeats, so only there the answer changes from "3 of 10" to
"3 of 7".

When the stored scores cannot decide the outcome of a copied repeat (see `_distinct_wins`),
the function falls back to counting every repeat:

```python run
undecided = rt.CurveStats(curve="rows", sizes=[None], planned=10)
undecided.paired[None] = (-0.001, 4, 10, 0.02)
undecided.paired_distinct[None] = (None, 7)
print(rt.split_counts(undecided, None))
```

**Used by:** `curve_split_counts` and `_wins` (the "29 of 40 repeats won" counts of the
data-efficiency bullet).

**Watch out:** raises `KeyError` for a size that is not in `st.paired`, which is the case
whenever TabPFN or XGBoost has no complete repeat.

## ENTRY SplitCounts
line: 517
kind: class

The repeats-won count of one learning-curve size in a form made for other modules: how often
TabPFN beat XGBoost, out of how many splits, and how that count treats repeated splits. It is
a frozen dataclass, a plain record.

| Field | Meaning |
| --- | --- |
| `wins` | splits in which TabPFN's macro F1 is above XGBoost's, as `split_counts` counts them |
| `n` | number of splits counted in `wins` |
| `n_repeats` | number of repeats behind the stored means (copies included) |
| `n_coinciding` | repeats that are a copy of an earlier repeat (0 if none) |
| `decided` | `False` if there are copies whose outcome the stored scores do not decide; then `wins` and `n` count every repeat |

```python run
counts = rt.curve_split_counts(res.get("curve"), "matches")
print("5 matches:", counts[5])
print("1 match  :", counts[1])
c = counts[5]
print(f"label for a figure: '{c.wins} of {c.n}" + (" distinct'" if c.n_coinciding else "'"))
```

At 5 matches one of the 10 repeats is a copy, so 9 splits are counted and TabPFN wins 4.

**Used by:** built by `curve_split_counts`; read by `visualize.curve_split_counts`, which
feeds the "repeats won" labels of the paired-difference figure.

## ENTRY curve_split_counts
line: 527
kind: function

Gives, for every training size of one learning curve, the repeats-won counts exactly as the
README's learning-curve table shows them. It exists so that the figures can print the same
counts without repeating the rules about complete repeats and repeated splits.

**Inputs** `curve_json`: the parsed `learning_curve.json` (or `None`); `curve`: `"rows"` or
`"matches"`; `variant`: label variant, `"synced"` by default.

**Returns** a dict from size to `SplitCounts`. It is empty when there is no file or when
TabPFN and XGBoost have no common complete repeat.

**How it works.** It wraps the dict in a `Results`, calls `curve_stats`, and for every size in
`st.paired` combines `split_counts` with the number of coinciding repeats.

```python run
counts = rt.curve_split_counts(res.get("curve"), "matches")
print("size  wins  n  n_repeats  n_coinciding  decided")
for size, c in counts.items():
    print(f"{size:>4}  {c.wins:>4} {c.n:>2}  {c.n_repeats:>9}  {c.n_coinciding:>12}  {c.decided}")

print("no file ->", rt.curve_split_counts(None, "matches"))
```

Compare with the README column "Repeats won by TabPFN": 9 of 10, 3 of 10, 2 of 10, 3 of 10,
4 of 9 distinct, 3 of 7 distinct.

**Used by:** `visualize.curve_split_counts`.

## ENTRY curve_coinciding_repeats
line: 546
kind: function

Lists, for one learning curve, the repeats that are exact copies of an earlier repeat, per
training size. Sizes without such repeats are left out. It is the public way for other modules
to get `CurveStats.duplicates` from the parsed `learning_curve.json`.

**Returns** a dict from size to a list of `(repeat, earlier repeat it coincides with)`.

```python run
lc = res.get("curve")
print("rows    ->", rt.curve_coinciding_repeats(lc, "rows"))
print("matches ->", rt.curve_coinciding_repeats(lc, "matches"))
print("no file ->", rt.curve_coinciding_repeats(None, "rows"))
```

On the rows curve only the "all rows" size (`None`) has copies. On the matches curve, 6
matches is the same full-data situation, and at 5 matches repeat 7 happened to draw the same
five training matches as repeat 0.

**Used by:** `visualize.coinciding_sizes`, which turns the sizes into labels for a figure note.

## ENTRY _int_list
line: 555
kind: function

Writes a list of integers as an English enumeration, by converting each to text and handing
them to `_join`.

```python run
print(rt._int_list([7, 8, 9]))
print(rt._int_list([7, 0]))
print(rt._int_list([7]))
```

**Used by:** `duplicate_note` ("repeats 7, 8 and 9 coincide with repeats 0, 1 and 2").

## ENTRY duplicate_note
line: 559
kind: function

Writes the footnote sentence that discloses repeated splits at one training size of a learning
curve: which repeats are copies of which, how many distinct splits remain, how many of those
TabPFN wins, and that the means in the table still include the copies.

**Inputs** `st`: a `CurveStats`; `size`: a size that has an entry in `st.duplicates`; `tab`:
the display name of TabPFN for the sentence.

**How it works.**

1. Take the `(repeat, earlier repeat)` pairs of the size and choose singular or plural wording.
2. State the number of distinct splits: repeats used minus copies.
3. If `st.paired_distinct` has the size: add either "TabPFN wins k of the d distinct splits"
   or, when the stored scores tie on a copy, that the outcome is not decided and all repeats
   are counted.
4. End with the reminder that mean ± std are over all repeats.

On the real results, a size with one copy and a size with three:

```python run
st = rt.curve_stats(res, "matches")
print("duplicates     :", st.duplicates)
print("paired_distinct:", st.paired_distinct)
print()
wrap(rt.duplicate_note(st, 5, "TabPFN (3,000-row context)"))
print()
wrap(rt.duplicate_note(st, 6, "TabPFN (3,000-row context)"))
```

The undecided case, built by hand:

```python run
st2 = rt.CurveStats(curve="rows", sizes=[100, None], planned=10, repeats=list(range(10)))
st2.duplicates[None] = [(7, 0)]
st2.paired_distinct[None] = (None, 9)
wrap(rt.duplicate_note(st2, None, "TabPFN"))
```

**Used by:** `block_learning_curve_table`, which joins the notes of all affected sizes into
the "*Repeated splits. ...*" line under each table.

**Watch out:** raises `KeyError` for a size without coinciding repeats.

## ENTRY size_label
line: 589
kind: function

Turns a training size of a learning curve into words. On the matches curve it is "1 match" or
"n matches". On the rows curve it is "1,000 rows", and the size `None` is "all rows", or
"all (13,946 rows)" when the mean number of rows is passed as `rows_mean`.

```python run
print(rt.size_label("matches", 1))
print(rt.size_label("matches", 6))
print(rt.size_label("rows", 100))
print(rt.size_label("rows", 3000))
print(rt.size_label("rows", None))
print(rt.size_label("rows", None, rows_mean=13946.2))
print(rt.size_label("rows", 3000, rows_mean=3000.0), " <- rows_mean is ignored unless size is None")
```

**Used by:** `duplicate_note`, `_size_group`, `_start_phrase`, `_end_phrase`,
`_distinct_clause`, `_sizes_list`, `data_efficiency_line`, `block_learning_curve_table`, and in
`visualize.py` by `coinciding_sizes` and `_paired_difference_figure`.

## ENTRY reach_size
line: 597
kind: function

Finds the smallest training size at which a model already gets close to its own best score:
the first size whose mean macro F1 is at least `share` (95% by default, `REACH_SHARE`) of the
model's highest mean over all sizes. It is a simple measure of data efficiency.

**Returns** the size. On the rows curve this can be `None`, which means "all rows". The
*string* `"none"` means the model has no statistics.

```python run
st = rt.curve_stats(res, "rows")
for model in ["xgboost", "tabpfn"]:
    means = [st.macro[(model, s)][0] for s in st.sizes]
    print(f"{model:8} means by size {means}")
    print(f"{'':8} 95% of the best = {0.95 * max(means):.4f}  -> reach_size = {rt.reach_size(st, model)}")
print("rules    ->", rt.reach_size(st, "rules"), "(flat curve: within 95% of its best from the start)")
print("catboost ->", repr(rt.reach_size(st, "catboost")))
```

XGBoost's best mean is 0.6523, 95% of it is 0.6197, and the first size at or above that is
3,000 rows (0.6233). TabPFN needs 0.6109 and also first passes it at 3,000 rows (0.6304); at
1,000 rows it has 0.6011.

A hand-made curve that only gets there with all rows:

```python run
late = rt.CurveStats(curve="rows", sizes=[100, None], planned=10)
late.macro = {("xgboost", 100): (0.50, None), ("xgboost", None): (0.70, None)}
print(repr(rt.reach_size(late, "xgboost")))
```

**Used by:** only the tests (`test_reach_size_rule`). No README block calls it at present.

**Watch out:** `None` (all rows) and `"none"` (no data) are different answers.

## ENTRY compare_sizes
line: 609
kind: function

Sorts the training sizes of one learning curve into three groups: sizes where TabPFN's mean
score is above XGBoost's, below it, or level with it. The data-efficiency bullet of the README
is worded from these groups.

**Inputs** `st`: a `CurveStats`; `metric`: `"macro"` (macro F1, the default) or anything else
for the F1 of the pass class.

**Returns** a dict with the keys `"above"`, `"below"` and `"level"`, each a list of sizes in
curve order.

**How it works.** For every size it takes the mean difference TabPFN minus XGBoost from
`st.paired` (or `st.paired_pass`) and rounds it to 3 decimals. Positive is "above", negative
is "below", and a difference that rounds to 0.000 is "level". Sizes without a paired entry
are skipped.

```python run
st = rt.curve_stats(res, "rows")
print("size       macro diff   pass diff")
for s in st.sizes:
    print(f"{rt.size_label('rows', s):>10} {st.paired[s][0]:>+11.4f} {st.paired_pass[s][0]:>+11.4f}")
print()
print("macro:", rt.compare_sizes(st))
print("pass :", rt.compare_sizes(st, "pass"))
```

In macro F1 TabPFN is above XGBoost up to 3,000 rows and below with all rows (−0.0091). In
pass F1 the difference with all rows is +0.0005, which rounds to 0.000, so that size is
"level". This is why the README says "In pass F1 TabPFN is above or level at every size".

The curve by matches gives a pattern without a clean switch:

```python run
print(rt.compare_sizes(rt.curve_stats(res, "matches")))
```

**Used by:** `_macro_sentence` and `_pass_sentence`, the two halves of `data_efficiency_line`.
