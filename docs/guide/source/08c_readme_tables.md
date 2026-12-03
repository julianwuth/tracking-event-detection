# MODULE src/tracking_events/readme_tables.py

This is the third part of the module that regenerates every number, table and result sentence of
`README.md` from `results/*.json`. It covers the headline and summary blocks, the ten block builders (one per
generated region of the README), the code that swaps the text between the
`<!-- BEGIN GENERATED: name -->` and `<!-- END GENERATED: name -->` markers, and the command line
with `--check`.

## SETUP

The examples read the six committed result files and the committed `README.md`, which holds the
real output of this code. Nothing is written to the repository: every example that writes works on
a copy of the README in a temporary directory.

The generated markdown has very long lines (one bullet or one table row per line), so `show`
prints it wrapped to 100 columns; a continuation line is indented by six spaces. `call` runs a
function that prints (the command line) and shows what it printed together with its return value.

```python run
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

## ENTRY missing_items
line: 1132
kind: function

Returns the list of things the planned experiment run has not produced yet, as the result files
themselves report it. The experiment scripts write a `missing` list (for example "TabPFN without
the cap: no fold cached") into `run_config.json` and into `lomo_metrics.json`. An empty list
means the run is complete.

**How it works.** The list in `run_config.json` wins whenever that file has a `missing` key, even
an empty one. Only when the key (or the whole file) is absent is the list of `lomo_metrics.json`
used. With neither, the result is an empty list.

```python run
print("real result files       :", rt.missing_items(res))

cfg = {"missing": ["lomo/synced/tabpfn_full: no fold cached"]}
lomo = {"missing": ["curve/rows: 3 of 10 repeats"]}
print("config lists one item   :", rt.missing_items(Results({"config": cfg, "lomo": lomo})))
print("config without the key  :", rt.missing_items(Results({"config": {}, "lomo": lomo})))
print("config says nothing left:", rt.missing_items(Results({"config": {"missing": []}, "lomo": lomo})))
print("no result files at all  :", rt.missing_items(Results({})))
```

In the fourth call the config's empty list is taken at its word, so the item in the other file is
not consulted.

**Used by:** `headline_lines` (the status line says "Still missing: N item(s)" or "Nothing listed
as missing") and `block_setup_table` (the wall-time total is labelled "Total so far" while
something is missing).

## ENTRY headline_lines
line: 1141
kind: function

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

**Returns** a list of markdown lines. `block_headline` joins them.

**How it works.**

1. Status line: what the brackets mean, and whether `missing_items` lists anything. It starts
   with a note if `run_config.json` does not exist. No time stamp of the run is shown. Then one
   empty line.
2. If `lomo_metrics.json` has no `synced` label variant, one bullet "Leave-one-match-out results:
   not yet run." is added and the function stops.
3. Pass bullet, written by `pass_headline`.
4. Shot bullet, built here. It lists the end-to-end shot F1 with interval of every finished
   learned model, best first, and the number of labelled shots. Two words depend on the
   intervals: "wide" is added when even the narrowest interval is at least 0.1 wide, and the
   sentence ends with "the intervals overlap, so the ranking is not settled" when all intervals
   share a common value (the largest lower bound is at most the smallest upper bound), otherwise
   with "do not all overlap".
5. "Other" bullet, written by `other_headline`.
6. Leave-one-match-out bullet: `paired_sentence` for TabPFN (capped) minus XGBoost, then the
   uncapped model against the capped one and against XGBoost. A comparison that is absent is
   named as "not yet run" or "not compared as a pair yet".
7. Learning-curve bullet: `curve_stats` for the curve by rows and the curve by matches, then
   `data_efficiency_line`. Without the file, or without a repeat that every model has finished,
   the bullet says "not yet run".

The first example shows the structure on the real result files: seven lines, of which the bullets
are several hundred characters long.

```python run
lines = rt.headline_lines(res)
for i, line in enumerate(lines):
    print(i, f"({len(line):3d} chars)", line[:78] + ("..." if len(line) > 78 else ""))
```

The shot bullet is the one assembled inside this function. The block below prints its inputs and
the two interval tests, then the finished line.

```python run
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

All three intervals are about 0.12 to 0.13 wide and share the range 0.60 to 0.67, so the bullet
says "the wide intervals overlap, so the ranking is not settled".

Partial results are stated as partial. Here the uncapped TabPFN is removed from a copy of the
real file, two items are reported as missing and the learning-curve file does not exist:

```python run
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

The first four printed lines are the status line, the end of the leave-one-match-out bullet and
the learning-curve bullet of the partial run. The part after the empty line is the complete
output for no result files at all.

**Used by:** `block_headline`.

**Watch out:** the docstring calls the bullets "each short". On the real results the longest one
has 777 characters.

## ENTRY _range
line: 1232
kind: function

Formats the smallest and largest of some numbers as a range with two decimals, such as
`0.03–0.05` (with an en dash). When both ends print the same, only one number is returned.

```python run
print(rt._range([0.0529, 0.0279, 0.0295]))
print(rt._range([0.051, 0.054]))
print(rt._range([0.2]))
```

**Used by:** `other_headline`, for the recall range and the F1 range of the learned models.

## ENTRY other_headline
line: 1237
kind: function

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
   baseline included (`_best_model`). If no model has finished: "no model has finished all folds
   yet".
2. Collect recall and F1 of every finished *learned* model (all models except the rules).
3. If the highest of those recalls is below `UNDETECTED_RECALL = 0.1`, the bullet says
   "essentially undetected by the learned models" and gives the recall range and F1 range
   (`_range`), followed by the rule baseline's recall and F1 when the rules have finished.
4. Otherwise the best F1 from step 1 decides: below 0.4 is "weak", from 0.4 on "moderate", and
   the model that reaches it is named.
5. Every version ends with the same sentence about the noisy event clock.

```python run
vb = edited("lomo")["variants"]["synced"]
for name in ("rules", "xgboost", "tabpfn", "tabpfn_full"):
    rec = vb["models"][name]["end_to_end"]["per_class"]["other"]
    print(f"{name:12s} recall {rec['recall']:.4f}  F1 {rec['f1']:.4f}")
print()
show(rt.other_headline(vb, 3000))
```

The learned models find 3% to 5% of the "other" events, all below the 0.1 limit, so the first
wording applies. The rules reach recall 0.21, which is reported but does not change the wording.

Now the same data with XGBoost changed by hand, first to recall 0.30 and F1 0.35, then to F1 0.45:

```python run
vb = edited("lomo")["variants"]["synced"]
other = vb["models"]["xgboost"]["end_to_end"]["per_class"]["other"]

other.update(recall=0.30, f1=0.35)
show(rt.other_headline(vb, 3000))
other.update(f1=0.45)
show(rt.other_headline(vb, 3000))
```

**Used by:** `headline_lines`.

## ENTRY block_headline
line: 1278
kind: function

Returns the `headline` region of the README as one string: the lines of `headline_lines` joined
with newlines. Every generated region has one such builder that takes the parsed result files
and returns markdown.

```python run
block = rt.block_headline(res)
print("same as the joined lines:", block == "\n".join(rt.headline_lines(res)))

readme = Path("README.md").read_text(encoding="utf-8")
region = next(r for r in rt.find_regions(readme) if r.name == "headline")
print("same as the text between the markers in README.md:",
      readme[region.start:region.end].strip() == block)
show(block, first=3)
```

**Used by:** `render_blocks`, through the registry `BLOCKS` (name `headline`).

## ENTRY _summary_takeaways
line: 1282
kind: function

Writes the one-line takeaways under the table of the `summary` region. Each line is worded by a
rule, so that it stays true when the result files change.

**Parameters**

- `res`: the parsed result files (the learning-curve file is read for the last line).
- `vb`: the `synced` variant of `lomo_metrics.json`.
- `cap`: the TabPFN context cap, for the model label.

**Returns** a list of markdown bullets. A bullet whose inputs are missing is left out.

**How it works.**

1. Passes: the word after "detected" comes from `_quality_word` applied to the best learned
   model's end-to-end pass F1. The bullet gives the range over the learned models (`_range`) and
   the F1 of the rule baseline.
2. Shots: the learned model with the highest end-to-end shot F1, with its bootstrap interval, and
   the number of labelled shots.
3. "Other": the same rule as `other_headline`. If every learned model's end-to-end recall is
   below `UNDETECTED_RECALL`, the class is "essentially undetected"; otherwise only the F1 range
   is stated.
4. TabPFN against XGBoost: "level with all training data" only if `_paired_verdict` is "none" for
   every metric of the paired record (each paired 95% interval contains 0). Otherwise the bullet
   says the two differ on some metrics and links to the paired table.
5. Data efficiency: `compare_sizes` on the curve by rows gives the sizes where TabPFN's mean
   macro F1 is above and below XGBoost's; `_size_group` words them.

```python run
vb = rt.lomo_variant(res, "synced")
for line in rt._summary_takeaways(res, vb, 3000):
    show(line)
```

The fourth bullet changes when one paired interval no longer contains 0:

```python run
lomo = edited("lomo")
rec = lomo["variants"]["synced"]["paired"]["tabpfn_minus_xgboost"]["end_to_end_pass_f1"]
rec["difference"], rec["ci95"] = 0.02, [0.01, 0.03]
show(rt._summary_takeaways(with_files(lomo=lomo), lomo["variants"]["synced"], 3000)[3])
```

**Used by:** `summary_lines`.

## ENTRY _summary_takeaways.f1s
line: 1301
kind: nested

Returns the end-to-end F1 of one class (`"pass"`, `"shot"` or `"other"`) for every learned model
that has finished all folds, leaving out values that are missing. It is defined inside
`_summary_takeaways` because it reads the list of learned models collected there.

A nested function cannot be imported, so the example reaches it through its parent: the range
in the pass bullet is the smallest and the largest of these values.

```python run
vb = rt.lomo_variant(res, "synced")
for name in ("xgboost", "tabpfn", "tabpfn_full"):
    print(f"{name:12s} end-to-end pass F1 {rt._class_f1(vb['models'][name], 'end_to_end', 'pass')[0]}")
print()
show(rt._summary_takeaways(res, vb, 3000)[0])
```

**Used by:** `_summary_takeaways` only.

## ENTRY summary_lines
line: 1367
kind: function

Builds the lines of the `summary` region, the short version at the top of the README. A reader
who stops after this region knows the setup and the main results.

**Returns** a list of markdown lines. `block_summary` joins them.

**How it works.**

1. Without a `synced` variant in `lomo_metrics.json` the result is one line, "Leave-one-match-out
   results: not yet run."
2. Five setup bullets: task, data, pipeline, models, evaluation. The counts of labelled events
   and candidates and the tolerance come from the `dataset` part of `lomo_metrics.json`, the
   number of features and the context cap from `run_config.json`.
3. One table of end-to-end F1 for pass, shot and "other", one row per model. It shows point
   estimates only; the intervals are in the `headline` and `lomo_table` regions. A model that has
   not finished every fold shows its state instead (`_state_cell`).
4. The takeaways of `_summary_takeaways`, then one fixed caveat line that links to the README
   section on what to take from the results.

```python run
lines = rt.summary_lines(res)
for i, line in enumerate(lines):
    print(f"{i:2d}", line[:90] + ("..." if len(line) > 90 else ""))
```

Partial results are stated as partial. Here the uncapped TabPFN is removed from a copy of the
real file; with no result files at all there is a single line.

```python run
lomo = edited("lomo")
del lomo["variants"]["synced"]["models"]["tabpfn_full"]
show(rt.summary_lines(with_files(lomo=lomo))[15])
print()
show("\n".join(rt.summary_lines(Results({}))))
```

**Used by:** `block_summary`.

## ENTRY block_summary
line: 1421
kind: function

Returns the `summary` region of the README as one string: the lines of `summary_lines` joined
with newlines.

```python run
block = rt.block_summary(res)
readme = Path("README.md").read_text(encoding="utf-8")
region = next(r for r in rt.find_regions(readme) if r.name == "summary")
print("same as the text between the markers in README.md:",
      readme[region.start:region.end].strip() == block)
print("first region of the README:", rt.find_regions(readme)[0].name)
```

**Used by:** `render_blocks`, through the registry `BLOCKS` (name `summary`).

## ENTRY block_lomo_table
line: 1425
kind: function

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
   (`fmt_val_ci`). A model without all 7 folds gets "not yet run" or "running: k of 7 folds" in
   all four cells instead of numbers.
4. A closing note says whether every model is complete (`_status_note`).

```python run
show(rt.block_lomo_table(res), first=10)
```

A model that is still running never shows half-finished numbers. Here TabPFN has 5 of 7 folds
and the uncapped TabPFN is absent (a copy of the real file, changed by hand):

```python run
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

**Used by:** `render_blocks`, through `BLOCKS` (name `lomo_table`).

## ENTRY block_paired_table
line: 1479
kind: function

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
   `_paired_verdict`.
3. A comparison that is absent from the file gets a single row: "not yet computed" when both
   models have all folds, "not yet run" otherwise. A comparison on fewer than 7 folds is named in
   the closing note.

```python run
lines = rt.block_paired_table(res).splitlines()
print(len(lines), "lines; the intro, the header, four of the twelve rows and the closing note:")
show("\n".join([lines[0], "", lines[2], lines[4], lines[8], lines[9], lines[12], "", lines[-1]]))
```

First row: TabPFN (capped) 0.884 against XGBoost 0.882, interval from -0.003 to +0.006, which
contains 0. Second row: the uncapped TabPFN is ahead of the capped one by 0.004 with an interval
that stays above 0. On macro F1 (third row) the same pair shows no clear difference.

With the third comparison deleted from a copy of the file and the second one reduced to 5 folds:

```python run
lomo = edited("lomo")
paired = lomo["variants"]["synced"]["paired"]
del paired["tabpfn_full_minus_xgboost"]
paired["tabpfn_full_minus_tabpfn"]["folds"] = paired["tabpfn_full_minus_tabpfn"]["folds"][:5]

text = rt.block_paired_table(with_files(lomo=lomo))
show("\n".join(text.splitlines()[-3:]))
```

**Used by:** `render_blocks`, through `BLOCKS` (name `paired_table`).

## ENTRY block_learning_curve_table
line: 1542
kind: function

Builds the learning-curve tables (region `learning_curve_table`): how the scores grow with the
amount of training data. There are two curves, one by number of training rows (100, 300, 1,000,
3,000, all) and one by number of training matches (1 to 6). Each size is measured in several
*repeats*: a repeat holds out one match and draws training subsets from the other six. Ten
repeats are planned.

**How it works**, for each curve:

1. `curve_stats` selects the repeats that every model has finished for every size and computes
   mean and standard deviation per model and size. Without such a repeat the curve gets one line
   "not yet run (0 of 10 planned repeats ...)".
2. A title line says how many of the planned repeats are used.
3. One table row per size: the mean ± std macro F1 of each model, the mean difference TabPFN
   minus XGBoost, the number of repeats TabPFN won, and the mean ± std pass F1 of each model.
   For the curve by matches the size label also gives the mean number of rows.
4. Notes below the table: which repeats were used and where the numbers come from, then a
   "Repeated splits" footnote when two repeats of one size are identical (`duplicate_note`), then
   a reminder that TabPFN sees only a 3,000-row subsample of larger training sets.

In the "repeats won" column a size with identical repeats counts each distinct split once
("3 of 7 distinct"). If the stored scores cannot decide that count, the cell reads
"k of n, incl. repeated splits".

A table row has nine cells and is about 300 characters long, so the example prints two rows of
the real table as header and cell side by side, and then the notes.

```python run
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

With 100 training rows TabPFN is 0.036 above XGBoost on average and wins 8 of 10 repeats. With
all rows it is 0.009 below. At that size repeats 7, 8 and 9 are identical to repeats 0, 1 and 2,
so only 7 distinct splits exist and TabPFN wins 3 of them.

Partial results: a copy of the file in which TabPFN has finished only repeats 0 to 2.

```python run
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

Only the three repeats common to all models are used, and the means are now computed from the
per-repeat rows because the file's own summary covers ten repeats.

**Used by:** `render_blocks`, through `BLOCKS` (name `learning_curve_table`).

## ENTRY _recall_row
line: 1630
kind: function

Looks up one recall value in a list of records from `candidate_recall.json`. Each record there
holds the share of labelled events that have a candidate nearby, for one match (or `"ALL"`
matches pooled), one group of labels and one time tolerance in seconds.

**Returns** the `recall` of the first record that matches the label name, the tolerance and the
match (default `"ALL"`), or `None` if there is none or `rows` is `None`.

```python run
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

**Used by:** `block_variants_table` (all twelve cells of the recall table) and
`heldout_offset_line`.

## ENTRY _variant_row
line: 1642
kind: function

Looks up one pooled value in the `variants.<name>.rows` list of `candidate_recall.json`. Those
records carry a `measure` field, either `candidate_recall` (the event has some candidate nearby)
or `matching_rate` (the event receives a candidate of its own in the one-to-one matching), next
to the label name. Returns the `recall` field of the first `"ALL"` record with the given measure
and label, or `None`.

```python run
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

**Used by:** `block_variants_table`, for its last bullet (the share of "other" events that
receive their own candidate, 44.2% on the real data).

## ENTRY VariantLeads
line: 1658
kind: class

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

```python run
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

**Used by:** `_variant_leads` creates it; `ranking_sentence` turns it into words.

## ENTRY VariantLeads.metrics
line: 1667
kind: method

Returns the labels of the metrics that have the given status (`'rules'`, `'level'` or
`'learned'`), in table order.

```python run
leads = rt._variant_leads(res, "rawclock")     # the real results on the rawclock labels
print("rule baseline leads on:")
show(", ".join(leads.metrics("rules")))
print("level on:", leads.metrics("level"), " a learned model leads on:", leads.metrics("learned"))
```

On the real `rawclock` results the rule baseline leads on all four metrics.

**Used by:** `ranking_sentence`, which counts the metrics per status and lists their names.

## ENTRY _variant_leads
line: 1671
kind: function

Compares the rule baseline with the learned models on one label variant and records the leader
of each of the four table metrics as a `VariantLeads`.

**How it works.**

1. Take the models of `CORE_MODELS` (rules, XGBoost, capped TabPFN) that have all folds on this
   variant. Return `None` unless the rules and at least one learned model are among them.
2. For each metric, read every model's score and round it to three decimals. Return `None` if a
   score is absent.
3. `top` is the best learned score, `tops` the learned model or models that reach it. The status
   is `'rules'` if the rule baseline is above `top`, `'level'` if equal, `'learned'` if below.

```python run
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

Metric by metric: TabPFN leads on end-to-end pass F1 (0.89). On end-to-end macro F1 the rules
equal the best learned model (0.48), so the status is `'level'`. On candidate pass F1 both
learned models share the top value. On candidate macro F1 the rules are ahead (0.66).

**Used by:** `ranking_sentence`.

**Watch out:** the uncapped TabPFN (`tabpfn_full`) is not part of this comparison, because it is
not run on the `rawclock` labels.

## ENTRY ranking_sentence
line: 1692
kind: function

Writes the sentences under the label-variants table that say which model scores highest on each
label variant, and whether the ranking changes between the two variants. This is one of the main
findings of the project: on the `synced` labels (passes and shots moved onto the kick in the
tracking) the learned models lead, on the noisier `rawclock` labels (event times corrected only
by one clock offset per half) the rule baseline leads.

**How it works.**

1. `_variant_leads` gives, for `synced` and for `rawclock`, the leader of each of the four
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

```python run
for v in ("synced", "rawclock"):
    for name in rt.CORE_MODELS:
        m = rt.lomo_variant(res, v)["models"][name]
        vals = [rt._class_f1(m, level, cls)[0] for level, cls, _ in rt.VARIANT_METRICS]
        print(f"{v:8s} {name:8s}", "  ".join(f"{x:.3f}" for x in vals))
print()
show(rt.ranking_sentence(res))
```

On `synced` the rules (first row) are below both learned models in every column. TabPFN has the
highest value in the first three columns and XGBoost in the fourth (0.655 against 0.652). On
`rawclock` the rules are highest in all four columns, so "the ranking reverses".

Three hand-made cases show the other wordings. `scores` takes the four metrics in table order.

```python run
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

In the second case the rules lead on the two end-to-end metrics, a learned model (XGBoost, 0.42)
leads on candidate pass F1, and candidate macro F1 is level at 0.37.

**Used by:** `block_variants_table`.

**Watch out:** the ranking uses point estimates only. It says nothing about whether a lead is
larger than the bootstrap uncertainty; the sentence itself starts with "Ranking by point
estimate (to 3 decimals)" for that reason.

## ENTRY ranking_sentence.who
line: 1707
kind: nested

Produces the parenthesis that names the leading learned models, such as "TabPFN (3,000-row
context) on end-to-end pass F1; XGBoost on candidate macro F1". It is defined inside
`ranking_sentence` because it needs the context cap for the model names.

It goes through the metrics of one `VariantLeads` whose status is `'learned'` and groups the
metric labels by leader. When two learned models share the top value, the leader is written as
"XGBoost and TabPFN (3,000-row context) (level)". The groups are joined by semicolons, in the
order in which each leader first appears.

A nested function cannot be imported, so the example reaches it through its parent.

```python run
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

End-to-end macro F1 and candidate pass F1 are both tied between the two learned models, so they
form one group marked "(level)".

**Used by:** `ranking_sentence` only.

## ENTRY _crossfit_row
line: 1749
kind: function

Picks one record out of the `clock_crossfit` list of `candidate_recall.json`. That list holds
one record per way of correcting the event clock (`"none"`, `"per match"`,
`"per period (chosen)"`, ...), each with the recall of passes measured on passes that were not
used to fit the correction. The caller passes a test on the `clock` name; the first record that
passes is returned as a copy, or `None`.

```python run
rows = res.get("recall")["clock_crossfit"]
print("clocks in the file:", [r["clock"] for r in rows])
print(rt._crossfit_row(rows, lambda c: "chosen" in c))
print(rt._crossfit_row(rows, lambda c: c == "none"))
print(rt._crossfit_row(rows, lambda c: c == "per week"), rt._crossfit_row(None, lambda c: True))
```

**Used by:** `heldout_offset_line`, with exactly the two tests shown.

## ENTRY _offset_spread
line: 1756
kind: function

Summarises how far the event clock is off the tracking clock. For every match,
`candidate_recall.json` stores one estimated clock offset in seconds per half
(`per_match[i].offsets_s`, keyed by half `"1"` and `"2"`).

**Returns** `(smallest offset, largest offset, largest difference between the two halves of one
match)`, or `None` when no offsets are stored.

```python run
rec = {"per_match": [
    {"match_id": "A", "offsets_s": {"1": -0.08, "2": -0.88}},
    {"match_id": "B", "offsets_s": {"1": 0.40, "2": 0.52}},
    {"match_id": "C", "offsets_s": {"1": 1.20}},
]}
print(rt._offset_spread(rec))
print(rt._offset_spread({"per_match": [{"match_id": "A"}]}))
print("real file:", rt._offset_spread(res.get("recall")))
```

In the hand-made input the offsets run from -0.88 s to 1.20 s. Match A has the largest gap
between its halves (0.80 s); match C has one half only and does not enter the gap.

**Used by:** `block_variants_table` ("Per-half clock offsets range from -0.88 s to +1.20 s; the
two halves of one match differ by up to 1.60 s").

## ENTRY block_variants_table
line: 1770
kind: function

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
2. The sentences of `ranking_sentence`.
3. A status note for the `rawclock` variant.

From `candidate_recall.json` (if it is absent, a "not yet available" line ends the block):

4. A table of six rows at tolerances 0.5 s and 1.0 s, all 7 matches pooled. *Candidate recall*
   is the share of labelled passes and shots with a candidate within the tolerance, on the raw
   event clock, after the per-half offset and after synchronisation. The *one-to-one matching
   rate* is the share that receive a candidate of their own.
5. Bullets: the held-out check of the offset (`heldout_offset_line`), the spread of the offsets
   (`_offset_spread`), how many passes and shots were synchronised, how many unsynchronised ones
   are still matched (`unsynced_matched`), the kick recall, and the matching rate of "other"
   events (`_variant_row`). A bullet whose inputs are absent is left out.

The first half on the real files:

```python run
text = rt.block_variants_table(res)
show(text, first=14)
```

The second half:

```python run
show(text, skip=15)
```

Only 65.2% of the labelled passes and shots have a candidate within 0.5 s on the raw event
clock, 67.8% after the per-half offset, and 95.1% after synchronisation.

```python run
print(rt.block_variants_table(Results({})))
```

**Used by:** `render_blocks`, through `BLOCKS` (name `variants_table`).

## ENTRY _pass_count
line: 1889
kind: function

Returns how many passes a pooled recall record covers: the `n_events` field of the record with
`match_id == "ALL"`, `label_name == "pass"` and the given tolerance, or `None`.

```python run
aligned = res.get("recall")["recall"]["aligned"]
print(rt._pass_count(aligned, 0.5), rt._pass_count(aligned, 1.0), rt._pass_count(aligned, 2.0))
```

**Used by:** `heldout_offset_line`, to check that the in-sample recall is measured on the same
6,062 passes as the held-out recall before the two are compared.

## ENTRY heldout_offset_line
line: 1898
kind: function

Writes the bullet that checks whether the per-half clock offset flatters the candidate recall.

Background: the event feed's clock is off the tracking clock by a different constant in each
half. The project estimates that offset as the shift that lines up most passes with candidates.
The recall measured afterwards could therefore be too good, because the offset was fitted to the
same passes it is scored on. The held-out check fits the offset on every other pass and scores
the rest, both ways round, so each pass is scored once with an offset it did not help to fit.

**Input** `rec`: the parsed `candidate_recall.json`. **Returns** one markdown bullet, or `None`
when the file has no `clock_crossfit` records for the chosen clock and for no offset.

**How it works.**

1. Held-out recall: the `clock_crossfit` record whose name contains "chosen" (`_crossfit_row`).
   No offset: the record named `"none"`.
2. In-sample recall: the pooled pass recall of `recall.aligned` at 0.5 s and 1.0 s
   (`_recall_row`). It is used only if it covers the same number of passes (`_pass_count`).
3. The bullet states held-out, in-sample (if usable) and no-offset recall at 0.5 s / 1.0 s.
4. Verdict, only with a usable in-sample value: the gain is the larger of "in sample minus held
   out" at the two tolerances. Up to `LITTLE_GAIN = 0.03` (3 percentage points) the text says
   fitting "adds little" and the recall is "nearly, but not strictly, detector-independent".
   Above it, the gain is printed and the recall is called "not detector-independent".

```python run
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

The larger gain is 0.018, below 0.03, so the bullet ends with "adds little".

Two changed copies show the other outcomes: an in-sample recall of 75% at 0.5 s, and an
in-sample record that covers a different number of passes.

```python run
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

In the second case no in-sample value is printed and no conclusion is drawn.

**Used by:** `block_variants_table`.

## ENTRY unsynced_matched
line: 1941
kind: function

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

```python run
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

6,233 − 5,682 = 551 passes and shots were not synchronised, and 5,851 − 5,635 = 216 of them are
matched anyway.

**Used by:** `block_variants_table` ("Of the 551 passes and shots that could not be
synchronised, 216 are still matched to a candidate by time ...").

## ENTRY block_per_class_table
line: 1971
kind: function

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

```python run
show(rt.block_per_class_table(res))
```

The row "other (3,083)" shows why that class is called undetected: the learned models reach a
recall of 0.03 to 0.05.

**Used by:** `render_blocks`, through `BLOCKS` (name `per_class_table`).

## ENTRY block_data_table
line: 2014
kind: function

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

```python run
show(rt.block_data_table(res))
```

```python run
text = rt.block_data_table(with_files(lomo=None))
show("\n".join(text.splitlines()[4:5] + text.splitlines()[11:]))
```

**Watch out:** as the second block shows, without `lomo_metrics.json` the per-match rows are
still filled from the other two files, but the "All" row shows `n/a` for candidates and classes,
and the two bullets with class counts disappear.

**Used by:** `render_blocks`, through `BLOCKS` (name `data_table`).

## ENTRY block_error_analysis
line: 2082
kind: function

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

```python run
show(rt.block_error_analysis(res))
```

The models agree on 95.2% of the rows. 289 rows are right only for XGBoost and 352 only for
TabPFN; 2,038 are wrong for both.

```python run
print(rt.block_error_analysis(with_files(errors={"available": False})))
print(rt.block_error_analysis(with_files(errors=None)))
```

**Used by:** `render_blocks`, through `BLOCKS` (name `error_analysis`).

## ENTRY block_setup_table
line: 2145
kind: function

Builds the region `setup_table`: the configuration of the run that produced the results, read
from `run_config.json`. It is the part of the README a reader needs to reproduce the numbers.

**How it works.**

1. A two-column table "Setting / Value": package versions, the TabPFN weights, constructor and
   context cap, the XGBoost grid and how a configuration is selected, the rule baseline (number
   of rules, number of thresholds and the size of the threshold grid, which is the product of
   the number of values per threshold), seeds, bootstrap, tolerances, learning-curve sizes,
   number of features and platform.
2. A table of measured wall time per stage of the experiment script (`lomo`, `curve_rows`,
   `curve_matches`, `rawclock`, `tabpfn_full`), formatted by `fmt_seconds`. A stage without a
   record shows "not yet run".
3. A total line. It starts with "Total so far" while `missing_items` lists something, else with
   "Total".

```python run
text = rt.block_setup_table(res)
show(text, first=9)
```

```python run
show(text, skip=16)
```

`curve_rows` ran twice (first with 3 repeats, later extended to 10), and its 62 minutes are the
sum of both runs.

**Used by:** `render_blocks`, through `BLOCKS` (name `setup_table`).

## ENTRY render_blocks
line: 2221
kind: function

Renders all generated regions at once. `BLOCKS` is the registry that maps a region name to its
builder function; `render_blocks` calls every builder with the parsed result files and returns
`{region name: markdown}`, with trailing whitespace removed.

| Region name | Builder |
| --- | --- |
| `summary` | `block_summary` |
| `headline` | `block_headline` |
| `lomo_table` | `block_lomo_table` |
| `paired_table` | `block_paired_table` |
| `learning_curve_table` | `block_learning_curve_table` |
| `variants_table` | `block_variants_table` |
| `per_class_table` | `block_per_class_table` |
| `data_table` | `block_data_table` |
| `error_analysis` | `block_error_analysis` |
| `setup_table` | `block_setup_table` |

Rendering reads no clock and uses no randomness, so the same files always give the same text.

```python run
blocks = rt.render_blocks(res)
for name, text in blocks.items():
    print(f"{name:21s} {len(text.splitlines()):3d} lines  {text.splitlines()[0][:58]}")
print("same text on a second call:", rt.render_blocks(res) == blocks)

print()
for name, text in rt.render_blocks(Results({})).items():
    print(f"{name:21s} {text.splitlines()[0][:75]}")
```

The second list is the output for no result files at all: every block still renders and says
what is not there yet.

**Used by:** `run`.

## ENTRY MarkerError
line: 2230
kind: class

The error raised when the region markers of a README are malformed: a `BEGIN` marker without its
`END` marker, or the same region name twice. It is a `ValueError` with no extra behaviour; having
its own class lets `run` catch exactly this problem and turn it into exit code 2.

```python run
try:
    rt.find_regions("<!-- BEGIN GENERATED: headline -->\nno end marker\n")
except rt.MarkerError as exc:
    print(type(exc).__name__, "-", exc)
print("is a ValueError:", issubclass(rt.MarkerError, ValueError))
```

**Used by:** raised by `find_regions`; caught by `run`.

## ENTRY Region
line: 2235
kind: class

One generated region found in a README text: its name and where its body sits in the string.

| Field | Meaning |
| --- | --- |
| `name` | The name in the marker, for example `lomo_table` |
| `start` | Index of the first character after the `BEGIN` marker |
| `end` | Index of the first character of the `END` marker |

So `text[start:end]` is the body between the two markers, including the newlines around it.

```python run
text = "Intro.\n<!-- BEGIN GENERATED: demo -->\nold body\n<!-- END GENERATED: demo -->\nOutro.\n"
region = rt.find_regions(text)[0]
print(region)
print("body:", repr(text[region.start:region.end]))
```

**Used by:** `find_regions` creates them; `update_text` and `outside_regions` cut the text with
them.

## ENTRY find_regions
line: 2241
kind: function

Finds all generated regions in a README text. A region starts with the HTML comment
`<!-- BEGIN GENERATED: name -->` and ends with `<!-- END GENERATED: name -->`. HTML comments are
invisible in rendered markdown, so the markers do not show on the page.

**Returns** a list of `Region` in the order of the text.

**How it works.**

1. Search for the next `BEGIN` marker (regular expression `BEGIN_RE`; a name consists of
   letters, digits and underscores).
2. A name seen before raises `MarkerError("duplicate region ...")`.
3. Find the `END` marker with the same name after it. If there is none, or if another `BEGIN`
   marker comes first (a nested or overlapping region), raise `MarkerError("region ... has no
   matching ...")`.
4. Record the region and continue after its `END` marker.

```python run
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

On the real README:

```python run
readme = Path("README.md").read_text(encoding="utf-8")
names = [r.name for r in rt.find_regions(readme)]
print(len(names), "regions, in the order of the file:")
show(", ".join(names))
print("same names as the registry BLOCKS:", sorted(names) == sorted(rt.BLOCKS))
```

**Used by:** `update_text`, `outside_regions`, and a test that checks the real README has exactly
the ten regions of `BLOCKS`.

**Watch out:** an `END` marker without a `BEGIN` marker is not an error; it stays in the text as
it is. A `BEGIN` marker whose name contains another character (a hyphen, say) is not recognised
as a marker at all.

## ENTRY UpdateReport
line: 2264
kind: class

The result of one pass of `update_text` over a README: the new text and four lists of region
names that say what happened.

| Field | Meaning |
| --- | --- |
| `text` | The README text with every known region rewritten |
| `changed` | Regions whose body is different now (they were out of date) |
| `unchanged` | Regions whose body was already up to date |
| `missing_markers` | Block names that have no region in the README, so their text could not be placed |
| `unknown_markers` | Regions in the README for which no block exists; their body is left as it was |

```python run
text = ("<!-- BEGIN GENERATED: a -->\nstale\n<!-- END GENERATED: a -->\n"
        "<!-- BEGIN GENERATED: b -->\n\nfresh b\n\n<!-- END GENERATED: b -->\n"
        "<!-- BEGIN GENERATED: old -->\nkept\n<!-- END GENERATED: old -->\n")
report = rt.update_text(text, {"a": "fresh a", "b": "fresh b", "c": "fresh c"})
print("changed        :", report.changed)
print("unchanged      :", report.unchanged)
print("missing_markers:", report.missing_markers)
print("unknown_markers:", report.unknown_markers)
```

**Used by:** `update_text` returns it; `run` reads the lists to decide what to print and which
exit code to return.

## ENTRY update_text
line: 2272
kind: function

Replaces the body of every generated region in a README text with freshly rendered markdown and
leaves every character outside the markers as it is. This is the core of `make readme`.

**Inputs**

- `text`: the whole README as one string.
- `blocks`: `{region name: markdown}`, normally from `render_blocks`.

**Returns** an `UpdateReport`. Nothing is written to disk.

**How it works.**

1. `find_regions` locates the regions (and raises `MarkerError` on malformed markers).
2. The text is copied piece by piece. Everything up to and including a `BEGIN` marker is copied
   unchanged. If the region's name is in `blocks`, its old body is replaced by an empty line, the
   block with leading and trailing newlines stripped, and another empty line. The region is
   listed as `changed` if that new body differs from the old one, else as `unchanged`.
3. A region without a block keeps its body and is listed in `unknown_markers`.
4. Block names without a region are listed in `missing_markers`.

A fake README of five lines with one region:

```python run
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

The stale line is gone, the two new bullets sit between the markers with one empty line on each
side, and the title, intro and outro are untouched. A second pass with the same blocks changes
nothing, which is what `--check` relies on.

The same on the real README and the real result files, in memory only:

```python run
real = Path("README.md").read_text(encoding="utf-8")
report = rt.update_text(real, rt.render_blocks(res))
print("changed:", report.changed)
print("unchanged:", len(report.unchanged), "regions;  text identical:", report.text == real)

lomo = edited("lomo")
lomo["variants"]["synced"]["models"]["rules"]["candidate"]["macro_f1"] = 0.123
report = rt.update_text(real, rt.render_blocks(with_files(lomo=lomo)))
print("after changing one number in a copy of lomo_metrics.json, changed:", report.changed)
```

The committed README is up to date. Changing the candidate-level macro F1 of the rule baseline
makes two regions stale, the main table and the label-variants table, which are the two places
that print this number.

**Used by:** `run`.

## ENTRY outside_regions
line: 2295
kind: function

Returns the README text with the body of every generated region removed. The markers stay, so
the result is everything a person wrote by hand.

```python run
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

**Used by:** the tests only. One test checks that an update leaves this part byte for byte the
same. Another scans this part of the real README for result-like numbers (decimals, percentages,
large counts) and fails if it finds one, which enforces that every result number lives inside a
generated region.

## ENTRY run
line: 2310
kind: function

Does the whole job for one README file: read it, render all blocks from the result files,
replace the regions and write the file back, or with `check=True` only report whether the file
is up to date.

**Inputs**: the path of the README, the directory with the result JSON files, and `check`.

**Returns** an exit code:

| Code | Meaning |
| --- | --- |
| 0 | Regions written (or, with `check`, all up to date) and the markers match the blocks |
| 1 | A block has no region in the README, a region has no block, or (with `check`) a region is out of date |
| 2 | The README does not exist, or its markers are malformed (`MarkerError`) |

**How it works.**

1. If the README does not exist: message on stderr, return 2.
2. `load_results`, `render_blocks`, then `update_text`. A `MarkerError` gives a message on
   stderr and return 2.
3. Missing or unknown markers are printed and set the code to 1.
4. With `check`: print "out of date: ..." and return 1 if any region changed; print "all N
   generated regions are up to date" if everything is fine. The file is never written.
5. Without `check`: write the file only if the text changed, print which regions were updated
   and which were unchanged, and return the code from step 3.

The example works on a copy of the real README in a temporary directory. It changes into that
directory so that the printed path is the short `README.md`.

```python run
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

First call: the committed README is up to date. Then one number in the main table of the copy is
edited by hand; `check` names the stale region and returns 1 without touching the file. The
plain call rewrites that region and the copy equals the original again.

The other exit codes, again in the temporary directory:

```python run
call(rt.run, Path("nope.md"), results_dir)

readme.write_text("<!-- BEGIN GENERATED: headline -->\nno end marker\n", encoding="utf-8")
call(rt.run, readme, results_dir)

readme.write_text("<!-- BEGIN GENERATED: headline -->\n<!-- END GENERATED: headline -->\n"
                  "<!-- BEGIN GENERATED: bogus -->\n<!-- END GENERATED: bogus -->\n", encoding="utf-8")
call(rt.run, readme, results_dir, check=True)
```

A file that does not exist and an unclosed region both return 2. The third README has only the
`headline` region, empty, and a region `bogus` that no block fills: eight blocks have no marker,
one marker is unknown and the one known region is stale, so three messages are printed and the
code is 1.

**Used by:** `main`.

**Watch out:** without `check`, a README with a missing or unknown marker is still written (the
regions that exist are updated) and the function returns 1.

## ENTRY main
line: 2342
kind: function

The command-line entry point. It parses three options and calls `run`:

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

```python run
import os
import shutil

results_dir = str(Path("results").resolve())
tmp = Path(tempfile.mkdtemp())
shutil.copy("README.md", tmp / "README.md")
os.chdir(tmp)                       # "README.md" now means the copy

call(rt.main, ["--readme", "README.md", "--results-dir", results_dir, "--check"])
call(rt.main, ["--readme", "README.md", "--results-dir", results_dir])
```

Both calls find the ten regions of the copy up to date, so the second one writes nothing.

**Used by:** the `if __name__ == "__main__"` line of the module, and so `make readme`. The tests
call it with argument lists as above.
