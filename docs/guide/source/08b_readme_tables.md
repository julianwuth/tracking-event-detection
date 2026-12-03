# MODULE src/tracking_events/readme_tables.py

This is the second of three parts on `readme_tables.py` and covers the **sentence builders for the
headline findings**: the functions that read numbers from `results/*.json` and decide what may
honestly be claimed in English (paired comparisons, the pass bullet, the learning-curve bullet).
The first part covers loading, formatting and the learning-curve statistics; the third part
covers the remaining bullets, the tables and the rewriting of `README.md`.

## SETUP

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
  higher than XGBoost's in that repeat. The statistics per size are held in a `CurveStats`
  object (built by `curve_stats`, described in the first part).

**Module constants defined in this part.**

| Constant | Content |
| --- | --- |
| `PAIRED_METRICS` | The four metrics of a paired comparison as `(JSON key, label)`, in the order the sentences list them: `end_to_end_pass_f1`, `end_to_end_macro_f1`, `candidate_pass_f1`, `candidate_macro_f1` |
| `PAIRED_MODELS` | The three pairs stored in the JSON: `tabpfn_minus_xgboost`, `tabpfn_full_minus_tabpfn`, `tabpfn_full_minus_xgboost`, each mapped to `(first model, second model)`. A stored difference is always first minus second |
| `PAIR_SHORT` | Short names of the two sides of each pair, used by the paired table |

The examples use the committed result files (read only) and four small builders for hand-made
inputs.

```python run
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

## ENTRY _paired_verdict
line: 626
kind: function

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

```python run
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

The bounds are inclusive: an interval that starts exactly at 0 still counts as containing 0.

The same rule on the twelve real records of the committed run (three pairs, four metrics):

```python run
for key, (first, second) in rt.PAIRED_MODELS.items():
    print(f"{first} minus {second}")
    for metric, label in rt.PAIRED_METRICS:
        r = vb["paired"][key][metric]
        verdict = rt._paired_verdict(r)
        print(f"   {label:25} {r['difference']:+.4f} {str(r['ci95']):20} -> {verdict!r}")
```

TabPFN with the cap and XGBoost cannot be told apart on any metric. TabPFN without the cap is
ahead of both on the two pass metrics, by about 0.004 to 0.006, and not on macro F1.

**Used by:** `paired_sentence`, `_paired_from` and `block_paired_table` (the "Reading" column of
the paired table).

**Watch out:** once the interval excludes 0, only the sign of `difference` decides between `"a"`
and `"b"`; the interval is not consulted again. A record whose difference is exactly 0 with an
interval that excludes 0 (which a consistent bootstrap does not produce) gives `"b"`.

## ENTRY _oriented_ci
line: 662
kind: function

Rewrites the interval of "A minus B" as the interval of "B minus A". The JSON always stores a
pair in one fixed direction, for example full-context TabPFN minus XGBoost. When a sentence names
XGBoost as the model ahead, the reader expects a positive lead with a positive interval, so the
interval is mirrored: both ends change sign and swap places.

With `flip=False`, or when `ci` is not a pair of two finite numbers, the input is returned
unchanged.

```python run
stored = [-0.016, -0.004]   # A minus B: B is ahead by 0.004 to 0.016
print("as stored          :", rt._oriented_ci(stored, flip=False))
print("read as B minus A  :", rt._oriented_ci(stored, flip=True))
print("an interval over 0 :", rt._oriented_ci([-0.003, 0.006], flip=True))
print("malformed, flip    :", rt._oriented_ci("n/a", flip=True), rt._oriented_ci([0.1], flip=True))
```

`[-0.016, -0.004]` becomes `[0.004, 0.016]`: the same statement seen from the other model.

**Used by:** `paired_sentence` (for metrics where the second model is ahead) and `_pair_clause`.

## ENTRY _metric_group
line: 670
kind: function

Words the list of metrics that follows "no clear difference on ...". The four metrics of a paired
comparison are two versions of pass F1 and two versions of macro F1 (end to end and candidate
level). When the list is exactly the two versions of one metric, the phrase is shortened to
"either macro F1" or "either pass F1". Any other list is written out with commas and "and".

```python run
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

The order of the labels does not matter for the "either" form (second case). One macro metric
alone, or one macro and one pass metric, is listed by name.

**Used by:** `paired_sentence`.

## ENTRY paired_sentence
line: 679
kind: function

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

1. Each metric gets a verdict from `_paired_verdict`: `"none"` (interval contains 0), `"a"`,
   `"b"`, or `None` when the record is missing. Missing metrics are dropped.
2. No metric left: the sentence is "A vs B: no paired comparison available yet."
3. Every remaining verdict is `"none"`: one sentence "A and B show no clear difference", which
   quotes the difference and interval of the first and the last metric present as evidence
   (written by the nested `dci`, in the stored direction A minus B).
4. Otherwise the metrics are grouped by verdict, in this order: those where A is ahead, those
   where B is ahead, those with no clear difference (worded by `_metric_group`). For a metric
   with a model ahead, the size of the lead is printed as a positive number and the interval is
   turned to the side of the model named (`_oriented_ci`), so a lead never appears with a
   negative interval.
5. The groups are joined with "; ". Without `brief`, the lead-in "A minus B, paired on the N
   held-out matches both have:" is put in front. If the block has no `folds` list it says "on the
   shared folds".

**Example on the committed results.** These are the calls `headline_lines` makes for the bullet
"Trained on the six other matches". The four verdicts are printed first, in the order end-to-end
pass, end-to-end macro, candidate pass, candidate macro.

```python run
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

For the first pair all four intervals contain 0, so step 3 applies and two of the four records
are quoted. For the second pair the two pass metrics have a model ahead and the two macro metrics
do not, so step 4 produces one "ahead" group and "no clear difference on either macro F1".

**Hand-made inputs for each wording.** `none` is a record whose interval contains 0, `a_up` one
where A is ahead, `b_up` one where B is ahead (negative difference, interval below 0).

```python run
none = rec(0.002, -0.003, 0.006)
a_up = rec(0.010, 0.004, 0.016)
b_up = rec(-0.010, -0.016, -0.004)

show("all contain 0", rt.paired_sentence(block(none, none, none, none), "A", "B", "a", "b"))
show("A ahead on all", rt.paired_sentence(block(a_up, a_up, a_up, a_up), "A", "B", "a", "b"))
show("mixed", rt.paired_sentence(block(a_up, none, b_up, none), "A", "B", "a", "b"))
```

In the mixed case B is ahead on candidate-level pass F1. The stored record is
`-0.010 [-0.016, -0.004]`; the sentence prints it from B's side as `0.010 [+0.004, +0.016]`.

**Options and missing data.**

```python run
blk = block(b_up, none, b_up, none)
show("default", rt.paired_sentence(blk, "A", "B", "a", "b"))
show("show_folds=False", rt.paired_sentence(blk, "A", "B", "a", "b", show_folds=False))
show("brief=True", rt.paired_sentence(blk, "A", "B", "a", "b", brief=True))
blk3 = block(b_up, none, b_up, none, n_folds=3)
show("3 shared matches", rt.paired_sentence(blk3, "A", "B", "a", "b"))
show("one metric only", rt.paired_sentence({"end_to_end_pass_f1": none}, "A", "B", "a", "b"))
show("no record at all", rt.paired_sentence({}, "A", "B", "a", "b"))
```

**Used by:** `headline_lines`, three times: capped TabPFN against XGBoost, then (with
`brief=True`) uncapped against capped TabPFN and uncapped TabPFN against XGBoost.

**Watch out:** `brief` only changes the "ahead" wording of step 4. When every interval contains 0
(step 3), or no record exists (step 2), the full sentence with both labels is returned even with
`brief=True`. In step 3 only the first and the last metric are quoted, the other two are covered
by the words "for every metric".

## ENTRY paired_sentence.dci
line: 702
kind: nested

A two-line helper inside `paired_sentence` that formats the **d**ifference and its **c**onfidence
**i**nterval of one metric, both with a sign and three decimals, for example
`+0.002 [-0.003, +0.006]`. It reads the record of metric key `k` from the paired block of the
enclosing call and returns a string. It does not turn the numbers round: they stay in the stored direction, first
model minus second model. It is only used in the "no clear difference for every metric"
sentence, where no model is named as ahead.

It cannot be imported, so the example copies its body, with the block passed as an argument.

```python run
def dci(block, k):   # copy of the nested function
    r = block[k]
    return f"{rt.fmt_signed(r['difference'])} {rt.fmt_ci(r['ci95'], 3, signed=True)}"

pair = vb["paired"]["tabpfn_minus_xgboost"]      # real: capped TabPFN minus XGBoost
for k, label in rt.PAIRED_METRICS:
    print(f"{label:25} stored {pair[k]['difference']:+.4f} {str(pair[k]['ci95']):20} -> {dci(pair, k)}")

print("a value that rounds to zero:", dci({"m": rec(0.0002, -0.0100, 0.0004)}, "m"))
```

The first and the last line of the loop are the two quotes in the real README sentence
("end-to-end pass F1 +0.002 [-0.003, +0.006]; candidate-level macro F1 -0.003 [-0.025, +0.022]").
A value that rounds to 0.000 is printed without a sign.

**Used by:** `paired_sentence` only.

## ENTRY _quality_word
line: 734
kind: function

Picks the adverb for the opening of the pass bullet, "Passes are detected ...", from the best
end-to-end pass F1 of any model. F1 runs from 0 (nothing right) to 1 (everything right). The
thresholds are fixed in the code: 0.8 and above is "well", 0.6 and above is "moderately well",
anything lower is "poorly".

```python run
for f1 in [0.888, 0.80, 0.799, 0.60, 0.59, 0.0]:
    print(f"best pass F1 {f1:.3f} -> Passes are detected {rt._quality_word(f1)}.")
```

The committed run has a best pass F1 of 0.888, so the README says "well".

**Used by:** `pass_headline`.

## ENTRY _best_model
line: 742
kind: function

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

```python run
for cls in ("pass", "shot", "other"):
    scores = {n: vb["models"][n]["end_to_end"]["per_class"][cls]["f1"] for n in rt.LOMO_MODELS}
    name, _block = rt._best_model(vb, "end_to_end", cls)
    print(f"{cls:5} {scores} -> {name}")
```

On the real results the uncapped TabPFN is best on passes and shots, and the rule baseline is
best on "other" events.

```python run
toy = toy_vb({"xgboost": (0.88, [0.87, 0.89]), "tabpfn": (0.88, [0.86, 0.90]),
              "tabpfn_full": (0.91, [0.90, 0.92])})
print("all three complete        ->", rt._best_model(toy, "end_to_end", "pass")[0])

toy["models"]["tabpfn_full"]["folds_missing"] = ["J03WR9"]   # one fold still to run
print("tabpfn_full has a gap     ->", rt._best_model(toy, "end_to_end", "pass")[0])
print("no model in the file      ->", rt._best_model(toy_vb({}), "end_to_end", "pass"))
```

With `tabpfn_full` incomplete, `xgboost` and `tabpfn` tie at 0.88 and `xgboost` is returned
because it comes first in `LOMO_MODELS`.

**Used by:** `pass_headline` (only to check that at least one model is complete) and
`other_headline` (the best model on "other" events).

## ENTRY _ci_pair
line: 755
kind: function

Checks that a value is a usable interval and returns it as a tuple `(low, high)` of floats.
Anything else gives `None`: a missing value, a list of the wrong length, or an end that is not a
finite number. The callers can then test one thing (`is None`) before doing arithmetic on the
two ends.

```python run
for ci in ([0.8762, 0.8981], (1, 2), [0.5], [0.1, None], [0.1, float("nan")], None, "ab"):
    print(f"{str(ci):20} -> {rt._ci_pair(ci)}")
```

Integers are converted to floats. The string `"ab"` has length 2 but its items are not numbers,
so it is rejected as well.

**Used by:** `_oriented_ci`, `intervals_overlap`, and `headline_lines` (width and overlap of the
shot intervals).

## ENTRY intervals_overlap
line: 762
kind: function

Tells whether two 95% intervals share at least one value. It is used on *marginal* intervals,
that is the interval around each model's own score. Overlapping marginal intervals are only a
rough hint that two models are close; the pass bullet uses the answer to decide whether a model
is listed together with the best one or named as "below".

**Returns** `True` or `False`, or `None` when either interval is missing or malformed. The
intervals are treated as closed: two intervals that only touch at one end do overlap.

```python run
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

In the committed run the three learned models overlap each other and the rule baseline lies
clearly below.

**Used by:** `pass_headline`.

**Watch out:** the `None` answer is falsy. `pass_headline` uses the result in an `if`, so a model
without a stored interval is treated like a model whose interval does not overlap.

## ENTRY _paired_from
line: 770
kind: function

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

```python run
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

Asked from XGBoost's side, the same record comes back as "behind" with the difference and the
interval negated and the two ends swapped. The rule baseline is in no stored pair, so the last
call returns `None`.

**Used by:** `_pair_clause`.

## ENTRY _pass_f1
line: 793
kind: function

Returns one model's end-to-end F1 for the class "pass" as a plain float. It is a shortcut for the
lookup `m["end_to_end"]["per_class"]["pass"]["f1"]` in a model block of `lomo_metrics.json`, used
wherever the pass bullet sorts or compares models.

```python run
for name in rt.LOMO_MODELS:
    print(f"{name:12} {rt._pass_f1(vb['models'][name])}")
print("a block without the score:", rt._pass_f1({"end_to_end": {}}))
```

**Used by:** `pass_headline` (sorting the learned models, the gap to the second-best model, the
tie check).

**Watch out:** a missing score is returned as `0.0`, the same value as a score of exactly 0.

## ENTRY _pair_clause
line: 797
kind: function

Writes the short clause that says how the best model compares with one other model on end-to-end
pass F1, for the second sentence of the pass bullet. The words "no clear difference" and "lead"
are only ever produced from a paired record (the bootstrap interval of the difference between the
two models). When the JSON has no paired record for the two models, the clause says so.

**Inputs.** `vb`: LOMO block. `best`, `other`: model names. `overlap`: whether the two models'
marginal intervals overlap (decided by the caller). `cap`: the TabPFN context cap, needed for the
model label.

**Returns** one of five things, decided by `_paired_from(vb, best, other)`:

| Paired record | Clause |
| --- | --- |
| interval contains 0 | "no clear difference from X (paired difference d [low, high])" |
| `best` is ahead | "paired lead over X +d [low, high]" |
| `other` is ahead | "X ahead when paired, by +d [low, high]", turned to X's side |
| none, `overlap=True` | "not compared as a pair with X (marginal intervals overlap)" |
| none, `overlap=False` | `None`: the bullet's first sentence already says X is below |

Every printed interval belongs to the model named as ahead, so a lead is always positive.

```python run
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

The "other ahead" case can only arise when the point estimates and the paired record disagree:
the caller chose `best` by its score over all events, yet the paired comparison finds the other
model ahead.

The same stored record read from the other model's side gives a positive lead:

```python run
toy = toy_vb({}, {"tabpfn_minus_xgboost": rec(-0.010, -0.016, -0.004)})
print(rt._pair_clause(toy, "xgboost", "tabpfn", True, 3000))
```

**Used by:** `pass_headline`, once per learned model other than the best one.

**Watch out:** `overlap` only matters when there is no paired record. A model named as "below"
still gets a paired clause when the JSON has the pair.

## ENTRY pass_headline
line: 823
kind: function

Writes the first findings bullet of the README, the one about passes: how well passes are
detected, which model has the highest end-to-end pass F1, how far it is ahead of the next model,
and what the paired comparisons say. All inputs come from one LOMO block of `lomo_metrics.json`;
`cap` is the TabPFN context cap used in the model label.

**How it works.**

1. If no model has finished all folds, return "- Passes: no model has finished all folds yet."
2. Collect the complete learned models (`xgboost`, `tabpfn`, `tabpfn_full`) and sort them by
   end-to-end pass F1, highest first. Note whether the rule baseline is complete.
3. The opening words come from the highest F1 of any model: "Passes are detected well" (0.8 or
   more), "moderately well" (0.6 or more) or "poorly" (`_quality_word`). The lead-in then names
   the label variant and the matching tolerance in seconds.
4. **Rule baseline on top.** If the rules' F1 exceeds the best learned model's by a difference
   that does not round to 0.000, the bullet says "the rule baseline scores highest" and still
   lists every learned model with its score. It ends here.
5. Otherwise the best learned model leads. With no other learned model, the bullet is "X reaches
   end-to-end F1 ..." and ends here.
6. Each other learned model is put in one of two groups by its *marginal* interval
   (`intervals_overlap`): it overlaps the best model's interval, or it does not ("below").
   - Nobody below: "all learned models reach end-to-end F1 lo–hi (each model with score and
     interval)". `lo` and `hi` are the lowest and highest score, to two decimals.
   - Somebody below: "X reaches ..., Y overlaps with it, and Z is below (the marginal intervals
     do not overlap)".
   The rules' score is appended as "; the rules reach ...".
7. A second sentence follows if `_pair_clause` returns a clause for at least one other model. It
   starts with the gap between the best and the **second-best** model by point estimate: "X is
   highest, 0.004 above the next model, Y". If any other model is within 0.0005 of the best
   (difference rounds to 0.000), it says instead "X and Y are level on the point estimate". Then
   come the pair clauses, one per other model, separated by "; ".

**Example on the committed results**, with the intermediate values of steps 2, 6 and 7.

```python run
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

`tabpfn_full` is best with 0.8879. Both other learned models overlap its interval, so step 6
writes "all learned models reach end-to-end F1 0.88–0.89". The second-best model is the capped
TabPFN at 0.8839, which gives the gap 0.004. Both paired intervals exclude 0, so both clauses are
"paired lead over ...".

**Hand-made inputs for the other wordings.** The lead-in is the same in every bullet, so the
helper `core` cuts it out and keeps the opening words and the part that changes.

```python run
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

In the first case XGBoost's interval `[0.68, 0.72]` lies below the best model's `[0.88, 0.90]`,
so it is named as below, and it gets no clause because the toy input has no paired record for it.
In the tie case the two TabPFN variants differ by 0.0003, which rounds to 0.000, so the bullet
says "level" and never "highest by 0.000".

```python run
toy = toy_vb({"rules": (0.50, [0.47, 0.53]), "xgboost": (0.55, [0.50, 0.60])})
show("one learned model", core(rt.pass_headline(toy, 3000)))

toy = toy_vb({"xgboost": (0.70, [0.66, 0.74]), "tabpfn": (0.72, [0.68, 0.76])})
show("no paired record", core(rt.pass_headline(toy, 3000)))

toy = toy_vb({"xgboost": (0.70, [0.68, 0.72]), "tabpfn": (0.88, [0.86, 0.90])})
show("below, no record", core(rt.pass_headline(toy, 3000)))

print("nothing complete:", rt.pass_headline(toy_vb({}), 3000))
```

Without a paired record the bullet does not claim "no clear difference"; it says the two were
"not compared as a pair". In the third case no pair clause exists, so the second sentence,
including the gap, is left out.

**Used by:** `headline_lines`, which puts this bullet first in the `headline` block of the README.

**Watch out:**

- A learned model with a missing marginal interval is put in the "below" group and described with
  "the marginal intervals do not overlap", although nothing was compared.
- The gap to the second-best model is only stated when at least one pair clause exists (last
  example but one).
- The rule baseline is never part of a pair clause. When it is on top, no paired comparison is
  mentioned at all.

## ENTRY pass_headline.score
line: 857
kind: nested

A helper inside `pass_headline` that formats one model for the lists in the bullet: the model's
display name, its end-to-end pass F1 to two decimals, and the marginal 95% interval in square
brackets. If the interval is missing, only the name and the score are printed. It uses the
`cap` argument of the enclosing call for the name of the capped TabPFN.

It cannot be imported, so the example copies its one line, with `cap` passed in.

```python run
def score(n, mm, cap):   # copy of the nested function
    return f"{rt.model_label(n, cap)} {rt.fmt_val_ci(*rt._class_f1(mm, 'end_to_end', 'pass'))}"

for n in ("tabpfn_full", "tabpfn", "xgboost"):
    stored = rt._class_f1(vb["models"][n], "end_to_end", "pass")
    print(f"{n:12} stored {stored} -> {score(n, vb['models'][n], cap)}")

no_ci = {"end_to_end": {"per_class": {"pass": {"f1": 0.87}}}}
print("without an interval ->", score("xgboost", no_ci, cap))
```

These three strings are the list in brackets in the real bullet: "(TabPFN (full context) 0.89
[0.88, 0.90], TabPFN (3,000-row context) 0.88 [0.87, 0.89], XGBoost 0.88 [0.87, 0.89])".

**Used by:** `pass_headline` only (the "all learned models reach ..." list, the "overlaps with
it" and "is below" lists, and the list of learned models when the rule baseline is on top).

## ENTRY _size_group
line: 921
kind: function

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

```python run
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

**Used by:** nothing in the package at present. Only `test_size_group_wording` calls it. The
learning-curve bullet builds the same kind of phrase with `_start_phrase`, `_end_phrase` and
`_sizes_list`.

## ENTRY _cap_matches
line: 936
kind: function

Finds the first size of the by-matches learning curve at which TabPFN no longer sees all training
data. TabPFN is fitted on at most `cap` rows (3,000 in the committed run). One training match
has about 2,300 candidate rows, so from some number of matches on TabPFN works on a subsample
while XGBoost still sees every row. The README states that size next to every comparison.

**Inputs.** `st`: the `CurveStats` of the by-matches curve (or `None`). Its `rows_mean` maps each
size to the mean number of training rows over the repeats. `cap`: the context cap in rows.

**Returns** the smallest size whose mean row count is strictly greater than `cap`, or `None` when
there is no such size or `st` is `None`.

```python run
for s in real_matches.sizes:
    rows = real_matches.rows_mean[s]
    print(f"{rt.size_label('matches', s):9} {rows:>9,.1f} rows on average"
          f"{'   > 3,000' if rows > 3000 else ''}")
print("first size above a cap of 3,000 :", rt._cap_matches(real_matches, 3000))
print("first size above a cap of 10,000:", rt._cap_matches(real_matches, 10000))
print("cap of 20,000                   :", rt._cap_matches(real_matches, 20000))
print("no by-matches curve             :", rt._cap_matches(None, 3000))
```

One match gives 2,372 rows on average, which fits under the cap. Two matches give 4,666, so the
README says "From 2 matches on (more than 3,000 training rows) TabPFN sees only a 3,000-row
subsample".

**Used by:** `data_efficiency_line` (last sentence of the learning-curve bullet) and
`block_learning_curve_table` (the note under the by-matches table).

## ENTRY curve_pattern
line: 946
kind: function

Classifies the shape of one learning curve: going through the training sizes from smallest to
largest, it records where TabPFN's mean F1 is above XGBoost's and where it is below. The result
decides how the learning-curve bullet is worded. Only a simple shape may be told as a simple story ("with little
data TabPFN is ahead, with more data XGBoost is").

**Inputs.** `st` is a `CurveStats`. `st.paired[size]` holds, as its first item, the mean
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

```python run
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

The difference 0.0002 rounds to 0.000, so that size is level and the curve is "mixed", even
though it otherwise looks like one switch.

**The committed results.**

```python run
for st in (real_rows, real_matches):
    print(f"by {st.curve}: mean macro F1 difference, TabPFN minus XGBoost")
    for s in st.sizes:
        print(f"   {rt.size_label(st.curve, s):10} {st.paired[s][0]:+.4f}")
    print("   macro F1 pattern:", rt.curve_pattern(st))
    print("   pass F1 pattern :", rt.curve_pattern(st, "pass"))
```

By rows the curve switches once, at the full data size. By matches TabPFN is above with 1 match,
below from 2 to 4, above again at 5 by 0.0014 and below at 6, so the curve is "mixed". This is
why the README lists the sizes one by one. For pass F1 both curves are "mixed" because one size
is level in each.

**Used by:** `_macro_sentence` and `_pass_sentence`.

## ENTRY _start_phrase
line: 974
kind: function

Names the small-data side of a learning curve that switches once. It receives the training sizes
before the switch (smallest first) and returns "up to X", with X the largest of them. For a
single size it returns the plain size label, because "up to 1 match" would be odd. The caller
puts "With" in front: "With up to 1,000 rows, TabPFN has the higher mean macro F1".

```python run
print(repr(rt._start_phrase("rows", [100, 300, 1000])))
print(repr(rt._start_phrase("rows", [100])))
print(repr(rt._start_phrase("matches", [1, 2, 3])))
print(repr(rt._start_phrase("matches", [1])))
```

**Used by:** `_macro_sentence` and `_pass_sentence`, for the first group returned by
`curve_pattern`.

## ENTRY _end_phrase
line: 978
kind: function

Names the large-data side of a learning curve that switches once. It receives the training sizes
after the switch and returns "from X on", with X the smallest of them. For a single size it
returns "with X". The size `None` of the by-rows curve is written "all rows".

```python run
print(repr(rt._end_phrase("rows", [3000, None])))
print(repr(rt._end_phrase("rows", [None])))
print(repr(rt._end_phrase("matches", [4, 5, 6])))
print(repr(rt._end_phrase("matches", [6])))
```

**Used by:** `_macro_sentence` and `_pass_sentence`, for the second group returned by
`curve_pattern`.

## ENTRY _merge_phrases
line: 984
kind: function

Joins the size phrases of several learning curves into one phrase without repeating the shared
words. The bullet talks about the by-rows and the by-matches curve at once, so "up to 300 rows"
and "up to 3 matches" become "up to 300 rows or 3 matches".

**How it works.** Three frames are tried in turn: "up to ...", "from ... on" and "with ...". If
there are at least two phrases and all of them fit the same frame, the frame is written once
around the inner parts joined with " or ". If they do not share a frame, the whole phrases are
joined with " or ". A single phrase is returned as it is.

```python run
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

In the fourth and fifth case the phrases have different frames, so nothing is factored out.

**Used by:** `_macro_sentence` and `_pass_sentence`, on the outputs of `_start_phrase` and
`_end_phrase`.

## ENTRY _wins
line: 994
kind: function

Adds up, over a group of training sizes, how many learning-curve repeats TabPFN won against
XGBoost, and returns the count as text: "29 of 40". A repeat is one training run with its own
random draw of data; TabPFN wins it when its macro F1 is higher than XGBoost's.

The per-size numbers come from `split_counts` (first part of this module). That function counts
a repeat that is an exact copy of an earlier one only once, wherever the stored scores allow it. Such copies arise at the full-data
size: with all rows of six matches there are only 7 different ways to choose the held-out match,
so 10 repeats cannot all be different.

```python run
for s in real_rows.sizes:
    stored = real_rows.paired[s][1:3]
    print(f"{rt.size_label('rows', s):10} stored (wins, repeats) {stored}  "
          f"counted {rt.split_counts(real_rows, s)}")
print("100 to 3,000 rows:", rt._wins(real_rows, [100, 300, 1000, 3000]))
print("all rows         :", rt._wins(real_rows, [None]))
```

8 + 8 + 6 + 7 = 29 wins of 4 x 10 = 40 repeats. At all rows the file has 10 repeats, of which 3
copy earlier ones; on the 7 distinct ones TabPFN wins 3. Both counts appear in the README
bullet.

**Used by:** `_macro_sentence`.

## ENTRY _distinct_clause
line: 1000
kind: function

Writes the sentence of the learning-curve bullet that tells the reader where repeats coincide and
how the "repeats won" counts deal with it. Two repeats *coincide* when their stored records are
identical for every model (same held-out match, same training size, same scores). Counting such
a pair twice would overstate the evidence.

**Input.** A list of `CurveStats`. For each size with coinciding repeats, `paired_distinct[size]`
is `(wins on the distinct splits, number of distinct splits)`. The first item is `None` when the
stored (rounded) scores tie on a repeated split, so that the wins on the distinct splits cannot
be derived.

**Returns** an empty string when no size has coinciding repeats. Otherwise a sentence that
starts with a space (the examples strip it) and has up to two parts: the sizes where each distinct split is counted once, and
the sizes where the outcome is undecided and every repeat is counted.

```python run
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

**Used by:** `data_efficiency_line`, which inserts the clause right after the macro F1 sentence.

## ENTRY _sizes_list
line: 1018
kind: function

Lists training sizes by name for the learning-curve bullet: "100 rows, 300 rows and 1,000 rows".
When the list is the complete list of the curve (and has more than one size) it returns "every
size" instead.

```python run
rows = [100, 300, 1000, 3000, None]
print(repr(rt._sizes_list("rows", [100, 300, 1000], rows)))
print(repr(rt._sizes_list("rows", [None], rows)))
print(repr(rt._sizes_list("rows", rows, rows)))
print(repr(rt._sizes_list("matches", [1, 5], [1, 2, 3, 4, 5, 6])))
```

**Used by:** `_macro_sentence` and `_pass_sentence`, in the wording that lists the sizes on each
side.

## ENTRY _macro_sentence
line: 1024
kind: function

Writes the sentence of the learning-curve bullet that compares TabPFN with XGBoost on
candidate-level macro F1 across the training sizes. It tells a simple story only when the numbers
have a simple shape, and it always states how many repeats TabPFN won, so that a small mean
difference is not read as a consistent advantage.

**Inputs.** `usable`: the `CurveStats` of the curves that have results for both models (normally
by rows and by matches). `tab`: the display name of the capped TabPFN.

**How it works.**

1. `curve_pattern` gives the shape of each curve.
2. If **all curves have the same shape** and it is a simple one:
   - `above`: "At every training size TabPFN has the higher mean macro F1 (W repeats won)."
   - `below`: "At every training size XGBoost has the higher mean macro F1 (TabPFN wins W)."
   - `tabpfn_first`: "With up to X, TabPFN has the higher mean macro F1 (W1 repeats won); from Y
     on, XGBoost does (TabPFN wins W2)."
   - `xgboost_first`: the same with the two models exchanged.
   X and Y come from `_start_phrase` and `_end_phrase`, merged over the curves by
   `_merge_phrases`. The win counts come from `_wins`, one per curve, joined with "and".
3. Otherwise (a `mixed` curve, or curves with different shapes) each curve is described on its
   own: "by rows, TabPFN has the higher mean macro F1 at ... (W repeats won), XGBoost at ...
   (TabPFN wins W) and the two are level at ... (TabPFN wins W)". The sizes are grouped by
   `compare_sizes`: sign of the mean difference rounded to 3 decimals.

```python run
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

The toy statistics have 3 repeats per size, and TabPFN wins all 3 where the difference is
positive. "9 of 9 and 9 of 9" therefore means 3 sizes x 3 repeats on each curve.

When the shapes differ, or one is not simple, the sizes are listed. The third call uses the
committed results:

```python run
both = [toy_stats("rows", [up, up, 0.0002, down, down]),
        toy_stats("matches", [up, down, down, down, down, down])]
show("a level size", rt._macro_sentence(both, tab))

show("one curve, two switches", rt._macro_sentence([toy_stats("rows", [up, down, up, down, down])], tab))

print("real shapes:", rt.curve_pattern(real_rows)[0], "and", rt.curve_pattern(real_matches)[0])
real = rt._macro_sentence([real_rows, real_matches], tab)
show("real", real)
print("this sentence is in README.md:", real in README)
```

On the real data the by-rows curve switches once but the by-matches curve does not (TabPFN is
above at 1 and at 5 matches), so the shapes differ and both curves are listed size by size.

**Used by:** `data_efficiency_line`.

## ENTRY _pass_sentence
line: 1067
kind: function

Writes the sentence of the learning-curve bullet about **pass F1**: at which training sizes
TabPFN's mean pass F1 is above, below or level with XGBoost's. It follows the same idea as
`_macro_sentence` but is shorter and gives no repeat counts.

**How it works.** Each size of each curve is classed as above, below or level by the sign of the
mean difference (TabPFN minus XGBoost) rounded to 3 decimals. Then, over all curves together:

1. neither above nor below anywhere: "In pass F1 the two are level at every size."
2. never below: "In pass F1 TabPFN is above at every size.", with "above or level" if some size
   is level.
3. never above: the same with "below".
4. both occur, and every curve shows the same single switch (`curve_pattern` gives
   `tabpfn_first` for all, or `xgboost_first` for all): "In pass F1 TabPFN is above with up to X
   and below from Y on." (or below first, then above).
5. anything else: the sizes are listed per curve.

**The committed results.** The mean pass F1 differences per size, then the sentence:

```python run
for st in (real_rows, real_matches):
    diffs = ", ".join(f"{rt.size_label(st.curve, s)} {st.paired_pass[s][0]:+.5f}" for s in st.sizes)
    show(f"by {st.curve}", diffs)
    print("   classes:", rt.compare_sizes(st, "pass"))
show("sentence", rt._pass_sentence([real_rows, real_matches]))
```

TabPFN is above at every size except the full data size, where the difference of +0.00049
rounds to 0.000 and counts as level. ("All rows" and "6 matches" are the same training set, all
six other matches, so the two curves share this value.) Rule 2 applies with "above or level".

**Hand-made inputs for the other wordings.**

```python run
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

**Used by:** `data_efficiency_line`.

## ENTRY data_efficiency_line
line: 1092
kind: function

Writes the last findings bullet of the README, "Data efficiency (learning curves ...)". It
answers whether TabPFN needs less training data than XGBoost, using the learning curves: both
models trained on growing amounts of data, 10 repeats per size. The bullet is assembled from
four parts, each written by its own function.

**Inputs.** `stats`: one `CurveStats` per curve, normally by rows and by matches (from
`curve_stats`). `cap`: the TabPFN context cap in rows.

**How it works.**

1. Keep the *usable* curves: those with at least one complete repeat and results for both
   `tabpfn` and `xgboost`. If none is usable, return "- **Data efficiency (learning curves):**
   not yet available for both TabPFN and XGBoost."
2. Title: "(learning curves, candidate level, N of P planned repeats)". If the curves have
   different numbers of complete repeats, each curve is named with its own count.
3. `_macro_sentence`: macro F1, TabPFN against XGBoost, with repeats won.
4. `_distinct_clause`: where repeats coincide and how they are counted (often empty).
5. `_pass_sentence`: the same comparison for pass F1.
6. Context cap: `_cap_matches` gives the first number of training matches with more rows than
   the cap, and the bullet ends "From K matches on (more than 3,000 training rows) TabPFN sees
   only a 3,000-row subsample, while XGBoost sees every row." If there is no such size, or no
   by-matches curve, it says "Beyond 3,000 training rows ..." instead. This sentence is always
   present, because a comparison at large sizes is a comparison with a subsampled TabPFN.

**The committed results**, part by part and then as a whole:

```python run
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

The bullet claims no general advantage for either model: TabPFN has the higher mean macro F1 with
few rows, XGBoost with all rows, and the picture by matches is not monotone, so the sizes are
listed.

**Hand-made inputs.** A clean switch on both curves, a run in which the curves have different
numbers of repeats, a by-rows curve alone, and a curve without TabPFN:

```python run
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

**Used by:** `headline_lines`, which calls it when `learning_curve.json` exists and at least one
curve has a complete repeat.

# TESTS tests/test_readme_tables.py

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
- `_recall_rows` — helper: pooled recall rows (`match_id` "ALL") from a dict of (label, tolerance) to recall.
- `make_recall` — helper: a `candidate_recall.json` with recall and matching rates per label clock, synchronisation counts, the held-out clock check and per-match clock offsets.
- `make_data` — helper: a `data_summary.json` with seven matches and totals.
- `make_errors` — helper: an `error_analysis.json` with the 2x2 right/wrong table, disagreement triples and feature shifts.
- `full_files` — helper: all six parsed result files in one dict; keyword arguments replace single files.
- `results` — helper: the same files wrapped in a `Results` object, ready for the block functions.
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
- `test_paired_sentence_groups_metrics_and_brief_mode` — `paired_sentence` groups the metrics by verdict, says "either macro F1" for the two macro metrics, drops the lead-in with `brief=True`, drops the fold count with `show_folds=False`, and mirrors the interval when the second model is ahead.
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
- `_stats` — helper: a `CurveStats` with a chosen mean difference per size and 3 repeats, all won by TabPFN where the difference is positive.
- `test_headline_data_efficiency_non_monotone_lists_sizes` — a curve that changes side more than once is described by listing the sizes on each side, without "up to" or "from ... on", and a by-rows curve alone ends with "Beyond 3,000 training rows".
- `test_headline_data_efficiency_level_and_different_patterns_per_curve` — a size whose difference rounds to 0.000 is reported as level, and curves with different shapes are described one by one.
- `test_curve_pattern` — `curve_pattern` returns `tabpfn_first`, `xgboost_first`, `above` or `below` for the simple shapes and `mixed` for two switches or a level size.
- `test_headline_data_efficiency_xgboost_first_switch` — when XGBoost leads at small sizes and TabPFN from some size on, the sentence names XGBoost first and merges the phrases of both curves ("up to 300 rows or 1 match").
- `test_compare_sizes_above_and_below` — on the default synthetic curve TabPFN is above at 100, 300 and 1,000 rows and below at 3,000 and all rows; shifted down by 0.2 it is above nowhere.
- `test_size_group_wording` — `_size_group` gives "up to X" for a run from the smallest size, "from X on" for a run to the largest, "at ..." for single or scattered sizes and "at every size by rows" for all of them.
- `test_reach_size_rule` — `reach_size` returns the smallest size whose mean macro F1 reaches 95% of the model's best mean: 3,000 rows for the synthetic TabPFN, only the full data size for XGBoost.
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
- `test_unsynced_matched_derivation` — `unsynced_matched` derives (20 unsynchronised, 15 of them matched) from the counts and returns `None` when the counts contradict each other.
- `test_per_class_block` — the per-class block prints precision / recall / F1 per class with its support for both levels, end to end first, and shows "running: 3 of 7 folds" for a partial model.
- `test_learning_curve_tables_name_the_capped_model_and_the_cap` — every TabPFN column header carries "(3,000-row context)", and each table has a note saying from where TabPFN is fitted on a 3,000-row subsample.
- `curve_with_duplicates` — helper: a 10-repeat learning curve in which, at all rows and at 6 matches, repeats 7, 8 and 9 are exact copies of repeats 0, 1 and 2; it can also add the file's own win counts.
- `test_duplicate_repeats_detected_only_where_records_are_identical` — repeats count as coinciding only when the records of every model are identical apart from the repeat number and the fit time, and wins are then counted as 3 of 7 distinct splits.
- `test_duplicate_repeats_table_footnote_and_cells` — the learning-curve table shows "3 of 7 distinct" at the affected sizes and a footnote that names the coinciding repeats and says the means include them.
- `test_duplicate_repeats_headline_counts_distinct_splits` — the data-efficiency bullet adds up distinct splits ("3 of 17") and names the sizes where repeats coincide.
- `test_no_duplicate_footnote_without_duplicates` — ten distinct repeats produce no footnote, no "distinct" and no "coincide" anywhere.
- `test_duplicate_wins_from_the_json_and_undecidable_ties` — the file's own win count is used with the copied repeats' wins subtracted; if a copied repeat ties at 4 decimals the distinct count is undecided and every repeat is counted, with wording that says so.
- `test_setup_total_so_far_only_while_items_are_missing` — the setup block says "Total so far" while the run lists missing items (from `run_config.json`, else from `lomo_metrics.json`) and "Total" once nothing is missing.
- `test_text_outside_markers_is_preserved_byte_for_byte` — `update_text` changes only the region bodies, keeps everything else byte for byte including trailing whitespace, and a second pass changes nothing.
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
