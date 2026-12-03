# MODULE src/tracking_events/visualize.py

This is the second part of `visualize.py` (source line 819 to the end): the label-variants figure, the confusion matrices, the paired-difference figure, and the whole animated pitch clip from choosing the passage to writing the GIF, followed by the command line. The first part covers the shared styling helpers, the result loading, the learning-curve figure and the results overview.

## SETUP

The examples read the committed result files once (`RES`) and use two kinds of clip input.
`toy_match` and `toy_clip` build a 20-second synthetic match that can be checked by hand: the
ball moves from x = -30 m to x = +40 m, there are two home and two away players at random
positions, and the fourth player is never on the pitch (his coordinates are `NaN`).
`real_match` loads the cached real match `J03WPY` and builds its labelled events the way the
dataset builder does. No model predictions are cached on this machine, so
`stand_in_predictions` invents some, and `real_clip` puts the pieces together.

```python run
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from tracking_events import visualize as vz
from tracking_events.schema import FPS, MatchData

np.set_printoptions(precision=2, suppress=True, linewidth=100)
pd.set_option("display.width", 100)

RES = vz.load_results(Path("results"))  # committed files: RES.lomo, RES.curve, RES.recall


def toy_match(seconds=20.0):
    n = int(seconds * FPS)
    t = np.round(np.arange(n) / FPS, 4)
    frames = pd.DataFrame({
        "frame_idx": np.arange(n), "period_id": 1, "t": t,
        "ball_x": np.linspace(-30, 40, n), "ball_y": np.sin(t / 3) * 10, "ball_z": 0.1,
        "ball_alive": True, "ball_owning_team": None})
    xy = np.random.default_rng(1).uniform(-40, 40, size=(n, 4, 2)).astype(np.float32)
    xy[:, 3] = np.nan  # a player who is not on the pitch
    meta = {"home_team": "Home FC", "away_team": "Away FC"}
    return MatchData("SYN", frames, xy, ("h1", "h2", "a1", "a2"),
                     np.array(["home", "home", "away", "away"]), pd.DataFrame(), meta)


def toy_clip():
    """One second of the toy match: 2 labelled events, 3 predictions (one is 'no_event')."""
    window = vz.ClipWindow("SYN", 1, t_start=2.0, t_end=3.0, t_shot=2.4, n_pass=1, n_events=2)
    events = pd.DataFrame({"match_id": "SYN", "period_id": 1, "t": [2.2, 2.4],
                           "label_name": ["pass", "shot"]})
    preds = pd.DataFrame({"match_id": "SYN", "period_id": 1, "t": [2.24, 2.5, 2.6],
                          "pred_name": ["pass", "no_event", "other"]})
    return vz.build_clip_data(toy_match(), events, preds, window, "xgboost")


def real_match():
    """Real match J03WPY and its labelled events (primary `synced` labels), about 2 s."""
    from tracking_events.build_dataset import variant_events
    from tracking_events.candidates import find_candidates
    from tracking_events.data import load_match

    match = load_match("J03WPY")
    events = variant_events(match, find_candidates(match))[0]["synced"]
    return match, events[["match_id", "period_id", "t", "label_name"]]


def stand_in_predictions(events, window):
    """Invented detections: every labelled pass and shot of the window 0.08 s late,
    no 'other' event, and one extra pass 5 s into the window."""
    inside = events.loc[(events["period_id"] == window.period_id)
                        & events["t"].between(window.t_start, window.t_end)]
    found = inside.loc[inside["label_name"] != "other"]
    preds = pd.DataFrame({"t": list(found["t"] + 0.08) + [window.t_start + 5.0],
                          "pred_name": list(found["label_name"]) + ["pass"]})
    preds = preds.sort_values("t").reset_index(drop=True)
    return preds.assign(match_id=window.match_id, period_id=window.period_id)


def real_clip():
    """The passage of J03WPY that the selection rule picks, with the invented detections."""
    match, events = real_match()
    frames = {"J03WPY": match.frames[["period_id", "t", "ball_alive"]]}
    window = vz.select_clip_window(events, frames)
    preds = stand_in_predictions(events, window)
    return vz.build_clip_data(match, events, preds, window, "a stand-in for a model",
                              note="(Detections invented for this example.)")
```

## ENTRY candidate_recall_table
line: 830
kind: function

Pulls the six numbers of panel (e) of the label-variants figure out of `candidate_recall.json`.
A *candidate* is a ball-touch moment that the physics rules of `candidates.py` propose from the
tracking. *Candidate recall* is the share of labelled events that have a candidate within a
time tolerance. The file stores it for several *label clocks*, which are versions of the event
timestamps:

| Clock | Meaning |
| --- | --- |
| `raw` | event times as the data provider delivered them |
| `aligned` | one constant time offset per match half added (this is the `rawclock` label variant) |
| `synced` | each pass and shot moved onto the kick of the player the event names (the primary labels) |

**Inputs.** `recall` is the parsed JSON file (or `None`); `tolerance_s` is the tolerance to pick,
in seconds.

**Returns** a DataFrame with the columns `clock`, `label_name`, `recall`, `n_events`,
`n_matched`. It keeps a stored row only if it is pooled over all matches
(`match_id == "ALL"`), its class is `pass` or `shot`, and its tolerance equals `tolerance_s`.
The clocks come in the order of the module constant `_CLOCKS` (`raw`, `aligned`, `synced`); other
clocks in the file are ignored. Nothing is recomputed. A missing file gives an empty table with
the same columns.

```python run
rec = RES.recall["recall"]
print("clocks in the file:", list(rec))
print("rows stored for the raw clock:", len(rec["raw"]), "- the first three:")
print(pd.DataFrame(rec["raw"][:3]).to_string(index=False))
print()
print("candidate_recall_table(recall, 0.5):")
print(vz.candidate_recall_table(RES.recall, 0.5).round(3).to_string(index=False))
```

Each clock has 120 stored rows (per match and pooled, three tolerances, five class groups). Two
rows per clock survive. On the raw clock only 66% of the 6,062 labelled passes have a candidate
within 0.5 s; after moving the labels onto the kick it is 95%.

```python run
print(vz.candidate_recall_table(RES.recall, 1.0).round(3).to_string(index=False))
print()
print("no file:", vz.candidate_recall_table(None).shape, "rows x columns")
```

**Used by:** `_label_variants_figure` for the bars of panel (e), always with 0.5 s.

## ENTRY _zoom_range
line: 845
kind: function

Chooses the limits of an F1 axis that is zoomed in on its values. The models' F1 scores often
differ by a few hundredths, which is invisible on an axis from 0 to 1, so the label-variants
figure shows only the stretch where the values are.

**How it works.**

1. No values: return `(0.0, 1.0)`.
2. Take the smallest and largest value and add a margin on each side: 8% of the spread, at
   least 0.01.
3. Round the lower end down and the upper end up to a multiple of `step` (0.05).
4. While the range is narrower than `min_width` (0.1), widen it by half a step on each side.
5. Clip to `[0, 1]` and round to four decimals.

```python run
for values in ([0.88, 0.90, 0.91], [0.31, 0.62], [0.5], [0.52], [0.97, 0.99], [0.0, 1.0], []):
    print(f"{str(values):<19} -> {vz._zoom_range(values)}")
```

For `[0.88, 0.90, 0.91]` the margin is 0.01 (8% of 0.03 would be less), so the padded range is
0.87 to 0.92, which rounds outwards to 0.85 and 0.95. For `[0.52]` step 3 gives 0.50 to 0.55,
only 0.05 wide, so step 4 widens it to 0.475 to 0.575.

**Used by:** `_label_variants_figure`, once per F1 panel, with every plotted point and both ends
of every interval as `values`.

**Watch out:** the docstring promises limits on the 0.05 grid and a width of at least 0.1.
Both can fail. Step 4 moves by half steps, so `[0.52]` ends on 0.475. Step 5 clips after the
widening, so `[0.97, 0.99]` ends up only 0.075 wide.

## ENTRY label_variants_figure
line: 860
kind: function

Builds the figure `label_variants.png`, the robustness check of the project. Every model is
scored against two sets of labels: `synced` (passes and shots moved onto the kick in the
tracking, tolerance 0.5 s) and `rawclock` (event times shifted by one constant per match half,
tolerance 1.0 s). The figure puts the two scores of every model next to each other and, in a
fifth panel, shows why two variants exist.

**Inputs.** `lomo` is the parsed `lomo_metrics.json` (LOMO means leave-one-match-out: each match
is predicted by models trained on the other six). `recall` is the parsed
`candidate_recall.json`. Either may be `None`; the figure then says what is missing.

**Returns** a matplotlib `Figure` of 12 x 6.9 inches. The function only switches on the module's
plot style (`_style()`) and calls `_label_variants_figure`, which does the drawing.

The example prints two of the plotted values per model and then shows the figure made from the
committed results. (`_metric` reads one F1 and its stored 95% interval from a model's block.)

```python run
for model in ("rules", "xgboost", "tabpfn"):
    line = f"{model:<8}"
    for variant in ("synced", "rawclock"):
        block = RES.lomo["variants"][variant]["models"][model]
        f1, ci = vz._metric(block, "end_to_end", "pass")
        line += f"  {variant}: pass F1 {f1:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"
    print(line)

fig = vz.label_variants_figure(RES.lomo, RES.recall)
show_figure(fig, dpi=60)
```

Filled markers are the `synced` scores, hollow markers the `rawclock` scores. In panel (a) the
learned models are far to the right of the rules on the `synced` labels (0.88 against 0.78) and
to the left of them on the `rawclock` labels. Panel (e) explains it: against the event clock
only two thirds of the passes have a candidate within 0.5 s.

**Used by:** `run`, which saves the result as `figures/label_variants.png`.

## ENTRY _label_variants_figure
line: 868
kind: function

Draws the label-variants figure. `label_variants_figure` is the public wrapper; this function
contains the layout.

**How it works.**

1. Read the model blocks of both variants with `_variant_models`. The models shown are the
   three core models (Rules, XGBoost, TabPFN with the 3,000-row context) that have `synced`
   results, plus any model with `rawclock` results.
2. Make a 2 x 3 grid. The left 2 x 2 block holds four panels: (a) end-to-end pass F1, (b)
   end-to-end macro F1, (c) candidate-level pass F1, (d) candidate-level macro F1. *End to end*
   scores labelled events found at the right time with the right class; *candidate level* scores
   the classifier on the candidates only.
3. In each panel every model has one row. The `synced` value sits slightly above the row
   centre with a filled marker, the `rawclock` value slightly below with a hollow one. A
   horizontal line with end caps shows the stored bootstrap 95% interval, drawn exactly as
   stored (`_draw_interval`).
4. The x axis is zoomed with `_zoom_range` over all points and interval ends of the panel. The
   axis label states the zoom, so nobody reads the axis as starting at 0.
5. Panel (e) takes the right column: bars from `candidate_recall_table(recall, 0.5)`, one pair
   (pass, shot) per label clock, each with its percentage, and a dashed line at the 95% that the
   project plan had set as target.
6. Title, legend and footnotes. Missing models or a missing `rawclock` stage are named in a
   "Partial results" footnote (`_lomo_partial_notes`).

The example reads the drawn objects back from the figure.

```python run
with vz._style():
    fig = vz._label_variants_figure(RES.lomo, RES.recall)

for ax in fig.axes[:4]:
    lo, hi = ax.get_xlim()
    print(f"{ax.get_title('left'):<31} x axis {lo:.2f} to {hi:.2f}, {len(ax.lines)} markers")

bars = [p for p in fig.axes[4].patches if (p.get_gid() or "").startswith("class:")]
print("panel (e) bars:", [(p.get_gid()[6:], round(p.get_height(), 3)) for p in bars])
```

Each F1 panel has six markers: three models times two variants. The six bars are the six rows
of `candidate_recall_table`.

With no input at all the figure is still produced and says so:

```python run
with vz._style():
    fig = vz._label_variants_figure(None, None)
for line in vz.figure_text(fig).splitlines():
    if "not available" in line or "no LOMO" in line:
        print(line)
```

**Used by:** `label_variants_figure` only.

**Watch out:** call it inside `with vz._style():` as above. Without the style it still draws,
with matplotlib's default fonts and frames.

## ENTRY confusion_figure
line: 994
kind: function

Builds the figure `confusion.png`: one confusion matrix per model. A *confusion matrix* counts,
for every true class (rows), how the candidates of that class were predicted (columns). The
classes are no event, pass, shot and other. The counts are pooled over the seven
leave-one-match-out folds, so every candidate of every match appears once, predicted by a model
that never saw its match.

**Inputs.** `lomo` is the parsed `lomo_metrics.json` or `None`; `variant` picks the label
variant (`"synced"` by default).

**Returns** a matplotlib `Figure`. The function switches on the module's plot style and calls
`_confusion_figure`.

```python run
conf = np.array(RES.lomo["variants"]["synced"]["models"]["xgboost"]["candidate"]["confusion"])
print("XGBoost counts; rows = true class, columns = predicted (no_event, pass, shot, other):")
print(conf)

fig = vz.confusion_figure(RES.lomo)
show_figure(fig, dpi=55)
```

Each cell shows the share of its row and the count below it. The bottom row of every learned
model shows the weak spot: about three quarters of the true "other" candidates are predicted as
"no event".

**Used by:** `run`, which saves the result as `figures/confusion.png`.

## ENTRY _confusion_figure
line: 1000
kind: function

Draws the confusion matrices. `confusion_figure` is the public wrapper.

**How it works.**

1. Keep the models of the variant that have a stored `candidate.confusion` matrix. One panel
   per model; the figure is `max(12, 3.1 * n + 1.1)` inches wide for `n` models and 5.3 inches
   high.
2. Divide every row by its sum. A cell then holds the share of the true class that went to
   each predicted class, and every row sums to 100%. A row of zeros stays zero.
3. Show the shares as a grey image. The grey scale ends at 1.25, so a 100% cell is dark grey
   and its text stays readable. Cell text is the share and the count, white on cells above 55%,
   bold on the diagonal.
4. Right of each row: `n=` the row total of this model. Above each panel: a strip in the
   model's colour and the model name (with "k/7 folds" if folds are missing).
5. One colour bar from 0% to 100%, title, footnote, and a "Partial results" line from
   `_lomo_partial_notes`.

The example does step 2 by hand for XGBoost and compares it with the text drawn in the figure.

```python run
conf = np.array(RES.lomo["variants"]["synced"]["models"]["xgboost"]["candidate"]["confusion"])
share = conf / conf.sum(axis=1, keepdims=True)
print("row shares in percent:")
print(np.round(100 * share).astype(int))

with vz._style():
    fig = vz._confusion_figure(RES.lomo, "synced")
ax = fig.axes[1]  # panels in model order: Rules, XGBoost, ...
print("first row as drawn:", [t.get_text().replace("\n", " / ") for t in ax.texts[:4]])
print("row totals as drawn:", [t.get_text() for t in ax.texts[16:20]])
print("figure size in inches:", fig.get_size_inches(), "for", len(fig.axes) - 1, "models")
```

8,359 of 9,047 true "no event" candidates are predicted as such, which is the 92% in the first
cell.

```python run
with vz._style():
    fig = vz._confusion_figure(None, "synced")
print([line for line in vz.figure_text(fig).splitlines() if "LOMO" in line or "Partial" in line])
```

**Used by:** `confusion_figure` only.

## ENTRY _symmetric_limit
line: 1086
kind: function

Returns the half-width of an axis that is symmetric around zero and wide enough for all
`values`. The paired-difference figure plots differences between two models, so zero ("no
difference") must sit in the middle.

**How it works.** Take the largest absolute value (ignoring `None`, `NaN` and infinities),
add 25% headroom and round up to the next hundredth. With no usable value, or only tiny ones,
the result is `floor`: the function uses `floor * 0.8` as a lower bound before the 25% are
added, and 0.8 x 1.25 = 1.

```python run
cases = [([-0.0255, 0.0217, 0.0061], 0.02), ([0.1, -0.3], 0.02), ([0.001], 0.02),
         ([None, float("nan")], 0.02), ([], 0.05)]
for values, floor in cases:
    print(f"{str(values):<26} floor={floor}  ->  axis from -L to +L with L = "
          f"{vz._symmetric_limit(values, floor)}")
```

First line: 0.0255 x 1.25 = 0.0319, rounded up to 0.04.

**Used by:** `_paired_difference_figure`, for the x axis of panel (a) (floor 0.02) and the y axis
of panels (b) and (c) (floor 0.05).

## ENTRY _join_words
line: 1092
kind: function

Joins a list of words into an English enumeration: commas between the items and "and" before
the last one.

```python run
for items in (["all rows"], ["all rows", "6 matches"], ["all rows", "5 matches", "6 matches"]):
    print(f"{len(items)} item(s): {vz._join_words(items)}")
```

**Used by:** the footnotes of the learning-curve figure and of `_paired_difference_figure`, in
sentences such as "At all rows, 5 matches and 6 matches some repeats coincide".

**Watch out:** an empty list raises `IndexError`. Both callers check for that before calling.

## ENTRY curve_split_counts
line: 1097
kind: function

Returns, for every size of both learning curves, in how many repeats TabPFN scored higher than
XGBoost, counted the same way as in the README table.

Some background. A *learning curve* shows the score against the amount of training data. There
are two curves: `rows` (100, 300, 1,000, 3,000 or all candidate rows) and `matches` (1 to 6
training matches). Every point is repeated 10 times; a *repeat* holds out one match and draws
the training data from the other six. With all six training matches the split is fixed by the
held-out match, and there are only seven matches, so some of the 10 repeats are the same split
twice. Such repeats *coincide*. The README counts every distinct split once, and this function
fetches exactly those counts (`readme_tables.curve_split_counts`) so that figure and table
cannot disagree.

**Returns** a dict `{"rows": {...}, "matches": {...}}`. The inner keys are sizes, with `-1`
(the module constant `_ALL`) standing for "all rows", which is `None` in the JSON. The values
are `readme_tables.SplitCounts` objects:

| Field | Meaning |
| --- | --- |
| `wins` | repeats (distinct splits) in which TabPFN had the higher macro F1 |
| `n` | number of splits counted in `wins` |
| `n_repeats` | repeats stored in the file for this size, coinciding ones included |
| `n_coinciding` | repeats that repeat an earlier split |
| `decided` | `False` if the stored scores cannot settle the outcome of coinciding repeats |

```python run
from dataclasses import asdict

counts = vz.curve_split_counts(RES.curve)
rows = [{"curve": curve, "size_key": size, **asdict(c)}
        for curve, by_size in counts.items() for size, c in by_size.items()]
print(pd.DataFrame(rows).to_string(index=False))
print()
print("no file:", vz.curve_split_counts(None))
```

At 100 rows TabPFN wins 8 of 10 repeats. At "all rows" (`size_key` -1) three of the ten repeats
coincide with earlier ones, so seven distinct splits are counted and TabPFN wins 3 of them.

**Used by:** `_paired_difference_figure` for the `k/n` labels under the points of panels (b) and
(c) and for the footnote about coinciding repeats.

## ENTRY coinciding_sizes
line: 1108
kind: function

Lists, as readable labels, the learning-curve sizes at which some repeats are the same split
twice. A *repeat* holds out one match and trains on the others; with five or six of the six
remaining matches in the training set there are few distinct ways to do that, so two of the 10
repeats can be identical in held-out match, training size and stored scores for every model.

**Returns** a list of labels, first for the `rows` curve, then for the `matches` curve. The
duplicates come from `readme_tables.curve_coinciding_repeats`, the labels from
`readme_tables.size_label`. No file gives an empty list.

```python run
print(vz.coinciding_sizes(RES.curve))
print(vz.coinciding_sizes(None))
```

**Used by:** the footnote of the learning-curve figure (`_learning_curve_figure`): "At all rows,
5 matches and 6 matches some repeats coincide …; lines and bands include every repeat."

## ENTRY curve_paired_points
line: 1120
kind: function

Reads the stored TabPFN-minus-XGBoost differences of the learning curves from
`learning_curve.json` into a table, one row per curve and training size. The differences are
*paired*: in every repeat both models get the same training subset and the same held-out match,
and the difference of their macro F1 scores is taken per repeat.

**Returns** a DataFrame with these columns, as stored (nothing is recomputed):

| Column | Meaning |
| --- | --- |
| `curve` | `"rows"` or `"matches"` |
| `size_key` | training size; `-1` means "all rows" (`null` in the JSON) |
| `n_repeats` | repeats behind the mean |
| `diff_mean` | mean over repeats of (TabPFN macro F1 minus XGBoost macro F1) |
| `diff_std` | standard deviation of the per-repeat differences (`None` with one repeat) |
| `n_tabpfn_wins` | repeats in which TabPFN was higher |
| `n_ties` | repeats with equal scores; 0 if the file has no such field |

A missing file or a missing block gives an empty table with the same columns.

```python run
points = vz.curve_paired_points(RES.curve)
print(points.to_string(index=False))
print()
print("no file:", vz.curve_paired_points(None).shape, "rows x columns")
```

With 100 training rows TabPFN is 0.036 ahead on average. With all rows (`size_key` -1) XGBoost
is 0.009 ahead.

**Used by:** `_paired_difference_figure` for the lines and bars of panels (b) and (c).

## ENTRY paired_difference_figure
line: 1137
kind: function

Builds the figure `paired_difference.png`: how far TabPFN and XGBoost are apart when both are
scored on identical data. The other figures use axes from 0 to 1, on which a gap of 0.01 is
invisible. This figure plots the *difference* of two scores on an axis that is symmetric around
zero.

**Inputs.** `lomo` is the parsed `lomo_metrics.json`, `curve` the parsed `learning_curve.json`
(either may be `None`), `variant` the label variant.

**Returns** a matplotlib `Figure` with three panels:

- (a) leave-one-match-out: for up to three pairs of models and four metrics, the difference of
  the pooled F1 as a dot and its bootstrap 95% interval as a line. An interval that contains 0
  means the data do not settle which model is better.
- (b) and (c) learning curves by training rows and by training matches: mean difference in
  macro F1 over the repeats, bars of one standard deviation, and under each point how many
  repeats TabPFN won.

The function switches on the module's plot style and calls `_paired_difference_figure`.

```python run
entry = RES.lomo["variants"]["synced"]["paired"]["tabpfn_minus_xgboost"]["end_to_end_pass_f1"]
print("one stored LOMO pair:", entry)

fig = vz.paired_difference_figure(RES.lomo, RES.curve)
show_figure(fig, dpi=60)
```

The printed entry is the fourth dot of the first group in panel (a): TabPFN 0.0017 above
XGBoost, interval from -0.0026 to +0.0059, which contains 0. In panel (b) TabPFN leads with
little training data and the lead shrinks towards "all rows", where TabPFN is fitted on a
3,000-row subsample (shaded region).

**Used by:** `run`, which saves the result as `figures/paired_difference.png`.

## ENTRY _paired_difference_figure
line: 1145
kind: function

Draws the paired-difference figure. `paired_difference_figure` is the public wrapper.

**How it works.**

1. Panel (a) reads `variants.<variant>.paired` of `lomo_metrics.json`. The module constant
   `PAIRED_LOMO` lists the three pairs it knows (TabPFN minus XGBoost, uncapped TabPFN minus
   XGBoost, uncapped TabPFN minus capped TabPFN); each pair present in the file becomes a group.
   `PAIRED_METRICS` lists the four rows per group: candidate macro F1, candidate pass F1,
   end-to-end macro F1, end-to-end pass F1.
2. Per row: the stored `ci95` as a horizontal line (`_draw_interval`), the stored `difference`
   as a marker in the colour of the first model, and the value as text such as `+0.002`.
3. The x axis runs from `-L` to `+L` with `L = _symmetric_limit(...)` over all differences and
   interval ends. The figure is 6 inches high and grows by 1.5 inches for every group beyond
   two.
4. Panels (b) and (c) read `curve_paired_points`. The x position is the training size (rows on
   a log axis, "all" at the mean actual row count; matches on a linear axis). The line is
   `diff_mean`, the vertical bars are `diff_mean ± diff_std`. The shared y axis is symmetric
   too, with a floor of 0.05.
5. Under each point stands `k/n`, the repeats TabPFN won. The numbers come from
   `curve_split_counts` (each distinct split once) when its repeat count equals the stored one,
   otherwise from the stored `n_tabpfn_wins` and `n_repeats`.
6. The region where TabPFN's context is capped (more than 3,000 training rows) is shaded. On
   the matches panel the boundary is where the mean row count crosses the cap
   (`_cap_boundary_matches`).
7. Footnotes explain the marks. Pairs that are missing, curves without results and repeat
   counts below the planned 10 go into a "Partial results" line.

```python run
paired = RES.lomo["variants"]["synced"]["paired"]
rows = [{"pair": key, "metric": metric, "difference": paired[key][metric]["difference"],
         "ci95": paired[key][metric]["ci95"]}
        for key, _, _ in vz.PAIRED_LOMO for metric, _ in vz.PAIRED_METRICS]
print(pd.DataFrame(rows).to_string(index=False))
```

These twelve rows are everything panel (a) shows. The largest absolute value is 0.0278 (an
interval end), which gives `L = 0.04`:

```python run
with vz._style():
    fig = vz._paired_difference_figure(RES.lomo, RES.curve, "synced")
ax_a, ax_b, ax_c = fig.axes
print("panel (a) x axis:      ", ax_a.get_xlim())
print("panels (b), (c) y axis:", ax_b.get_ylim())
wins = {t.get_gid(): t.get_text() for ax in (ax_b, ax_c) for t in ax.texts
        if (t.get_gid() or "").startswith("wins:")}
print("k/n labels:", wins)
print("figure height:", fig.get_figheight(), "in (three groups in panel (a))")
```

`wins:rows:-1` is the "all rows" point: 3 of 7, the count of distinct splits from
`curve_split_counts`, while the stored record says 3 of 10 repeats.

```python run
with vz._style():
    fig = vz._paired_difference_figure(None, None, "synced")
print([line for line in vz.figure_text(fig).splitlines() if line.startswith("Partial")])
print("figure height:", fig.get_figheight(), "in")
```

**Used by:** `paired_difference_figure` only.

## ENTRY ClipWindow
line: 1348
kind: class

Describes the passage of a match that the animated clip shows: which match, which half, from
when to when, and the labelled shot it was built around. All times are in seconds since the
start of the half, on the clock of the tracking data.

| Field | Meaning |
| --- | --- |
| `match_id` | match identifier, for example `"J03WPY"` |
| `period_id` | 1 for the first half, 2 for the second |
| `t_start`, `t_end` | first and last second of the passage |
| `t_shot` | time of the labelled shot the passage is built around |
| `n_pass` | labelled passes between `t_start` and `t_end` |
| `n_events` | labelled events of any class (pass, shot, other) in the same span |

The class is a frozen dataclass: it only holds values, two windows with equal fields compare
equal, and a field cannot be changed afterwards.

```python run
w = vz.ClipWindow("J03WPY", 1, t_start=1478.28, t_end=1494.28, t_shot=1490.28, n_pass=5,
                  n_events=9)
print(w)
print("length:", round(w.t_end - w.t_start, 2), "s")
try:
    w.t_shot = 0.0
except Exception as e:
    print("changing a field fails:", type(e).__name__)
```

**Used by:** `select_clip_window` creates it; `build_clip_data` cuts the tracking and the
events to it; `save_clip_still` uses `t_shot` to pick the frame; `run` prints its fields.

## ENTRY select_clip_window
line: 1360
kind: function

Chooses which 16 seconds of which match the animated clip shows. The choice follows a fixed
rule that reads only the labelled events and the tracking. It never looks at a model's
predictions, so the passage cannot be picked because a model looks good on it.

**Inputs**

- `events`: labelled events with the columns `match_id`, `period_id`, `t` (seconds since the
  start of the half) and `label_name` (`pass`, `shot` or `other`; other values are ignored).
- `frames`: a dict from match id to that match's frame table with the columns `period_id`,
  `t` and `ball_alive` (`True` while the ball is in play).
- `match_order`: the order of the matches, used only to break ties.
- `lead_s`, `tail_s`: seconds shown before and after the shot (12 and 4).
- `min_alive`: required share of in-play frames (0.95).

**Returns** a `ClipWindow`, or `None` if no window is eligible.

**How it works.** Every labelled shot is one candidate window.

1. The window is `[t_shot - 12 s, t_shot + 4 s]` in the shot's half.
2. Skip the shot if its match is not in `frames` or not in `match_order`, or if the window
   reaches outside the tracking of the half (a shot in the first 12 s, for example).
3. Compute the share of frames between the window start and the shot in which the ball is in
   play. Skip the shot if it is below 0.95. This removes shots straight from a free kick or a
   corner, where most of the 12 seconds show players waiting.
4. Count the labelled passes (`n_pass`) and all labelled events (`n_events`) between window
   start and window end.
5. Rank the windows by the tuple `(-n_pass, -n_events, position in match_order, period, t_shot)`
   and take the smallest. So the most passes win; ties go to the most events, then to the
   earlier match, half and time.

The first example is small enough to check by hand. `window_scores` repeats the function's loop
and returns the intermediate numbers of every shot.

```python run
def window_scores(events, frames, lead_s=12.0, tail_s=4.0, min_alive=0.95):
    """Steps 1 to 4 for every labelled shot (a copy of the loop in select_clip_window)."""
    rows = []
    for shot in events.loc[events["label_name"] == "shot"].itertuples(index=False):
        per = frames[shot.match_id]
        per = per.loc[per["period_id"] == shot.period_id]
        start, end = shot.t - lead_s, shot.t + tail_s
        in_tracking = start >= per["t"].min() and end <= per["t"].max()
        alive = per.loc[per["t"].between(start, shot.t), "ball_alive"].mean()
        inside = events.loc[(events["match_id"] == shot.match_id)
                            & (events["period_id"] == shot.period_id)
                            & events["t"].between(start, end)]
        rows.append({"match": shot.match_id, "period": shot.period_id, "t_shot": shot.t,
                     "start": start, "end": end, "in_tracking": in_tracking,
                     "alive_share": round(alive, 3),
                     "eligible": bool(in_tracking and alive >= min_alive),
                     "n_pass": int((inside["label_name"] == "pass").sum()),
                     "n_events": len(inside)})
    return pd.DataFrame(rows)


def toy_frames(seconds=60.0, alive_until=None):
    t = np.round(np.arange(int(seconds * FPS)) / FPS, 4)
    alive = np.ones(t.size, dtype=bool) if alive_until is None else t < alive_until
    return pd.DataFrame({"period_id": 1, "t": t, "ball_alive": alive})


events = pd.DataFrame(
    [("A", 5.0, "shot"),
     ("A", 10.0, "pass"), ("A", 12.0, "pass"), ("A", 20.0, "shot"),
     ("A", 30.0, "pass"), ("A", 33.0, "pass"), ("A", 36.0, "pass"), ("A", 38.0, "other"),
     ("A", 40.0, "shot"),
     ("B", 30.0, "pass"), ("B", 33.0, "pass"), ("B", 36.0, "pass"), ("B", 37.0, "other"),
     ("B", 38.0, "other"), ("B", 40.0, "shot")],
    columns=["match_id", "t", "label_name"]).assign(period_id=1)
frames = {"A": toy_frames(), "B": toy_frames()}  # two matches, 60 s each, ball always in play

print(window_scores(events, frames).to_string(index=False))
print()
print(vz.select_clip_window(events, frames, match_order=["A", "B"]))
```

The shot at 5 s in match A is out: its window would start at -7 s. The shot at 20 s has 2
passes. The two shots at 40 s have 3 passes each, so the tie goes to the number of events: 6 in
match B against 5 in match A. Match B wins.

The next block changes one thing at a time.

```python run
def pick(events, frames):
    w = vz.select_clip_window(events, frames, match_order=["A", "B"])
    return None if w is None else (w.match_id, w.t_shot, w.n_pass, w.n_events)

print("as above:                       ", pick(events, frames))
print("rows shuffled:                  ", pick(events.sample(frac=1.0, random_state=0), frames))

fewer = events.loc[~((events["match_id"] == "B") & (events["t"] == 37.0))]
print("one 'other' event less in B:    ", pick(fewer, frames))

dead = {"A": toy_frames(alive_until=29.0), "B": toy_frames(alive_until=29.0)}
print("ball out of play from 29 s on:  ", pick(events, dead))
print("   alive_share of the windows:  ", window_scores(events, dead)["alive_share"].tolist())
print("no shot at all:                 ", pick(events.loc[events["label_name"] != "shot"], frames))
```

The order of the rows does not matter. With one event less, both 40 s windows have 3 passes and
5 events, and match A wins because it comes first in `match_order`. With the ball out of play
from 29 s on, only 8% of the frames before the 40 s shots are in play, so the 20 s shot is the
only eligible one left.

Now the real match `J03WPY` with its 26 labelled shots (the `clock` column is the match clock
from `_clock`):

```python run
match, real_events = real_match()
real_frames = {"J03WPY": match.frames[["period_id", "t", "ball_alive"]]}

scores = window_scores(real_events, real_frames)
scores.insert(1, "clock", [vz._clock(p, t) for p, t in zip(scores["period"], scores["t_shot"])])
print(scores.drop(columns=["match", "start", "end"]).round(2).to_string(index=False))
```

```python run
ranked = scores.loc[scores["eligible"]].sort_values(
    ["n_pass", "n_events", "period", "t_shot"], ascending=[False, False, True, True])
print("best eligible windows:")
print(ranked[["clock", "t_shot", "n_pass", "n_events"]].head(4).round(2).to_string(index=False))
print()
print(vz.select_clip_window(real_events, real_frames))
```

The window with the most passes (6, shot at 49:18) is not eligible: the ball is in play in only
84% of its build-up. The shot at 24:50 has 5 passes and 97% in play and wins. Its window also
contains the earlier shot at 24:43, whose own window fails the in-play test.

In the full run the function sees all seven matches. The committed clip
(`figures/detected_events.gif`) shows the window it picked there: match `J03WOY`, second half,
76:39 to 76:55.

**Used by:** `load_clip_inputs`.

**Watch out:** passes are counted over the whole window, including the 4 s after the shot, and
the in-play test covers only the 12 s before the shot. The caption drawn on the clip says
"shot with most passes before it", which is a simplification.

## ENTRY choose_clip_model
line: 1413
kind: function

Decides whose detections the clip shows. The clip must show *out-of-sample* predictions: the
chosen match must have been predicted by a model trained on the other matches, and that
prediction must be in the cache of the experiment run. The function walks through the module
constant `CLIP_MODELS = ("tabpfn", "xgboost", "rules")` and returns the first model that has
such predictions for `match_id`, or `None` if no model has.

**Inputs.** `available` maps a model name to the set of match ids for which its held-out
predictions are cached.

```python run
print("order of preference:", vz.CLIP_MODELS)
print(vz.choose_clip_model({"tabpfn": {"A"}, "xgboost": {"A"}}, "A"))
print(vz.choose_clip_model({"tabpfn": {"B"}, "xgboost": {"A"}}, "A"))
print(vz.choose_clip_model({"rules": {"A"}}, "A"))
print(vz.choose_clip_model({}, "A"))
```

In the second call TabPFN has predictions only for match B, so XGBoost is used for match A.

**Used by:** `load_clip_inputs`. When the result is not TabPFN, it adds a note to the clip's
subtitle that says so.

## ENTRY ClipData
line: 1422
kind: class

Everything the renderer needs to draw the clip, already cut to the chosen window: positions per
frame, the events to mark, the texts and the counts for the caption. `n` below is the number of
tracking frames in the window (401 for 16 s at 25 frames per second).

| Field | Content |
| --- | --- |
| `window` | the `ClipWindow` |
| `model` | name of the model whose detections are shown |
| `title` | headline, for example "Home FC vs Away FC (SYN), 1st half, 0:02-0:03" |
| `t` | shape `(n,)`, seconds since the start of the half |
| `ball` | shape `(n, 2)`, ball x and y in metres (origin at the centre of the pitch) |
| `alive` | shape `(n,)`, `True` while the ball is in play |
| `home`, `away` | shape `(n, players, 2)`, player positions; `NaN` for a player not on the pitch |
| `labelled` | table `t, label_name, x, y`: labelled events with the position of their marker |
| `detected` | the same table for the model's detections |
| `home_name`, `away_name` | team names for the legend |
| `pitch_length`, `pitch_width` | pitch size in metres |
| `note` | extra sentence for the subtitle (empty by default) |
| `n_labelled` | labelled events in the window |
| `n_hits` | labelled events matched to a detection of the same class |
| `n_false_alarms` | detections matched to no labelled event |
| `tolerance_s` | time tolerance of that matching in seconds (0.5) |

It has two computed properties, `caption` and `first_alive`.

```python run
clip = toy_clip()
print("title:", clip.title)
print("frames:", clip.t.size, "from t =", clip.t[0], "to", clip.t[-1])
print("ball", clip.ball.shape, "| home", clip.home.shape, "| away", clip.away.shape)
print("labelled:")
print(clip.labelled.round(2).to_string(index=False))
print("detected:")
print(clip.detected.round(2).to_string(index=False))
print("counts:", clip.n_labelled, "labelled,", clip.n_hits, "hit,", clip.n_false_alarms,
      "false alarm")
```

One second of tracking is 26 frames (both ends included).

**Used by:** `build_clip_data` creates it; `ClipRenderer`, `make_clip_gif`, `save_clip_still` and
`run` read it.

## ENTRY ClipData.caption
line: 1444
kind: method

The one-line summary printed under the clip's subtitle: how many labelled events of this window
the model detected and how many detections were false alarms. It also reminds the viewer that
the passage was picked by a rule and is not a typical 16 seconds. It is a property, so it is
read without brackets.

```python run
clip = toy_clip()
print(clip.caption)

clip.n_false_alarms = 2
print(clip.caption)
```

The word "alarm" gets its plural from `_plural`. The tolerance is printed with `:g`, so 0.5
appears as "0.5" and 1.0 as "1".

**Used by:** `ClipRenderer._build`.

## ENTRY ClipData.first_alive
line: 1452
kind: method

Index of the first frame of the clip in which the ball is in play. If the clip starts during a
stoppage, the GIF skips those leading frames. If the ball is never in play, the property
returns 0. It is a property, read without brackets.

```python run
clip = toy_clip()
print("ball in play from the start:", clip.first_alive)

clip.alive[:10] = False  # first 0.4 s out of play
print("first 10 frames out of play:", clip.first_alive)

clip.alive[:] = False
print("never in play:              ", clip.first_alive)
```

**Used by:** `make_clip_gif`, as the first frame it renders.

## ENTRY _clock
line: 1458
kind: function

Turns a time inside a half into the match clock that viewers know, as `minutes:seconds`. `t` is
in seconds since the start of the half; the second half starts at 45:00.

```python run
for period, t in [(1, 0.0), (1, 59.99), (1, 1478.28), (1, 2733.08), (2, 83.16), (2, 1911.6)]:
    print(f"period {period}, t = {t:>7} s  ->  {vz._clock(period, t)}")
```

Seconds are cut off and never rounded up: 59.99 s is still 0:59. Minutes keep counting past 59.

**Used by:** `build_clip_data` for the clip title and `run` for its log line.

**Watch out:** first-half stoppage time is not treated specially. A first-half time of 2,733 s
prints as 45:33, and the second half starts again at 45:00, so the two clocks overlap.

## ENTRY build_clip_data
line: 1463
kind: function

Collects everything the clip shows for one window of one match: the tracking frames, the
labelled events, the model's detections, and the counts for the caption. The result is a
`ClipData`.

**Inputs**

- `match`: the `MatchData` of the match (frame table, player positions, team of each player).
- `events`: labelled events, columns `match_id, period_id, t, label_name`. It may contain
  other matches; they are filtered out.
- `preds`: the model's predictions, one row per candidate, columns
  `match_id, period_id, t, pred_name`. Rows predicted `no_event` are not detections and are
  dropped.
- `window`: the `ClipWindow`; `model`: the model name; `note`: an optional subtitle sentence.
- `tolerance_s`: time tolerance for counting hits (0.5 s).

**How it works.**

1. Select the frames of the window's half with `t_start <= t <= t_end` and cut out time, ball
   position, in-play flag and player positions. The players are split into `home` and `away` by
   `match.player_team`.
2. Run the nested helper `located` on `events` and on `preds`. It keeps the rows of this match,
   half and window whose class is pass, shot or other, and gives each the ball position of the
   nearest frame. That is where the marker will be drawn.
3. Count hits and false alarms with `evaluate.match_events_to_predictions`, the same one-to-one
   matching that the end-to-end scores use: a labelled event is a hit (`tp`) if an unused
   detection of the same class lies within the tolerance; a detection left over is a false
   alarm (`fp`).
4. Build the title from the team names in `match.meta`, the half and the match clock
   (`_clock`).

The toy window is 2.0 s to 3.0 s with a labelled pass at 2.2 s and a labelled shot at 2.4 s.

```python run
from tracking_events.evaluate import match_events_to_predictions

match = toy_match()
window = vz.ClipWindow("SYN", 1, t_start=2.0, t_end=3.0, t_shot=2.4, n_pass=1, n_events=2)
events = pd.DataFrame({"match_id": "SYN", "period_id": 1, "t": [2.2, 2.4, 7.0],
                       "label_name": ["pass", "shot", "pass"]})
preds = pd.DataFrame({"match_id": "SYN", "period_id": 1, "t": [2.24, 2.5, 2.6],
                      "pred_name": ["pass", "no_event", "other"]})

clip = vz.build_clip_data(match, events, preds, window, "xgboost")
print("labelled:")
print(clip.labelled.round(2).to_string(index=False))
print("detected:")
print(clip.detected.round(2).to_string(index=False))

print("\nstep 3, the matching behind the counts:")
outcomes = match_events_to_predictions(events.iloc[:2], preds, 0.5)
print(outcomes[["class_name", "outcome", "t_event", "t_pred"]].to_string(index=False))
print("\nn_labelled, n_hits, n_false_alarms:", clip.n_labelled, clip.n_hits, clip.n_false_alarms)
print(clip.caption)
```

The pass at 7.0 s lies outside the window and is gone. The prediction `no_event` at 2.5 s is
gone too. The detected pass at 2.24 s matches the labelled pass at 2.2 s (hit). The labelled
shot has no detected shot (miss), and the detected "other" matches nothing (false alarm).

The same on the real match, with the window from `select_clip_window` and invented detections
(see SETUP):

```python run
clip = real_clip()
print(clip.title)
print("frames:", clip.t.size, "| home players:", clip.home.shape[1],
      "| away players:", clip.away.shape[1], "| in play:", f"{clip.alive.mean():.1%}")
print(pd.concat({"labelled": clip.labelled, "detected": clip.detected}, axis=1)
      .round(2).fillna("").to_string(index=False))
print(clip.caption)
```

The player arrays have 15 and 16 columns because substitutes are included; a player who is not
on the pitch has `NaN` coordinates and is skipped when drawing.

**Used by:** `load_clip_inputs`.

**Watch out:** hits and false alarms are counted from the rows inside the window only. A
labelled event at the edge whose detection falls just outside counts as missed here, although
the end-to-end score of the whole match counts it as found.

## ENTRY build_clip_data.located
line: 1487
kind: nested

A helper defined inside `build_clip_data`. It cuts a table of events (or predictions) to the
window and decides where each marker is drawn: at the ball position of the tracking frame
nearest in time. `cls_col` names the column with the class (`label_name` for labelled events,
`pred_name` for predictions).

**How it works.**

1. Keep the rows of the window's match and half with `t_start <= t <= t_end`.
2. Keep the rows whose class is pass, shot or other, sorted by time. This is where `no_event`
   predictions disappear.
3. For each time, `np.searchsorted` finds the first frame at or after it. The frame before is
   used if it is closer.
4. Return `t`, the class (always in a column named `label_name`), and the ball `x`, `y` of that
   frame. With no rows left it returns an empty table with these columns.

It cannot be imported, so the example repeats step 3 on five frames.

```python run
t = np.array([2.00, 2.04, 2.08, 2.12, 2.16])                # frame times
ball = np.array([[0, 0], [1, 0], [2, 0], [3, 0], [4, 0]])   # ball position per frame
event_t = np.array([2.00, 2.05, 2.07, 2.16])

# copy of the nearest-frame lines of `located`
pos = np.clip(np.searchsorted(t, event_t), 0, t.size - 1)
prev = np.clip(pos - 1, 0, t.size - 1)
use_prev = np.abs(t[prev] - event_t) < np.abs(t[pos] - event_t)
near = np.where(use_prev, prev, pos)

print("event time       :", event_t)
print("frame at or after:", pos)
print("frame before     :", prev)
print("nearest frame    :", near, "-> marker x =", ball[near, 0])
```

The event at 2.05 s lies between frame 1 (2.04 s) and frame 2 (2.08 s); frame 1 is closer. The
event at 2.07 s is closer to frame 2.

Through the parent, with a prediction table that has one row of each kind:

```python run
clip = toy_clip()   # predictions: pass at 2.24 s, no_event at 2.5 s, other at 2.6 s
print(clip.detected.round(2).to_string(index=False))
i = int(np.argmin(np.abs(clip.t - 2.24)))
print("ball at the frame nearest to 2.24 s:", clip.ball[i].round(2))
```

**Used by:** `build_clip_data`, once for the labelled events and once for the predictions.

## ENTRY draw_pitch
line: 1526
kind: function

Draws the markings of a football pitch on a matplotlib axes, in metres, with the origin at the
centre spot. This is the coordinate system of the whole repository: x runs along the length
(-52.5 to +52.5 on a 105 m pitch), y along the width (-34 to +34 on 68 m).

It draws the pitch surface, the outline, the halfway line, the centre circle (radius 9.15 m),
and at each end the penalty area (16.5 m deep, 40.32 m wide), the goal area (5.5 m deep,
18.32 m wide), the penalty spot (11 m from the goal line) with its arc, the goal (7.32 m wide)
and the corner arcs. It then sets the limits to the pitch plus a small margin, makes one metre
the same length in both directions, and hides the axis ticks. It returns nothing.

```python run
from matplotlib.figure import Figure

fig = Figure(figsize=(5.2, 3.5))
ax = fig.add_subplot()
vz.draw_pitch(ax)   # default 105 x 68 m
for x, y, label in [(0, 0, "(0, 0)"), (52.5, 0, "(52.5, 0)"), (-52.5, 34, "(-52.5, 34)"),
                    (41.5, 0, "penalty spot (41.5, 0)")]:
    ax.plot(x, y, "o", color="black", ms=4)
    ax.annotate(label, (x, y), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7)

print("x limits:", ax.get_xlim(), "| y limits:", ax.get_ylim(), "| aspect:", ax.get_aspect())
show_figure(fig)
```

The four black dots and their labels were added by the example to show the coordinates.

**Used by:** `ClipRenderer._build`.

## ENTRY ClipRenderer
line: 1564
kind: class

Draws the clip. One matplotlib figure is built once with everything that never changes (texts,
pitch, timeline, legend) and with empty placeholders for everything that moves. `draw(i)` then
only moves the placeholders to tracking frame `i`. Re-using the figure is what makes a few
hundred frames cheap.

| Attribute | What it is |
| --- | --- |
| `clip` | the `ClipData` being shown |
| `fig` | the figure, 8.0 x 7.6 inches |
| `ax`, `tl` | the pitch axes and the timeline axes |
| `home`, `away`, `ball` | scatter plots of the player and ball positions |
| `trail` | line with the ball's path over the last second |
| `lab`, `det` | scatter plots of the event markers: rings for labelled, filled dots for detected |
| `texts` | the text labels next to the visible markers (rebuilt in every frame) |
| `cursor` | vertical line on the timeline at the current time |
| `t0` | time of the first frame, the zero of the timeline |

Methods: `__init__` and `_build` set the figure up; `draw(i)` updates it (using `_events_at` and
`_rgba` for the markers); `rgb(i)` draws frame `i` and returns it as a pixel array.

```python run
clip = toy_clip()
r = vz.ClipRenderer(clip, dpi=50)
for name in ("home", "away", "ball", "trail", "lab", "det", "cursor"):
    print(f"{name:<7}", type(getattr(r, name)).__name__)

for i in (0, 10, 25):
    r.draw(i)
    print(f"draw({i:>2}): t = {clip.t[i]:.2f} s, cursor at {r.cursor.get_xdata()[0]:.2f} s, "
          f"ball at {np.asarray(r.ball.get_offsets())[0].round(1)}, "
          f"{len(r.lab.get_offsets())} ring(s), {len(r.det.get_offsets())} dot(s)")
```

At frame 0 (2.0 s) no event has happened yet. At frame 10 (2.4 s) the labelled pass (2.2 s) and
shot (2.4 s) are visible as rings and the detected pass (2.24 s) as a dot. At frame 25 (3.0 s)
all four markers of the last second are on the pitch.

**Used by:** `make_clip_gif` (one renderer per attempted GIF setting) and `save_clip_still`.

## ENTRY ClipRenderer.__init__
line: 1567
kind: method

Stores the clip, creates the figure and calls `_build` to fill it, all inside the module's plot
style. The figure is always 8.0 x 7.6 inches; `dpi` (dots per inch) therefore sets the pixel
size: width = 8 x `dpi`, height = 7.6 x `dpi`. Callers that want a certain pixel width pass
`dpi = width / 8`.

```python run
clip = toy_clip()
for dpi in (100.0, 50.0, 420 / 8):
    r = vz.ClipRenderer(clip, dpi=dpi)
    frame = r.rgb(0)
    print(f"dpi={dpi:<5} -> figure dpi {r.fig.dpi}, frame {frame.shape[1]} x {frame.shape[0]} px")
```

**Watch out:** `dpi` is rounded to a whole number. A requested width of 420 px gives
`dpi = 52.5`, which rounds to 52, and the frame is 416 px wide. The widths in `GIF_SETTINGS`
(800, 720, 640, 560) are all multiples of 8.

**Used by:** every `vz.ClipRenderer(clip, dpi=...)` call in `make_clip_gif` and
`save_clip_still`.

## ENTRY ClipRenderer._build
line: 1575
kind: method

Creates everything in the figure that stays the same for every frame, and the empty artists
that `draw` fills later.

**How it works, top to bottom of the figure.**

1. Title (`clip.title`), then a grey subtitle that explains the markers and names the model,
   followed by `clip.note` if there is one. The subtitle is wrapped at 115 characters.
2. The caption (`clip.caption`) below it. If it is wider than 99% of the figure, its font is
   reduced in steps of 0.25 pt until it fits or reaches 6 pt.
3. The pitch (`draw_pitch`) with an arrow "<home team> attacks" pointing to +x. The data layer
   turns every half so that the home team always attacks to the right.
4. Empty artists on the pitch: ball trail, home players (dark), away players (white with a dark
   edge), ball (yellow), rings for labelled events, filled dots for detections.
5. The timeline: x is seconds into the clip, with two rows, "labelled" (rings) and "detected"
   (filled dots), coloured by class. All events of the clip are drawn here from the start, so
   the viewer sees the whole passage at a glance. Stretches with the ball out of play are
   shaded. A vertical cursor starts at 0.
6. The legend at the bottom.

The picture shows the result before any `draw` call: no players yet, the cursor at 0. The
example sets frames 10 to 17 to "out of play" to make the shading visible.

```python run
clip = toy_clip()
clip.alive[10:18] = False        # 0.40 s to 0.72 s into the clip

dead = ~clip.alive               # copy of the two lines that find the out-of-play stretches
edges = np.flatnonzero(np.diff(np.r_[0, dead.astype(int), 0]))
print("out-of-play stretches as (first frame, frame after the last):", edges.reshape(-1, 2))

r = vz.ClipRenderer(clip, dpi=60)   # __init__ calls _build
for text in r.fig.texts:
    print(f"{text.get_fontsize():>5} pt | {text.get_text()}")
print("timeline x axis:", r.tl.get_xlim(), "s")
show_figure(r.fig, dpi=60)
```

The caption was shrunk from 8 pt until it fitted the width.

**Used by:** `ClipRenderer.__init__`.

## ENTRY ClipRenderer._events_at
line: 1661
kind: method

Picks the event markers that are visible at time `now` and computes how faded each one is. A
marker appears at the moment of its event and stays for `MARKER_HOLD_S = 1.0` second while its
opacity (`alpha`) falls linearly from 1.0 to 0.25.

**Inputs.** `df` is `clip.labelled` or `clip.detected` (columns `t, label_name, x, y`); `now` is
the current time in seconds since the start of the half.

**Returns** the visible rows with an extra column `alpha = 1 - 0.75 * age / 1.0`, where `age` is
`now - t`. Rows whose marker position is `NaN` (the ball was not tracked at that frame) are
dropped.

```python run
clip = toy_clip()
r = vz.ClipRenderer(clip, dpi=50)
print("labelled events:", clip.labelled[["t", "label_name"]].to_dict("records"))
for now in (2.1, 2.2, 2.6, 3.3, 3.5):
    shown = r._events_at(clip.labelled, now)
    print(f"now = {now}: ", [(row.label_name, round(row.alpha, 3))
                             for row in shown.itertuples()] or "nothing")
```

At 2.1 s nothing has happened. At 2.2 s the pass appears at full opacity. At 2.6 s it is 0.4 s
old (alpha 0.7) and the shot 0.2 s old (alpha 0.85). At 3.3 s the pass is gone (1.1 s old) and
the shot is almost faded out.

**Used by:** `ClipRenderer.draw`, for the rings and for the filled dots.

## ENTRY ClipRenderer._rgba
line: 1671
kind: method

Turns class names and opacities into colours for matplotlib: one row of red, green, blue and
alpha (each between 0 and 1) per marker. The colour of a class comes from the module palette
`CLASS_COLORS`. It is a static method, so it needs no renderer. An empty input gives an array of
shape `(0, 4)`, which matplotlib accepts for "no markers".

```python run
print({name: vz.CLASS_COLORS[name] for name in ("pass", "shot", "other")})
print(vz.ClipRenderer._rgba(["pass", "shot"], [1.0, 0.4]))
print("empty:", vz.ClipRenderer._rgba([], []).shape)
```

The first row is the green of a pass (`#009E73`) at full opacity, the second the orange of a
shot at 40%.

**Used by:** `ClipRenderer.draw`, with the names and alphas from `_events_at`.

**Watch out:** the two lists must have the same length (`zip(..., strict=True)` raises
otherwise), and a name outside `CLASS_COLORS` raises `KeyError`.

## ENTRY ClipRenderer.draw
line: 1676
kind: method

Updates the figure to tracking frame `i` of the clip. Nothing is created anew except the small
text labels; the existing artists are moved.

**How it works.**

1. `now = clip.t[i]`. Move the timeline cursor to `now - t0`.
2. Set the positions of the home players, the away players and the ball. The nested helper
   `offsets` removes entries with `NaN` coordinates (players not on the pitch, an untracked
   ball).
3. Set the ball trail to the ball positions of the last `TRAIL_S = 1.0` second (25 frames).
4. Remove the text labels of the previous frame.
5. Get the visible markers with `_events_at`, once for the labelled and once for the detected
   events. Labelled events become rings whose edge has the class colour; detections become
   filled dots. The fading comes from `_rgba`.
6. Write "labelled: <class>" above each ring and "detected: <class>" below each dot, faded
   like the marker.

The example draws one frame of the real match `J03WPY`: 0.3 s after the shot the window was
built around. The detections are invented (see SETUP); the subtitle's fixed wording
"out-of-sample, this match held out" describes the real clip.

```python run
clip = real_clip()
r = vz.ClipRenderer(clip, dpi=70)
i = int(np.argmin(np.abs(clip.t - (clip.window.t_shot + 0.3))))
with vz._style():
    r.draw(i)

now = clip.t[i]
print(f"frame {i} of {clip.t.size}: t = {now:.2f} s, {now - clip.t[0]:.2f} s into the clip")
print("rings shown:")
print(r._events_at(clip.labelled, now).round(2).to_string(index=False))
print("dots shown:")
print(r._events_at(clip.detected, now).round(2).to_string(index=False))
show_figure(r.fig)
```

The ring is the labelled shot of 0.3 s ago, the dot inside it the detection 0.08 s later. The
short line behind the ball is its trail. On the timeline the cursor stands just after the
second orange ring; the grey band at the very left is a stretch with the ball out of play, and
the two purple rings without a dot below them are "other" events that the invented detections
miss.

**Used by:** `ClipRenderer.rgb` (for the GIF) and `save_clip_still`.

## ENTRY ClipRenderer.draw.offsets
line: 1681
kind: nested

A helper defined inside `draw`. It takes an array of positions with one row per player (or one
row for the ball) and returns only the rows where both coordinates are real numbers. Players
who are not on the pitch are stored as `NaN` and must not be handed to the scatter plot. If no
row is usable it returns an empty array of shape `(0, 2)`.

It cannot be imported, so the example copies its two lines.

```python run
def offsets(a):   # copy of the nested function
    ok = np.isfinite(a).all(axis=1)
    return a[ok] if ok.any() else np.empty((0, 2))

players = np.array([[10.0, 5.0], [np.nan, np.nan], [-3.0, 20.0], [7.0, np.nan]])
print("input:")
print(players)
print("kept:")
print(offsets(players))
print("ball not tracked:", offsets(np.array([[np.nan, np.nan]])).shape)
```

**Used by:** `ClipRenderer.draw`, for the home players, the away players and the ball.

## ENTRY ClipRenderer.rgb
line: 1711
kind: method

Draws frame `i` and returns the finished picture as a numpy array of pixels. The array has the
shape `(height, width, 3)` with red, green and blue values from 0 to 255 (`uint8`). It calls
`draw(i)` inside the module's plot style, lets matplotlib render the figure, and copies the
pixels without the transparency channel.

```python run
clip = toy_clip()
r = vz.ClipRenderer(clip, dpi=50)
a = r.rgb(0)
b = r.rgb(20)
print("shape:", a.shape, "dtype:", a.dtype)
print("top-left pixel (white background):", a[0, 0])
print("pixels that differ between frame 0 and frame 20:", int((a != b).any(axis=2).sum()),
      "of", a.shape[0] * a.shape[1])
```

At 50 dpi the 8.0 x 7.6 inch figure is 400 x 380 pixels. Only a small part of the picture
changes between two frames: players, ball, markers and the cursor.

**Used by:** `make_clip_gif`, once per GIF frame.

## ENTRY write_gif
line: 1725
kind: function

Writes a list of pictures as an endlessly looping GIF file and returns the file size in bytes.

A GIF can hold at most 256 different colours. This function gives all frames **one shared
palette** of `colors = 96` colours, so that a colour never flickers from frame to frame, and it
makes sure the colours that carry meaning (classes, teams, pitch) are in that palette.

**Inputs.** `frames`: arrays of shape `(height, width, 3)`, `uint8`, as returned by
`ClipRenderer.rgb`. `path`: output file. `fps`: frames per second. `key_colors`: colours that
must survive; the default `KEY_COLORS` holds the 16 text, pitch, team, ball, class and model
colours.

**How it works.**

1. Take up to 8 frames evenly spread over the clip and stack them into one tall image.
2. Append a 64-pixel-high band across the full width for every key colour. A colour that covers
   only a few small dots would otherwise lose its palette entry to shades of grey.
3. Reduce that image to 96 colours (median cut). This is the palette.
4. Map every frame to the palette without dithering, so flat areas stay flat.
5. Save all frames with `round(1000 / fps)` milliseconds per frame and `loop=0` (repeat
   forever). The parent directory is created if needed.

An empty `frames` raises `ValueError`.

```python run
import matplotlib.colors as mcolors
from PIL import Image

r = vz.ClipRenderer(toy_clip(), dpi=40)
frames = [r.rgb(i) for i in (0, 8, 16, 24)]
print("input:", len(frames), "frames of shape", frames[0].shape)

path = Path(tempfile.mkdtemp()) / "four_frames.gif"
size = vz.write_gif(frames, path, fps=5)

with Image.open(path) as im:
    print(f"output: {path.name}, {size / 1024:.0f} KB, {im.n_frames} frames, {im.size} px, "
          f"{im.info['duration']} ms per frame, loop = {im.info['loop']}")
    palette = np.array(im.getpalette()).reshape(-1, 3)
    print("colours used in frame 1:", len(im.getcolors()))
for name in ("pass", "shot", "other"):
    rgb = np.round(255 * np.array(mcolors.to_rgb(vz.CLASS_COLORS[name]))).astype(int)
    print(f"{name:<5} {vz.CLASS_COLORS[name]} = {rgb} in the palette:", bool((palette == rgb).all(axis=1).any()))
```

5 frames per second gives 200 ms per frame, and the three class colours are in the palette
with their exact values.

**Used by:** `make_clip_gif`.

## ENTRY ClipResult
line: 1759
kind: class

What `make_clip_gif` reports about the GIF it wrote. A plain dataclass.

| Field | Meaning |
| --- | --- |
| `path` | the GIF file |
| `size_bytes` | its size |
| `step` | every `step`-th tracking frame was used |
| `width_px` | width of the picture in pixels |
| `fps` | playback speed in frames per second, 25 / `step`, so the clip plays in real time |
| `n_frames` | number of frames in the GIF |

```python run
tmp = Path(tempfile.mkdtemp())
res = vz.make_clip_gif(toy_clip(), tmp / "clip.gif", settings=((5, 400),))
print(type(res).__name__)
print("path:", res.path.name, "| size_bytes:", res.size_bytes, "| step:", res.step,
      "| width_px:", res.width_px, "| fps:", res.fps, "| n_frames:", res.n_frames)
```

The toy clip has 26 tracking frames; every fifth gives 6 GIF frames at 5 frames per second.

**Used by:** `make_clip_gif` returns it; `run` prints `n_frames`, `fps` and `width_px` and
reports `path`.

## ENTRY make_clip_gif
line: 1768
kind: function

Renders the clip to a GIF and keeps the file small. A GIF of 400 frames at full size would be
too large for a README, so the function tries a list of settings from best to smallest and
stops at the first that is small enough.

**Inputs.** `clip`: the `ClipData`. `path`: output file. `settings`: pairs
`(frame step, width in pixels)`; the default `GIF_SETTINGS` is
`(2, 800), (3, 800), (3, 720), (3, 640), (4, 560)`. `target_bytes`: the size to get under
(3 MB). `max_bytes`: the hard limit (5 MB).

**How it works.**

1. For each setting: create a `ClipRenderer` at `dpi = width / 8`, render every `step`-th frame
   starting at `clip.first_alive` (leading frames with the ball out of play are skipped), and
   write them with `write_gif` at `25 / step` frames per second.
2. Remember the smallest result so far. Stop as soon as a file is under `target_bytes`.
3. If the loop ended without reaching the target and the last file written is not the smallest,
   render the smallest setting again so that it is the file on disk.
4. If the file is `max_bytes` or larger, raise `RuntimeError`.

**Returns** a `ClipResult` describing the file that was kept.

```python run
clip = toy_clip()   # 26 tracking frames
tmp = Path(tempfile.mkdtemp())

def show(label, res):
    print(f"{label:<28} step {res.step}, {res.width_px} px, {res.n_frames} frames, "
          f"{res.fps:g} fps, {res.size_bytes / 1024:.0f} KB")

two = ((5, 400), (10, 240))
show("default target (3 MB):", vz.make_clip_gif(clip, tmp / "a.gif", settings=two))
show("target of 1 byte:", vz.make_clip_gif(clip, tmp / "b.gif", settings=two, target_bytes=1))

try:
    vz.make_clip_gif(clip, tmp / "c.gif", settings=((10, 240),), max_bytes=10)
except RuntimeError as e:
    print("max_bytes=10:", str(e).replace(str(tmp), "<tmp>"))
```

With the normal target the first setting is small enough and the second is never tried. No file
is under 1 byte, so both settings are tried and the smaller one (step 10, 240 px) is kept.

The committed clip, made by the full run with real predictions:

```python run
from PIL import Image

with Image.open("figures/detected_events.gif") as im:
    print(f"{im.n_frames} frames, {im.size[0]} x {im.size[1]} px, {im.info['duration']} ms per frame, "
          f"{Path('figures/detected_events.gif').stat().st_size / 1e6:.2f} MB")
```

80 ms per frame is 12.5 frames per second: the first setting, `(2, 800)`, was already under
3 MB.

**Used by:** `run`.

## ENTRY save_clip_still
line: 1797
kind: function

Saves one frame of the clip as a PNG image, for places that cannot show an animation. By
default it takes the frame 0.3 s after the shot the clip was built around. Markers appear at
the time of their event and stay for one second, so at that moment the labelled shot and a
detection close to it are both on the pitch.

**Inputs.** `clip`: the `ClipData`. `path`: output file. `at_t`: another time in seconds since
the start of the half, if the default is not wanted. `width_px`: width of the image (1,200).

**How it works.** Find the frame nearest to the target time, create a `ClipRenderer` at
`dpi = width_px / 8`, call `draw` for that frame and save with `save_figure`.

**Returns** the file size in bytes.

```python run
from PIL import Image

clip = toy_clip()   # shot labelled at 2.4 s
tmp = Path(tempfile.mkdtemp())
size = vz.save_clip_still(clip, tmp / "still.png", width_px=600)
with Image.open(tmp / "still.png") as im:
    print(f"still.png: {im.size[0]} x {im.size[1]} px, {size / 1024:.0f} KB")
target = clip.window.t_shot + 0.3
print("default target time:", round(target, 2), "s -> frame at t =",
      clip.t[int(np.argmin(np.abs(clip.t - target)))], "s")

print("the still of the full run, figures/detected_events_still.png:")
show_image("figures/detected_events_still.png")
```

The picture is the committed still of the real clip: match `J03WOY`, TabPFN's held-out
detections, 0.3 s after the shot. Six of nine labelled events are detected; the three that are
missed are the first pass and the two "other" events at the end.

**Used by:** `run`, which writes `figures/detected_events_still.png`.

## ENTRY load_clip_inputs
line: 1808
kind: function

Gets everything for the clip from the real files and returns a finished `ClipData`. This is the
only function of the clip pipeline that reads from disk; all the others work on what it hands
them.

**Returns** a pair `(clip, reason)`. On success `reason` is an empty string. If something is
missing, `clip` is `None` and `reason` says what, so the caller can skip the clip and still
produce the other figures.

**How it works.**

1. Read `data_dir/events_labelled.parquet` (the labelled events of all matches, primary
   `synced` labels) and keep the classes pass, shot and other. Missing file: stop.
2. Load each of the seven matches that is cached and keep its frame columns `period_id`, `t`,
   `ball_alive`.
3. Choose the window with `select_clip_window`. No eligible window: stop.
4. Load the `synced` dataset and, for each model in `CLIP_MODELS`, its cached
   leave-one-match-out predictions (`run_experiments.load_lomo_predictions`). These are
   out-of-sample: every match was predicted by a model trained on the other six.
5. Choose the model with `choose_clip_model`. No model has the chosen match: stop. If the
   model is not TabPFN, prepare a note for the subtitle that says which model is shown and why.
6. Load the chosen match again in full and call `build_clip_data`.

The cached predictions are not on this machine, so the example shows the early exit.

```python run
empty = Path(tempfile.mkdtemp())
clip, reason = vz.load_clip_inputs(results_dir=empty, data_dir=empty)
print("clip:", clip)
print("reason:", reason.replace(str(empty), "<data_dir>"))
```

The successful call needs the built dataset and `results/cache/` and is therefore only shown,
not run:

```python norun
clip, reason = vz.load_clip_inputs(Path("results"), Path("data"))
print(clip.title)     # Fortuna Düsseldorf vs F.C. Hansa Rostock (J03WOY), 2nd half, 76:39-76:55
print(clip.model)     # tabpfn
print(clip.caption)   # This window: 6 of 9 labelled events detected (same class, ±0.5 s), 0 false alarms; ...
```

The comments are the texts on the committed still `figures/detected_events_still.png`.

**Used by:** `run`.

## ENTRY _report
line: 1860
kind: function

Prints one line that says which file was written and how large it is, in kilobytes (1,024
bytes, rounded).

```python run
import contextlib
import io

tmp = Path(tempfile.mkdtemp())
path = tmp / "example.png"
path.write_bytes(b"x" * 20480)

out = io.StringIO()
with contextlib.redirect_stdout(out):
    vz._report(path)
print(out.getvalue().replace(str(tmp), "<tmp>"))
```

(The example catches the printed line to hide the random name of the temporary directory.)

**Used by:** `run`, after every file it writes.

## ENTRY run
line: 1864
kind: function

Produces all figures. It reads the result files, builds each figure, saves it into
`figures_dir` and prints what it wrote.

**Inputs.** `results_dir`: where the `*.json` result files are. `figures_dir`: where the images
go. `data_dir`: where the cached matches and the dataset are (needed only for the clip).
`only`: one name from `FIGURE_NAMES` to build just that output, or `None` for all.

**How it works.**

1. `load_results(results_dir)` reads the JSON files; a missing file becomes `None`.
2. The five static figures are built and saved with `save_figure`, in this order:
   `learning_curve`, `results_overview`, `label_variants`, `confusion`, `paired_difference`.
   Each figure function copes with missing input by drawing an explanatory placeholder.
3. For the clip (`only` is `None` or `"detected_events"`): `load_clip_inputs`. If it returns no
   clip, print "detected_events: skipped (reason)" and stop. Otherwise print the chosen window,
   write the GIF with `make_clip_gif` and the still with `save_clip_still`.

**Returns** 0 in every case.

The example writes into a temporary directory and points `data_dir` at an empty one, so the
clip is skipped.

```python run
import contextlib
import io

tmp = Path(tempfile.mkdtemp())
out = io.StringIO()
with contextlib.redirect_stdout(out):
    code = vz.run(Path("results"), tmp / "figures", tmp / "no_data")
print(out.getvalue().replace(str(tmp), "<tmp>"), end="")
print("return value:", code)

same = [(tmp / "figures" / f"{name}.png").read_bytes() == Path(f"figures/{name}.png").read_bytes()
        for name in vz.FIGURE_NAMES[:5]]
print("byte-identical to the committed figures/*.png:", same)
```

The files are written without timestamps, so the same result files give the same bytes; the
last line compares the five new files with the committed ones.

**Used by:** `main`.

**Watch out:** a real call with `figures_dir=Path("figures")` overwrites the committed figures.

## ENTRY main
line: 1901
kind: function

The command-line entry point of the module, behind `make figures`. It parses four options and
calls `run`.

| Option | Default | Meaning |
| --- | --- | --- |
| `--results-dir` | `results` | directory with the result JSON files |
| `--figures-dir` | `figures` | output directory |
| `--data-dir` | `data` | cached matches and dataset, for the clip |
| `--only` | all | one of `learning_curve`, `results_overview`, `label_variants`, `confusion`, `paired_difference`, `detected_events` |

```bash
python -m tracking_events.visualize                    # everything, into figures/
python -m tracking_events.visualize --only confusion   # one figure
```

`argv` is the list of arguments; `None` means the real command line. The return value is the
exit code, always 0 unless the arguments are invalid.

```python run
import contextlib
import io

tmp = Path(tempfile.mkdtemp())
out = io.StringIO()
with contextlib.redirect_stdout(out):
    code = vz.main(["--results-dir", "results", "--figures-dir", str(tmp), "--only", "confusion"])
print(out.getvalue().replace(str(tmp), "<tmp>"), end="")
print("exit code:", code)

try:
    vz.main(["--only", "pitch"])
except SystemExit as e:
    print("unknown figure name -> argparse exits with code", e.code)
```

**Used by:** `python -m tracking_events.visualize` (the last two lines of the module) and the
`figures` target of the Makefile.

**Watch out:** without `--figures-dir` it writes into `figures/` and replaces the committed
files.
