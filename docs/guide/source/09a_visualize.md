# MODULE src/tracking_events/visualize.py

This module turns the stored result files into the pictures under `figures/`. It computes no new
score: every number is read from `results/*.json` as stored, and the only arithmetic is the mean
and spread over the learning-curve repeats. Missing models, stages or repeats are left out and
named in a "Partial results" footnote, so the figures can be drawn at any point of an unfinished
run.

| Output in `figures/` | Built by | Reads |
| --- | --- | --- |
| `learning_curve.png` | `learning_curve_figure` | `learning_curve.json` |
| `results_overview.png` | `results_overview_figure` | `lomo_metrics.json` |
| `label_variants.png` | `label_variants_figure` | `lomo_metrics.json`, `candidate_recall.json` |
| `confusion.png` | `confusion_figure` | `lomo_metrics.json` |
| `paired_difference.png` | `paired_difference_figure` | `lomo_metrics.json`, `learning_curve.json` |
| `detected_events.gif`, `detected_events_still.png` | `make_clip_gif`, `save_clip_still` | labelled events, tracking, cached predictions |

The code has five layers:

1. **Loading.** `load_results` reads the JSON files into a `Results` object (`None` for a missing file).
2. **Plain data ("specs").** Functions that return tables, lists and strings and draw nothing, so
   tests can check them without rendering: `learning_curve_points`, `select_complete_repeats`,
   `summarise_points`, `candidate_recall_table`, `curve_paired_points`, the tick-label helpers
   (`_rows_ticks`, `_group_labels`) and the footnote helpers (`_lomo_partial_notes`, `_coverage_notes`).
3. **Drawing.** Each public `*_figure` function switches on the shared style (`_style`) and calls
   its private twin `_*_figure`, which lays out the panels with `_curve_panel`, `_bar_groups`,
   `_draw_interval`, `_titles` and `_footnote`. Figures are returned, not saved.
4. **Clip.** `select_clip_window` picks a 16 s passage by rule, `build_clip_data` collects tracking
   and events, `ClipRenderer` draws one frame, `make_clip_gif` writes the animation.
   `load_clip_inputs` does the disk reading for this.
5. **Command line.** `main` parses the arguments and `run` saves everything with `save_figure`:

```bash
python -m tracking_events.visualize                         # all figures (make figures)
python -m tracking_events.visualize --only learning_curve   # one of FIGURE_NAMES
```

Constants to know: `MODEL_ORDER = ("rules", "xgboost", "tabpfn", "tabpfn_full")` fixes the order
of models everywhere, `MODEL_COLORS`, `MODEL_LABELS` and `MODEL_MARKERS` give each model one
colour, name and marker in every figure, `PLAN_REPEATS = 10` is the number of learning-curve
repeats a full run has, `_ALL = -1` stands for the training size "all rows", and figures are
12 inches wide at `DPI = 150` (1,800 pixels).

## SETUP

The examples read the committed result files and use three small helpers: `axes` makes an empty
figure for the drawing helpers, `block` makes a hand-made *model block* (the dict that
`lomo_metrics.json` stores for one model), `tiny_curve` makes a hand-made `learning_curve.json`
with three training-row sizes (100, 1,000, all) and two training-match sizes (1, 2), and
`show_text` prints a long figure text re-wrapped to the page width.

```python run
import tempfile
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
from tracking_events import visualize as vz

pd.set_option("display.width", 110)

res = vz.load_results(Path("results"))  # the committed result files, read only
lomo, curve = res.lomo, res.curve  # contents of lomo_metrics.json and learning_curve.json


def axes(width=5.0, height=2.6):
    """An empty figure with one axes in the module's style, for the drawing helpers."""
    with vz._style():
        fig = vz._new_figure(width, height, dpi=70)
        return fig, fig.add_subplot()


def block(f1, done=7, missing=()):
    """A model block: pass F1 = f1, the other scores derived from it, 7 folds unless said."""
    def pc(v, n):
        return {"f1": round(v, 2), "f1_ci95": [round(v - 0.04, 2), round(v + 0.03, 2)],
                "support": n}
    return {
        "n_folds_done": done, "folds_missing": list(missing),
        "candidate": {"macro_f1": round(f1 - 0.25, 2), "n": 1000,
                      "macro_f1_ci95": [round(f1 - 0.28, 2), round(f1 - 0.23, 2)],
                      "per_class": {"no_event": pc(f1, 600), "pass": pc(f1, 300),
                                    "shot": pc(f1 - 0.2, 10), "other": pc(0.1, 90)}},
        "end_to_end": {"macro_f1": round(f1 - 0.35, 2), "n_events": 450, "tolerance_s": 0.5,
                       "macro_f1_ci95": [round(f1 - 0.38, 2), round(f1 - 0.33, 2)],
                       "per_class": {"pass": pc(f1 - 0.02, 320), "shot": pc(f1 - 0.25, 12),
                                     "other": pc(0.05, 118)}},
    }


def tiny_curve(repeats=3, models=("rules", "xgboost", "tabpfn")):
    """A learning_curve.json with made-up scores; one match has about 2,400 candidate rows."""
    start = {"rules": 0.50, "xgboost": 0.40, "tabpfn": 0.44}  # macro F1 at 100 rows
    gain = {"rules": 0.0, "xgboost": 0.08, "tabpfn": 0.07}  # gained per tenfold more rows
    rows = []
    for model in models:
        for rep in range(repeats):
            for cname, sizes in (("rows", [100, 1000, None]), ("matches", [1, 2])):
                for s in sizes:
                    n = (s or 4700 + 10 * rep) if cname == "rows" else 2400 * s - 100 * rep
                    f1 = start[model] + gain[model] * np.log10(n / 100) + (0, 0.06, -0.03)[rep % 3]
                    rows.append({"model": model, "curve": cname, "repeat": rep, "size": s,
                                 "n_train_rows": n, "n_train_matches": 2 if cname == "rows" else s,
                                 "macro_f1": round(f1, 3), "f1_pass": round(f1 + 0.3, 3)})
    return {"repeats_planned": repeats, "tabpfn_context_cap": 3000,
            "sizes": {"rows": [100, 1000, None], "matches": [1, 2]},
            "variants": {"synced": {"rows": rows}}}


def show_text(text, width=100):
    """Print a figure text (title, footnote) re-wrapped to the page width."""
    for note in text.replace("\n  ", " ").split("\n"):
        print(textwrap.fill(note, width, subsequent_indent="    "))
```

## ENTRY _style
line: 181
kind: function

A context manager that switches matplotlib to the module's look for the duration of a `with`
block and restores the previous settings afterwards. The look is the dict `_RC`: 9 pt DejaVu Sans,
no top and right axis lines, left-aligned titles, legends without a frame, white backgrounds.
Because the settings are applied temporarily, importing this module does not change the plots of
any other code in the same process.

```python run
import matplotlib

keys = ["font.size", "axes.spines.top", "legend.frameon"]
print("before:", {k: matplotlib.rcParams[k] for k in keys})
with vz._style():
    print("inside:", {k: matplotlib.rcParams[k] for k in keys})
print("after :", {k: matplotlib.rcParams[k] for k in keys})
```

Matplotlib reads most of these settings at the moment an axes or a text is created, so the
drawing code has to run inside the block; styling a finished figure afterwards has no effect.

**Used by:** every public figure function (`learning_curve_figure`, `results_overview_figure`,
`label_variants_figure`, `confusion_figure`, `paired_difference_figure`), `save_figure`,
`ClipRenderer.__init__`, `ClipRenderer.rgb` and `save_clip_still`.

## ENTRY _new_figure
line: 186
kind: function

Creates an empty matplotlib `Figure` of the given size in inches with a white background and
attaches an Agg canvas to it. Agg is matplotlib's renderer that draws into memory, so the figure
can be saved or turned into pixels without a display. The figure is built directly from the
`Figure` class and never registered with `matplotlib.pyplot`, so nothing has to be closed
afterwards and no global "current figure" exists.

```python run
import matplotlib.pyplot as plt

fig = vz._new_figure(12.0, 6.2)
print("size in inches:", fig.get_size_inches(), "| dpi:", fig.dpi)
print("size in pixels:", fig.canvas.get_width_height())
print("canvas        :", type(fig.canvas).__name__, "| axes so far:", len(fig.axes))
print("figures pyplot knows about:", plt.get_fignums())
```

12 inches at the default `DPI = 150` give the 1,800 pixel width of the committed figures.

**Used by:** the five private figure builders (`_learning_curve_figure`,
`_results_overview_figure`, `_label_variants_figure`, `_confusion_figure`,
`_paired_difference_figure`) and `ClipRenderer.__init__`.

## ENTRY save_figure
line: 192
kind: function

Writes a figure to a PNG file and returns the file size in bytes. It creates the target directory
if needed, saves on a white background inside the module style, and removes the "Software"
metadata field that matplotlib normally stores (it contains the matplotlib version). With no
version string and no timestamp in the file, the same figure always gives the same bytes, so a
committed figure only changes in git when its content changes.

```python run
from PIL import Image

tmp = Path(tempfile.mkdtemp())
fig, ax = axes(3, 2)
ax.plot([0, 1, 2], [0.5, 0.7, 0.6])

size_a = vz.save_figure(fig, tmp / "new_dir" / "a.png")
size_b = vz.save_figure(fig, tmp / "new_dir" / "b.png")
print("returned size      :", size_a, "bytes")
print("size on disk       :", (tmp / "new_dir" / "a.png").stat().st_size, "bytes")
print("two saves identical:", (tmp / "new_dir" / "a.png").read_bytes()
      == (tmp / "new_dir" / "b.png").read_bytes())
with Image.open(tmp / "new_dir" / "a.png") as im:
    print("image              :", im.format, im.size, "| metadata keys:", sorted(im.info))
```

The 3 x 2 inch figure becomes 450 x 300 pixels: the `dpi` argument (default 150) decides the
resolution, whatever dpi the figure was created with. The only metadata left is the resolution.

**Used by:** `run` (the five result figures) and `save_clip_still`; the tests use it to render
every figure.

## ENTRY figure_text
line: 200
kind: function

Collects every piece of text that a figure shows and returns it as one string, one piece per
line: figure-level texts (title, subtitle, footnote), legend entries, and per axes the titles,
axis labels, free texts and tick labels. Empty strings are skipped. It exists so that tests can
check what a figure says ("does the footnote mention the missing model?") without comparing
pixels.

```python run
fig, ax = axes()
ax.plot([100, 1000], [0.46, 0.58], label="XGBoost")
ax.set_xticks([100, 1000], ["100", "1,000"])
ax.set_yticks([0.4, 0.6])
ax.set_title("(a) Macro F1")
ax.set_xlabel("Training rows")
ax.legend()
ax.text(300, 0.5, "capped here")
fig.text(0.01, 0.01, "Partial results: 3 of 10 planned repeats.")

print(vz.figure_text(fig))
```

On the real overview figure it shows that the committed run was complete:

```python run
text = vz.figure_text(vz.results_overview_figure(lomo))
print("pieces of text:", len(text.splitlines()))
print("'Partial results' in the figure:", "Partial results" in text)
```

**Used by:** `tests/test_visualize.py` only. No figure is built from it.

**Watch out:** a text that contains line breaks (a wrapped footnote, a two-line tick label) comes
back with those line breaks, so one piece can span several lines of the result.

## ENTRY _wrap
line: 216
kind: function

Wraps each string of a list to at most `width` characters and joins everything with line breaks.
A continuation line starts with two spaces, so the reader can see where a new note begins. An
empty string stays an empty line.

```python run
lines = ["Error bars: bootstrap 95% interval over match halves; numbers above bars: pass F1.",
         "",
         "Short note."]
print(vz._wrap(lines, 40))
```

The first note needs three lines, the second and third of them indented.

**Used by:** `_footnote` (width 190 characters) and `ClipRenderer._build` (the subtitle of the
clip, width 115).

## ENTRY _footnote
line: 223
kind: function

Puts the footnote of a figure in its bottom-left corner: the given notes, each wrapped with
`_wrap` to `width_chars` characters, as small grey text (7.5 pt). The position is given in figure
fractions: `x = 0.012` and `y` (default 0.012) is the bottom edge of the text block.

```python run
fig, ax = axes()
vz._footnote(fig, ["Band = mean ± 1 std over repeats (ddof 1).",
                   "Partial results: rows curve: 3 of 10 planned repeats."], width_chars=40)
t = fig.texts[0]
print(t.get_text())
print()
print("position:", t.get_position(), "| font size:", t.get_fontsize(), "| colour:", t.get_color())
```

The picture in the `_titles` entry shows a footnote in place.

**Used by:** the five private figure builders, each with its list of explanatory notes followed
by the "Partial results" line from `_partial_line`.

**Watch out:** the footnote does not reserve space. Each figure builder leaves room for it by
setting the bottom margin of its panels.

## ENTRY _titles
line: 228
kind: function

Writes the heading of a figure in its top-left corner: a bold 13 pt title and, below it, a grey
9.5 pt subtitle. `top` is the height of the title's upper edge as a fraction of the figure
height; the subtitle starts 0.045 of the figure height lower.

The example builds the frame that every result figure shares: heading, footnote, and a panel
that has nothing to show yet (`_empty_panel`).

```python run
fig, ax = axes(7.5, 5.0)
with vz._style():
    fig.subplots_adjust(top=0.78, bottom=0.25)
    vz._titles(fig, "Event detection from tracking data: F1 per class",
               "7 matches, each predicted by models trained on the other six.")
    vz._footnote(fig, ["Error bars: bootstrap 95% interval.",
                       "Partial results: lomo_metrics.json not available."], y=0.03)
    vz._empty_panel(ax, "no LOMO results yet")

for t in fig.texts:
    x, y = t.get_position()
    print(f"y = {y:.3f}  size {t.get_fontsize():>4}  {t.get_fontweight():>6}  {t.get_text()[:48]!r}")
show_figure(fig)
```

**Used by:** the five private figure builders.

**Watch out:** the gap of 0.045 between title and subtitle is a share of the figure height. It
suits the real figures (5.3 to 8.6 inches tall); on a much shorter figure the two lines overlap.

## ENTRY _empty_panel
line: 233
kind: function

Writes a grey message in the middle of an axes, on a white rounded box, to say why the panel has
no data. The figures are meant to be drawn during an unfinished run, and an empty panel with a
reason is clearer than a blank one. The position is (0.5, 0.5) in axes fractions, so the message
is centred whatever the axis limits are.

```python run
fig, ax = axes()
ax.set_xlim(70, 20000)
vz._empty_panel(ax, "no LOMO results yet")
t = ax.texts[0]
print("text     :", repr(t.get_text()))
print("position :", t.get_position(), "in axes fractions, aligned", t.get_ha(), "/", t.get_va())

fig = vz.results_overview_figure(None)  # no lomo_metrics.json at all
print("panels of the real figure showing the message:",
      sum(t.get_text() == "no LOMO results yet" for ax in fig.axes for t in ax.texts))
```

The picture in the `_titles` entry shows such a panel.

**Used by:** `_learning_curve_figure`, `_results_overview_figure`, `_label_variants_figure`,
`_confusion_figure` and `_paired_difference_figure`.

## ENTRY _fmt_int
line: 239
kind: function

Formats a number as a whole number with thousands separators, for labels such as "5,713 rows".
Floats are rounded to the nearest integer first.

```python run
for n in [16261, 13946.2, 3000.0, 999.5, 2.5, 3.5]:
    print(f"_fmt_int({n!r:>7}) -> {vz._fmt_int(n)!r}")
```

**Used by:** tick labels (`_rows_ticks`, `_group_labels`), the notes of `_coverage_notes`, and the
titles, legends and footnotes built in `_learning_curve_figure`, `_results_overview_figure`,
`_confusion_figure` and `_paired_difference_figure`.

**Watch out:** rounding uses `np.rint`, which sends exact halves to the even neighbour: 2.5
becomes 2 and 3.5 becomes 4.

## ENTRY _plural
line: 243
kind: function

Returns a count with its noun, adding an "s" unless the count is exactly 1. It keeps figure
texts from saying "1 repeats".

```python run
for n in [0, 1, 2, 10]:
    print(vz._plural(n, "repeat"))
print(vz._plural(1, "false alarm"))
```

**Used by:** `_learning_curve_figure._reps` (subtitle of the learning-curve figure) and
`ClipData.caption`.

**Watch out:** it only appends "s", so it suits regular nouns ("repeat", "false alarm") and
would turn "match" into "matchs".

## ENTRY _partial_line
line: 253
kind: function

Turns a list of notes about missing results into the last line of a footnote: one sentence that
starts with "Partial results:" and lists the notes separated by semicolons. With no notes it
returns an empty list, so a complete run gets no such line. The result is a list (of zero or one
string) so that callers can splice it into their list of footnote lines with `*`.

```python run
print(vz._partial_line(["TabPFN (full context) not yet run", "rows curve: 3 of 10 planned repeats"]))
print(vz._partial_line([]))
```

**Used by:** the five private figure builders, at the end of their footnotes. The tests look for
the words "Partial results" to tell complete from incomplete figures.

## ENTRY Results
line: 263
kind: class

A plain container for the contents of the four result files a run writes. Each field holds the
parsed JSON of one file as a dict, or `None` when the file is missing or unreadable. Nothing is
validated or computed here.

| Field | File in `results/` | Content |
| --- | --- | --- |
| `lomo` | `lomo_metrics.json` | Leave-one-match-out scores: every match is predicted by models trained on the other six. Per label variant and model. |
| `curve` | `learning_curve.json` | Learning curves: scores for growing training sets, one record per model, size and repeat. |
| `recall` | `candidate_recall.json` | How many labelled events have a detected ball touch nearby, per label clock. |
| `run_config` | `run_config.json` | Versions, seeds and settings of the run. |

```python run
for name in ("lomo", "curve", "recall", "run_config"):
    content = getattr(res, name)
    print(f"{name:10} {type(content).__name__} with {len(content):>2} keys, e.g. {list(content)[:3]}")

nothing = vz.Results(lomo=None, curve=None, recall=None, run_config=None)
print("no result file at all:", nothing)
```

**Used by:** `load_results` builds it and `run` hands its fields to the figure functions. No
figure reads `run_config`; it is loaded for completeness.

**Watch out:** `readme_tables.py` has its own, different class with the same name.

## ENTRY _read_json
line: 270
kind: function

Reads one JSON file and returns its content as a dict. A missing file and a file that cannot be
parsed (for example one that is being written at this moment) both give `None`, with no
exception. That is what lets the figures be drawn while a run is still producing its results.

```python run
tmp = Path(tempfile.mkdtemp())
(tmp / "good.json").write_text('{"variants": {}, "seed": 0}')
(tmp / "broken.json").write_text('{"variants": {')

for name in ("good.json", "broken.json", "missing.json"):
    print(f"{name:13} -> {vz._read_json(tmp / name)}")
```

**Used by:** `load_results`, once per result file.

**Watch out:** only invalid JSON and read errors are caught. A valid JSON file whose top level is
a list of numbers would raise in the conversion to `dict`. The result files of this project all
have an object at the top level.

## ENTRY load_results
line: 279
kind: function

Reads the four result files of a run from one directory into a `Results` object. Files that are
missing or unreadable become `None`, so the call never fails because a stage has not run yet.

```python run
real = vz.load_results(Path("results"))
print("committed results:", {name: value is not None for name, value in vars(real).items()})

tmp = Path(tempfile.mkdtemp())  # a run that has only finished its first stage
(tmp / "lomo_metrics.json").write_text('{"variants": {}}')
(tmp / "learning_curve.json").write_text("{half written")
part = vz.load_results(tmp)
print("unfinished run   :", {name: value is not None for name, value in vars(part).items()})
print("its lomo content :", part.lomo)
```

**Used by:** `run`, the function behind the command line. `readme_tables.py` has its own
`load_results` and does not use this one.

## ENTRY _variant_models
line: 289
kind: function

Returns the model blocks of one label variant from `lomo_metrics.json`, as a dict from model name
to block, always in the order of `MODEL_ORDER` (rules, XGBoost, TabPFN, TabPFN full context). A
*label variant* is one of the two ways the event labels were timed: `synced` (passes and shots
moved onto the kick, the primary one) and `rawclock`. A *model block* is everything stored for
one model: folds done, candidate-level and end-to-end scores. Models that are not in
`MODEL_ORDER` are dropped; a missing file or variant gives an empty dict.

```python run
print("synced   :", list(vz._variant_models(lomo, "synced")))
print("rawclock :", list(vz._variant_models(lomo, "rawclock")))
show_text("keys of one block: " + ", ".join(vz._variant_models(lomo, "synced")["tabpfn"]))

hand = {"variants": {"synced": {"models": {
    "tabpfn": {"n_folds_done": 7}, "catboost": {"n_folds_done": 7}, "rules": {"n_folds_done": 7}}}}}
print("hand-made :", vz._variant_models(hand, "synced"))
print("no file   :", vz._variant_models(None, "synced"))
print("no variant:", vz._variant_models(hand, "rawclock"))
```

In the hand-made input `rules` comes out first although it was stored last, and the unknown
`catboost` is gone. The fixed order is what keeps bars and legends in the same order in every
figure.

**Used by:** `_lomo_partial_notes`, `_results_overview_figure`, `_label_variants_figure` and
`_confusion_figure`.

## ENTRY _metric
line: 296
kind: function

Looks up one F1 score and its stored 95% interval in a model block. `level` is `"candidate"`
(every detected ball touch is classified, four classes) or `"end_to_end"` (every labelled event
has to be found, three classes). `cls` is a class name, or `None` for macro F1, the unweighted
mean of the per-class F1 scores. It returns the pair `(point, ci95)`, where `ci95` is
`[low, high]`. Anything that is not stored comes back as `None`; the function never raises on a
missing key.

```python run
tabpfn = vz._variant_models(lomo, "synced")["tabpfn"]
print("candidate, pass   :", vz._metric(tabpfn, "candidate", "pass"))
print("candidate, macro  :", vz._metric(tabpfn, "candidate", None))
print("end to end, shot  :", vz._metric(tabpfn, "end_to_end", "shot"))
print("end to end, no_event (not an event class):", vz._metric(tabpfn, "end_to_end", "no_event"))
print("empty block       :", vz._metric({}, "candidate", "pass"))
```

The numbers are the ones in `lomo_metrics.json`: per-class values sit under
`<level>.per_class.<class>.f1` and `.f1_ci95`, macro values under `<level>.macro_f1` and
`.macro_f1_ci95`.

**Used by:** `_bar_groups` (results overview) and `_label_variants_figure`.

## ENTRY _ci_ok
line: 306
kind: function

Says whether a stored interval can be drawn: it must be a pair and neither end may be `None`.
The check guards every interval drawn in the figures, because a score without a bootstrap
interval is stored as `None` or `[None, None]`.

```python run
for ci in ([0.89, 0.91], None, [None, None], [0.89, None], [0.89], (0.2, 0.3)):
    print(f"{str(ci):14} -> {vz._ci_ok(ci)}")
```

**Used by:** `_bar_groups`, `_label_variants_figure` and `_paired_difference_figure`.

## ENTRY _draw_interval
line: 310
kind: function

Draws one stored interval `[low, high]` as a thin line on an axes, with optional end caps.
`pos` is where the line sits on the other axis. With `vertical=True` the line runs from `low` to
`high` in y at `x = pos` (bars); with `vertical=False` it runs in x at `y = pos` (dot plots).
`cap` is half the length of the end caps, in data units; 0 means no caps. `gid` is a name tag
stored on the line so that tests can find it again.

The interval is drawn exactly as stored. The usual matplotlib error bar is defined relative to
the point ("point minus 0.02, plus 0.03") and cannot show an interval that does not contain its
point. That happens with bootstrap intervals now and then, and this function shows it honestly.

```python run
fig, ax = axes(5.0, 2.6)
with vz._style():
    ax.bar([0, 1], [0.90, 0.50], width=0.6, color=["#0072B2", "#D55E00"])
    vz._draw_interval(ax, 0, [0.88, 0.93], vertical=True, cap=0.08, gid="ci:inside")
    vz._draw_interval(ax, 1, [0.60, 0.70], vertical=True, cap=0.08, gid="ci:outside")
    ax.set_xticks([0, 1], ["point 0.90\ninterval 0.88 to 0.93", "point 0.50\ninterval 0.60 to 0.70"])
    ax.set_ylim(0, 1)
    fig.subplots_adjust(bottom=0.25)

for coll in ax.collections:
    if coll.get_gid():
        (x0, y0), (x1, y1) = coll.get_segments()[0]
        print(f"{coll.get_gid():11} line from (x={x0:g}, y={y0:g}) to (x={x1:g}, y={y1:g})")
show_figure(fig)
```

The right bar ends at 0.50, below its interval, and the interval is still drawn from 0.60 to
0.70.

**Used by:** `_bar_groups` (vertical, on bars), `_label_variants_figure` (horizontal) and
`_paired_difference_figure` (horizontal for the leave-one-match-out differences, vertical for
mean ± 1 std on the learning-curve panels).

**Watch out:** only the main line gets the `gid`; the two caps are separate, untagged lines.

## ENTRY _fold_note
line: 332
kind: function

Writes a short note for a model whose leave-one-match-out run is unfinished, for example
"XGBoost 5 of 7 folds". A *fold* is one held-out match. The model block stores how many folds are
done (`n_folds_done`) and which are missing (`folds_missing`); the total is their sum. A model
with no missing fold gives `None`, meaning there is nothing to say.

```python run
print(vz._fold_note("xgboost", block(0.85, done=5, missing=["J03WQQ", "J03WR9"])))
print(vz._fold_note("tabpfn", block(0.88)))
print(vz._fold_note("my_model", {"n_folds_done": 1, "folds_missing": ["a", "b"]}))
```

A name without an entry in `MODEL_LABELS` is used as it is.

**Used by:** `_lomo_partial_notes`.

## ENTRY _model_legend_label
line: 341
kind: function

Returns the display name of a model for a legend or panel title, and appends the fold count when
its leave-one-match-out run is unfinished, for example "(3/7 folds)". A reader then sees next to
the colour swatch that this model's bars rest on fewer held-out matches than the others.

```python run
print(vz._model_legend_label("xgboost", block(0.85)))
print(vz._model_legend_label("tabpfn", block(0.88, done=3, missing=["M4", "M5", "M6", "M7"])))
print(vz._model_legend_label("tabpfn_full", None))
```

**Used by:** `_results_overview_figure` (legend) and `_confusion_figure` (panel titles).

## ENTRY _lomo_partial_notes
line: 349
kind: function

Lists what is missing from the leave-one-match-out results of one label variant, as short notes
for the "Partial results" footnote. Two things are reported:

1. **Models not there at all.** `PLANNED_LOMO` says which models a full run scores per variant
   (all four for `synced`; rules, XGBoost and capped TabPFN for `rawclock`). Planned models
   without a block are named in one note "not yet available (variant): ...".
2. **Models with folds missing**, one note each from `_fold_note`. `folds=False` switches these
   off, for a figure that reports them in another way.

`shown` restricts both checks to the models a figure displays, so a figure does not apologise
for a model it would not show anyway. A complete run gives an empty list.

```python run
print("committed results, synced  :", vz._lomo_partial_notes(lomo, "synced"))
print("committed results, rawclock:", vz._lomo_partial_notes(lomo, "rawclock"))

part = {"variants": {"synced": {"models": {
    "rules": block(0.70), "xgboost": block(0.85, done=5, missing=["J03WQQ", "J03WR9"])}}}}
for kwargs in ({}, {"shown": vz.CORE_MODELS}, {"folds": False}):
    print(f"\nunfinished run, synced, {kwargs or 'defaults'}:")
    for note in vz._lomo_partial_notes(part, "synced", **kwargs):
        print("   ", note)
print("\nunfinished run, rawclock:", vz._lomo_partial_notes(part, "rawclock"))
```

With `shown=CORE_MODELS` the full-context TabPFN is no longer reported, because it is not one of
the three core models. The `rawclock` variant is absent from the hand-made input, so all three
of its planned models are named.

**Used by:** `_results_overview_figure` (with `folds=False`, because `_coverage_notes` describes
the missing folds there), `_label_variants_figure` (with `shown=CORE_MODELS`, for both variants)
and `_confusion_figure`.

## ENTRY learning_curve_points
line: 376
kind: function

Turns the learning-curve records of `learning_curve.json` into a table with one row per record.
A *learning curve* shows how a score grows with the amount of training data. The file has two
curves: `rows` (training on 100, 300, 1,000, 3,000 or all candidate rows of six matches) and
`matches` (training on all rows of 1 to 6 matches). Each *repeat* holds out one match for
testing and is one independent run of both curves.

**Returns** a DataFrame with these columns, in the order of the JSON records (empty when the
file, the variant or its records are missing):

| Column | Meaning |
| --- | --- |
| `model`, `curve`, `repeat` | as stored; records of models outside `MODEL_ORDER` are dropped |
| `size_key` | the requested size: rows or matches; `-1` (`_ALL`) where the JSON has `null` = all rows |
| `x` | where the point is plotted: the actual number of training rows (curve `rows`) or of training matches (curve `matches`) |
| `n_train_rows` | actual number of training rows |
| `macro_f1`, `f1_pass` | candidate-level macro F1 and pass F1 on the held-out match |

```python run
tc = tiny_curve(repeats=1, models=("tabpfn",))
print("JSON records (variants.synced.rows):")
print(pd.DataFrame(tc["variants"]["synced"]["rows"], dtype=object).to_string())
print("\nlearning_curve_points:")
print(vz.learning_curve_points(tc).to_string())
```

The record with `size` `None` gets `size_key` -1 and is plotted at its real row count, 4,700. The
two `matches` records are plotted at 1 and 2 and keep their row counts in `n_train_rows`.

On the committed results:

```python run
pts = vz.learning_curve_points(curve)
print("points:", len(pts))
print(pts.groupby(["curve", "model"]).size().unstack())
print(pts.loc[(pts["model"] == "tabpfn") & (pts["repeat"] == 0) & (pts["curve"] == "rows")]
      .to_string(index=False))
```

330 points: 3 models x 10 repeats x (5 row sizes + 6 match sizes).

**Used by:** `_learning_curve_figure` and `_paired_difference_figure`.

## ENTRY CurveSelection
line: 401
kind: class

The result of `select_complete_repeats`: the learning-curve points that will be drawn, together
with a record of what was left out.

| Field | Type | Meaning |
| --- | --- | --- |
| `points` | DataFrame | the rows of `learning_curve_points` that belong to complete, common repeats |
| `repeats` | dict | per curve (`"rows"`, `"matches"`) the sorted repeat numbers that are used |
| `notes` | list of str | one short note per thing that is missing, for the "Partial results" footnote |

```python run
tc = tiny_curve(repeats=2, models=("rules", "xgboost"))  # 2 of 10 repeats, TabPFN not run
pts = vz.learning_curve_points(tc)
sel = vz.select_complete_repeats(pts, tc["sizes"], planned=10)

print(type(sel).__name__)
print("points :", sel.points.shape, "rows x columns, models", sorted(set(sel.points["model"])))
print("repeats:", sel.repeats)
for note in sel.notes:
    print("note   :", note)
```

**Used by:** returned by `select_complete_repeats`, read by `_learning_curve_figure`.

## ENTRY select_complete_repeats
line: 407
kind: function

Decides which learning-curve repeats are drawn, so that every model's line is an average over
the same held-out matches. During an unfinished run, one model may have finished ten repeats and
another three, or a repeat may lack its largest training size. Averaging whatever exists would
compare models on different test matches. This function keeps only the repeats that are complete
for every model shown and reports everything else in notes.

**Inputs**

- `pts`: the table from `learning_curve_points`.
- `sizes`: the planned sizes per curve, as in the JSON, for example
  `{"rows": [100, 300, 1000, 3000, None], "matches": [1, 2, 3, 4, 5, 6]}` (`None` = all rows).
- `planned`: how many repeats a full run has, or `None` to skip that note.

**Returns** a `CurveSelection` (`points`, `repeats`, `notes`).

**How it works.** For each curve (`rows`, then `matches`) separately:

1. For every model, find the repeats that have a point for every planned size. These are the
   model's *complete* repeats.
2. A model with at least one complete repeat is shown. A model that has points but no complete
   repeat is not shown and gets the note "... has no complete repeat yet".
3. The repeats used are those complete for all shown models (the intersection).
4. Keep the points of the shown models in those repeats. If any points were dropped, a note
   gives their number.
5. A core model (rules, XGBoost, TabPFN) with no point at all gets "... not yet run".
6. If fewer repeats are used than planned, a note says "N of M planned repeats".

The example has three repeats of three models. One record is deleted: TabPFN, rows curve,
repeat 2, size 1,000. The first table shows which sizes each repeat has per model.

```python run
tc = tiny_curve(repeats=3)
tc["variants"]["synced"]["rows"] = [
    r for r in tc["variants"]["synced"]["rows"]
    if not (r["model"] == "tabpfn" and r["curve"] == "rows" and r["repeat"] == 2
            and r["size"] == 1000)]
pts = vz.learning_curve_points(tc)

print("planned sizes:", tc["sizes"], " (None is stored as size_key -1)\n")
have = pts.groupby(["curve", "model", "repeat"])["size_key"].apply(sorted).unstack("repeat")
print(have.to_string())
```

```python run
sel = vz.select_complete_repeats(pts, tc["sizes"], planned=10)
print("repeats used:", sel.repeats)
print("points kept :", len(sel.points), "of", len(pts))
print(sel.points.groupby(["curve", "model"])["repeat"].apply(lambda s: sorted(set(s))).to_string())
for note in sel.notes:
    print("note:", note)
```

On the rows curve, repeat 2 is incomplete for TabPFN, so it is dropped for all three models:
TabPFN's two remaining points of that repeat plus three each of the rules and XGBoost make the
8 points "not shown". The matches curve is untouched and uses all three repeats.

A model that has not started changes the notes but not the comparison of the others:

```python run
tc = tiny_curve(repeats=2, models=("rules", "xgboost"))
sel = vz.select_complete_repeats(vz.learning_curve_points(tc), tc["sizes"], planned=10)
print("repeats used:", sel.repeats)
for note in sel.notes:
    print("note:", note)

real = vz.select_complete_repeats(vz.learning_curve_points(curve), curve["sizes"], planned=10)
print("\ncommitted results:", real.repeats)
print("notes:", real.notes, "| points:", len(real.points))
```

**Used by:** `_learning_curve_figure`. The README's learning-curve table applies the same rule
in `readme_tables.curve_stats`, with its own code.

**Watch out:** if `sizes` has no entry for a curve, no repeat counts as complete and every model
with points gets the "no complete repeat yet" note for that curve.

## ENTRY summarise_points
line: 450
kind: function

Aggregates the per-repeat points into what the learning-curve figure draws for one score: a mean
per model, curve and training size (the line) and a lower and upper value around it (the shaded
band). This is the only place in the module where numbers are computed and not just read.

**Inputs:** `points` as returned by `select_complete_repeats(...).points`; `metric` is the column
to summarise, `"macro_f1"` or `"f1_pass"`.

**Returns** one row per (model, curve, size) with these columns:

| Column | Meaning |
| --- | --- |
| `model`, `curve`, `size_key` | the group |
| `x` | mean plotting position of the group (for "all rows" the mean actual row count) |
| `mean`, `std`, `min`, `max`, `n` | statistics of the metric over the `n` repeats; `std` is the sample standard deviation (ddof 1) |
| `lo`, `hi` | the band: `mean ± std` with 3 or more repeats, `min` and `max` with exactly 2, and `mean` itself (no band) with 1 |

```python run
pts = pd.DataFrame({
    "model": ["xgboost"] * 3 + ["rules"] * 2 + ["tabpfn"],
    "curve": "rows", "size_key": 100, "x": 100.0, "repeat": [0, 1, 2, 0, 1, 0],
    "macro_f1": [0.5, 0.6, 0.7, 0.4, 0.6, 0.3],
})
print(pts.to_string(index=False))
print()
print(vz.summarise_points(pts, "macro_f1").round(3).to_string(index=False))
```

XGBoost has three repeats: mean 0.6, std 0.1, band 0.5 to 0.7. The rules have two, so the band
is their minimum and maximum, 0.4 to 0.6 (a standard deviation of two values would suggest more
than is known). TabPFN has one repeat: `std` is NaN and `lo = hi = mean`, so no band is drawn.

On the committed results, TabPFN on the rows curve:

```python run
sel = vz.select_complete_repeats(vz.learning_curve_points(curve), curve["sizes"], planned=10)
summ = vz.summarise_points(sel.points, "macro_f1")
print(summ.loc[(summ["model"] == "tabpfn") & (summ["curve"] == "rows")]
      .sort_values("x").round(3).to_string(index=False))
```

Macro F1 rises from 0.50 with 100 training rows to 0.64 with all rows, which are 13,946 rows on
average (`size_key` -1 sorts first in the function's output; the example sorts by `x`).

**Used by:** `_learning_curve_figure`, once per score for the panels and once more to find out
which band rules occur, so that the footnote can name them.

## ENTRY _dodge
line: 467
kind: function

Returns a small sideways offset for one model among those drawn in a panel, so that the dots of
different models at the same training size do not sit on top of each other. The offsets are
whole steps centred on zero: with three models -1, 0 and 1, with two models -0.5 and 0.5.

```python run
models = ["rules", "xgboost", "tabpfn"]
print("three models:", {m: vz._dodge(m, models) for m in models})
print("two models  :", {m: vz._dodge(m, models[1:]) for m in models[1:]})

# how _curve_panel uses the offset d for a dot at 1,000 training rows and at 3 training matches
for m in models:
    d = vz._dodge(m, models)
    print(f"{m:8} d = {d:+.0f}   rows axis: {1000 * 10 ** (0.018 * d):7.1f}   matches axis: {3 + 0.09 * d:.2f}")
```

On the logarithmic rows axis the offset is a factor (about 4% per step), which looks the same
at 100 and at 10,000 rows. On the matches axis it is 0.09 of a match per step.

**Used by:** `_curve_panel`, for the faint single-repeat dots only. Lines and bands are not
shifted.

## ENTRY _curve_panel
line: 472
kind: function

Draws the data of one learning-curve panel: for each model the faint dots of the single repeats,
the shaded band and the line of means with markers. It draws onto an existing axes and sets no
axis scale, ticks or labels; the caller does that.

**Inputs**

- `points`: per-repeat points (`select_complete_repeats(...).points`), used for the dots.
- `summ`: the output of `summarise_points` for the same points and `metric`, used for line and band.
- `curve`: `"rows"` or `"matches"`, which rows of both tables to use.
- `metric`: the score column, `"macro_f1"` or `"f1_pass"`.
- `models`: the models to draw, in drawing order. A model without summary rows is skipped.

**How it works.** Per model, in its colour from `MODEL_COLORS`: (1) a scatter of the repeats,
shifted sideways by `_dodge` and 35% opaque; (2) `fill_between` from `lo` to `hi`, 16% opaque;
(3) the line through the means with the model's marker. Dots and line carry the tag
`model:<name>` (`gid`) so that tests can check the colours.

```python run
sel = vz.select_complete_repeats(vz.learning_curve_points(curve), curve["sizes"], planned=10)
summ = vz.summarise_points(sel.points, "macro_f1")

fig, ax = axes(6.0, 3.0)
with vz._style():
    ax.set_xscale("log")
    vz._curve_panel(ax, sel.points, summ, "rows", "macro_f1", ["rules", "xgboost", "tabpfn"])
    ax.set_xlabel("training rows (log scale)")
    ax.set_ylabel("macro F1")
    ax.legend(loc="lower right")
    fig.subplots_adjust(bottom=0.18)

for line in ax.lines:
    print(f"{line.get_gid():14} line through {len(line.get_xdata())} means, colour {line.get_color()}")
print("other artists:", len(ax.collections), "(a dot cloud and a band per model)")
show_figure(fig)
```

These are the committed results for the rows curve, 10 repeats per point. The rule baseline is
flat because it has only five thresholds to fit; the two learned models gain with more rows.

**Used by:** `_learning_curve_figure`, for each of its four panels.

## ENTRY _rows_ticks
line: 492
kind: function

Computes the x-axis ticks of the "training rows" panels: one tick per planned size, at the
positions and with the labels the reader should see. Numeric sizes sit at their value and are
labelled with thousands separators. The size `None` ("all rows") has no fixed value, because the
number of rows depends on which match is held out; its tick sits at the mean actual row count of
the "all" points and is labelled "all (≈13.9k)". If there are no such points, that tick is left
out.

**Returns** `(positions, labels)`, two lists of equal length.

```python run
sel = vz.select_complete_repeats(vz.learning_curve_points(curve), curve["sizes"], planned=10)
pos, lab = vz._rows_ticks(sel.points, curve["sizes"]["rows"])
print("planned sizes:", curve["sizes"]["rows"])
print("positions    :", pos)
print("labels       :", lab)

tc = tiny_curve()
tp = vz.learning_curve_points(tc)
print("\ntiny curve   :", vz._rows_ticks(tp, [100, 1000, None]))
print("no 'all' points yet:", vz._rows_ticks(tp.loc[tp["size_key"] != -1], [100, 1000, None]))
```

The `\n` in a label is a line break: "all" stands on the first line of the tick label and the
approximate row count below it.

**Used by:** `_learning_curve_figure`.

## ENTRY _matches_ticks
line: 509
kind: function

Computes the x-axis ticks of the "training matches" panels. The positions are the match counts
themselves. Each label carries, on a second line, the mean number of training rows that this
many matches provide, so the reader can relate the two x-axes of the figure ("2 matches are
about 4.7k rows"). A size without points gets the bare number.

**Returns** `(positions, labels)`.

```python run
sel = vz.select_complete_repeats(vz.learning_curve_points(curve), curve["sizes"], planned=10)
pos, lab = vz._matches_ticks(sel.points, curve["sizes"]["matches"])
print("positions:", pos)
for p, l in zip(pos, lab):
    print(f"  tick at {p:g}: {l!r}")

print("no points at all:", vz._matches_ticks(sel.points.iloc[0:0], [1, 2]))
```

**Used by:** `_learning_curve_figure`.

## ENTRY _cap_boundary_matches
line: 518
kind: function

Finds the position on the "training matches" axis from which TabPFN's context cap applies, so
that the figure can shade that region. The *context cap* is a limit of this project: TabPFN is
fitted on at most `cap` training rows (3,000), and a larger training set is cut down to a
class-stratified subsample. On the rows axis the boundary is the cap itself. On the matches axis
it has to be translated, because that axis counts matches and one match has about 2,400
candidate rows.

**How it works.**

1. Take the points of the `matches` curve and compute the mean number of training rows per
   match count.
2. If even the largest mean is at or below the cap, return `None`: nothing is capped.
3. If even the smallest mean is above the cap, return the smallest match count minus 0.5:
   everything is capped, and the boundary sits left of the first tick.
4. Otherwise interpolate linearly between the two match counts whose means enclose the cap.

It also returns `None` when there are no `matches` points.

```python run
sel = vz.select_complete_repeats(vz.learning_curve_points(curve), curve["sizes"], planned=10)
mp = sel.points.loc[sel.points["curve"] == "matches"]
by = mp.groupby("size_key")["n_train_rows"].mean()
print("mean training rows per number of training matches:")
print(by.round(1).to_string())

b = vz._cap_boundary_matches(sel.points, 3000)
print(f"\nboundary for cap 3,000: {b:.3f} matches")
print("by hand: 1 + (3000 - 2371.6) / (4666.2 - 2371.6) =",
      round(1 + (3000 - 2371.6) / (4666.2 - 2371.6), 3))
print("cap 20,000 (never reached) :", vz._cap_boundary_matches(sel.points, 20000))
print("cap 1,000 (always exceeded):", vz._cap_boundary_matches(sel.points, 1000))
print("no points                  :", vz._cap_boundary_matches(sel.points.iloc[0:0], 3000))
```

One match gives 2,372 rows on average and two give 4,666, so 3,000 rows are reached 27% of the
way from 1 to 2. In the figure, everything right of 1.27 matches is shaded: from two training
matches on, TabPFN sees a subsample.

**Used by:** `_learning_curve_figure` and `_paired_difference_figure` (panel c).

**Watch out:** the boundary is based on mean row counts. A single repeat with a large match can
exceed the cap at a match count left of the boundary.

## ENTRY learning_curve_figure
line: 533
kind: function

Builds the figure `learning_curve.png`: how good each model is with little and with much training
data. It is the public entry point; it switches on the module style and hands over to
`_learning_curve_figure`, which does the work.

**Inputs:** `curve` is the parsed `learning_curve.json` (or `None` if the file does not exist);
`variant` is the label variant, `"synced"` by default (the only one the learning curves are
computed for).

**Returns** a matplotlib `Figure`, 12 x 8.6 inches. Nothing is saved; `save_figure` does that.

**What the figure shows.** Four panels: macro F1 over the four classes in the top row, pass F1 in
the bottom row; against the number of training rows (log scale) on the left and the number of
training matches on the right. Per model: a line through the means over the repeats, a band
(mean ± 1 standard deviation) and faint dots for the single repeats. The grey region marks
training sizes above TabPFN's 3,000-row cap, where TabPFN sees only a subsample. The footnote
explains the band, the cap and anything that is missing.

```python run
fig = vz.learning_curve_figure(curve)

tmp = Path(tempfile.mkdtemp())
vz.save_figure(fig, tmp / "learning_curve.png")
print("identical to the committed figures/learning_curve.png:",
      (tmp / "learning_curve.png").read_bytes() == Path("figures/learning_curve.png").read_bytes())
print("subtitle:")
show_text(fig.texts[1].get_text())
print("panels:")
for ax in fig.axes:
    print("   ", ax.get_title("left"))
show_figure(fig, dpi=80)
```

Reading the committed result: with 100 rows the rule baseline is ahead (grey line, panel a);
from 300 rows on the learned models pass it, TabPFN slightly above XGBoost up to 3,000 rows. In
pass F1 (bottom row) both learned models are near 0.9 from the start.

**Used by:** `run` (the command line) and the tests.

## ENTRY _learning_curve_figure
line: 539
kind: function

Lays out and draws the learning-curve figure. It is the body of `learning_curve_figure` and
expects to be called inside `_style()`.

**How it works.**

1. **Settings.** `planned` is `repeats_planned` from the JSON, but at least `PLAN_REPEATS` = 10
   (an unfinished run may report a smaller number for its first pass). `sizes` are the planned
   training sizes (default: rows 100, 300, 1,000, 3,000, all; matches 1 to 6). `cap` is
   `tabpfn_context_cap`.
2. **Data.** `learning_curve_points`, then `select_complete_repeats`. The models drawn are those
   that have points left. The cap is only shown when a TabPFN curve is drawn.
3. **Panels.** A 2 x 2 grid: rows of the grid are the scores (`macro_f1`, `f1_pass`), columns are
   the curves (`rows`, `matches`). Every panel has y from 0 to 1. The rows panels get a log axis
   from 70 to beyond the largest tick, ticks from `_rows_ticks` and shading from the cap to the
   right edge. The matches panels get ticks from `_matches_ticks` and shading from
   `_cap_boundary_matches`. The top panels carry a three-line note at the boundary. A panel
   without points says "no complete learning-curve repeat yet" (`_empty_panel`); otherwise
   `_curve_panel` draws it with the summary from `summarise_points`.
4. **Heading.** The subtitle states the number of repeats (nested helper `_reps`), separately
   for the two curves if they differ, and adds "of 10 planned" when there are fewer.
5. **Legend.** One entry per model drawn, plus the shading if shown.
6. **Footnote.** The band rules that occur in the data, a fixed explanation of the method, the
   shading note, a note if some repeats coincide (`coinciding_sizes`: two repeats that held out
   the same match with the same training set and scores), and the "Partial results" line from
   the selection notes.

The example is an unfinished run: two repeats of the tiny curve, and repeat 1 of TabPFN lacks its
1,000-row point.

```python run
tc = tiny_curve(repeats=2)
tc["variants"]["synced"]["rows"] = [
    r for r in tc["variants"]["synced"]["rows"]
    if not (r["model"] == "tabpfn" and r["repeat"] == 1 and r["size"] == 1000)]
with vz._style():
    fig = vz._learning_curve_figure(tc, "synced")

title, subtitle, footnote = [t.get_text() for t in fig.texts]
show_text(subtitle)
print()
show_text(footnote)
show_figure(fig)
```

On the rows curve only repeat 0 is complete for all three models, so the left panels show single
points joined by a line and no band. The matches curve has both repeats, so the right panels
show the minimum-to-maximum band. The footnote names both band rules and lists what is missing.

**Used by:** `learning_curve_figure` only.

**Watch out:** the sentence "draws nested training subsets from the other six" in the footnote
is fixed text; it is not derived from the input.

## ENTRY _learning_curve_figure._reps
line: 608
kind: nested

A two-line helper inside `_learning_curve_figure` that words the number of repeats for the
subtitle: "1 repeat", "3 repeats", or "no repeat yet" for zero. The parent calls it once when
both curves use the same number of repeats and twice ("... (rows) / ... (matches)") when they
differ.

It cannot be imported, so the example copies its two lines.

```python run
def _reps(n):  # copy of the nested function
    return vz._plural(n, "repeat") if n else "no repeat yet"

for n_rows_rep, n_match_rep in [(10, 10), (1, 2), (0, 3)]:
    if n_rows_rep == n_match_rep:  # the parent's use of it
        nrep = _reps(n_rows_rep)
    else:
        nrep = f"{_reps(n_rows_rep)} (rows) / {_reps(n_match_rep)} (matches)"
    print(f"repeats used: {n_rows_rep:>2} (rows curve), {n_match_rep:>2} (matches curve) -> 'mean over {nrep}'")
```

**Used by:** `_learning_curve_figure`, for the subtitle.

## ENTRY _bar_groups
line: 667
kind: function

Draws the grouped bars of one panel of the results overview: one group per class (or macro F1),
and inside each group one bar per model in the model's colour, with its stored 95% interval and,
for selected groups, the value printed above the bar.

**Inputs**

- `models`: dict from model name to model block, in drawing order (from `_variant_models`).
- `level`: `"candidate"` or `"end_to_end"`, which scores of the block to read (see `_metric`).
- `groups`: the class names in x order; `None` stands for macro F1.
- `show_values_for`: the groups whose bars get their value as text (two decimals).

**How it works.** Group number `gi` is centred at `x = gi`; the macro group is moved 0.35 to the
right to set it apart from the classes. The bars of a group share a width of 0.8. A model with
no stored score for a group leaves a gap. The interval is drawn with `_draw_interval` if
`_ci_ok` accepts it, and the value text sits above the bar or the interval, whichever is higher.
With more than three models the value texts are rotated by 90 degrees to fit.

```python run
models = {"rules": block(0.70), "xgboost": block(0.85), "tabpfn": block(0.88)}
groups = ["pass", "shot", None]

fig, ax = axes(6.0, 2.8)
with vz._style():
    vz._bar_groups(ax, models, "candidate", groups, show_values_for={None, "pass"})
    ax.set_xticks(*vz._group_labels(models, "candidate", groups, 4))
    ax.set_ylim(0, 1.08)
    fig.subplots_adjust(bottom=0.2)

for p in ax.patches:
    print(f"{p.get_gid():14} bar centred at x = {p.get_x() + p.get_width() / 2:5.3f}, "
          f"height {p.get_height():.2f}")
print("value texts:", [t.get_text() for t in ax.texts])
show_figure(fig)
```

The pass group is centred at 0, the shot group at 1 and the macro group at 2.35. Values are
printed for pass and macro F1 only, as requested.

**Used by:** `_results_overview_figure`, for both panels, with `show_values_for={None, "pass"}`.

## ENTRY _reference_block
line: 691
kind: function

Picks the model block that the results overview reads its shared numbers from: the number of
rows or events per class under the bars, the totals in the footnote and the matching tolerance
in the panel title. These numbers are the same for every model that has finished all its folds,
and smaller for a model that has not. So the function returns the block of the model with the
most folds done; on a tie, the model that comes first in `MODEL_ORDER`. It returns a copy, and
an empty dict when there are no models.

```python run
models = {"rules": block(0.70, done=7), "xgboost": block(0.85, done=7),
          "tabpfn": block(0.88, done=3, missing=["M4", "M5", "M6", "M7"])}
ref = vz._reference_block(models)
print("tie between rules and xgboost -> block of rules:", ref == models["rules"])

unfinished = {"rules": block(0.70, done=2), "tabpfn": block(0.88, done=6)}
print("most folds wins -> block of tabpfn:",
      vz._reference_block(unfinished) == unfinished["tabpfn"])
print("no models:", vz._reference_block({}))
```

**Used by:** `_group_labels` and `_results_overview_figure`.

## ENTRY _coverage_notes
line: 700
kind: function

Writes a "Partial results" note for every model whose leave-one-match-out run lacks folds. Such
a model was scored on fewer held-out matches, so its bars rest on fewer candidate rows and
labelled events than the numbers printed under the bars (those come from `_reference_block`).
The note states how many folds are done and how many rows and events the model's scores cover,
read from `candidate.n` and `end_to_end.n_events` of its block. Complete models produce no note.

```python run
models = {"xgboost": block(0.85),
          "tabpfn": block(0.88, done=3, missing=["M4", "M5", "M6", "M7"])}
models["tabpfn"]["candidate"]["n"] = 430
models["tabpfn"]["end_to_end"]["n_events"] = 190

notes = vz._coverage_notes(models)
print(len(notes), "note:")
show_text(notes[0])
print("complete run:", vz._coverage_notes({"xgboost": block(0.85)}))
```

**Used by:** `_results_overview_figure`.

**Watch out:** if a block has `n_events` but no candidate `n`, the note has a closing bracket
without an opening one ("... cover fewer rows, 190 labelled events)"). Blocks written by the
experiment runner always have both.

## ENTRY _group_labels
line: 720
kind: function

Computes the x-axis ticks under the bar groups of the results overview: positions that match
`_bar_groups`, and two-line labels with the class name and its *support*, the number of true
cases of that class. At candidate level the support counts candidate rows, end to end it counts
labelled events. The macro group (`None`) is labelled "macro F1" with the number of classes
passed in as `n_classes`.

Supports are read from the block chosen by `_reference_block`. A class without a stored support
gets its bare name. `no_event` is written "no event".

**Returns** `(positions, labels)`.

```python run
models = vz._variant_models(lomo, "synced")
for level, groups, k in (("candidate", ["pass", "shot", "other", "no_event", None], 4),
                         ("end_to_end", ["pass", "shot", "other", None], 3)):
    pos, lab = vz._group_labels(models, level, groups, k)
    print(level)
    for p, l in zip(pos, lab):
        print(f"   tick at {p:<4g} {l!r}")

print("no models:", vz._group_labels({}, "candidate", ["pass", None], 4))
```

The committed results have 5,713 candidate rows labelled pass, but 6,062 labelled passes end to
end: some passes have no candidate assigned to them and count as misses there.

**Used by:** `_results_overview_figure`.

## ENTRY results_overview_figure
line: 738
kind: function

Builds the figure `results_overview.png`, the main result of the project: F1 per class for every
model under leave-one-match-out evaluation (each of the 7 matches is predicted by models trained
on the other six). It is the public entry point; it switches on the module style and hands over
to `_results_overview_figure`.

**Inputs:** `lomo` is the parsed `lomo_metrics.json` (or `None`); `variant` is the label variant,
`"synced"` by default.

**Returns** a matplotlib `Figure`, 12 x 6.2 inches. Nothing is saved.

**What the figure shows.** Two bar panels. (a) *Candidate level*: every detected ball touch is
classified as pass, shot, other or no event, and F1 is computed over those rows. (b) *End to
end*: every labelled event must be found by a candidate predicted as its class within 0.5 s, so
touches the detector missed count against the model. In each panel the right-most group is
macro F1, the unweighted mean over the classes. Error bars are the stored bootstrap 95%
intervals.

```python run
fig = vz.results_overview_figure(lomo)

tmp = Path(tempfile.mkdtemp())
vz.save_figure(fig, tmp / "results_overview.png")
print("identical to the committed figures/results_overview.png:",
      (tmp / "results_overview.png").read_bytes() == Path("figures/results_overview.png").read_bytes())
show_text(fig.texts[1].get_text())
show_figure(fig, dpi=80)
```

Reading the committed result: passes are detected well by both learned models (F1 about 0.9),
shots have wide intervals because there are only 171 of them, and "other" events are barely
found, which pulls macro F1 down.

**Used by:** `run` (the command line) and the tests.

## ENTRY _results_overview_figure
line: 744
kind: function

Lays out and draws the results overview. It is the body of `results_overview_figure` and expects
to be called inside `_style()`.

**How it works.**

1. Get the model blocks with `_variant_models` and the shared numbers from `_reference_block`.
2. Make two panels with a common y-axis from 0 to 1.08: candidate level with the groups pass,
   shot, other, no event and macro F1; end to end with pass, shot, other and macro F1. The title
   of the second panel quotes the stored matching tolerance ("within 0.5 s").
3. Per panel: `_bar_groups` draws the bars (values printed for pass and macro F1),
   `_group_labels` gives the ticks, and a dotted vertical line separates the macro group. With
   no models the panel says "no LOMO results yet".
4. Heading: the subtitle quotes the number of matches and of labelled shots from
   `variants.<variant>.dataset`.
5. Legend: one swatch per model, labelled by `_model_legend_label`.
6. Footnote: what the error bars are (with `bootstrap.n_boot`), the row and event totals, the
   note on the noisy "other" class, and the "Partial results" line from `_lomo_partial_notes`
   (missing models) plus `_coverage_notes` (models with folds missing).

The example is an unfinished run made by hand: TabPFN has 3 of 7 folds and the full-context
TabPFN has not run.

```python run
part = {"bootstrap": {"n_boot": 1000},
        "variants": {"synced": {
            "dataset": {"n_matches": 7, "events_per_class": {"shot": 12}},
            "models": {"rules": block(0.70), "xgboost": block(0.85),
                       "tabpfn": block(0.88, done=3, missing=["M4", "M5", "M6", "M7"])}}}}
part["variants"]["synced"]["models"]["tabpfn"]["candidate"]["n"] = 430  # rows of its 3 folds
part["variants"]["synced"]["models"]["tabpfn"]["end_to_end"]["n_events"] = 190
with vz._style():
    fig = vz._results_overview_figure(part, "synced")

print("legend:", [t.get_text() for t in fig.legends[0].get_texts()])
print("footnote:")
show_text(fig.texts[2].get_text())
show_figure(fig)
```

The legend marks TabPFN with "(3/7 folds)". The footnote takes its totals (1,000 rows, 450
events) from the reference block, here the rules, and ends with the "Partial results" line: the
missing model, and the smaller coverage of the unfinished one. Every bar that is drawn is still
a stored number.

**Used by:** `results_overview_figure` only.

**Watch out:** the input is not modified, and the tests check this (`test_lomo_input_is_not_modified`).

# TESTS tests/test_visualize.py

The tests build small synthetic result dicts with the same shape as the real JSON files, and a
tiny synthetic match for the clip, then check what the figures say (through `figure_text`), which
artists they contain and that the saved files are valid and deterministic. Nothing is compared
pixel by pixel, and no real result file is read.

- `_per_class` — helper: one per-class score entry (precision, recall, F1, support, interval), with hit and miss counts added for the end-to-end level.
- `_model_block` — helper: a complete model block as in `lomo_metrics.json`, with folds done and missing derived from the list of matches passed in.
- `_paired_entry` — helper: one paired-difference entry (both scores, their difference and its interval).
- `make_paired` — helper: the `paired` section for those of the three model pairs whose two models are both present.
- `make_lomo` — helper: a full synthetic `lomo_metrics.json` with a chosen set of models and, optionally, the `rawclock` variant.
- `make_curve` — helper: a synthetic `learning_curve.json` with a chosen number of repeats and models, including the stored paired differences.
- `make_recall` — helper: a synthetic `candidate_recall.json` with per-match and pooled rows for three clocks, three tolerances and three class groups.
- `_png_ok` — helper: saves a figure with `save_figure` and asserts that the file is a PNG at least 1,500 pixels wide whose size equals the returned size.
- `test_every_figure_renders` — with complete inputs all five figures render to valid PNGs, none contains "Partial results", and the note on the "other" class uses the current wording.
- `test_png_output_is_deterministic` — building and saving the same figure twice gives byte-identical files.
- `test_lomo_figures_handle_partial_results` — with a model missing, the `rawclock` variant missing, folds missing or no file at all, the three LOMO figures still render and say "Partial results" (with "3/7 folds" and the coverage note where folds are missing).
- `test_label_variants_without_recall_file` — without `candidate_recall.json` the label-variants figure renders and its recall panel says that the file is not available.
- `test_candidate_recall_table_reads_pooled_rows` — the recall table keeps only the pooled rows at the requested tolerance for pass and shot: 6 rows for 3 clocks.
- `test_learning_curve_partial` — with 0, 1, 2 or 3 repeats the learning-curve figure renders, reports "N of 10 planned repeats" and names the band rule that applies (none, min-max, ± 1 std).
- `test_learning_curve_none_and_missing_model` — the learning-curve figure renders without any input, names a model that has not run and reports 0 of 10 repeats for an empty curve.
- `test_incomplete_repeats_are_left_out` — removing one TabPFN point of repeat 2 on the rows curve drops repeat 2 there for every model, leaves the matches curve alone and produces a "not shown" note.
- `test_summary_band_rules` — the band is mean ± std with 3 repeats, min to max with 2 and absent with 1.
- `_model_colors_in` — helper: collects, per model, the colours of all lines, collections and patches tagged `model:<name>` in a figure.
- `_model_colors_in.add` — nested helper: records the opaque colours of one tagged artist under its model name.
- `test_model_colours_are_consistent_across_figures` — each model has exactly its `MODEL_COLORS` colour in all five figures, all four models appear, and model colours never coincide with each other or with a class colour.
- `make_frames` — helper: a synthetic tracking frame table for one half at 25 frames per second, optionally with the ball out of play after a given time.
- `make_events` — helper: labelled events of two matches with shots at known times and known numbers of passes before them.
- `test_clip_selection_rule_is_deterministic` — the clip window is the shot with the most passes in its window, ties broken by total events and then by match order; shuffling the events does not change it, a dead ball in the build-up disqualifies a window, and no events give `None`.
- `test_choose_clip_model_falls_back` — the clip uses TabPFN if it has predictions for the match, otherwise XGBoost, then the rules, and `None` if no model has any.
- `make_match` — helper: a synthetic `MatchData` with two players per team, one of them off the pitch (NaN positions).
- `_small_clip` — helper: a one-second `ClipData` with two labelled events and three predictions.
- `test_build_clip_data` — the clip data covers exactly the window, splits players by team, leaves out `no_event` predictions, places markers at the ball position of the nearest frame, and its title names the teams but not the model.
- `test_clip_gif_and_still` — the GIF has the expected number of frames and width, two renderings are byte-identical, and the still image is written.
- `test_clip_gif_reduces_size_until_under_target` — if no setting reaches the target size the smallest attempt is kept, and a result at or above the hard limit raises `RuntimeError`.
- `test_draw_pitch_has_equal_aspect` — the pitch is drawn with equal scaling on both axes and limits that include the whole 105 x 68 m field.
- `test_load_results_tolerates_missing_files` — a broken JSON file and a missing one both load as `None` while the valid file is read.
- `test_main_with_empty_results_dir` — the command line run on an empty results directory exits with 0, still writes the five PNGs and reports the clip as skipped.
- `test_lomo_input_is_not_modified` — building the three LOMO figures leaves the input dict unchanged.
- `test_planned_repeats_never_below_plan` — a file that reports 3 planned repeats is still shown as "3 of 10 planned", and 10 of 10 repeats give no partial note.
- `_segments` — helper: the line segments of all collections in a figure that carry a given `gid` tag.
- `test_intervals_are_drawn_as_stored_even_if_point_is_outside` — an interval of 0.6 to 0.7 around a point of 0.5 is drawn from 0.6 to 0.7 in the overview and in the label-variants figure.
- `test_label_variants_notes_name_only_shown_models` — the label-variants footnote does not mention the full-context TabPFN, which that figure never shows, and says that its axes are zoomed.
- `test_zoom_range` — the zoomed axis range snaps to a 0.05 grid, is at least 0.1 wide, stays inside 0 to 1 and is 0 to 1 for no values.
- `test_learning_curve_singular_and_cap_only_with_tabpfn` — one repeat is worded "1 repeat", and the context-cap shading and its texts appear only when a TabPFN curve is drawn.
- `test_paired_difference_partial` — the paired-difference figure renders with no input, with LOMO results only and with few repeats, names what is missing each time, and shows the stored differences with their sign when complete.
- `test_paired_difference_with_and_without_full_vs_xgboost` — the pair "full-context TabPFN minus XGBoost" is drawn as a third group in that model's colour when present (making the figure taller) and is skipped and named in the footnote when absent.
- `test_clip_caption_counts` — the clip caption counts 1 of 2 labelled events detected and 1 false alarm for the small clip.
- `test_clip_gif_skips_leading_dead_ball_frames` — frames before the ball first comes into play are left out of the GIF.
- `test_model_labels_are_the_readme_names` — the model names used in the figures are the ones the README generator uses.
- `_curve_with_coinciding_repeats` — helper: a 10-repeat curve in which repeats 7, 8 and 9 duplicate repeats 0, 1 and 2 at "all rows" and at 6 matches.
- `_win_labels` — helper: the "wins/n" texts of the paired-difference figure, by their `gid` tag.
- `test_paired_difference_wins_match_the_readme_table` — the win counts printed in the figure equal those of the README table, counting duplicated repeats once (7 instead of 10 distinct splits), and both figures mention coinciding repeats only when there are any.
