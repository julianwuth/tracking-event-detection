# visualize

`src/tracking_events/visualize.py` · Figures and the pitch animation · 78 definitions explained · [back to the guide](README.md)

This module turns the stored result files into the pictures under `figures/`. It computes no new
score: every number is read from `results/*.json` as stored, and the only arithmetic is the mean
and spread over the learning-curve repeats. Missing models, stages or repeats are left out and
named in a "Partial results" footnote, so the figures can be drawn at any point of an unfinished
run.

| Output in `figures/` | Built by | Reads |
| --- | --- | --- |
| `learning_curve.png` | [`learning_curve_figure`](#learning-curve-figure) | `learning_curve.json` |
| `results_overview.png` | [`results_overview_figure`](#results-overview-figure) | `lomo_metrics.json` |
| `label_variants.png` | [`label_variants_figure`](#label-variants-figure) | `lomo_metrics.json`, `candidate_recall.json` |
| `confusion.png` | [`confusion_figure`](#confusion-figure) | `lomo_metrics.json` |
| `paired_difference.png` | [`paired_difference_figure`](#paired-difference-figure) | `lomo_metrics.json`, `learning_curve.json` |
| `detected_events.gif`, `detected_events_still.png` | [`make_clip_gif`](#make-clip-gif), [`save_clip_still`](#save-clip-still) | labelled events, tracking, cached predictions |

The code has five layers:

1. **Loading.** [`load_results`](#load-results) reads the JSON files into a [`Results`](#Results) object (`None` for a missing file).
2. **Plain data ("specs").** Functions that return tables, lists and strings and draw nothing, so
   tests can check them without rendering: [`learning_curve_points`](#learning-curve-points), [`select_complete_repeats`](#select-complete-repeats),
   [`summarise_points`](#summarise-points), [`candidate_recall_table`](#candidate-recall-table), [`curve_paired_points`](#curve-paired-points), the tick-label helpers
   ([`_rows_ticks`](#u-rows-ticks), [`_group_labels`](#u-group-labels)) and the footnote helpers ([`_lomo_partial_notes`](#u-lomo-partial-notes), [`_coverage_notes`](#u-coverage-notes)).
3. **Drawing.** Each public `*_figure` function switches on the shared style ([`_style`](#u-style)) and calls
   its private twin `_*_figure`, which lays out the panels with [`_curve_panel`](#u-curve-panel), [`_bar_groups`](#u-bar-groups),
   [`_draw_interval`](#u-draw-interval), [`_titles`](#u-titles) and [`_footnote`](#u-footnote). Figures are returned, not saved.
4. **Clip.** [`select_clip_window`](#select-clip-window) picks a 16 s passage by rule, [`build_clip_data`](#build-clip-data) collects tracking
   and events, [`ClipRenderer`](#ClipRenderer) draws one frame, [`make_clip_gif`](#make-clip-gif) writes the animation.
   [`load_clip_inputs`](#load-clip-inputs) does the disk reading for this.
5. **Command line.** [`main`](#main) parses the arguments and [`run`](#run) saves everything with [`save_figure`](#save-figure):

```bash
python -m tracking_events.visualize                         # all figures (make figures)
python -m tracking_events.visualize --only learning_curve   # one of FIGURE_NAMES
```

Constants to know: `MODEL_ORDER = ("rules", "xgboost", "tabpfn", "tabpfn_full")` fixes the order
of models everywhere, `MODEL_COLORS`, `MODEL_LABELS` and `MODEL_MARKERS` give each model one
colour, name and marker in every figure, `PLAN_REPEATS = 10` is the number of learning-curve
repeats a full run has, `_ALL = -1` stands for the training size "all rows", and figures are
12 inches wide at `DPI = 150` (1,800 pixels).

## Contents

- [`_style`](#u-style) · function
- [`_new_figure`](#u-new-figure) · function
- [`save_figure`](#save-figure) · function
- [`figure_text`](#figure-text) · function
- [`_wrap`](#u-wrap) · function
- [`_footnote`](#u-footnote) · function
- [`_titles`](#u-titles) · function
- [`_empty_panel`](#u-empty-panel) · function
- [`_fmt_int`](#u-fmt-int) · function
- [`_plural`](#u-plural) · function
- [`_partial_line`](#u-partial-line) · function
- [`Results`](#Results) · class
- [`_read_json`](#u-read-json) · function
- [`load_results`](#load-results) · function
- [`_variant_models`](#u-variant-models) · function
- [`_metric`](#u-metric) · function
- [`_ci_ok`](#u-ci-ok) · function
- [`_draw_interval`](#u-draw-interval) · function
- [`_fold_note`](#u-fold-note) · function
- [`_model_legend_label`](#u-model-legend-label) · function
- [`_lomo_partial_notes`](#u-lomo-partial-notes) · function
- [`learning_curve_points`](#learning-curve-points) · function
- [`CurveSelection`](#CurveSelection) · class
- [`select_complete_repeats`](#select-complete-repeats) · function
- [`summarise_points`](#summarise-points) · function
- [`_dodge`](#u-dodge) · function
- [`_curve_panel`](#u-curve-panel) · function
- [`_rows_ticks`](#u-rows-ticks) · function
- [`_matches_ticks`](#u-matches-ticks) · function
- [`_cap_boundary_matches`](#u-cap-boundary-matches) · function
- [`learning_curve_figure`](#learning-curve-figure) · function
- [`_learning_curve_figure`](#u-learning-curve-figure) · function
  - [`_learning_curve_figure._reps`](#u-learning-curve-figure--u-reps) · nested function
- [`_bar_groups`](#u-bar-groups) · function
- [`_reference_block`](#u-reference-block) · function
- [`_coverage_notes`](#u-coverage-notes) · function
- [`_group_labels`](#u-group-labels) · function
- [`results_overview_figure`](#results-overview-figure) · function
- [`_results_overview_figure`](#u-results-overview-figure) · function
- [`candidate_recall_table`](#candidate-recall-table) · function
- [`_zoom_range`](#u-zoom-range) · function
- [`label_variants_figure`](#label-variants-figure) · function
- [`_label_variants_figure`](#u-label-variants-figure) · function
- [`confusion_figure`](#confusion-figure) · function
- [`_confusion_figure`](#u-confusion-figure) · function
- [`_symmetric_limit`](#u-symmetric-limit) · function
- [`_join_words`](#u-join-words) · function
- [`curve_split_counts`](#curve-split-counts) · function
- [`coinciding_sizes`](#coinciding-sizes) · function
- [`curve_paired_points`](#curve-paired-points) · function
- [`paired_difference_figure`](#paired-difference-figure) · function
- [`_paired_difference_figure`](#u-paired-difference-figure) · function
- [`ClipWindow`](#ClipWindow) · class
- [`select_clip_window`](#select-clip-window) · function
- [`choose_clip_model`](#choose-clip-model) · function
- [`ClipData`](#ClipData) · class
  - [`ClipData.caption`](#ClipData--caption) · method
  - [`ClipData.first_alive`](#ClipData--first-alive) · method
- [`_clock`](#u-clock) · function
- [`build_clip_data`](#build-clip-data) · function
  - [`build_clip_data.located`](#build-clip-data--located) · nested function
- [`draw_pitch`](#draw-pitch) · function
- [`ClipRenderer`](#ClipRenderer) · class
  - [`ClipRenderer.__init__`](#ClipRenderer--u--init) · method
  - [`ClipRenderer._build`](#ClipRenderer--u-build) · method
  - [`ClipRenderer._events_at`](#ClipRenderer--u-events-at) · method
  - [`ClipRenderer._rgba`](#ClipRenderer--u-rgba) · method
  - [`ClipRenderer.draw`](#ClipRenderer--draw) · method
    - [`ClipRenderer.draw.offsets`](#ClipRenderer--draw--offsets) · nested function
  - [`ClipRenderer.rgb`](#ClipRenderer--rgb) · method
- [`write_gif`](#write-gif) · function
- [`ClipResult`](#ClipResult) · class
- [`make_clip_gif`](#make-clip-gif) · function
- [`save_clip_still`](#save-clip-still) · function
- [`load_clip_inputs`](#load-clip-inputs) · function
- [`_report`](#u-report) · function
- [`run`](#run) · function
- [`main`](#main) · function
- [Tests](#tests)

## Setup for the examples in this part of the module

The examples read the committed result files and use three small helpers: `axes` makes an empty
figure for the drawing helpers, `block` makes a hand-made *model block* (the dict that
`lomo_metrics.json` stores for one model), `tiny_curve` makes a hand-made `learning_curve.json`
with three training-row sizes (100, 1,000, all) and two training-match sizes (1, 2), and
`show_text` prints a long figure text re-wrapped to the page width.

```python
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

---

<a id="u-style"></a>

## `_style`

*function, internal helper* · [`visualize.py:181`](../../src/tracking_events/visualize.py#L181)

```python
@contextlib.contextmanager
def _style() -> Iterator[None]:
```

A context manager that switches matplotlib to the module's look for the duration of a `with`
block and restores the previous settings afterwards. The look is the dict `_RC`: 9 pt DejaVu Sans,
no top and right axis lines, left-aligned titles, legends without a frame, white backgrounds.
Because the settings are applied temporarily, importing this module does not change the plots of
any other code in the same process.

```python
import matplotlib

keys = ["font.size", "axes.spines.top", "legend.frameon"]
print("before:", {k: matplotlib.rcParams[k] for k in keys})
with vz._style():
    print("inside:", {k: matplotlib.rcParams[k] for k in keys})
print("after :", {k: matplotlib.rcParams[k] for k in keys})
```

Output:

```text
before: {'font.size': 10.0, 'axes.spines.top': True, 'legend.frameon': True}
inside: {'font.size': 9.0, 'axes.spines.top': False, 'legend.frameon': False}
after : {'font.size': 10.0, 'axes.spines.top': True, 'legend.frameon': True}
```

Matplotlib reads most of these settings at the moment an axes or a text is created, so the
drawing code has to run inside the block; styling a finished figure afterwards has no effect.

**Used by:** every public figure function ([`learning_curve_figure`](#learning-curve-figure), [`results_overview_figure`](#results-overview-figure),
[`label_variants_figure`](#label-variants-figure), [`confusion_figure`](#confusion-figure), [`paired_difference_figure`](#paired-difference-figure)), [`save_figure`](#save-figure),
[`ClipRenderer.__init__`](#ClipRenderer--u--init), [`ClipRenderer.rgb`](#ClipRenderer--rgb) and [`save_clip_still`](#save-clip-still).

---

<a id="u-new-figure"></a>

## `_new_figure`

*function, internal helper* · [`visualize.py:186`](../../src/tracking_events/visualize.py#L186)

```python
def _new_figure(width: float, height: float, dpi: int = DPI) -> Figure:
```

Creates an empty matplotlib `Figure` of the given size in inches with a white background and
attaches an Agg canvas to it. Agg is matplotlib's renderer that draws into memory, so the figure
can be saved or turned into pixels without a display. The figure is built directly from the
`Figure` class and never registered with `matplotlib.pyplot`, so nothing has to be closed
afterwards and no global "current figure" exists.

```python
import matplotlib.pyplot as plt

fig = vz._new_figure(12.0, 6.2)
print("size in inches:", fig.get_size_inches(), "| dpi:", fig.dpi)
print("size in pixels:", fig.canvas.get_width_height())
print("canvas        :", type(fig.canvas).__name__, "| axes so far:", len(fig.axes))
print("figures pyplot knows about:", plt.get_fignums())
```

Output:

```text
size in inches: [12.   6.2] | dpi: 150
size in pixels: (1800, 930)
canvas        : FigureCanvasAgg | axes so far: 0
figures pyplot knows about: []
```

12 inches at the default `DPI = 150` give the 1,800 pixel width of the committed figures.

**Used by:** the five private figure builders ([`_learning_curve_figure`](#u-learning-curve-figure),
[`_results_overview_figure`](#u-results-overview-figure), [`_label_variants_figure`](#u-label-variants-figure), [`_confusion_figure`](#u-confusion-figure),
[`_paired_difference_figure`](#u-paired-difference-figure)) and [`ClipRenderer.__init__`](#ClipRenderer--u--init).

---

<a id="save-figure"></a>

## `save_figure`

*function* · [`visualize.py:192`](../../src/tracking_events/visualize.py#L192)

```python
def save_figure(fig: Figure, path: Path, dpi: int = DPI) -> int:
```

Writes a figure to a PNG file and returns the file size in bytes. It creates the target directory
if needed, saves on a white background inside the module style, and removes the "Software"
metadata field that matplotlib normally stores (it contains the matplotlib version). With no
version string and no timestamp in the file, the same figure always gives the same bytes, so a
committed figure only changes in git when its content changes.

```python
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

Output:

```text
returned size      : 17784 bytes
size on disk       : 17784 bytes
two saves identical: True
image              : PNG (450, 300) | metadata keys: ['dpi']
```

The 3 x 2 inch figure becomes 450 x 300 pixels: the `dpi` argument (default 150) decides the
resolution, whatever dpi the figure was created with. The only metadata left is the resolution.

**Used by:** [`run`](#run) (the five result figures) and [`save_clip_still`](#save-clip-still); the tests use it to render
every figure.

---

<a id="figure-text"></a>

## `figure_text`

*function* · [`visualize.py:200`](../../src/tracking_events/visualize.py#L200)

```python
def figure_text(fig: Figure) -> str:
```

Collects every piece of text that a figure shows and returns it as one string, one piece per
line: figure-level texts (title, subtitle, footnote), legend entries, and per axes the titles,
axis labels, free texts and tick labels. Empty strings are skipped. It exists so that tests can
check what a figure says ("does the footnote mention the missing model?") without comparing
pixels.

```python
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

Output:

```text
Partial results: 3 of 10 planned repeats.
(a) Macro F1
Training rows
capped here
100
1,000
0.4
0.6
XGBoost
```

On the real overview figure it shows that the committed run was complete:

```python
text = vz.figure_text(vz.results_overview_figure(lomo))
print("pieces of text:", len(text.splitlines()))
print("'Partial results' in the figure:", "Partial results" in text)
```

Output:

```text
pieces of text: 53
'Partial results' in the figure: False
```

**Used by:** `tests/test_visualize.py` only. No figure is built from it.

**Watch out:** a text that contains line breaks (a wrapped footnote, a two-line tick label) comes
back with those line breaks, so one piece can span several lines of the result.

---

<a id="u-wrap"></a>

## `_wrap`

*function, internal helper* · [`visualize.py:216`](../../src/tracking_events/visualize.py#L216)

```python
def _wrap(lines: Sequence[str], width: int) -> str:
```

Wraps each string of a list to at most `width` characters and joins everything with line breaks.
A continuation line starts with two spaces, so the reader can see where a new note begins. An
empty string stays an empty line.

```python
lines = ["Error bars: bootstrap 95% interval over match halves; numbers above bars: pass F1.",
         "",
         "Short note."]
print(vz._wrap(lines, 40))
```

Output:

```text
Error bars: bootstrap 95% interval over
  match halves; numbers above bars: pass
  F1.

Short note.
```

The first note needs three lines, the second and third of them indented.

**Used by:** [`_footnote`](#u-footnote) (width 190 characters) and [`ClipRenderer._build`](#ClipRenderer--u-build) (the subtitle of the
clip, width 115).

---

<a id="u-footnote"></a>

## `_footnote`

*function, internal helper* · [`visualize.py:223`](../../src/tracking_events/visualize.py#L223)

```python
def _footnote(fig: Figure, lines: Sequence[str], width_chars: int = 190, y: float = 0.012) -> None:
```

Puts the footnote of a figure in its bottom-left corner: the given notes, each wrapped with
[`_wrap`](#u-wrap) to `width_chars` characters, as small grey text (7.5 pt). The position is given in figure
fractions: `x = 0.012` and `y` (default 0.012) is the bottom edge of the text block.

```python
fig, ax = axes()
vz._footnote(fig, ["Band = mean ± 1 std over repeats (ddof 1).",
                   "Partial results: rows curve: 3 of 10 planned repeats."], width_chars=40)
t = fig.texts[0]
print(t.get_text())
print()
print("position:", t.get_position(), "| font size:", t.get_fontsize(), "| colour:", t.get_color())
```

Output:

```text
Band = mean ± 1 std over repeats (ddof
  1).
Partial results: rows curve: 3 of 10
  planned repeats.

position: (0.012, 0.012) | font size: 7.5 | colour: #555555
```

The picture in the [`_titles`](#u-titles) entry shows a footnote in place.

**Used by:** the five private figure builders, each with its list of explanatory notes followed
by the "Partial results" line from [`_partial_line`](#u-partial-line).

**Watch out:** the footnote does not reserve space. Each figure builder leaves room for it by
setting the bottom margin of its panels.

---

<a id="u-titles"></a>

## `_titles`

*function, internal helper* · [`visualize.py:228`](../../src/tracking_events/visualize.py#L228)

```python
def _titles(fig: Figure, title: str, subtitle: str, top: float = 0.975) -> None:
```

Writes the heading of a figure in its top-left corner: a bold 13 pt title and, below it, a grey
9.5 pt subtitle. `top` is the height of the title's upper edge as a fraction of the figure
height; the subtitle starts 0.045 of the figure height lower.

The example builds the frame that every result figure shares: heading, footnote, and a panel
that has nothing to show yet ([`_empty_panel`](#u-empty-panel)).

```python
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

Output:

```text
y = 0.975  size 13.0    bold  'Event detection from tracking data: F1 per class'
y = 0.930  size  9.5  normal  '7 matches, each predicted by models trained on t'
y = 0.030  size  7.5  normal  'Error bars: bootstrap 95% interval.\nPartial resu'
[figure shown below: 7.5 x 5.0 in]
```

![Figure produced by the example above](img/5b2c713e48431ab6.png)

**Used by:** the five private figure builders.

**Watch out:** the gap of 0.045 between title and subtitle is a share of the figure height. It
suits the real figures (5.3 to 8.6 inches tall); on a much shorter figure the two lines overlap.

---

<a id="u-empty-panel"></a>

## `_empty_panel`

*function, internal helper* · [`visualize.py:233`](../../src/tracking_events/visualize.py#L233)

```python
def _empty_panel(ax: Any, message: str) -> None:
```

Writes a grey message in the middle of an axes, on a white rounded box, to say why the panel has
no data. The figures are meant to be drawn during an unfinished run, and an empty panel with a
reason is clearer than a blank one. The position is (0.5, 0.5) in axes fractions, so the message
is centred whatever the axis limits are.

```python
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

Output:

```text
text     : 'no LOMO results yet'
position : (0.5, 0.5) in axes fractions, aligned center / center
panels of the real figure showing the message: 2
```

The picture in the [`_titles`](#u-titles) entry shows such a panel.

**Used by:** [`_learning_curve_figure`](#u-learning-curve-figure), [`_results_overview_figure`](#u-results-overview-figure), [`_label_variants_figure`](#u-label-variants-figure),
[`_confusion_figure`](#u-confusion-figure) and [`_paired_difference_figure`](#u-paired-difference-figure).

---

<a id="u-fmt-int"></a>

## `_fmt_int`

*function, internal helper* · [`visualize.py:239`](../../src/tracking_events/visualize.py#L239)

```python
def _fmt_int(n: float) -> str:
```

Formats a number as a whole number with thousands separators, for labels such as "5,713 rows".
Floats are rounded to the nearest integer first.

```python
for n in [16261, 13946.2, 3000.0, 999.5, 2.5, 3.5]:
    print(f"_fmt_int({n!r:>7}) -> {vz._fmt_int(n)!r}")
```

Output:

```text
_fmt_int(  16261) -> '16,261'
_fmt_int(13946.2) -> '13,946'
_fmt_int( 3000.0) -> '3,000'
_fmt_int(  999.5) -> '1,000'
_fmt_int(    2.5) -> '2'
_fmt_int(    3.5) -> '4'
```

**Used by:** tick labels ([`_rows_ticks`](#u-rows-ticks), [`_group_labels`](#u-group-labels)), the notes of [`_coverage_notes`](#u-coverage-notes), and the
titles, legends and footnotes built in [`_learning_curve_figure`](#u-learning-curve-figure), [`_results_overview_figure`](#u-results-overview-figure),
[`_confusion_figure`](#u-confusion-figure) and [`_paired_difference_figure`](#u-paired-difference-figure).

**Watch out:** rounding uses `np.rint`, which sends exact halves to the even neighbour: 2.5
becomes 2 and 3.5 becomes 4.

---

<a id="u-plural"></a>

## `_plural`

*function, internal helper* · [`visualize.py:243`](../../src/tracking_events/visualize.py#L243)

```python
def _plural(n: int, word: str) -> str:
```

Returns a count with its noun, adding an "s" unless the count is exactly 1. It keeps figure
texts from saying "1 repeats".

```python
for n in [0, 1, 2, 10]:
    print(vz._plural(n, "repeat"))
print(vz._plural(1, "false alarm"))
```

Output:

```text
0 repeats
1 repeat
2 repeats
10 repeats
1 false alarm
```

**Used by:** [`_learning_curve_figure._reps`](#u-learning-curve-figure--u-reps) (subtitle of the learning-curve figure) and
[`ClipData.caption`](#ClipData--caption).

**Watch out:** it only appends "s", so it suits regular nouns ("repeat", "false alarm") and
would turn "match" into "matchs".

---

<a id="u-partial-line"></a>

## `_partial_line`

*function, internal helper* · [`visualize.py:253`](../../src/tracking_events/visualize.py#L253)

```python
def _partial_line(notes: Sequence[str]) -> list[str]:
```

Turns a list of notes about missing results into the last line of a footnote: one sentence that
starts with "Partial results:" and lists the notes separated by semicolons. With no notes it
returns an empty list, so a complete run gets no such line. The result is a list (of zero or one
string) so that callers can splice it into their list of footnote lines with `*`.

```python
print(vz._partial_line(["TabPFN (full context) not yet run", "rows curve: 3 of 10 planned repeats"]))
print(vz._partial_line([]))
```

Output:

```text
['Partial results: TabPFN (full context) not yet run; rows curve: 3 of 10 planned repeats.']
[]
```

**Used by:** the five private figure builders, at the end of their footnotes. The tests look for
the words "Partial results" to tell complete from incomplete figures.

---

<a id="Results"></a>

## `Results`

*class* · [`visualize.py:263`](../../src/tracking_events/visualize.py#L263)

```python
@dataclass
class Results:
```

A plain container for the contents of the four result files a run writes. Each field holds the
parsed JSON of one file as a dict, or `None` when the file is missing or unreadable. Nothing is
validated or computed here.

| Field | File in `results/` | Content |
| --- | --- | --- |
| `lomo` | `lomo_metrics.json` | Leave-one-match-out scores: every match is predicted by models trained on the other six. Per label variant and model. |
| `curve` | `learning_curve.json` | Learning curves: scores for growing training sets, one record per model, size and repeat. |
| `recall` | `candidate_recall.json` | How many labelled events have a detected ball touch nearby, per label clock. |
| `run_config` | `run_config.json` | Versions, seeds and settings of the run. |

```python
for name in ("lomo", "curve", "recall", "run_config"):
    content = getattr(res, name)
    print(f"{name:10} {type(content).__name__} with {len(content):>2} keys, e.g. {list(content)[:3]}")

nothing = vz.Results(lomo=None, curve=None, recall=None, run_config=None)
print("no result file at all:", nothing)
```

Output:

```text
lomo       dict with  7 keys, e.g. ['description', 'class_names', 'event_classes']
curve      dict with  9 keys, e.g. ['description', 'seed', 'repeats_planned']
recall     dict with 14 keys, e.g. ['variant_tolerance_s', 'offset_tolerance_s', 'candidate_config']
run_config dict with 17 keys, e.g. ['generated_at', 'smoke', 'versions']
no result file at all: Results(lomo=None, curve=None, recall=None, run_config=None)
```

**Used by:** [`load_results`](#load-results) builds it and [`run`](#run) hands its fields to the figure functions. No
figure reads `run_config`; it is loaded for completeness.

**Watch out:** `readme_tables.py` has its own, different class with the same name.

---

<a id="u-read-json"></a>

## `_read_json`

*function, internal helper* · [`visualize.py:270`](../../src/tracking_events/visualize.py#L270)

```python
def _read_json(path: Path) -> dict[str, Any] | None:
```

Reads one JSON file and returns its content as a dict. A missing file and a file that cannot be
parsed (for example one that is being written at this moment) both give `None`, with no
exception. That is what lets the figures be drawn while a run is still producing its results.

```python
tmp = Path(tempfile.mkdtemp())
(tmp / "good.json").write_text('{"variants": {}, "seed": 0}')
(tmp / "broken.json").write_text('{"variants": {')

for name in ("good.json", "broken.json", "missing.json"):
    print(f"{name:13} -> {vz._read_json(tmp / name)}")
```

Output:

```text
good.json     -> {'variants': {}, 'seed': 0}
broken.json   -> None
missing.json  -> None
```

**Used by:** [`load_results`](#load-results), once per result file.

**Watch out:** only invalid JSON and read errors are caught. A valid JSON file whose top level is
a list of numbers would raise in the conversion to `dict`. The result files of this project all
have an object at the top level.

---

<a id="load-results"></a>

## `load_results`

*function* · [`visualize.py:279`](../../src/tracking_events/visualize.py#L279)

```python
def load_results(results_dir: Path) -> Results:
```

Reads the four result files of a run from one directory into a [`Results`](#Results) object. Files that are
missing or unreadable become `None`, so the call never fails because a stage has not run yet.

```python
real = vz.load_results(Path("results"))
print("committed results:", {name: value is not None for name, value in vars(real).items()})

tmp = Path(tempfile.mkdtemp())  # a run that has only finished its first stage
(tmp / "lomo_metrics.json").write_text('{"variants": {}}')
(tmp / "learning_curve.json").write_text("{half written")
part = vz.load_results(tmp)
print("unfinished run   :", {name: value is not None for name, value in vars(part).items()})
print("its lomo content :", part.lomo)
```

Output:

```text
committed results: {'lomo': True, 'curve': True, 'recall': True, 'run_config': True}
unfinished run   : {'lomo': True, 'curve': False, 'recall': False, 'run_config': False}
its lomo content : {'variants': {}}
```

**Used by:** [`run`](#run), the function behind the command line. `readme_tables.py` has its own
`load_results` and does not use this one.

---

<a id="u-variant-models"></a>

## `_variant_models`

*function, internal helper* · [`visualize.py:289`](../../src/tracking_events/visualize.py#L289)

```python
def _variant_models(lomo: Mapping[str, Any] | None, variant: str) -> dict[str, Any]:
```

Returns the model blocks of one label variant from `lomo_metrics.json`, as a dict from model name
to block, always in the order of `MODEL_ORDER` (rules, XGBoost, TabPFN, TabPFN full context). A
*label variant* is one of the two ways the event labels were timed: `synced` (passes and shots
moved onto the kick, the primary one) and `rawclock`. A *model block* is everything stored for
one model: folds done, candidate-level and end-to-end scores. Models that are not in
`MODEL_ORDER` are dropped; a missing file or variant gives an empty dict.

```python
print("synced   :", list(vz._variant_models(lomo, "synced")))
print("rawclock :", list(vz._variant_models(lomo, "rawclock")))
show_text("keys of one block: " + ", ".join(vz._variant_models(lomo, "synced")["tabpfn"]))

hand = {"variants": {"synced": {"models": {
    "tabpfn": {"n_folds_done": 7}, "catboost": {"n_folds_done": 7}, "rules": {"n_folds_done": 7}}}}}
print("hand-made :", vz._variant_models(hand, "synced"))
print("no file   :", vz._variant_models(None, "synced"))
print("no variant:", vz._variant_models(hand, "rawclock"))
```

Output:

```text
synced   : ['rules', 'xgboost', 'tabpfn', 'tabpfn_full']
rawclock : ['rules', 'xgboost', 'tabpfn']
keys of one block: cache_name, complete, n_folds_done, folds_done, folds_missing, candidate,
    end_to_end, per_fold, fit_seconds_total
hand-made : {'rules': {'n_folds_done': 7}, 'tabpfn': {'n_folds_done': 7}}
no file   : {}
no variant: {}
```

In the hand-made input `rules` comes out first although it was stored last, and the unknown
`catboost` is gone. The fixed order is what keeps bars and legends in the same order in every
figure.

**Used by:** [`_lomo_partial_notes`](#u-lomo-partial-notes), [`_results_overview_figure`](#u-results-overview-figure), [`_label_variants_figure`](#u-label-variants-figure) and
[`_confusion_figure`](#u-confusion-figure).

---

<a id="u-metric"></a>

## `_metric`

*function, internal helper* · [`visualize.py:296`](../../src/tracking_events/visualize.py#L296)

```python
def _metric(block: Mapping[str, Any], level: str, cls: str | None) -> tuple[float | None,
                                                                            list[float] | None]:
```

Looks up one F1 score and its stored 95% interval in a model block. `level` is `"candidate"`
(every detected ball touch is classified, four classes) or `"end_to_end"` (every labelled event
has to be found, three classes). `cls` is a class name, or `None` for macro F1, the unweighted
mean of the per-class F1 scores. It returns the pair `(point, ci95)`, where `ci95` is
`[low, high]`. Anything that is not stored comes back as `None`; the function never raises on a
missing key.

```python
tabpfn = vz._variant_models(lomo, "synced")["tabpfn"]
print("candidate, pass   :", vz._metric(tabpfn, "candidate", "pass"))
print("candidate, macro  :", vz._metric(tabpfn, "candidate", None))
print("end to end, shot  :", vz._metric(tabpfn, "end_to_end", "shot"))
print("end to end, no_event (not an event class):", vz._metric(tabpfn, "end_to_end", "no_event"))
print("empty block       :", vz._metric({}, "candidate", "pass"))
```

Output:

```text
candidate, pass   : (0.9037, [0.8938, 0.9131])
candidate, macro  : (0.6521, [0.6289, 0.6754])
end to end, shot  : (0.6554, [0.5981, 0.7152])
end to end, no_event (not an event class): (None, None)
empty block       : (None, None)
```

The numbers are the ones in `lomo_metrics.json`: per-class values sit under
`<level>.per_class.<class>.f1` and `.f1_ci95`, macro values under `<level>.macro_f1` and
`.macro_f1_ci95`.

**Used by:** [`_bar_groups`](#u-bar-groups) (results overview) and [`_label_variants_figure`](#u-label-variants-figure).

---

<a id="u-ci-ok"></a>

## `_ci_ok`

*function, internal helper* · [`visualize.py:306`](../../src/tracking_events/visualize.py#L306)

```python
def _ci_ok(ci: Sequence[float | None] | None) -> bool:
```

Says whether a stored interval can be drawn: it must be a pair and neither end may be `None`.
The check guards every interval drawn in the figures, because a score without a bootstrap
interval is stored as `None` or `[None, None]`.

```python
for ci in ([0.89, 0.91], None, [None, None], [0.89, None], [0.89], (0.2, 0.3)):
    print(f"{str(ci):14} -> {vz._ci_ok(ci)}")
```

Output:

```text
[0.89, 0.91]   -> True
None           -> False
[None, None]   -> False
[0.89, None]   -> False
[0.89]         -> False
(0.2, 0.3)     -> True
```

**Used by:** [`_bar_groups`](#u-bar-groups), [`_label_variants_figure`](#u-label-variants-figure) and [`_paired_difference_figure`](#u-paired-difference-figure).

---

<a id="u-draw-interval"></a>

## `_draw_interval`

*function, internal helper* · [`visualize.py:310`](../../src/tracking_events/visualize.py#L310)

```python
def _draw_interval(
    ax: Any, pos: float, ci: Sequence[float], *, vertical: bool, color: str = "#333333",
    lw: float = 0.9, cap: float = 0.0, gid: str | None = None, zorder: float = 3,
) -> None:
```

Draws one stored interval `[low, high]` as a thin line on an axes, with optional end caps.
`pos` is where the line sits on the other axis. With `vertical=True` the line runs from `low` to
`high` in y at `x = pos` (bars); with `vertical=False` it runs in x at `y = pos` (dot plots).
`cap` is half the length of the end caps, in data units; 0 means no caps. `gid` is a name tag
stored on the line so that tests can find it again.

The interval is drawn exactly as stored. The usual matplotlib error bar is defined relative to
the point ("point minus 0.02, plus 0.03") and cannot show an interval that does not contain its
point. That happens with bootstrap intervals now and then, and this function shows it honestly.

```python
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

Output:

```text
ci:inside   line from (x=0, y=0.88) to (x=0, y=0.93)
ci:outside  line from (x=1, y=0.6) to (x=1, y=0.7)
[figure shown below: 5.0 x 2.6 in]
```

![Figure produced by the example above](img/9922b60389fcae45.png)

The right bar ends at 0.50, below its interval, and the interval is still drawn from 0.60 to
0.70.

**Used by:** [`_bar_groups`](#u-bar-groups) (vertical, on bars), [`_label_variants_figure`](#u-label-variants-figure) (horizontal) and
[`_paired_difference_figure`](#u-paired-difference-figure) (horizontal for the leave-one-match-out differences, vertical for
mean ± 1 std on the learning-curve panels).

**Watch out:** only the main line gets the `gid`; the two caps are separate, untagged lines.

---

<a id="u-fold-note"></a>

## `_fold_note`

*function, internal helper* · [`visualize.py:332`](../../src/tracking_events/visualize.py#L332)

```python
def _fold_note(name: str, block: Mapping[str, Any]) -> str | None:
```

Writes a short note for a model whose leave-one-match-out run is unfinished, for example
"XGBoost 5 of 7 folds". A *fold* is one held-out match. The model block stores how many folds are
done (`n_folds_done`) and which are missing (`folds_missing`); the total is their sum. A model
with no missing fold gives `None`, meaning there is nothing to say.

```python
print(vz._fold_note("xgboost", block(0.85, done=5, missing=["J03WQQ", "J03WR9"])))
print(vz._fold_note("tabpfn", block(0.88)))
print(vz._fold_note("my_model", {"n_folds_done": 1, "folds_missing": ["a", "b"]}))
```

Output:

```text
XGBoost 5 of 7 folds
None
my_model 1 of 3 folds
```

A name without an entry in `MODEL_LABELS` is used as it is.

**Used by:** [`_lomo_partial_notes`](#u-lomo-partial-notes).

---

<a id="u-model-legend-label"></a>

## `_model_legend_label`

*function, internal helper* · [`visualize.py:341`](../../src/tracking_events/visualize.py#L341)

```python
def _model_legend_label(name: str, block: Mapping[str, Any] | None) -> str:
```

Returns the display name of a model for a legend or panel title, and appends the fold count when
its leave-one-match-out run is unfinished, for example "(3/7 folds)". A reader then sees next to
the colour swatch that this model's bars rest on fewer held-out matches than the others.

```python
print(vz._model_legend_label("xgboost", block(0.85)))
print(vz._model_legend_label("tabpfn", block(0.88, done=3, missing=["M4", "M5", "M6", "M7"])))
print(vz._model_legend_label("tabpfn_full", None))
```

Output:

```text
XGBoost
TabPFN (3,000-row context) (3/7 folds)
TabPFN (full context)
```

**Used by:** [`_results_overview_figure`](#u-results-overview-figure) (legend) and [`_confusion_figure`](#u-confusion-figure) (panel titles).

---

<a id="u-lomo-partial-notes"></a>

## `_lomo_partial_notes`

*function, internal helper* · [`visualize.py:349`](../../src/tracking_events/visualize.py#L349)

```python
def _lomo_partial_notes(
    lomo: Mapping[str, Any] | None, variant: str, shown: Sequence[str] | None = None,
    folds: bool = True,
) -> list[str]:
```

Lists what is missing from the leave-one-match-out results of one label variant, as short notes
for the "Partial results" footnote. Two things are reported:

1. **Models not there at all.** `PLANNED_LOMO` says which models a full run scores per variant
   (all four for `synced`; rules, XGBoost and capped TabPFN for `rawclock`). Planned models
   without a block are named in one note "not yet available (variant): ...".
2. **Models with folds missing**, one note each from [`_fold_note`](#u-fold-note). `folds=False` switches these
   off, for a figure that reports them in another way.

`shown` restricts both checks to the models a figure displays, so a figure does not apologise
for a model it would not show anyway. A complete run gives an empty list.

```python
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

Output:

```text
committed results, synced  : []
committed results, rawclock: []

unfinished run, synced, defaults:
    not yet available (synced): TabPFN (3,000-row context), TabPFN (full context)
    XGBoost 5 of 7 folds (synced)

unfinished run, synced, {'shown': ('rules', 'xgboost', 'tabpfn')}:
    not yet available (synced): TabPFN (3,000-row context)
    XGBoost 5 of 7 folds (synced)

unfinished run, synced, {'folds': False}:
    not yet available (synced): TabPFN (3,000-row context), TabPFN (full context)

unfinished run, rawclock: ['not yet available (rawclock): Rules, XGBoost, TabPFN (3,000-row context)']
```

With `shown=CORE_MODELS` the full-context TabPFN is no longer reported, because it is not one of
the three core models. The `rawclock` variant is absent from the hand-made input, so all three
of its planned models are named.

**Used by:** [`_results_overview_figure`](#u-results-overview-figure) (with `folds=False`, because [`_coverage_notes`](#u-coverage-notes) describes
the missing folds there), [`_label_variants_figure`](#u-label-variants-figure) (with `shown=CORE_MODELS`, for both variants)
and [`_confusion_figure`](#u-confusion-figure).

---

<a id="learning-curve-points"></a>

## `learning_curve_points`

*function* · [`visualize.py:376`](../../src/tracking_events/visualize.py#L376)

```python
def learning_curve_points(curve: Mapping[str, Any] | None, variant: str = "synced") -> pd.DataFrame:
```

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

```python
tc = tiny_curve(repeats=1, models=("tabpfn",))
print("JSON records (variants.synced.rows):")
print(pd.DataFrame(tc["variants"]["synced"]["rows"], dtype=object).to_string())
print("\nlearning_curve_points:")
print(vz.learning_curve_points(tc).to_string())
```

Output:

```text
JSON records (variants.synced.rows):
    model    curve repeat  size n_train_rows n_train_matches macro_f1 f1_pass
0  tabpfn     rows      0   100          100               2     0.44    0.74
1  tabpfn     rows      0  1000         1000               2     0.51    0.81
2  tabpfn     rows      0  None         4700               2    0.557   0.857
3  tabpfn  matches      0     1         2400               1    0.537   0.837
4  tabpfn  matches      0     2         4800               2    0.558   0.858

learning_curve_points:
    model    curve  repeat  size_key       x  n_train_rows  macro_f1  f1_pass
0  tabpfn     rows       0       100   100.0         100.0     0.440    0.740
1  tabpfn     rows       0      1000  1000.0        1000.0     0.510    0.810
2  tabpfn     rows       0        -1  4700.0        4700.0     0.557    0.857
3  tabpfn  matches       0         1     1.0        2400.0     0.537    0.837
4  tabpfn  matches       0         2     2.0        4800.0     0.558    0.858
```

The record with `size` `None` gets `size_key` -1 and is plotted at its real row count, 4,700. The
two `matches` records are plotted at 1 and 2 and keep their row counts in `n_train_rows`.

On the committed results:

```python
pts = vz.learning_curve_points(curve)
print("points:", len(pts))
print(pts.groupby(["curve", "model"]).size().unstack())
print(pts.loc[(pts["model"] == "tabpfn") & (pts["repeat"] == 0) & (pts["curve"] == "rows")]
      .to_string(index=False))
```

Output:

```text
points: 330
model    rules  tabpfn  xgboost
curve                          
matches     60      60       60
rows        50      50       50
 model curve  repeat  size_key       x  n_train_rows  macro_f1  f1_pass
tabpfn  rows       0       100   100.0         100.0    0.5115   0.8766
tabpfn  rows       0       300   300.0         300.0    0.6324   0.8939
tabpfn  rows       0      1000  1000.0        1000.0    0.6251   0.9093
tabpfn  rows       0      3000  3000.0        3000.0    0.6337   0.9183
tabpfn  rows       0        -1 13923.0       13923.0    0.6468   0.9130
```

330 points: 3 models x 10 repeats x (5 row sizes + 6 match sizes).

**Used by:** [`_learning_curve_figure`](#u-learning-curve-figure) and [`_paired_difference_figure`](#u-paired-difference-figure).

---

<a id="CurveSelection"></a>

## `CurveSelection`

*class* · [`visualize.py:401`](../../src/tracking_events/visualize.py#L401)

```python
@dataclass
class CurveSelection:
```

The result of [`select_complete_repeats`](#select-complete-repeats): the learning-curve points that will be drawn, together
with a record of what was left out.

| Field | Type | Meaning |
| --- | --- | --- |
| `points` | DataFrame | the rows of [`learning_curve_points`](#learning-curve-points) that belong to complete, common repeats |
| `repeats` | dict | per curve (`"rows"`, `"matches"`) the sorted repeat numbers that are used |
| `notes` | list of str | one short note per thing that is missing, for the "Partial results" footnote |

```python
tc = tiny_curve(repeats=2, models=("rules", "xgboost"))  # 2 of 10 repeats, TabPFN not run
pts = vz.learning_curve_points(tc)
sel = vz.select_complete_repeats(pts, tc["sizes"], planned=10)

print(type(sel).__name__)
print("points :", sel.points.shape, "rows x columns, models", sorted(set(sel.points["model"])))
print("repeats:", sel.repeats)
for note in sel.notes:
    print("note   :", note)
```

Output:

```text
CurveSelection
points : (20, 8) rows x columns, models ['rules', 'xgboost']
repeats: {'rows': [0, 1], 'matches': [0, 1]}
note   : TabPFN (3,000-row context) not yet run (rows curve)
note   : rows curve: 2 of 10 planned repeats
note   : TabPFN (3,000-row context) not yet run (matches curve)
note   : matches curve: 2 of 10 planned repeats
```

**Used by:** returned by [`select_complete_repeats`](#select-complete-repeats), read by [`_learning_curve_figure`](#u-learning-curve-figure).

---

<a id="select-complete-repeats"></a>

## `select_complete_repeats`

*function* · [`visualize.py:407`](../../src/tracking_events/visualize.py#L407)

```python
def select_complete_repeats(
    pts: pd.DataFrame, sizes: Mapping[str, Sequence[int | None]], planned: int | None
) -> CurveSelection:
```

Decides which learning-curve repeats are drawn, so that every model's line is an average over
the same held-out matches. During an unfinished run, one model may have finished ten repeats and
another three, or a repeat may lack its largest training size. Averaging whatever exists would
compare models on different test matches. This function keeps only the repeats that are complete
for every model shown and reports everything else in notes.

**Inputs**

- `pts`: the table from [`learning_curve_points`](#learning-curve-points).
- `sizes`: the planned sizes per curve, as in the JSON, for example
  `{"rows": [100, 300, 1000, 3000, None], "matches": [1, 2, 3, 4, 5, 6]}` (`None` = all rows).
- `planned`: how many repeats a full run has, or `None` to skip that note.

**Returns** a [`CurveSelection`](#CurveSelection) (`points`, `repeats`, `notes`).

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

```python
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

Output:

```text
planned sizes: {'rows': [100, 1000, None], 'matches': [1, 2]}  (None is stored as size_key -1)

repeat                         0                1                2
curve   model                                                     
matches rules             [1, 2]           [1, 2]           [1, 2]
        tabpfn            [1, 2]           [1, 2]           [1, 2]
        xgboost           [1, 2]           [1, 2]           [1, 2]
rows    rules    [-1, 100, 1000]  [-1, 100, 1000]  [-1, 100, 1000]
        tabpfn   [-1, 100, 1000]  [-1, 100, 1000]        [-1, 100]
        xgboost  [-1, 100, 1000]  [-1, 100, 1000]  [-1, 100, 1000]
```

```python
sel = vz.select_complete_repeats(pts, tc["sizes"], planned=10)
print("repeats used:", sel.repeats)
print("points kept :", len(sel.points), "of", len(pts))
print(sel.points.groupby(["curve", "model"])["repeat"].apply(lambda s: sorted(set(s))).to_string())
for note in sel.notes:
    print("note:", note)
```

Output:

```text
repeats used: {'rows': [0, 1], 'matches': [0, 1, 2]}
points kept : 36 of 44
curve    model  
matches  rules      [0, 1, 2]
         tabpfn     [0, 1, 2]
         xgboost    [0, 1, 2]
rows     rules         [0, 1]
         tabpfn        [0, 1]
         xgboost       [0, 1]
note: 8 points of unfinished repeats not shown (rows curve)
note: rows curve: 2 of 10 planned repeats
note: matches curve: 3 of 10 planned repeats
```

On the rows curve, repeat 2 is incomplete for TabPFN, so it is dropped for all three models:
TabPFN's two remaining points of that repeat plus three each of the rules and XGBoost make the
8 points "not shown". The matches curve is untouched and uses all three repeats.

A model that has not started changes the notes but not the comparison of the others:

```python
tc = tiny_curve(repeats=2, models=("rules", "xgboost"))
sel = vz.select_complete_repeats(vz.learning_curve_points(tc), tc["sizes"], planned=10)
print("repeats used:", sel.repeats)
for note in sel.notes:
    print("note:", note)

real = vz.select_complete_repeats(vz.learning_curve_points(curve), curve["sizes"], planned=10)
print("\ncommitted results:", real.repeats)
print("notes:", real.notes, "| points:", len(real.points))
```

Output:

```text
repeats used: {'rows': [0, 1], 'matches': [0, 1]}
note: TabPFN (3,000-row context) not yet run (rows curve)
note: rows curve: 2 of 10 planned repeats
note: TabPFN (3,000-row context) not yet run (matches curve)
note: matches curve: 2 of 10 planned repeats

committed results: {'rows': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], 'matches': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]}
notes: [] | points: 330
```

**Used by:** [`_learning_curve_figure`](#u-learning-curve-figure). The README's learning-curve table applies the same rule
in [`readme_tables.curve_stats`](readme_tables.md#curve-stats), with its own code.

**Watch out:** if `sizes` has no entry for a curve, no repeat counts as complete and every model
with points gets the "no complete repeat yet" note for that curve.

---

<a id="summarise-points"></a>

## `summarise_points`

*function* · [`visualize.py:450`](../../src/tracking_events/visualize.py#L450)

```python
def summarise_points(points: pd.DataFrame, metric: str) -> pd.DataFrame:
```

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

```python
pts = pd.DataFrame({
    "model": ["xgboost"] * 3 + ["rules"] * 2 + ["tabpfn"],
    "curve": "rows", "size_key": 100, "x": 100.0, "repeat": [0, 1, 2, 0, 1, 0],
    "macro_f1": [0.5, 0.6, 0.7, 0.4, 0.6, 0.3],
})
print(pts.to_string(index=False))
print()
print(vz.summarise_points(pts, "macro_f1").round(3).to_string(index=False))
```

Output:

```text
  model curve  size_key     x  repeat  macro_f1
xgboost  rows       100 100.0       0       0.5
xgboost  rows       100 100.0       1       0.6
xgboost  rows       100 100.0       2       0.7
  rules  rows       100 100.0       0       0.4
  rules  rows       100 100.0       1       0.6
 tabpfn  rows       100 100.0       0       0.3

  model curve  size_key     x  mean   std  min  max  n  lo  hi
  rules  rows       100 100.0   0.5 0.141  0.4  0.6  2 0.4 0.6
 tabpfn  rows       100 100.0   0.3   NaN  0.3  0.3  1 0.3 0.3
xgboost  rows       100 100.0   0.6 0.100  0.5  0.7  3 0.5 0.7
```

XGBoost has three repeats: mean 0.6, std 0.1, band 0.5 to 0.7. The rules have two, so the band
is their minimum and maximum, 0.4 to 0.6 (a standard deviation of two values would suggest more
than is known). TabPFN has one repeat: `std` is NaN and `lo = hi = mean`, so no band is drawn.

On the committed results, TabPFN on the rows curve:

```python
sel = vz.select_complete_repeats(vz.learning_curve_points(curve), curve["sizes"], planned=10)
summ = vz.summarise_points(sel.points, "macro_f1")
print(summ.loc[(summ["model"] == "tabpfn") & (summ["curve"] == "rows")]
      .sort_values("x").round(3).to_string(index=False))
```

Output:

```text
 model curve  size_key       x  mean   std   min   max  n    lo    hi
tabpfn  rows       100   100.0 0.501 0.062 0.434 0.637 10 0.438 0.563
tabpfn  rows       300   300.0 0.592 0.045 0.522 0.643 10 0.547 0.638
tabpfn  rows      1000  1000.0 0.601 0.034 0.537 0.653 10 0.567 0.635
tabpfn  rows      3000  3000.0 0.630 0.030 0.583 0.674 10 0.601 0.660
tabpfn  rows        -1 13946.2 0.643 0.011 0.627 0.661 10 0.632 0.655
```

Macro F1 rises from 0.50 with 100 training rows to 0.64 with all rows, which are 13,946 rows on
average (`size_key` -1 sorts first in the function's output; the example sorts by `x`).

**Used by:** [`_learning_curve_figure`](#u-learning-curve-figure), once per score for the panels and once more to find out
which band rules occur, so that the footnote can name them.

---

<a id="u-dodge"></a>

## `_dodge`

*function, internal helper* · [`visualize.py:467`](../../src/tracking_events/visualize.py#L467)

```python
def _dodge(model: str, models: Sequence[str]) -> float:
```

Returns a small sideways offset for one model among those drawn in a panel, so that the dots of
different models at the same training size do not sit on top of each other. The offsets are
whole steps centred on zero: with three models -1, 0 and 1, with two models -0.5 and 0.5.

```python
models = ["rules", "xgboost", "tabpfn"]
print("three models:", {m: vz._dodge(m, models) for m in models})
print("two models  :", {m: vz._dodge(m, models[1:]) for m in models[1:]})

# how _curve_panel uses the offset d for a dot at 1,000 training rows and at 3 training matches
for m in models:
    d = vz._dodge(m, models)
    print(f"{m:8} d = {d:+.0f}   rows axis: {1000 * 10 ** (0.018 * d):7.1f}   matches axis: {3 + 0.09 * d:.2f}")
```

Output:

```text
three models: {'rules': -1.0, 'xgboost': 0.0, 'tabpfn': 1.0}
two models  : {'xgboost': -0.5, 'tabpfn': 0.5}
rules    d = -1   rows axis:   959.4   matches axis: 2.91
xgboost  d = +0   rows axis:  1000.0   matches axis: 3.00
tabpfn   d = +1   rows axis:  1042.3   matches axis: 3.09
```

On the logarithmic rows axis the offset is a factor (about 4% per step), which looks the same
at 100 and at 10,000 rows. On the matches axis it is 0.09 of a match per step.

**Used by:** [`_curve_panel`](#u-curve-panel), for the faint single-repeat dots only. Lines and bands are not
shifted.

---

<a id="u-curve-panel"></a>

## `_curve_panel`

*function, internal helper* · [`visualize.py:472`](../../src/tracking_events/visualize.py#L472)

```python
def _curve_panel(
    ax: Any, points: pd.DataFrame, summ: pd.DataFrame, curve: str, metric: str,
    models: Sequence[str],
) -> None:
```

Draws the data of one learning-curve panel: for each model the faint dots of the single repeats,
the shaded band and the line of means with markers. It draws onto an existing axes and sets no
axis scale, ticks or labels; the caller does that.

**Inputs**

- `points`: per-repeat points (`select_complete_repeats(...).points`), used for the dots.
- `summ`: the output of [`summarise_points`](#summarise-points) for the same points and `metric`, used for line and band.
- `curve`: `"rows"` or `"matches"`, which rows of both tables to use.
- `metric`: the score column, `"macro_f1"` or `"f1_pass"`.
- `models`: the models to draw, in drawing order. A model without summary rows is skipped.

**How it works.** Per model, in its colour from `MODEL_COLORS`: (1) a scatter of the repeats,
shifted sideways by [`_dodge`](#u-dodge) and 35% opaque; (2) `fill_between` from `lo` to `hi`, 16% opaque;
(3) the line through the means with the model's marker. Dots and line carry the tag
`model:<name>` (`gid`) so that tests can check the colours.

```python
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

Output:

```text
model:rules    line through 5 means, colour #999999
model:xgboost  line through 5 means, colour #D55E00
model:tabpfn   line through 5 means, colour #0072B2
other artists: 6 (a dot cloud and a band per model)
[figure shown below: 6.0 x 3.0 in]
```

![Figure produced by the example above](img/3844ccfb2c8c9e77.png)

These are the committed results for the rows curve, 10 repeats per point. The rule baseline is
flat because it has only five thresholds to fit; the two learned models gain with more rows.

**Used by:** [`_learning_curve_figure`](#u-learning-curve-figure), for each of its four panels.

---

<a id="u-rows-ticks"></a>

## `_rows_ticks`

*function, internal helper* · [`visualize.py:492`](../../src/tracking_events/visualize.py#L492)

```python
def _rows_ticks(points: pd.DataFrame, sizes: Sequence[int | None]) -> tuple[list[float], list[str]]:
```

Computes the x-axis ticks of the "training rows" panels: one tick per planned size, at the
positions and with the labels the reader should see. Numeric sizes sit at their value and are
labelled with thousands separators. The size `None` ("all rows") has no fixed value, because the
number of rows depends on which match is held out; its tick sits at the mean actual row count of
the "all" points and is labelled "all (≈13.9k)". If there are no such points, that tick is left
out.

**Returns** `(positions, labels)`, two lists of equal length.

```python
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

Output:

```text
planned sizes: [100, 300, 1000, 3000, None]
positions    : [100.0, 300.0, 1000.0, 3000.0, 13946.2]
labels       : ['100', '300', '1,000', '3,000', 'all\n(≈13.9k)']

tiny curve   : ([100.0, 1000.0, 4710.0], ['100', '1,000', 'all\n(≈4.7k)'])
no 'all' points yet: ([100.0, 1000.0], ['100', '1,000'])
```

The `\n` in a label is a line break: "all" stands on the first line of the tick label and the
approximate row count below it.

**Used by:** [`_learning_curve_figure`](#u-learning-curve-figure).

---

<a id="u-matches-ticks"></a>

## `_matches_ticks`

*function, internal helper* · [`visualize.py:509`](../../src/tracking_events/visualize.py#L509)

```python
def _matches_ticks(points: pd.DataFrame, sizes: Sequence[int]) -> tuple[list[float], list[str]]:
```

Computes the x-axis ticks of the "training matches" panels. The positions are the match counts
themselves. Each label carries, on a second line, the mean number of training rows that this
many matches provide, so the reader can relate the two x-axes of the figure ("2 matches are
about 4.7k rows"). A size without points gets the bare number.

**Returns** `(positions, labels)`.

```python
sel = vz.select_complete_repeats(vz.learning_curve_points(curve), curve["sizes"], planned=10)
pos, lab = vz._matches_ticks(sel.points, curve["sizes"]["matches"])
print("positions:", pos)
for p, l in zip(pos, lab):
    print(f"  tick at {p:g}: {l!r}")

print("no points at all:", vz._matches_ticks(sel.points.iloc[0:0], [1, 2]))
```

Output:

```text
positions: [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
  tick at 1: '1\n≈2.4k rows'
  tick at 2: '2\n≈4.7k rows'
  tick at 3: '3\n≈7.1k rows'
  tick at 4: '4\n≈9.4k rows'
  tick at 5: '5\n≈11.7k rows'
  tick at 6: '6\n≈13.9k rows'
no points at all: ([1.0, 2.0], ['1', '2'])
```

**Used by:** [`_learning_curve_figure`](#u-learning-curve-figure).

---

<a id="u-cap-boundary-matches"></a>

## `_cap_boundary_matches`

*function, internal helper* · [`visualize.py:518`](../../src/tracking_events/visualize.py#L518)

```python
def _cap_boundary_matches(points: pd.DataFrame, cap: float) -> float | None:
```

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

```python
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

Output:

```text
mean training rows per number of training matches:
size_key
1     2371.6
2     4666.2
3     7111.2
4     9420.2
5    11709.7
6    13946.2

boundary for cap 3,000: 1.274 matches
by hand: 1 + (3000 - 2371.6) / (4666.2 - 2371.6) = 1.274
cap 20,000 (never reached) : None
cap 1,000 (always exceeded): 0.5
no points                  : None
```

One match gives 2,372 rows on average and two give 4,666, so 3,000 rows are reached 27% of the
way from 1 to 2. In the figure, everything right of 1.27 matches is shaded: from two training
matches on, TabPFN sees a subsample.

**Used by:** [`_learning_curve_figure`](#u-learning-curve-figure) and [`_paired_difference_figure`](#u-paired-difference-figure) (panel c).

**Watch out:** the boundary is based on mean row counts. A single repeat with a large match can
exceed the cap at a match count left of the boundary.

---

<a id="learning-curve-figure"></a>

## `learning_curve_figure`

*function* · [`visualize.py:533`](../../src/tracking_events/visualize.py#L533)

```python
def learning_curve_figure(curve: Mapping[str, Any] | None, variant: str = "synced") -> Figure:
```

Builds the figure `learning_curve.png`: how good each model is with little and with much training
data. It is the public entry point; it switches on the module style and hands over to
[`_learning_curve_figure`](#u-learning-curve-figure), which does the work.

**Inputs:** `curve` is the parsed `learning_curve.json` (or `None` if the file does not exist);
`variant` is the label variant, `"synced"` by default (the only one the learning curves are
computed for).

**Returns** a matplotlib `Figure`, 12 x 8.6 inches. Nothing is saved; [`save_figure`](#save-figure) does that.

**What the figure shows.** Four panels: macro F1 over the four classes in the top row, pass F1 in
the bottom row; against the number of training rows (log scale) on the left and the number of
training matches on the right. Per model: a line through the means over the repeats, a band
(mean ± 1 standard deviation) and faint dots for the single repeats. The grey region marks
training sizes above TabPFN's 3,000-row cap, where TabPFN sees only a subsample. The footnote
explains the band, the cap and anything that is missing.

```python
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

Output:

```text
identical to the committed figures/learning_curve.png: True
subtitle:
Candidate-level F1 on one held-out match per repeat (synced labels); line = mean over 10 repeats,
    faint dots = single repeats.
panels:
    (a) Macro F1 (4 classes) by number of training rows
    (b) Macro F1 (4 classes) by number of training matches
    (c) Pass F1 by number of training rows
    (d) Pass F1 by number of training matches
[figure shown below: 12.0 x 8.6 in]
```

![Figure produced by the example above](img/ab241b1e2b4d624d.png)

Reading the committed result: with 100 rows the rule baseline is ahead (grey line, panel a);
from 300 rows on the learned models pass it, TabPFN slightly above XGBoost up to 3,000 rows. In
pass F1 (bottom row) both learned models are near 0.9 from the start.

**Used by:** [`run`](#run) (the command line) and the tests.

---

<a id="u-learning-curve-figure"></a>

## `_learning_curve_figure`

*function, internal helper* · [`visualize.py:539`](../../src/tracking_events/visualize.py#L539)

```python
def _learning_curve_figure(curve: Mapping[str, Any] | None, variant: str) -> Figure:
```

Lays out and draws the learning-curve figure. It is the body of [`learning_curve_figure`](#learning-curve-figure) and
expects to be called inside [`_style()`](#u-style).

**How it works.**

1. **Settings.** `planned` is `repeats_planned` from the JSON, but at least `PLAN_REPEATS` = 10
   (an unfinished run may report a smaller number for its first pass). `sizes` are the planned
   training sizes (default: rows 100, 300, 1,000, 3,000, all; matches 1 to 6). `cap` is
   `tabpfn_context_cap`.
2. **Data.** [`learning_curve_points`](#learning-curve-points), then [`select_complete_repeats`](#select-complete-repeats). The models drawn are those
   that have points left. The cap is only shown when a TabPFN curve is drawn.
3. **Panels.** A 2 x 2 grid: rows of the grid are the scores (`macro_f1`, `f1_pass`), columns are
   the curves (`rows`, `matches`). Every panel has y from 0 to 1. The rows panels get a log axis
   from 70 to beyond the largest tick, ticks from [`_rows_ticks`](#u-rows-ticks) and shading from the cap to the
   right edge. The matches panels get ticks from [`_matches_ticks`](#u-matches-ticks) and shading from
   [`_cap_boundary_matches`](#u-cap-boundary-matches). The top panels carry a three-line note at the boundary. A panel
   without points says "no complete learning-curve repeat yet" ([`_empty_panel`](#u-empty-panel)); otherwise
   [`_curve_panel`](#u-curve-panel) draws it with the summary from [`summarise_points`](#summarise-points).
4. **Heading.** The subtitle states the number of repeats (nested helper `_reps`), separately
   for the two curves if they differ, and adds "of 10 planned" when there are fewer.
5. **Legend.** One entry per model drawn, plus the shading if shown.
6. **Footnote.** The band rules that occur in the data, a fixed explanation of the method, the
   shading note, a note if some repeats coincide ([`coinciding_sizes`](#coinciding-sizes): two repeats that held out
   the same match with the same training set and scores), and the "Partial results" line from
   the selection notes.

The example is an unfinished run: two repeats of the tiny curve, and repeat 1 of TabPFN lacks its
1,000-row point.

```python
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

Output:

```text
Candidate-level F1 on one held-out match per repeat (synced labels); line = mean over 1 repeat
    (rows) / 2 repeats (matches) of 10 planned, faint dots = single repeats.

Band = min-max of the 2 repeats; no band where only 1 repeat exists.
Each repeat holds out one match and draws nested training subsets from the other six, identical for
    every model. Rows curve: 'all' = every candidate row of the 6 training matches. Macro F1
    averages no_event, pass, shot and other; 'other' labels (duels, clearances, tackles) stay on the
    per-half-aligned event clock (not moved to the kick), so that class is noisy (see NOTES.md),
    which pulls macro F1 down.
Shaded: above 3,000 training rows TabPFN is fitted on a class-stratified 3,000-row subsample (CPU
    limit), while XGBoost and the rules see every row.
Partial results: 8 points of unfinished repeats not shown (rows curve); rows curve: 1 of 10 planned
    repeats; matches curve: 2 of 10 planned repeats.
[figure shown below: 12.0 x 8.6 in]
```

![Figure produced by the example above](img/7a4db911d2b33d33.png)

On the rows curve only repeat 0 is complete for all three models, so the left panels show single
points joined by a line and no band. The matches curve has both repeats, so the right panels
show the minimum-to-maximum band. The footnote names both band rules and lists what is missing.

**Used by:** [`learning_curve_figure`](#learning-curve-figure) only.

**Watch out:** the sentence "draws nested training subsets from the other six" in the footnote
is fixed text; it is not derived from the input.

---

<a id="u-learning-curve-figure--u-reps"></a>

## `_learning_curve_figure._reps`

*nested function, internal helper* · [`visualize.py:608`](../../src/tracking_events/visualize.py#L608)

```python
def _reps(n: int) -> str:
```

A two-line helper inside [`_learning_curve_figure`](#u-learning-curve-figure) that words the number of repeats for the
subtitle: "1 repeat", "3 repeats", or "no repeat yet" for zero. The parent calls it once when
both curves use the same number of repeats and twice ("... (rows) / ... (matches)") when they
differ.

It cannot be imported, so the example copies its two lines.

```python
def _reps(n):  # copy of the nested function
    return vz._plural(n, "repeat") if n else "no repeat yet"

for n_rows_rep, n_match_rep in [(10, 10), (1, 2), (0, 3)]:
    if n_rows_rep == n_match_rep:  # the parent's use of it
        nrep = _reps(n_rows_rep)
    else:
        nrep = f"{_reps(n_rows_rep)} (rows) / {_reps(n_match_rep)} (matches)"
    print(f"repeats used: {n_rows_rep:>2} (rows curve), {n_match_rep:>2} (matches curve) -> 'mean over {nrep}'")
```

Output:

```text
repeats used: 10 (rows curve), 10 (matches curve) -> 'mean over 10 repeats'
repeats used:  1 (rows curve),  2 (matches curve) -> 'mean over 1 repeat (rows) / 2 repeats (matches)'
repeats used:  0 (rows curve),  3 (matches curve) -> 'mean over no repeat yet (rows) / 3 repeats (matches)'
```

**Used by:** [`_learning_curve_figure`](#u-learning-curve-figure), for the subtitle.

---

<a id="u-bar-groups"></a>

## `_bar_groups`

*function, internal helper* · [`visualize.py:667`](../../src/tracking_events/visualize.py#L667)

```python
def _bar_groups(
    ax: Any, models: dict[str, Any], level: str, groups: Sequence[str | None],
    show_values_for: set[str | None],
) -> None:
```

Draws the grouped bars of one panel of the results overview: one group per class (or macro F1),
and inside each group one bar per model in the model's colour, with its stored 95% interval and,
for selected groups, the value printed above the bar.

**Inputs**

- `models`: dict from model name to model block, in drawing order (from [`_variant_models`](#u-variant-models)).
- `level`: `"candidate"` or `"end_to_end"`, which scores of the block to read (see [`_metric`](#u-metric)).
- `groups`: the class names in x order; `None` stands for macro F1.
- `show_values_for`: the groups whose bars get their value as text (two decimals).

**How it works.** Group number `gi` is centred at `x = gi`; the macro group is moved 0.35 to the
right to set it apart from the classes. The bars of a group share a width of 0.8. A model with
no stored score for a group leaves a gap. The interval is drawn with [`_draw_interval`](#u-draw-interval) if
[`_ci_ok`](#u-ci-ok) accepts it, and the value text sits above the bar or the interval, whichever is higher.
With more than three models the value texts are rotated by 90 degrees to fit.

```python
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

Output:

```text
model:rules    bar centred at x = -0.267, height 0.70
model:xgboost  bar centred at x = 0.000, height 0.85
model:tabpfn   bar centred at x = 0.267, height 0.88
model:rules    bar centred at x = 0.733, height 0.50
model:xgboost  bar centred at x = 1.000, height 0.65
model:tabpfn   bar centred at x = 1.267, height 0.68
model:rules    bar centred at x = 2.083, height 0.45
model:xgboost  bar centred at x = 2.350, height 0.60
model:tabpfn   bar centred at x = 2.617, height 0.63
value texts: ['0.70', '0.85', '0.88', '0.45', '0.60', '0.63']
[figure shown below: 6.0 x 2.8 in]
```

![Figure produced by the example above](img/34bb144c893101ff.png)

The pass group is centred at 0, the shot group at 1 and the macro group at 2.35. Values are
printed for pass and macro F1 only, as requested.

**Used by:** [`_results_overview_figure`](#u-results-overview-figure), for both panels, with `show_values_for={None, "pass"}`.

---

<a id="u-reference-block"></a>

## `_reference_block`

*function, internal helper* · [`visualize.py:691`](../../src/tracking_events/visualize.py#L691)

```python
def _reference_block(models: Mapping[str, Any]) -> dict[str, Any]:
```

Picks the model block that the results overview reads its shared numbers from: the number of
rows or events per class under the bars, the totals in the footnote and the matching tolerance
in the panel title. These numbers are the same for every model that has finished all its folds,
and smaller for a model that has not. So the function returns the block of the model with the
most folds done; on a tie, the model that comes first in `MODEL_ORDER`. It returns a copy, and
an empty dict when there are no models.

```python
models = {"rules": block(0.70, done=7), "xgboost": block(0.85, done=7),
          "tabpfn": block(0.88, done=3, missing=["M4", "M5", "M6", "M7"])}
ref = vz._reference_block(models)
print("tie between rules and xgboost -> block of rules:", ref == models["rules"])

unfinished = {"rules": block(0.70, done=2), "tabpfn": block(0.88, done=6)}
print("most folds wins -> block of tabpfn:",
      vz._reference_block(unfinished) == unfinished["tabpfn"])
print("no models:", vz._reference_block({}))
```

Output:

```text
tie between rules and xgboost -> block of rules: True
most folds wins -> block of tabpfn: True
no models: {}
```

**Used by:** [`_group_labels`](#u-group-labels) and [`_results_overview_figure`](#u-results-overview-figure).

---

<a id="u-coverage-notes"></a>

## `_coverage_notes`

*function, internal helper* · [`visualize.py:700`](../../src/tracking_events/visualize.py#L700)

```python
def _coverage_notes(models: Mapping[str, Any]) -> list[str]:
```

Writes a "Partial results" note for every model whose leave-one-match-out run lacks folds. Such
a model was scored on fewer held-out matches, so its bars rest on fewer candidate rows and
labelled events than the numbers printed under the bars (those come from [`_reference_block`](#u-reference-block)).
The note states how many folds are done and how many rows and events the model's scores cover,
read from `candidate.n` and `end_to_end.n_events` of its block. Complete models produce no note.

```python
models = {"xgboost": block(0.85),
          "tabpfn": block(0.88, done=3, missing=["M4", "M5", "M6", "M7"])}
models["tabpfn"]["candidate"]["n"] = 430
models["tabpfn"]["end_to_end"]["n_events"] = 190

notes = vz._coverage_notes(models)
print(len(notes), "note:")
show_text(notes[0])
print("complete run:", vz._coverage_notes({"xgboost": block(0.85)}))
```

Output:

```text
1 note:
TabPFN (3,000-row context) has 3 of 7 folds done, so its scores cover fewer rows (430 candidate
    rows, 190 labelled events); supports on the axis are those of the model with the most folds
complete run: []
```

**Used by:** [`_results_overview_figure`](#u-results-overview-figure).

**Watch out:** if a block has `n_events` but no candidate `n`, the note has a closing bracket
without an opening one ("... cover fewer rows, 190 labelled events)"). Blocks written by the
experiment runner always have both.

---

<a id="u-group-labels"></a>

## `_group_labels`

*function, internal helper* · [`visualize.py:720`](../../src/tracking_events/visualize.py#L720)

```python
def _group_labels(models: dict[str, Any], level: str, groups: Sequence[str | None],
                  n_classes: int) -> tuple[list[float], list[str]]:
```

Computes the x-axis ticks under the bar groups of the results overview: positions that match
[`_bar_groups`](#u-bar-groups), and two-line labels with the class name and its *support*, the number of true
cases of that class. At candidate level the support counts candidate rows, end to end it counts
labelled events. The macro group (`None`) is labelled "macro F1" with the number of classes
passed in as `n_classes`.

Supports are read from the block chosen by [`_reference_block`](#u-reference-block). A class without a stored support
gets its bare name. `no_event` is written "no event".

**Returns** `(positions, labels)`.

```python
models = vz._variant_models(lomo, "synced")
for level, groups, k in (("candidate", ["pass", "shot", "other", "no_event", None], 4),
                         ("end_to_end", ["pass", "shot", "other", None], 3)):
    pos, lab = vz._group_labels(models, level, groups, k)
    print(level)
    for p, l in zip(pos, lab):
        print(f"   tick at {p:<4g} {l!r}")

print("no models:", vz._group_labels({}, "candidate", ["pass", None], 4))
```

Output:

```text
candidate
   tick at 0    'pass\n5,713 rows'
   tick at 1    'shot\n138 rows'
   tick at 2    'other\n1,363 rows'
   tick at 3    'no event\n9,047 rows'
   tick at 4.35 'macro F1\n(4 classes)'
end_to_end
   tick at 0    'pass\n6,062 events'
   tick at 1    'shot\n171 events'
   tick at 2    'other\n3,083 events'
   tick at 3.35 'macro F1\n(3 classes)'
no models: ([0.0, 1.35], ['pass', 'macro F1\n(4 classes)'])
```

The committed results have 5,713 candidate rows labelled pass, but 6,062 labelled passes end to
end: some passes have no candidate assigned to them and count as misses there.

**Used by:** [`_results_overview_figure`](#u-results-overview-figure).

---

<a id="results-overview-figure"></a>

## `results_overview_figure`

*function* · [`visualize.py:738`](../../src/tracking_events/visualize.py#L738)

```python
def results_overview_figure(lomo: Mapping[str, Any] | None, variant: str = "synced") -> Figure:
```

Builds the figure `results_overview.png`, the main result of the project: F1 per class for every
model under leave-one-match-out evaluation (each of the 7 matches is predicted by models trained
on the other six). It is the public entry point; it switches on the module style and hands over
to [`_results_overview_figure`](#u-results-overview-figure).

**Inputs:** `lomo` is the parsed `lomo_metrics.json` (or `None`); `variant` is the label variant,
`"synced"` by default.

**Returns** a matplotlib `Figure`, 12 x 6.2 inches. Nothing is saved.

**What the figure shows.** Two bar panels. (a) *Candidate level*: every detected ball touch is
classified as pass, shot, other or no event, and F1 is computed over those rows. (b) *End to
end*: every labelled event must be found by a candidate predicted as its class within 0.5 s, so
touches the detector missed count against the model. In each panel the right-most group is
macro F1, the unweighted mean over the classes. Error bars are the stored bootstrap 95%
intervals.

```python
fig = vz.results_overview_figure(lomo)

tmp = Path(tempfile.mkdtemp())
vz.save_figure(fig, tmp / "results_overview.png")
print("identical to the committed figures/results_overview.png:",
      (tmp / "results_overview.png").read_bytes() == Path("figures/results_overview.png").read_bytes())
show_text(fig.texts[1].get_text())
show_figure(fig, dpi=80)
```

Output:

```text
identical to the committed figures/results_overview.png: True
7 matches, each predicted by models trained on the other matches (synced labels). Pass is the
    headline class; with only 171 labelled shots, shot scores are uncertain.
[figure shown below: 12.0 x 6.2 in]
```

![Figure produced by the example above](img/256fcdc291aa4189.png)

Reading the committed result: passes are detected well by both learned models (F1 about 0.9),
shots have wide intervals because there are only 171 of them, and "other" events are barely
found, which pulls macro F1 down.

**Used by:** [`run`](#run) (the command line) and the tests.

---

<a id="u-results-overview-figure"></a>

## `_results_overview_figure`

*function, internal helper* · [`visualize.py:744`](../../src/tracking_events/visualize.py#L744)

```python
def _results_overview_figure(lomo: Mapping[str, Any] | None, variant: str) -> Figure:
```

Lays out and draws the results overview. It is the body of [`results_overview_figure`](#results-overview-figure) and expects
to be called inside [`_style()`](#u-style).

**How it works.**

1. Get the model blocks with [`_variant_models`](#u-variant-models) and the shared numbers from [`_reference_block`](#u-reference-block).
2. Make two panels with a common y-axis from 0 to 1.08: candidate level with the groups pass,
   shot, other, no event and macro F1; end to end with pass, shot, other and macro F1. The title
   of the second panel quotes the stored matching tolerance ("within 0.5 s").
3. Per panel: [`_bar_groups`](#u-bar-groups) draws the bars (values printed for pass and macro F1),
   [`_group_labels`](#u-group-labels) gives the ticks, and a dotted vertical line separates the macro group. With
   no models the panel says "no LOMO results yet".
4. Heading: the subtitle quotes the number of matches and of labelled shots from
   `variants.<variant>.dataset`.
5. Legend: one swatch per model, labelled by [`_model_legend_label`](#u-model-legend-label).
6. Footnote: what the error bars are (with `bootstrap.n_boot`), the row and event totals, the
   note on the noisy "other" class, and the "Partial results" line from [`_lomo_partial_notes`](#u-lomo-partial-notes)
   (missing models) plus [`_coverage_notes`](#u-coverage-notes) (models with folds missing).

The example is an unfinished run made by hand: TabPFN has 3 of 7 folds and the full-context
TabPFN has not run.

```python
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

Output:

```text
legend: ['Rules', 'XGBoost', 'TabPFN (3,000-row context) (3/7 folds)']
footnote:
Error bars: bootstrap 95% interval (percentile, 1,000 resamples of match halves); numbers above
    bars: pass and macro F1.
Candidate level: all 1,000 candidate rows pooled over the held-out matches, macro F1 over 4 classes.
    End to end: 450 labelled events, each matched one-to-one to a candidate predicted as its class
    within 0.5 s (events with no candidate are misses), macro F1 over the 3 event classes.
'other' labels (duels, clearances, tackles) stay on the per-half-aligned event clock (not moved to
    the kick), so that class is noisy (see NOTES.md).
Partial results: not yet available (synced): TabPFN (full context); TabPFN (3,000-row context) has 3
    of 7 folds done, so its scores cover fewer rows (430 candidate rows, 190 labelled events);
    supports on the axis are those of the model with the most folds.
[figure shown below: 12.0 x 6.2 in]
```

![Figure produced by the example above](img/5f799b78811abe0f.png)

The legend marks TabPFN with "(3/7 folds)". The footnote takes its totals (1,000 rows, 450
events) from the reference block, here the rules, and ends with the "Partial results" line: the
missing model, and the smaller coverage of the unfinished one. Every bar that is drawn is still
a stored number.

**Used by:** [`results_overview_figure`](#results-overview-figure) only.

**Watch out:** the input is not modified, and the tests check this (`test_lomo_input_is_not_modified`).

## Setup for the examples in this part of the module

The examples read the committed result files once (`RES`) and use two kinds of clip input.
`toy_match` and `toy_clip` build a 20-second synthetic match that can be checked by hand: the
ball moves from x = -30 m to x = +40 m, there are two home and two away players at random
positions, and the fourth player is never on the pitch (his coordinates are `NaN`).
`real_match` loads the cached real match `J03WPY` and builds its labelled events the way the
dataset builder does. No model predictions are cached on this machine, so
`stand_in_predictions` invents some, and `real_clip` puts the pieces together.

```python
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

---

<a id="candidate-recall-table"></a>

## `candidate_recall_table`

*function* · [`visualize.py:830`](../../src/tracking_events/visualize.py#L830)

```python
def candidate_recall_table(recall: Mapping[str, Any] | None, tolerance_s: float = 0.5
                           ) -> pd.DataFrame:
```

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

```python
rec = RES.recall["recall"]
print("clocks in the file:", list(rec))
print("rows stored for the raw clock:", len(rec["raw"]), "- the first three:")
print(pd.DataFrame(rec["raw"][:3]).to_string(index=False))
print()
print("candidate_recall_table(recall, 0.5):")
print(vz.candidate_recall_table(RES.recall, 0.5).round(3).to_string(index=False))
```

Output:

```text
clocks in the file: ['raw', 'aligned', 'diag_aligned_time_only', 'diag_local_offset', 'synced']
rows stored for the raw clock: 120 - the first three:
 tolerance_s label_name  n_events  n_matched match_id   recall
        0.25       pass       891        308   J03WPY 0.345679
        0.25       shot        26          5   J03WPY 0.192308
        0.25  pass+shot       917        313   J03WPY 0.341330

candidate_recall_table(recall, 0.5):
  clock label_name  recall  n_events  n_matched
    raw       pass   0.657      6062       3980
    raw       shot   0.480       171         82
aligned       pass   0.684      6062       4145
aligned       shot   0.485       171         83
 synced       pass   0.955      6062       5788
 synced       shot   0.813       171        139
```

Each clock has 120 stored rows (per match and pooled, three tolerances, five class groups). Two
rows per clock survive. On the raw clock only 66% of the 6,062 labelled passes have a candidate
within 0.5 s; after moving the labels onto the kick it is 95%.

```python
print(vz.candidate_recall_table(RES.recall, 1.0).round(3).to_string(index=False))
print()
print("no file:", vz.candidate_recall_table(None).shape, "rows x columns")
```

Output:

```text
  clock label_name  recall  n_events  n_matched
    raw       pass   0.888      6062       5386
    raw       shot   0.643       171        110
aligned       pass   0.894      6062       5418
aligned       shot   0.702       171        120
 synced       pass   0.973      6062       5901
 synced       shot   0.854       171        146

no file: (0, 5) rows x columns
```

**Used by:** [`_label_variants_figure`](#u-label-variants-figure) for the bars of panel (e), always with 0.5 s.

---

<a id="u-zoom-range"></a>

## `_zoom_range`

*function, internal helper* · [`visualize.py:845`](../../src/tracking_events/visualize.py#L845)

```python
def _zoom_range(values: Sequence[float], step: float = 0.05,
                min_width: float = 0.1) -> tuple[float, float]:
```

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

```python
for values in ([0.88, 0.90, 0.91], [0.31, 0.62], [0.5], [0.52], [0.97, 0.99], [0.0, 1.0], []):
    print(f"{str(values):<19} -> {vz._zoom_range(values)}")
```

Output:

```text
[0.88, 0.9, 0.91]   -> (0.85, 0.95)
[0.31, 0.62]        -> (0.25, 0.65)
[0.5]               -> (0.45, 0.55)
[0.52]              -> (0.475, 0.575)
[0.97, 0.99]        -> (0.925, 1.0)
[0.0, 1.0]          -> (0.0, 1.0)
[]                  -> (0.0, 1.0)
```

For `[0.88, 0.90, 0.91]` the margin is 0.01 (8% of 0.03 would be less), so the padded range is
0.87 to 0.92, which rounds outwards to 0.85 and 0.95. For `[0.52]` step 3 gives 0.50 to 0.55,
only 0.05 wide, so step 4 widens it to 0.475 to 0.575.

**Used by:** [`_label_variants_figure`](#u-label-variants-figure), once per F1 panel, with every plotted point and both ends
of every interval as `values`.

**Watch out:** the docstring promises limits on the 0.05 grid and a width of at least 0.1.
Both can fail. Step 4 moves by half steps, so `[0.52]` ends on 0.475. Step 5 clips after the
widening, so `[0.97, 0.99]` ends up only 0.075 wide.

---

<a id="label-variants-figure"></a>

## `label_variants_figure`

*function* · [`visualize.py:860`](../../src/tracking_events/visualize.py#L860)

```python
def label_variants_figure(
    lomo: Mapping[str, Any] | None, recall: Mapping[str, Any] | None
) -> Figure:
```

Builds the figure `label_variants.png`, the robustness check of the project. Every model is
scored against two sets of labels: `synced` (passes and shots moved onto the kick in the
tracking, tolerance 0.5 s) and `rawclock` (event times shifted by one constant per match half,
tolerance 1.0 s). The figure puts the two scores of every model next to each other and, in a
fifth panel, shows why two variants exist.

**Inputs.** `lomo` is the parsed `lomo_metrics.json` (LOMO means leave-one-match-out: each match
is predicted by models trained on the other six). `recall` is the parsed
`candidate_recall.json`. Either may be `None`; the figure then says what is missing.

**Returns** a matplotlib `Figure` of 12 x 6.9 inches. The function only switches on the module's
plot style ([`_style()`](#u-style)) and calls [`_label_variants_figure`](#u-label-variants-figure), which does the drawing.

The example prints two of the plotted values per model and then shows the figure made from the
committed results. ([`_metric`](#u-metric) reads one F1 and its stored 95% interval from a model's block.)

```python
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

Output:

```text
rules     synced: pass F1 0.775 [0.759, 0.790]  rawclock: pass F1 0.551 [0.511, 0.592]
xgboost   synced: pass F1 0.882 [0.871, 0.892]  rawclock: pass F1 0.501 [0.485, 0.517]
tabpfn    synced: pass F1 0.884 [0.873, 0.894]  rawclock: pass F1 0.496 [0.479, 0.511]
[figure shown below: 12.0 x 6.9 in]
```

![Figure produced by the example above](img/f29af7482d66f9ed.png)

Filled markers are the `synced` scores, hollow markers the `rawclock` scores. In panel (a) the
learned models are far to the right of the rules on the `synced` labels (0.88 against 0.78) and
to the left of them on the `rawclock` labels. Panel (e) explains it: against the event clock
only two thirds of the passes have a candidate within 0.5 s.

**Used by:** [`run`](#run), which saves the result as `figures/label_variants.png`.

---

<a id="u-label-variants-figure"></a>

## `_label_variants_figure`

*function, internal helper* · [`visualize.py:868`](../../src/tracking_events/visualize.py#L868)

```python
def _label_variants_figure(lomo: Mapping[str, Any] | None,
                           recall: Mapping[str, Any] | None) -> Figure:
```

Draws the label-variants figure. [`label_variants_figure`](#label-variants-figure) is the public wrapper; this function
contains the layout.

**How it works.**

1. Read the model blocks of both variants with [`_variant_models`](#u-variant-models). The models shown are the
   three core models (Rules, XGBoost, TabPFN with the 3,000-row context) that have `synced`
   results, plus any model with `rawclock` results.
2. Make a 2 x 3 grid. The left 2 x 2 block holds four panels: (a) end-to-end pass F1, (b)
   end-to-end macro F1, (c) candidate-level pass F1, (d) candidate-level macro F1. *End to end*
   scores labelled events found at the right time with the right class; *candidate level* scores
   the classifier on the candidates only.
3. In each panel every model has one row. The `synced` value sits slightly above the row
   centre with a filled marker, the `rawclock` value slightly below with a hollow one. A
   horizontal line with end caps shows the stored bootstrap 95% interval, drawn exactly as
   stored ([`_draw_interval`](#u-draw-interval)).
4. The x axis is zoomed with [`_zoom_range`](#u-zoom-range) over all points and interval ends of the panel. The
   axis label states the zoom, so nobody reads the axis as starting at 0.
5. Panel (e) takes the right column: bars from [`candidate_recall_table(recall, 0.5)`](#candidate-recall-table), one pair
   (pass, shot) per label clock, each with its percentage, and a dashed line at the 95% that the
   project plan had set as target.
6. Title, legend and footnotes. Missing models or a missing `rawclock` stage are named in a
   "Partial results" footnote ([`_lomo_partial_notes`](#u-lomo-partial-notes)).

The example reads the drawn objects back from the figure.

```python
with vz._style():
    fig = vz._label_variants_figure(RES.lomo, RES.recall)

for ax in fig.axes[:4]:
    lo, hi = ax.get_xlim()
    print(f"{ax.get_title('left'):<31} x axis {lo:.2f} to {hi:.2f}, {len(ax.lines)} markers")

bars = [p for p in fig.axes[4].patches if (p.get_gid() or "").startswith("class:")]
print("panel (e) bars:", [(p.get_gid()[6:], round(p.get_height(), 3)) for p in bars])
```

Output:

```text
(a) End to end: pass F1         x axis 0.40 to 0.95, 6 markers
(b) End to end: macro F1        x axis 0.25 to 0.60, 6 markers
(c) Candidate level: pass F1    x axis 0.30 to 1.00, 6 markers
(d) Candidate level: macro F1   x axis 0.30 to 0.75, 6 markers
panel (e) bars: [('pass', np.float64(0.657)), ('shot', np.float64(0.48)), ('pass', np.float64(0.684)), ('shot', np.float64(0.485)), ('pass', np.float64(0.955)), ('shot', np.float64(0.813))]
```

Each F1 panel has six markers: three models times two variants. The six bars are the six rows
of [`candidate_recall_table`](#candidate-recall-table).

With no input at all the figure is still produced and says so:

```python
with vz._style():
    fig = vz._label_variants_figure(None, None)
for line in vz.figure_text(fig).splitlines():
    if "not available" in line or "no LOMO" in line:
        print(line)
```

Output:

```text
Partial results: lomo_metrics.json not available.
no LOMO results yet
no LOMO results yet
no LOMO results yet
no LOMO results yet
candidate_recall.json not available
```

**Used by:** [`label_variants_figure`](#label-variants-figure) only.

**Watch out:** call it inside `with vz._style():` as above. Without the style it still draws,
with matplotlib's default fonts and frames.

---

<a id="confusion-figure"></a>

## `confusion_figure`

*function* · [`visualize.py:994`](../../src/tracking_events/visualize.py#L994)

```python
def confusion_figure(lomo: Mapping[str, Any] | None, variant: str = "synced") -> Figure:
```

Builds the figure `confusion.png`: one confusion matrix per model. A *confusion matrix* counts,
for every true class (rows), how the candidates of that class were predicted (columns). The
classes are no event, pass, shot and other. The counts are pooled over the seven
leave-one-match-out folds, so every candidate of every match appears once, predicted by a model
that never saw its match.

**Inputs.** `lomo` is the parsed `lomo_metrics.json` or `None`; `variant` picks the label
variant (`"synced"` by default).

**Returns** a matplotlib `Figure`. The function switches on the module's plot style and calls
[`_confusion_figure`](#u-confusion-figure).

```python
conf = np.array(RES.lomo["variants"]["synced"]["models"]["xgboost"]["candidate"]["confusion"])
print("XGBoost counts; rows = true class, columns = predicted (no_event, pass, shot, other):")
print(conf)

fig = vz.confusion_figure(RES.lomo)
show_figure(fig, dpi=55)
```

Output:

```text
XGBoost counts; rows = true class, columns = predicted (no_event, pass, shot, other):
[[8359  492   21  175]
 [ 354 5289    6   64]
 [  30   21   83    4]
 [1012  210    1  140]]
[figure shown below: 13.5 x 5.3 in]
```

![Figure produced by the example above](img/0bc42c2b91f9c18e.png)

Each cell shows the share of its row and the count below it. The bottom row of every learned
model shows the weak spot: about three quarters of the true "other" candidates are predicted as
"no event".

**Used by:** [`run`](#run), which saves the result as `figures/confusion.png`.

---

<a id="u-confusion-figure"></a>

## `_confusion_figure`

*function, internal helper* · [`visualize.py:1000`](../../src/tracking_events/visualize.py#L1000)

```python
def _confusion_figure(lomo: Mapping[str, Any] | None, variant: str) -> Figure:
```

Draws the confusion matrices. [`confusion_figure`](#confusion-figure) is the public wrapper.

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
   [`_lomo_partial_notes`](#u-lomo-partial-notes).

The example does step 2 by hand for XGBoost and compares it with the text drawn in the figure.

```python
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

Output:

```text
row shares in percent:
[[92  5  0  2]
 [ 6 93  0  1]
 [22 15 60  3]
 [74 15  0 10]]
first row as drawn: ['92% / 8,359', '5% / 492', '0% / 21', '2% / 175']
row totals as drawn: ['n=9,047', 'n=5,713', 'n=138', 'n=1,363']
figure size in inches: [13.5  5.3] for 4 models
```

8,359 of 9,047 true "no event" candidates are predicted as such, which is the 92% in the first
cell.

```python
with vz._style():
    fig = vz._confusion_figure(None, "synced")
print([line for line in vz.figure_text(fig).splitlines() if "LOMO" in line or "Partial" in line])
```

Output:

```text
['Partial results: lomo_metrics.json not available.', 'no LOMO results yet']
```

**Used by:** [`confusion_figure`](#confusion-figure) only.

---

<a id="u-symmetric-limit"></a>

## `_symmetric_limit`

*function, internal helper* · [`visualize.py:1086`](../../src/tracking_events/visualize.py#L1086)

```python
def _symmetric_limit(values: Sequence[float], floor: float = 0.02) -> float:
```

Returns the half-width of an axis that is symmetric around zero and wide enough for all
`values`. The paired-difference figure plots differences between two models, so zero ("no
difference") must sit in the middle.

**How it works.** Take the largest absolute value (ignoring `None`, `NaN` and infinities),
add 25% headroom and round up to the next hundredth. With no usable value, or only tiny ones,
the result is `floor`: the function uses `floor * 0.8` as a lower bound before the 25% are
added, and 0.8 x 1.25 = 1.

```python
cases = [([-0.0255, 0.0217, 0.0061], 0.02), ([0.1, -0.3], 0.02), ([0.001], 0.02),
         ([None, float("nan")], 0.02), ([], 0.05)]
for values, floor in cases:
    print(f"{str(values):<26} floor={floor}  ->  axis from -L to +L with L = "
          f"{vz._symmetric_limit(values, floor)}")
```

Output:

```text
[-0.0255, 0.0217, 0.0061]  floor=0.02  ->  axis from -L to +L with L = 0.04
[0.1, -0.3]                floor=0.02  ->  axis from -L to +L with L = 0.38
[0.001]                    floor=0.02  ->  axis from -L to +L with L = 0.02
[None, nan]                floor=0.02  ->  axis from -L to +L with L = 0.02
[]                         floor=0.05  ->  axis from -L to +L with L = 0.06
```

First line: 0.0255 x 1.25 = 0.0319, rounded up to 0.04.

**Used by:** [`_paired_difference_figure`](#u-paired-difference-figure), for the x axis of panel (a) (floor 0.02) and the y axis
of panels (b) and (c) (floor 0.05).

---

<a id="u-join-words"></a>

## `_join_words`

*function, internal helper* · [`visualize.py:1092`](../../src/tracking_events/visualize.py#L1092)

```python
def _join_words(items: Sequence[str]) -> str:
```

Joins a list of words into an English enumeration: commas between the items and "and" before
the last one.

```python
for items in (["all rows"], ["all rows", "6 matches"], ["all rows", "5 matches", "6 matches"]):
    print(f"{len(items)} item(s): {vz._join_words(items)}")
```

Output:

```text
1 item(s): all rows
2 item(s): all rows and 6 matches
3 item(s): all rows, 5 matches and 6 matches
```

**Used by:** the footnotes of the learning-curve figure and of [`_paired_difference_figure`](#u-paired-difference-figure), in
sentences such as "At all rows, 5 matches and 6 matches some repeats coincide".

**Watch out:** an empty list raises `IndexError`. Both callers check for that before calling.

---

<a id="curve-split-counts"></a>

## `curve_split_counts`

*function* · [`visualize.py:1097`](../../src/tracking_events/visualize.py#L1097)

```python
def curve_split_counts(curve: Mapping[str, Any] | None, variant: str = "synced"
                       ) -> dict[str, dict[int, readme_tables.SplitCounts]]:
```

Returns, for every size of both learning curves, in how many repeats TabPFN scored higher than
XGBoost, counted the same way as in the README table.

Some background. A *learning curve* shows the score against the amount of training data. There
are two curves: `rows` (100, 300, 1,000, 3,000 or all candidate rows) and `matches` (1 to 6
training matches). Every point is repeated 10 times; a *repeat* holds out one match and draws
the training data from the other six. With all six training matches the split is fixed by the
held-out match, and there are only seven matches, so some of the 10 repeats are the same split
twice. Such repeats *coincide*. The README counts every distinct split once, and this function
fetches exactly those counts ([`readme_tables.curve_split_counts`](readme_tables.md#curve-split-counts)) so that figure and table
cannot disagree.

**Returns** a dict `{"rows": {...}, "matches": {...}}`. The inner keys are sizes, with `-1`
(the module constant `_ALL`) standing for "all rows", which is `None` in the JSON. The values
are [`readme_tables.SplitCounts`](readme_tables.md#SplitCounts) objects:

| Field | Meaning |
| --- | --- |
| `wins` | repeats (distinct splits) in which TabPFN had the higher macro F1 |
| `n` | number of splits counted in `wins` |
| `n_repeats` | repeats stored in the file for this size, coinciding ones included |
| `n_coinciding` | repeats that repeat an earlier split |
| `decided` | `False` if the stored scores cannot settle the outcome of coinciding repeats |

```python
from dataclasses import asdict

counts = vz.curve_split_counts(RES.curve)
rows = [{"curve": curve, "size_key": size, **asdict(c)}
        for curve, by_size in counts.items() for size, c in by_size.items()]
print(pd.DataFrame(rows).to_string(index=False))
print()
print("no file:", vz.curve_split_counts(None))
```

Output:

```text
  curve  size_key  wins  n  n_repeats  n_coinciding  decided
   rows       100     8 10         10             0     True
   rows       300     8 10         10             0     True
   rows      1000     6 10         10             0     True
   rows      3000     7 10         10             0     True
   rows        -1     3  7         10             3     True
matches         1     9 10         10             0     True
matches         2     3 10         10             0     True
matches         3     2 10         10             0     True
matches         4     3 10         10             0     True
matches         5     4  9         10             1     True
matches         6     3  7         10             3     True

no file: {'rows': {}, 'matches': {}}
```

At 100 rows TabPFN wins 8 of 10 repeats. At "all rows" (`size_key` -1) three of the ten repeats
coincide with earlier ones, so seven distinct splits are counted and TabPFN wins 3 of them.

**Used by:** [`_paired_difference_figure`](#u-paired-difference-figure) for the `k/n` labels under the points of panels (b) and
(c) and for the footnote about coinciding repeats.

---

<a id="coinciding-sizes"></a>

## `coinciding_sizes`

*function* · [`visualize.py:1108`](../../src/tracking_events/visualize.py#L1108)

```python
def coinciding_sizes(curve: Mapping[str, Any] | None, variant: str = "synced") -> list[str]:
```

Lists, as readable labels, the learning-curve sizes at which some repeats are the same split
twice. A *repeat* holds out one match and trains on the others; with five or six of the six
remaining matches in the training set there are few distinct ways to do that, so two of the 10
repeats can be identical in held-out match, training size and stored scores for every model.

**Returns** a list of labels, first for the `rows` curve, then for the `matches` curve. The
duplicates come from [`readme_tables.curve_coinciding_repeats`](readme_tables.md#curve-coinciding-repeats), the labels from
[`readme_tables.size_label`](readme_tables.md#size-label). No file gives an empty list.

```python
print(vz.coinciding_sizes(RES.curve))
print(vz.coinciding_sizes(None))
```

Output:

```text
['all rows', '5 matches', '6 matches']
[]
```

**Used by:** the footnote of the learning-curve figure ([`_learning_curve_figure`](#u-learning-curve-figure)): "At all rows,
5 matches and 6 matches some repeats coincide …; lines and bands include every repeat."

---

<a id="curve-paired-points"></a>

## `curve_paired_points`

*function* · [`visualize.py:1120`](../../src/tracking_events/visualize.py#L1120)

```python
def curve_paired_points(curve: Mapping[str, Any] | None, variant: str = "synced"
                        ) -> pd.DataFrame:
```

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

```python
points = vz.curve_paired_points(RES.curve)
print(points.to_string(index=False))
print()
print("no file:", vz.curve_paired_points(None).shape, "rows x columns")
```

Output:

```text
  curve  size_key  n_repeats  diff_mean  diff_std  n_tabpfn_wins  n_ties
matches         1         10     0.0111    0.0128              9       0
matches         2         10    -0.0177    0.0261              3       0
matches         3         10    -0.0182    0.0225              2       0
matches         4         10    -0.0018    0.0316              3       0
matches         5         10     0.0014    0.0380              4       0
matches         6         10    -0.0091    0.0178              3       0
   rows       100         10     0.0364    0.0344              8       0
   rows       300         10     0.0336    0.0489              8       0
   rows      1000         10     0.0251    0.0462              6       0
   rows      3000         10     0.0071    0.0174              7       0
   rows        -1         10    -0.0091    0.0178              3       0

no file: (0, 7) rows x columns
```

With 100 training rows TabPFN is 0.036 ahead on average. With all rows (`size_key` -1) XGBoost
is 0.009 ahead.

**Used by:** [`_paired_difference_figure`](#u-paired-difference-figure) for the lines and bars of panels (b) and (c).

---

<a id="paired-difference-figure"></a>

## `paired_difference_figure`

*function* · [`visualize.py:1137`](../../src/tracking_events/visualize.py#L1137)

```python
def paired_difference_figure(
    lomo: Mapping[str, Any] | None, curve: Mapping[str, Any] | None, variant: str = "synced"
) -> Figure:
```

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

The function switches on the module's plot style and calls [`_paired_difference_figure`](#u-paired-difference-figure).

```python
entry = RES.lomo["variants"]["synced"]["paired"]["tabpfn_minus_xgboost"]["end_to_end_pass_f1"]
print("one stored LOMO pair:", entry)

fig = vz.paired_difference_figure(RES.lomo, RES.curve)
show_figure(fig, dpi=60)
```

Output:

```text
one stored LOMO pair: {'tabpfn': 0.8839, 'xgboost': 0.8822, 'difference': 0.0017, 'ci95': [-0.0026, 0.0059], 'n_halves': 14}
[figure shown below: 12.0 x 7.5 in]
```

![Figure produced by the example above](img/28a7791faa1d6daa.png)

The printed entry is the fourth dot of the first group in panel (a): TabPFN 0.0017 above
XGBoost, interval from -0.0026 to +0.0059, which contains 0. In panel (b) TabPFN leads with
little training data and the lead shrinks towards "all rows", where TabPFN is fitted on a
3,000-row subsample (shaded region).

**Used by:** [`run`](#run), which saves the result as `figures/paired_difference.png`.

---

<a id="u-paired-difference-figure"></a>

## `_paired_difference_figure`

*function, internal helper* · [`visualize.py:1145`](../../src/tracking_events/visualize.py#L1145)

```python
def _paired_difference_figure(lomo: Mapping[str, Any] | None, curve: Mapping[str, Any] | None,
                              variant: str) -> Figure:
```

Draws the paired-difference figure. [`paired_difference_figure`](#paired-difference-figure) is the public wrapper.

**How it works.**

1. Panel (a) reads `variants.<variant>.paired` of `lomo_metrics.json`. The module constant
   `PAIRED_LOMO` lists the three pairs it knows (TabPFN minus XGBoost, uncapped TabPFN minus
   XGBoost, uncapped TabPFN minus capped TabPFN); each pair present in the file becomes a group.
   `PAIRED_METRICS` lists the four rows per group: candidate macro F1, candidate pass F1,
   end-to-end macro F1, end-to-end pass F1.
2. Per row: the stored `ci95` as a horizontal line ([`_draw_interval`](#u-draw-interval)), the stored `difference`
   as a marker in the colour of the first model, and the value as text such as `+0.002`.
3. The x axis runs from `-L` to `+L` with `L = _symmetric_limit(...)` over all differences and
   interval ends. The figure is 6 inches high and grows by 1.5 inches for every group beyond
   two.
4. Panels (b) and (c) read [`curve_paired_points`](#curve-paired-points). The x position is the training size (rows on
   a log axis, "all" at the mean actual row count; matches on a linear axis). The line is
   `diff_mean`, the vertical bars are `diff_mean ± diff_std`. The shared y axis is symmetric
   too, with a floor of 0.05.
5. Under each point stands `k/n`, the repeats TabPFN won. The numbers come from
   [`curve_split_counts`](#curve-split-counts) (each distinct split once) when its repeat count equals the stored one,
   otherwise from the stored `n_tabpfn_wins` and `n_repeats`.
6. The region where TabPFN's context is capped (more than 3,000 training rows) is shaded. On
   the matches panel the boundary is where the mean row count crosses the cap
   ([`_cap_boundary_matches`](#u-cap-boundary-matches)).
7. Footnotes explain the marks. Pairs that are missing, curves without results and repeat
   counts below the planned 10 go into a "Partial results" line.

```python
paired = RES.lomo["variants"]["synced"]["paired"]
rows = [{"pair": key, "metric": metric, "difference": paired[key][metric]["difference"],
         "ci95": paired[key][metric]["ci95"]}
        for key, _, _ in vz.PAIRED_LOMO for metric, _ in vz.PAIRED_METRICS]
print(pd.DataFrame(rows).to_string(index=False))
```

Output:

```text
                     pair              metric  difference              ci95
     tabpfn_minus_xgboost  candidate_macro_f1     -0.0025 [-0.0255, 0.0217]
     tabpfn_minus_xgboost   candidate_pass_f1      0.0015 [-0.0029, 0.0061]
     tabpfn_minus_xgboost end_to_end_macro_f1      0.0019 [-0.0214, 0.0278]
     tabpfn_minus_xgboost  end_to_end_pass_f1      0.0017 [-0.0026, 0.0059]
tabpfn_full_minus_xgboost  candidate_macro_f1      0.0041 [-0.0097, 0.0193]
tabpfn_full_minus_xgboost   candidate_pass_f1      0.0054  [0.0017, 0.0091]
tabpfn_full_minus_xgboost end_to_end_macro_f1      0.0087 [-0.0074, 0.0275]
tabpfn_full_minus_xgboost  end_to_end_pass_f1      0.0056  [0.0022, 0.0092]
 tabpfn_full_minus_tabpfn  candidate_macro_f1      0.0065 [-0.0101, 0.0233]
 tabpfn_full_minus_tabpfn   candidate_pass_f1      0.0039  [0.0012, 0.0066]
 tabpfn_full_minus_tabpfn end_to_end_macro_f1      0.0068 [-0.0098, 0.0228]
 tabpfn_full_minus_tabpfn  end_to_end_pass_f1      0.0039  [0.0016, 0.0064]
```

These twelve rows are everything panel (a) shows. The largest absolute value is 0.0278 (an
interval end), which gives `L = 0.04`:

```python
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

Output:

```text
panel (a) x axis:       (np.float64(-0.04), np.float64(0.04))
panels (b), (c) y axis: (np.float64(-0.11), np.float64(0.11))
k/n labels: {'wins:rows:100': '8/10', 'wins:rows:300': '8/10', 'wins:rows:1000': '6/10', 'wins:rows:3000': '7/10', 'wins:rows:-1': '3/7', 'wins:matches:1': '9/10', 'wins:matches:2': '3/10', 'wins:matches:3': '2/10', 'wins:matches:4': '3/10', 'wins:matches:5': '4/9', 'wins:matches:6': '3/7'}
figure height: 7.5 in (three groups in panel (a))
```

`wins:rows:-1` is the "all rows" point: 3 of 7, the count of distinct splits from
[`curve_split_counts`](#curve-split-counts), while the stored record says 3 of 10 repeats.

```python
with vz._style():
    fig = vz._paired_difference_figure(None, None, "synced")
print([line for line in vz.figure_text(fig).splitlines() if line.startswith("Partial")])
print("figure height:", fig.get_figheight(), "in")
```

Output:

```text
['Partial results: LOMO paired differences not available yet; learning-curve paired differences not reported yet.']
figure height: 6.0 in
```

**Used by:** [`paired_difference_figure`](#paired-difference-figure) only.

---

<a id="ClipWindow"></a>

## `ClipWindow`

*class* · [`visualize.py:1348`](../../src/tracking_events/visualize.py#L1348)

```python
@dataclass(frozen=True)
class ClipWindow:
```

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

```python
w = vz.ClipWindow("J03WPY", 1, t_start=1478.28, t_end=1494.28, t_shot=1490.28, n_pass=5,
                  n_events=9)
print(w)
print("length:", round(w.t_end - w.t_start, 2), "s")
try:
    w.t_shot = 0.0
except Exception as e:
    print("changing a field fails:", type(e).__name__)
```

Output:

```text
ClipWindow(match_id='J03WPY', period_id=1, t_start=1478.28, t_end=1494.28, t_shot=1490.28, n_pass=5, n_events=9)
length: 16.0 s
changing a field fails: FrozenInstanceError
```

**Used by:** [`select_clip_window`](#select-clip-window) creates it; [`build_clip_data`](#build-clip-data) cuts the tracking and the
events to it; [`save_clip_still`](#save-clip-still) uses `t_shot` to pick the frame; [`run`](#run) prints its fields.

---

<a id="select-clip-window"></a>

## `select_clip_window`

*function* · [`visualize.py:1360`](../../src/tracking_events/visualize.py#L1360)

```python
def select_clip_window(
    events: pd.DataFrame,
    frames: Mapping[str, pd.DataFrame],
    match_order: Sequence[str] = MATCH_IDS,
    lead_s: float = CLIP_LEAD_S,
    tail_s: float = CLIP_TAIL_S,
    min_alive: float = CLIP_MIN_ALIVE,
) -> ClipWindow | None:
```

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

**Returns** a [`ClipWindow`](#ClipWindow), or `None` if no window is eligible.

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

```python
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

Output:

```text
match  period  t_shot  start  end  in_tracking  alive_share  eligible  n_pass  n_events
    A       1     5.0   -7.0  9.0        False          1.0     False       0         1
    A       1    20.0    8.0 24.0         True          1.0      True       2         3
    A       1    40.0   28.0 44.0         True          1.0      True       3         5
    B       1    40.0   28.0 44.0         True          1.0      True       3         6

ClipWindow(match_id='B', period_id=1, t_start=28.0, t_end=44.0, t_shot=40.0, n_pass=3, n_events=6)
```

The shot at 5 s in match A is out: its window would start at -7 s. The shot at 20 s has 2
passes. The two shots at 40 s have 3 passes each, so the tie goes to the number of events: 6 in
match B against 5 in match A. Match B wins.

The next block changes one thing at a time.

```python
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

Output:

```text
as above:                        ('B', 40.0, 3, 6)
rows shuffled:                   ('B', 40.0, 3, 6)
one 'other' event less in B:     ('A', 40.0, 3, 5)
ball out of play from 29 s on:   ('A', 20.0, 2, 3)
   alive_share of the windows:   [1.0, 1.0, 0.083, 0.083]
no shot at all:                  None
```

The order of the rows does not matter. With one event less, both 40 s windows have 3 passes and
5 events, and match A wins because it comes first in `match_order`. With the ball out of play
from 29 s on, only 8% of the frames before the 40 s shots are in play, so the 20 s shot is the
only eligible one left.

Now the real match `J03WPY` with its 26 labelled shots (the `clock` column is the match clock
from [`_clock`](#u-clock)):

```python
match, real_events = real_match()
real_frames = {"J03WPY": match.frames[["period_id", "t", "ball_alive"]]}

scores = window_scores(real_events, real_frames)
scores.insert(1, "clock", [vz._clock(p, t) for p, t in zip(scores["period"], scores["t_shot"])])
print(scores.drop(columns=["match", "start", "end"]).round(2).to_string(index=False))
```

Output:

```text
clock  period  t_shot  in_tracking  alive_share  eligible  n_pass  n_events
 7:39       1  459.77         True         1.00      True       3         5
12:24       1  744.76         True         1.00      True       3         8
16:21       1  981.76         True         0.86     False       2         4
16:58       1 1018.44         True         0.28     False       1         5
21:09       1 1269.84         True         1.00      True       3         6
22:06       1 1326.96         True         1.00      True       1         4
24:43       1 1483.88         True         0.44     False       3         5
24:50       1 1490.28         True         0.97      True       5         9
25:48       1 1548.56         True         1.00      True       2         7
29:16       1 1756.24         True         1.00      True       3         4
40:37       1 2437.23         True         0.93     False       2         7
42:17       1 2537.24         True         1.00      True       2         5
45:33       1 2733.08         True         1.00      True       2         4
46:23       2   83.16         True         1.00      True       3         8
49:18       2  258.72         True         0.84     False       6         9
52:23       2  443.80         True         1.00      True       1         4
56:48       2  708.36         True         0.78     False       1         6
67:55       2 1375.20         True         1.00      True       1         5
68:48       2 1428.73         True         1.00      True       4         7
74:52       2 1792.08         True         1.00      True       4         6
76:51       2 1911.60         True         1.00      True       3         6
77:51       2 1971.48         True         1.00      True       3         4
91:43       2 2803.64         True         1.00      True       2         6
92:04       2 2824.32         True         0.28     False       1         4
93:23       2 2903.24         True         1.00      True       3         6
94:35       2 2975.96         True         1.00      True       4         6
```

```python
ranked = scores.loc[scores["eligible"]].sort_values(
    ["n_pass", "n_events", "period", "t_shot"], ascending=[False, False, True, True])
print("best eligible windows:")
print(ranked[["clock", "t_shot", "n_pass", "n_events"]].head(4).round(2).to_string(index=False))
print()
print(vz.select_clip_window(real_events, real_frames))
```

Output:

```text
best eligible windows:
clock  t_shot  n_pass  n_events
24:50 1490.28       5         9
68:48 1428.73       4         7
74:52 1792.08       4         6
94:35 2975.96       4         6

ClipWindow(match_id='J03WPY', period_id=1, t_start=1478.276, t_end=1494.276, t_shot=1490.276, n_pass=5, n_events=9)
```

The window with the most passes (6, shot at 49:18) is not eligible: the ball is in play in only
84% of its build-up. The shot at 24:50 has 5 passes and 97% in play and wins. Its window also
contains the earlier shot at 24:43, whose own window fails the in-play test.

In the full run the function sees all seven matches. The committed clip
(`figures/detected_events.gif`) shows the window it picked there: match `J03WOY`, second half,
76:39 to 76:55.

**Used by:** [`load_clip_inputs`](#load-clip-inputs).

**Watch out:** passes are counted over the whole window, including the 4 s after the shot, and
the in-play test covers only the 12 s before the shot. The caption drawn on the clip says
"shot with most passes before it", which is a simplification.

---

<a id="choose-clip-model"></a>

## `choose_clip_model`

*function* · [`visualize.py:1413`](../../src/tracking_events/visualize.py#L1413)

```python
def choose_clip_model(available: Mapping[str, set[str]], match_id: str) -> str | None:
```

Decides whose detections the clip shows. The clip must show *out-of-sample* predictions: the
chosen match must have been predicted by a model trained on the other matches, and that
prediction must be in the cache of the experiment run. The function walks through the module
constant `CLIP_MODELS = ("tabpfn", "xgboost", "rules")` and returns the first model that has
such predictions for `match_id`, or `None` if no model has.

**Inputs.** `available` maps a model name to the set of match ids for which its held-out
predictions are cached.

```python
print("order of preference:", vz.CLIP_MODELS)
print(vz.choose_clip_model({"tabpfn": {"A"}, "xgboost": {"A"}}, "A"))
print(vz.choose_clip_model({"tabpfn": {"B"}, "xgboost": {"A"}}, "A"))
print(vz.choose_clip_model({"rules": {"A"}}, "A"))
print(vz.choose_clip_model({}, "A"))
```

Output:

```text
order of preference: ('tabpfn', 'xgboost', 'rules')
tabpfn
xgboost
rules
None
```

In the second call TabPFN has predictions only for match B, so XGBoost is used for match A.

**Used by:** [`load_clip_inputs`](#load-clip-inputs). When the result is not TabPFN, it adds a note to the clip's
subtitle that says so.

---

<a id="ClipData"></a>

## `ClipData`

*class* · [`visualize.py:1422`](../../src/tracking_events/visualize.py#L1422)

```python
@dataclass
class ClipData:
```

Everything the renderer needs to draw the clip, already cut to the chosen window: positions per
frame, the events to mark, the texts and the counts for the caption. `n` below is the number of
tracking frames in the window (401 for 16 s at 25 frames per second).

| Field | Content |
| --- | --- |
| `window` | the [`ClipWindow`](#ClipWindow) |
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

```python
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

Output:

```text
title: Home FC vs Away FC (SYN), 1st half, 0:02-0:03
frames: 26 from t = 2.0 to 3.0
ball (26, 2) | home (26, 2, 2) | away (26, 2, 2)
labelled:
  t label_name      x    y
2.2       pass -22.28 6.69
2.4       shot -21.58 7.17
detected:
   t label_name      x    y
2.24       pass -22.14 6.79
2.60      other -20.88 7.62
counts: 2 labelled, 1 hit, 1 false alarm
```

One second of tracking is 26 frames (both ends included).

**Used by:** [`build_clip_data`](#build-clip-data) creates it; [`ClipRenderer`](#ClipRenderer), [`make_clip_gif`](#make-clip-gif), [`save_clip_still`](#save-clip-still) and
[`run`](#run) read it.

---

<a id="ClipData--caption"></a>

## `ClipData.caption`

*method* · [`visualize.py:1444`](../../src/tracking_events/visualize.py#L1444)

```python
@property
def caption(self) -> str:
```

The one-line summary printed under the clip's subtitle: how many labelled events of this window
the model detected and how many detections were false alarms. It also reminds the viewer that
the passage was picked by a rule and is not a typical 16 seconds. It is a property, so it is
read without brackets.

```python
clip = toy_clip()
print(clip.caption)

clip.n_false_alarms = 2
print(clip.caption)
```

Output:

```text
This window: 1 of 2 labelled events detected (same class, ±0.5 s), 1 false alarm; picked by rule (shot with most passes before it), not typical.
This window: 1 of 2 labelled events detected (same class, ±0.5 s), 2 false alarms; picked by rule (shot with most passes before it), not typical.
```

The word "alarm" gets its plural from [`_plural`](#u-plural). The tolerance is printed with `:g`, so 0.5
appears as "0.5" and 1.0 as "1".

**Used by:** [`ClipRenderer._build`](#ClipRenderer--u-build).

---

<a id="ClipData--first-alive"></a>

## `ClipData.first_alive`

*method* · [`visualize.py:1452`](../../src/tracking_events/visualize.py#L1452)

```python
@property
def first_alive(self) -> int:
```

Index of the first frame of the clip in which the ball is in play. If the clip starts during a
stoppage, the GIF skips those leading frames. If the ball is never in play, the property
returns 0. It is a property, read without brackets.

```python
clip = toy_clip()
print("ball in play from the start:", clip.first_alive)

clip.alive[:10] = False  # first 0.4 s out of play
print("first 10 frames out of play:", clip.first_alive)

clip.alive[:] = False
print("never in play:              ", clip.first_alive)
```

Output:

```text
ball in play from the start: 0
first 10 frames out of play: 10
never in play:               0
```

**Used by:** [`make_clip_gif`](#make-clip-gif), as the first frame it renders.

---

<a id="u-clock"></a>

## `_clock`

*function, internal helper* · [`visualize.py:1458`](../../src/tracking_events/visualize.py#L1458)

```python
def _clock(period: int, t: float) -> str:
```

Turns a time inside a half into the match clock that viewers know, as `minutes:seconds`. `t` is
in seconds since the start of the half; the second half starts at 45:00.

```python
for period, t in [(1, 0.0), (1, 59.99), (1, 1478.28), (1, 2733.08), (2, 83.16), (2, 1911.6)]:
    print(f"period {period}, t = {t:>7} s  ->  {vz._clock(period, t)}")
```

Output:

```text
period 1, t =     0.0 s  ->  0:00
period 1, t =   59.99 s  ->  0:59
period 1, t = 1478.28 s  ->  24:38
period 1, t = 2733.08 s  ->  45:33
period 2, t =   83.16 s  ->  46:23
period 2, t =  1911.6 s  ->  76:51
```

Seconds are cut off and never rounded up: 59.99 s is still 0:59. Minutes keep counting past 59.

**Used by:** [`build_clip_data`](#build-clip-data) for the clip title and [`run`](#run) for its log line.

**Watch out:** first-half stoppage time is not treated specially. A first-half time of 2,733 s
prints as 45:33, and the second half starts again at 45:00, so the two clocks overlap.

---

<a id="build-clip-data"></a>

## `build_clip_data`

*function* · [`visualize.py:1463`](../../src/tracking_events/visualize.py#L1463)

```python
def build_clip_data(
    match: MatchData, events: pd.DataFrame, preds: pd.DataFrame, window: ClipWindow, model: str,
    note: str = "", tolerance_s: float = TOLERANCE_S,
) -> ClipData:
```

Collects everything the clip shows for one window of one match: the tracking frames, the
labelled events, the model's detections, and the counts for the caption. The result is a
[`ClipData`](#ClipData).

**Inputs**

- `match`: the [`MatchData`](schema.md#MatchData) of the match (frame table, player positions, team of each player).
- `events`: labelled events, columns `match_id, period_id, t, label_name`. It may contain
  other matches; they are filtered out.
- `preds`: the model's predictions, one row per candidate, columns
  `match_id, period_id, t, pred_name`. Rows predicted `no_event` are not detections and are
  dropped.
- `window`: the [`ClipWindow`](#ClipWindow); `model`: the model name; `note`: an optional subtitle sentence.
- `tolerance_s`: time tolerance for counting hits (0.5 s).

**How it works.**

1. Select the frames of the window's half with `t_start <= t <= t_end` and cut out time, ball
   position, in-play flag and player positions. The players are split into `home` and `away` by
   `match.player_team`.
2. Run the nested helper `located` on `events` and on `preds`. It keeps the rows of this match,
   half and window whose class is pass, shot or other, and gives each the ball position of the
   nearest frame. That is where the marker will be drawn.
3. Count hits and false alarms with [`evaluate.match_events_to_predictions`](evaluate.md#match-events-to-predictions), the same one-to-one
   matching that the end-to-end scores use: a labelled event is a hit (`tp`) if an unused
   detection of the same class lies within the tolerance; a detection left over is a false
   alarm (`fp`).
4. Build the title from the team names in `match.meta`, the half and the match clock
   ([`_clock`](#u-clock)).

The toy window is 2.0 s to 3.0 s with a labelled pass at 2.2 s and a labelled shot at 2.4 s.

```python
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

Output:

```text
labelled:
  t label_name      x    y
2.2       pass -22.28 6.69
2.4       shot -21.58 7.17
detected:
   t label_name      x    y
2.24       pass -22.14 6.79
2.60      other -20.88 7.62

step 3, the matching behind the counts:
class_name outcome  t_event  t_pred
     other      fp      NaN    2.60
      pass      tp      2.2    2.24
      shot      fn      2.4     NaN

n_labelled, n_hits, n_false_alarms: 2 1 1
This window: 1 of 2 labelled events detected (same class, ±0.5 s), 1 false alarm; picked by rule (shot with most passes before it), not typical.
```

The pass at 7.0 s lies outside the window and is gone. The prediction `no_event` at 2.5 s is
gone too. The detected pass at 2.24 s matches the labelled pass at 2.2 s (hit). The labelled
shot has no detected shot (miss), and the detected "other" matches nothing (false alarm).

The same on the real match, with the window from [`select_clip_window`](#select-clip-window) and invented detections
(see SETUP):

```python
clip = real_clip()
print(clip.title)
print("frames:", clip.t.size, "| home players:", clip.home.shape[1],
      "| away players:", clip.away.shape[1], "| in play:", f"{clip.alive.mean():.1%}")
print(pd.concat({"labelled": clip.labelled, "detected": clip.detected}, axis=1)
      .round(2).fillna("").to_string(index=False))
print(clip.caption)
```

Output:

```text
Fortuna Düsseldorf vs 1. FC Nürnberg (J03WPY), 1st half, 24:38-24:54
frames: 400 | home players: 15 | away players: 16 | in play: 97.5%
labelled                         detected                         
       t label_name     x      y        t label_name      x      y
 1478.72       pass 52.16  32.04   1478.8       pass  51.91  30.74
 1480.20       pass 49.59  15.20  1480.28       pass   49.0  15.88
 1481.72       pass 40.16  24.41   1481.8       pass  39.15  23.59
 1483.88       shot 28.84  11.42  1483.28       pass  29.09  13.44
 1486.68      other 37.44 -21.45  1483.96       shot  30.65  10.24
 1488.56       pass 37.28 -31.12  1488.64       pass  37.88 -29.45
 1490.28       shot 41.46  -1.80  1490.36       shot  41.13  -1.89
 1491.67      other 37.91  -4.26  1491.84       pass  38.13  -5.32
 1491.76       pass 37.77  -4.37                                  
This window: 7 of 9 labelled events detected (same class, ±0.5 s), 1 false alarm; picked by rule (shot with most passes before it), not typical.
```

The player arrays have 15 and 16 columns because substitutes are included; a player who is not
on the pitch has `NaN` coordinates and is skipped when drawing.

**Used by:** [`load_clip_inputs`](#load-clip-inputs).

**Watch out:** hits and false alarms are counted from the rows inside the window only. A
labelled event at the edge whose detection falls just outside counts as missed here, although
the end-to-end score of the whole match counts it as found.

---

<a id="build-clip-data--located"></a>

## `build_clip_data.located`

*nested function* · [`visualize.py:1487`](../../src/tracking_events/visualize.py#L1487)

```python
def located(df: pd.DataFrame, cls_col: str) -> pd.DataFrame:
```

A helper defined inside [`build_clip_data`](#build-clip-data). It cuts a table of events (or predictions) to the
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

```python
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

Output:

```text
event time       : [2.   2.05 2.07 2.16]
frame at or after: [0 2 2 4]
frame before     : [0 1 1 3]
nearest frame    : [0 1 2 4] -> marker x = [0 1 2 4]
```

The event at 2.05 s lies between frame 1 (2.04 s) and frame 2 (2.08 s); frame 1 is closer. The
event at 2.07 s is closer to frame 2.

Through the parent, with a prediction table that has one row of each kind:

```python
clip = toy_clip()   # predictions: pass at 2.24 s, no_event at 2.5 s, other at 2.6 s
print(clip.detected.round(2).to_string(index=False))
i = int(np.argmin(np.abs(clip.t - 2.24)))
print("ball at the frame nearest to 2.24 s:", clip.ball[i].round(2))
```

Output:

```text
   t label_name      x    y
2.24       pass -22.14 6.79
2.60      other -20.88 7.62
ball at the frame nearest to 2.24 s: [-22.14   6.79]
```

**Used by:** [`build_clip_data`](#build-clip-data), once for the labelled events and once for the predictions.

---

<a id="draw-pitch"></a>

## `draw_pitch`

*function* · [`visualize.py:1526`](../../src/tracking_events/visualize.py#L1526)

```python
def draw_pitch(ax: Any, length: float = 105.0, width: float = 68.0) -> None:
```

Draws the markings of a football pitch on a matplotlib axes, in metres, with the origin at the
centre spot. This is the coordinate system of the whole repository: x runs along the length
(-52.5 to +52.5 on a 105 m pitch), y along the width (-34 to +34 on 68 m).

It draws the pitch surface, the outline, the halfway line, the centre circle (radius 9.15 m),
and at each end the penalty area (16.5 m deep, 40.32 m wide), the goal area (5.5 m deep,
18.32 m wide), the penalty spot (11 m from the goal line) with its arc, the goal (7.32 m wide)
and the corner arcs. It then sets the limits to the pitch plus a small margin, makes one metre
the same length in both directions, and hides the axis ticks. It returns nothing.

```python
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

Output:

```text
x limits: (np.float64(-55.5), np.float64(55.5)) | y limits: (np.float64(-36.5), np.float64(36.5)) | aspect: 1.0
[figure shown below: 5.2 x 3.5 in]
```

![Figure produced by the example above](img/fc1e597bb579da12.png)

The four black dots and their labels were added by the example to show the coordinates.

**Used by:** [`ClipRenderer._build`](#ClipRenderer--u-build).

---

<a id="ClipRenderer"></a>

## `ClipRenderer`

*class* · [`visualize.py:1564`](../../src/tracking_events/visualize.py#L1564)

```python
class ClipRenderer:
```

Draws the clip. One matplotlib figure is built once with everything that never changes (texts,
pitch, timeline, legend) and with empty placeholders for everything that moves. `draw(i)` then
only moves the placeholders to tracking frame `i`. Re-using the figure is what makes a few
hundred frames cheap.

| Attribute | What it is |
| --- | --- |
| `clip` | the [`ClipData`](#ClipData) being shown |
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

```python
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

Output:

```text
home    PathCollection
away    PathCollection
ball    PathCollection
trail   Line2D
lab     PathCollection
det     PathCollection
cursor  Line2D
draw( 0): t = 2.00 s, cursor at 0.00 s, ball at [-23.    6.2], 0 ring(s), 0 dot(s)
draw(10): t = 2.40 s, cursor at 0.40 s, ball at [-21.6   7.2], 2 ring(s), 1 dot(s)
draw(25): t = 3.00 s, cursor at 1.00 s, ball at [-19.5   8.4], 2 ring(s), 2 dot(s)
```

At frame 0 (2.0 s) no event has happened yet. At frame 10 (2.4 s) the labelled pass (2.2 s) and
shot (2.4 s) are visible as rings and the detected pass (2.24 s) as a dot. At frame 25 (3.0 s)
all four markers of the last second are on the pitch.

**Used by:** [`make_clip_gif`](#make-clip-gif) (one renderer per attempted GIF setting) and [`save_clip_still`](#save-clip-still).

---

<a id="ClipRenderer--u--init"></a>

## `ClipRenderer.__init__`

*method* · [`visualize.py:1567`](../../src/tracking_events/visualize.py#L1567)

```python
def __init__(self, clip: ClipData, dpi: float = 100.0) -> None:
```

Stores the clip, creates the figure and calls `_build` to fill it, all inside the module's plot
style. The figure is always 8.0 x 7.6 inches; `dpi` (dots per inch) therefore sets the pixel
size: width = 8 x `dpi`, height = 7.6 x `dpi`. Callers that want a certain pixel width pass
`dpi = width / 8`.

```python
clip = toy_clip()
for dpi in (100.0, 50.0, 420 / 8):
    r = vz.ClipRenderer(clip, dpi=dpi)
    frame = r.rgb(0)
    print(f"dpi={dpi:<5} -> figure dpi {r.fig.dpi}, frame {frame.shape[1]} x {frame.shape[0]} px")
```

Output:

```text
dpi=100.0 -> figure dpi 100, frame 800 x 760 px
dpi=50.0  -> figure dpi 50, frame 400 x 380 px
dpi=52.5  -> figure dpi 52, frame 416 x 395 px
```

**Watch out:** `dpi` is rounded to a whole number. A requested width of 420 px gives
`dpi = 52.5`, which rounds to 52, and the frame is 416 px wide. The widths in `GIF_SETTINGS`
(800, 720, 640, 560) are all multiples of 8.

**Used by:** every `vz.ClipRenderer(clip, dpi=...)` call in [`make_clip_gif`](#make-clip-gif) and
[`save_clip_still`](#save-clip-still).

---

<a id="ClipRenderer--u-build"></a>

## `ClipRenderer._build`

*method, internal helper* · [`visualize.py:1575`](../../src/tracking_events/visualize.py#L1575)

```python
def _build(self) -> None:
```

Creates everything in the figure that stays the same for every frame, and the empty artists
that `draw` fills later.

**How it works, top to bottom of the figure.**

1. Title (`clip.title`), then a grey subtitle that explains the markers and names the model,
   followed by `clip.note` if there is one. The subtitle is wrapped at 115 characters.
2. The caption (`clip.caption`) below it. If it is wider than 99% of the figure, its font is
   reduced in steps of 0.25 pt until it fits or reaches 6 pt.
3. The pitch ([`draw_pitch`](#draw-pitch)) with an arrow "<home team> attacks" pointing to +x. The data layer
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

```python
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

Output:

```text
out-of-play stretches as (first frame, frame after the last): [[10 18]]
 10.5 pt | Home FC vs Away FC (SYN), 1st half, 0:02-0:03
  8.5 pt | Rings: labelled events. Filled: events detected by XGBoost (out-of-sample, this match held out).
 7.75 pt | This window: 1 of 2 labelled events detected (same class, ±0.5 s), 1 false alarm; picked by rule (shot with most passes before it), not typical.
timeline x axis: (np.float64(-0.2), np.float64(1.2)) s
[figure shown below: 8.0 x 7.6 in]
```

![Figure produced by the example above](img/38d9adc8ed6069ca.png)

The caption was shrunk from 8 pt until it fitted the width.

**Used by:** [`ClipRenderer.__init__`](#ClipRenderer--u--init).

---

<a id="ClipRenderer--u-events-at"></a>

## `ClipRenderer._events_at`

*method, internal helper* · [`visualize.py:1661`](../../src/tracking_events/visualize.py#L1661)

```python
def _events_at(self, df: pd.DataFrame, now: float) -> pd.DataFrame:
```

Picks the event markers that are visible at time `now` and computes how faded each one is. A
marker appears at the moment of its event and stays for `MARKER_HOLD_S = 1.0` second while its
opacity (`alpha`) falls linearly from 1.0 to 0.25.

**Inputs.** `df` is `clip.labelled` or `clip.detected` (columns `t, label_name, x, y`); `now` is
the current time in seconds since the start of the half.

**Returns** the visible rows with an extra column `alpha = 1 - 0.75 * age / 1.0`, where `age` is
`now - t`. Rows whose marker position is `NaN` (the ball was not tracked at that frame) are
dropped.

```python
clip = toy_clip()
r = vz.ClipRenderer(clip, dpi=50)
print("labelled events:", clip.labelled[["t", "label_name"]].to_dict("records"))
for now in (2.1, 2.2, 2.6, 3.3, 3.5):
    shown = r._events_at(clip.labelled, now)
    print(f"now = {now}: ", [(row.label_name, round(row.alpha, 3))
                             for row in shown.itertuples()] or "nothing")
```

Output:

```text
labelled events: [{'t': 2.2, 'label_name': 'pass'}, {'t': 2.4, 'label_name': 'shot'}]
now = 2.1:  nothing
now = 2.2:  [('pass', 1.0)]
now = 2.6:  [('pass', 0.7), ('shot', 0.85)]
now = 3.3:  [('shot', 0.325)]
now = 3.5:  nothing
```

At 2.1 s nothing has happened. At 2.2 s the pass appears at full opacity. At 2.6 s it is 0.4 s
old (alpha 0.7) and the shot 0.2 s old (alpha 0.85). At 3.3 s the pass is gone (1.1 s old) and
the shot is almost faded out.

**Used by:** [`ClipRenderer.draw`](#ClipRenderer--draw), for the rings and for the filled dots.

---

<a id="ClipRenderer--u-rgba"></a>

## `ClipRenderer._rgba`

*method, internal helper* · [`visualize.py:1671`](../../src/tracking_events/visualize.py#L1671)

```python
@staticmethod
def _rgba(names: Sequence[str], alphas: Sequence[float]) -> np.ndarray:
```

Turns class names and opacities into colours for matplotlib: one row of red, green, blue and
alpha (each between 0 and 1) per marker. The colour of a class comes from the module palette
`CLASS_COLORS`. It is a static method, so it needs no renderer. An empty input gives an array of
shape `(0, 4)`, which matplotlib accepts for "no markers".

```python
print({name: vz.CLASS_COLORS[name] for name in ("pass", "shot", "other")})
print(vz.ClipRenderer._rgba(["pass", "shot"], [1.0, 0.4]))
print("empty:", vz.ClipRenderer._rgba([], []).shape)
```

Output:

```text
{'pass': '#009E73', 'shot': '#E69F00', 'other': '#CC79A7'}
[[0.   0.62 0.45 1.  ]
 [0.9  0.62 0.   0.4 ]]
empty: (0, 4)
```

The first row is the green of a pass (`#009E73`) at full opacity, the second the orange of a
shot at 40%.

**Used by:** [`ClipRenderer.draw`](#ClipRenderer--draw), with the names and alphas from `_events_at`.

**Watch out:** the two lists must have the same length (`zip(..., strict=True)` raises
otherwise), and a name outside `CLASS_COLORS` raises `KeyError`.

---

<a id="ClipRenderer--draw"></a>

## `ClipRenderer.draw`

*method* · [`visualize.py:1676`](../../src/tracking_events/visualize.py#L1676)

```python
def draw(self, i: int) -> None:
```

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

```python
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

Output:

```text
frame 307 of 400: t = 1490.56 s, 12.28 s into the clip
rings shown:
      t label_name     x    y  alpha
1490.28       shot 41.46 -1.8   0.79
dots shown:
      t label_name     x     y  alpha
1490.36       shot 41.13 -1.89   0.85
[figure shown below: 8.0 x 7.6 in]
```

![Figure produced by the example above](img/1142dfea187f2ff3.png)

The ring is the labelled shot of 0.3 s ago, the dot inside it the detection 0.08 s later. The
short line behind the ball is its trail. On the timeline the cursor stands just after the
second orange ring; the grey band at the very left is a stretch with the ball out of play, and
the two purple rings without a dot below them are "other" events that the invented detections
miss.

**Used by:** [`ClipRenderer.rgb`](#ClipRenderer--rgb) (for the GIF) and [`save_clip_still`](#save-clip-still).

---

<a id="ClipRenderer--draw--offsets"></a>

## `ClipRenderer.draw.offsets`

*nested function* · [`visualize.py:1681`](../../src/tracking_events/visualize.py#L1681)

```python
def offsets(a: np.ndarray) -> np.ndarray:
```

A helper defined inside `draw`. It takes an array of positions with one row per player (or one
row for the ball) and returns only the rows where both coordinates are real numbers. Players
who are not on the pitch are stored as `NaN` and must not be handed to the scatter plot. If no
row is usable it returns an empty array of shape `(0, 2)`.

It cannot be imported, so the example copies its two lines.

```python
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

Output:

```text
input:
[[10.  5.]
 [nan nan]
 [-3. 20.]
 [ 7. nan]]
kept:
[[10.  5.]
 [-3. 20.]]
ball not tracked: (0, 2)
```

**Used by:** [`ClipRenderer.draw`](#ClipRenderer--draw), for the home players, the away players and the ball.

---

<a id="ClipRenderer--rgb"></a>

## `ClipRenderer.rgb`

*method* · [`visualize.py:1711`](../../src/tracking_events/visualize.py#L1711)

```python
def rgb(self, i: int) -> np.ndarray:
```

Draws frame `i` and returns the finished picture as a numpy array of pixels. The array has the
shape `(height, width, 3)` with red, green and blue values from 0 to 255 (`uint8`). It calls
`draw(i)` inside the module's plot style, lets matplotlib render the figure, and copies the
pixels without the transparency channel.

```python
clip = toy_clip()
r = vz.ClipRenderer(clip, dpi=50)
a = r.rgb(0)
b = r.rgb(20)
print("shape:", a.shape, "dtype:", a.dtype)
print("top-left pixel (white background):", a[0, 0])
print("pixels that differ between frame 0 and frame 20:", int((a != b).any(axis=2).sum()),
      "of", a.shape[0] * a.shape[1])
```

Output:

```text
shape: (380, 400, 3) dtype: uint8
top-left pixel (white background): [255 255 255]
pixels that differ between frame 0 and frame 20: 1341 of 152000
```

At 50 dpi the 8.0 x 7.6 inch figure is 400 x 380 pixels. Only a small part of the picture
changes between two frames: players, ball, markers and the cursor.

**Used by:** [`make_clip_gif`](#make-clip-gif), once per GIF frame.

---

<a id="write-gif"></a>

## `write_gif`

*function* · [`visualize.py:1725`](../../src/tracking_events/visualize.py#L1725)

```python
def write_gif(
    frames: Sequence[np.ndarray], path: Path, fps: float, colors: int = 96,
    key_colors: Sequence[str] = KEY_COLORS,
) -> int:
```

Writes a list of pictures as an endlessly looping GIF file and returns the file size in bytes.

A GIF can hold at most 256 different colours. This function gives all frames **one shared
palette** of `colors = 96` colours, so that a colour never flickers from frame to frame, and it
makes sure the colours that carry meaning (classes, teams, pitch) are in that palette.

**Inputs.** `frames`: arrays of shape `(height, width, 3)`, `uint8`, as returned by
[`ClipRenderer.rgb`](#ClipRenderer--rgb). `path`: output file. `fps`: frames per second. `key_colors`: colours that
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

```python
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

Output:

```text
input: 4 frames of shape (304, 320, 3)
output: four_frames.gif, 17 KB, 4 frames, (320, 304) px, 200 ms per frame, loop = 0
colours used in frame 1: 80
pass  #009E73 = [  0 158 115] in the palette: True
shot  #E69F00 = [230 159   0] in the palette: True
other #CC79A7 = [204 121 167] in the palette: True
```

5 frames per second gives 200 ms per frame, and the three class colours are in the palette
with their exact values.

**Used by:** [`make_clip_gif`](#make-clip-gif).

---

<a id="ClipResult"></a>

## `ClipResult`

*class* · [`visualize.py:1759`](../../src/tracking_events/visualize.py#L1759)

```python
@dataclass
class ClipResult:
```

What [`make_clip_gif`](#make-clip-gif) reports about the GIF it wrote. A plain dataclass.

| Field | Meaning |
| --- | --- |
| `path` | the GIF file |
| `size_bytes` | its size |
| `step` | every `step`-th tracking frame was used |
| `width_px` | width of the picture in pixels |
| `fps` | playback speed in frames per second, 25 / `step`, so the clip plays in real time |
| `n_frames` | number of frames in the GIF |

```python
tmp = Path(tempfile.mkdtemp())
res = vz.make_clip_gif(toy_clip(), tmp / "clip.gif", settings=((5, 400),))
print(type(res).__name__)
print("path:", res.path.name, "| size_bytes:", res.size_bytes, "| step:", res.step,
      "| width_px:", res.width_px, "| fps:", res.fps, "| n_frames:", res.n_frames)
```

Output:

```text
ClipResult
path: clip.gif | size_bytes: 29241 | step: 5 | width_px: 400 | fps: 5.0 | n_frames: 6
```

The toy clip has 26 tracking frames; every fifth gives 6 GIF frames at 5 frames per second.

**Used by:** [`make_clip_gif`](#make-clip-gif) returns it; [`run`](#run) prints `n_frames`, `fps` and `width_px` and
reports `path`.

---

<a id="make-clip-gif"></a>

## `make_clip_gif`

*function* · [`visualize.py:1768`](../../src/tracking_events/visualize.py#L1768)

```python
def make_clip_gif(
    clip: ClipData, path: Path, settings: Sequence[tuple[int, int]] = GIF_SETTINGS,
    target_bytes: int = GIF_TARGET_BYTES, max_bytes: int = GIF_MAX_BYTES,
) -> ClipResult:
```

Renders the clip to a GIF and keeps the file small. A GIF of 400 frames at full size would be
too large for a README, so the function tries a list of settings from best to smallest and
stops at the first that is small enough.

**Inputs.** `clip`: the [`ClipData`](#ClipData). `path`: output file. `settings`: pairs
`(frame step, width in pixels)`; the default `GIF_SETTINGS` is
`(2, 800), (3, 800), (3, 720), (3, 640), (4, 560)`. `target_bytes`: the size to get under
(3 MB). `max_bytes`: the hard limit (5 MB).

**How it works.**

1. For each setting: create a [`ClipRenderer`](#ClipRenderer) at `dpi = width / 8`, render every `step`-th frame
   starting at `clip.first_alive` (leading frames with the ball out of play are skipped), and
   write them with [`write_gif`](#write-gif) at `25 / step` frames per second.
2. Remember the smallest result so far. Stop as soon as a file is under `target_bytes`.
3. If the loop ended without reaching the target and the last file written is not the smallest,
   render the smallest setting again so that it is the file on disk.
4. If the file is `max_bytes` or larger, raise `RuntimeError`.

**Returns** a [`ClipResult`](#ClipResult) describing the file that was kept.

```python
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

Output:

```text
default target (3 MB):       step 5, 400 px, 6 frames, 5 fps, 29 KB
target of 1 byte:            step 10, 240 px, 3 frames, 2.5 fps, 10 KB
max_bytes=10: GIF <tmp>/c.gif is 10269 bytes, over 10
```

With the normal target the first setting is small enough and the second is never tried. No file
is under 1 byte, so both settings are tried and the smaller one (step 10, 240 px) is kept.

The committed clip, made by the full run with real predictions:

```python
from PIL import Image

with Image.open("figures/detected_events.gif") as im:
    print(f"{im.n_frames} frames, {im.size[0]} x {im.size[1]} px, {im.info['duration']} ms per frame, "
          f"{Path('figures/detected_events.gif').stat().st_size / 1e6:.2f} MB")
```

Output:

```text
200 frames, 800 x 760 px, 80 ms per frame, 1.96 MB
```

80 ms per frame is 12.5 frames per second: the first setting, `(2, 800)`, was already under
3 MB.

**Used by:** [`run`](#run).

---

<a id="save-clip-still"></a>

## `save_clip_still`

*function* · [`visualize.py:1797`](../../src/tracking_events/visualize.py#L1797)

```python
def save_clip_still(clip: ClipData, path: Path, at_t: float | None = None,
                    width_px: int = 1200) -> int:
```

Saves one frame of the clip as a PNG image, for places that cannot show an animation. By
default it takes the frame 0.3 s after the shot the clip was built around. Markers appear at
the time of their event and stay for one second, so at that moment the labelled shot and a
detection close to it are both on the pitch.

**Inputs.** `clip`: the [`ClipData`](#ClipData). `path`: output file. `at_t`: another time in seconds since
the start of the half, if the default is not wanted. `width_px`: width of the image (1,200).

**How it works.** Find the frame nearest to the target time, create a [`ClipRenderer`](#ClipRenderer) at
`dpi = width_px / 8`, call `draw` for that frame and save with [`save_figure`](#save-figure).

**Returns** the file size in bytes.

```python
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

Output:

```text
still.png: 600 x 570 px, 49 KB
default target time: 2.7 s -> frame at t = 2.68 s
the still of the full run, figures/detected_events_still.png:
[image shown below]
```

![Figure produced by the example above](img/5c6ab846c362cffc.png)

The picture is the committed still of the real clip: match `J03WOY`, TabPFN's held-out
detections, 0.3 s after the shot. Six of nine labelled events are detected; the three that are
missed are the first pass and the two "other" events at the end.

**Used by:** [`run`](#run), which writes `figures/detected_events_still.png`.

---

<a id="load-clip-inputs"></a>

## `load_clip_inputs`

*function* · [`visualize.py:1808`](../../src/tracking_events/visualize.py#L1808)

```python
def load_clip_inputs(
    results_dir: Path, data_dir: Path
) -> tuple[ClipData | None, str]:
```

Gets everything for the clip from the real files and returns a finished [`ClipData`](#ClipData). This is the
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
3. Choose the window with [`select_clip_window`](#select-clip-window). No eligible window: stop.
4. Load the `synced` dataset and, for each model in `CLIP_MODELS`, its cached
   leave-one-match-out predictions ([`run_experiments.load_lomo_predictions`](run_experiments.md#load-lomo-predictions)). These are
   out-of-sample: every match was predicted by a model trained on the other six.
5. Choose the model with [`choose_clip_model`](#choose-clip-model). No model has the chosen match: stop. If the
   model is not TabPFN, prepare a note for the subtitle that says which model is shown and why.
6. Load the chosen match again in full and call [`build_clip_data`](#build-clip-data).

The cached predictions are not on this machine, so the example shows the early exit.

```python
empty = Path(tempfile.mkdtemp())
clip, reason = vz.load_clip_inputs(results_dir=empty, data_dir=empty)
print("clip:", clip)
print("reason:", reason.replace(str(empty), "<data_dir>"))
```

Output:

```text
clip: None
reason: <data_dir>/events_labelled.parquet missing
```

The successful call needs the built dataset and `results/cache/` and is therefore only shown,
not run:

Shown, not executed:

```python
clip, reason = vz.load_clip_inputs(Path("results"), Path("data"))
print(clip.title)     # Fortuna Düsseldorf vs F.C. Hansa Rostock (J03WOY), 2nd half, 76:39-76:55
print(clip.model)     # tabpfn
print(clip.caption)   # This window: 6 of 9 labelled events detected (same class, ±0.5 s), 0 false alarms; ...
```

The comments are the texts on the committed still `figures/detected_events_still.png`.

**Used by:** [`run`](#run).

---

<a id="u-report"></a>

## `_report`

*function, internal helper* · [`visualize.py:1860`](../../src/tracking_events/visualize.py#L1860)

```python
def _report(path: Path) -> None:
```

Prints one line that says which file was written and how large it is, in kilobytes (1,024
bytes, rounded).

```python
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

Output:

```text
wrote <tmp>/example.png (20 KB)
```

(The example catches the printed line to hide the random name of the temporary directory.)

**Used by:** [`run`](#run), after every file it writes.

---

<a id="run"></a>

## `run`

*function* · [`visualize.py:1864`](../../src/tracking_events/visualize.py#L1864)

```python
def run(results_dir: Path, figures_dir: Path, data_dir: Path, only: str | None = None) -> int:
```

Produces all figures. It reads the result files, builds each figure, saves it into
`figures_dir` and prints what it wrote.

**Inputs.** `results_dir`: where the `*.json` result files are. `figures_dir`: where the images
go. `data_dir`: where the cached matches and the dataset are (needed only for the clip).
`only`: one name from `FIGURE_NAMES` to build just that output, or `None` for all.

**How it works.**

1. [`load_results(results_dir)`](#load-results) reads the JSON files; a missing file becomes `None`.
2. The five static figures are built and saved with [`save_figure`](#save-figure), in this order:
   `learning_curve`, `results_overview`, `label_variants`, `confusion`, `paired_difference`.
   Each figure function copes with missing input by drawing an explanatory placeholder.
3. For the clip (`only` is `None` or `"detected_events"`): [`load_clip_inputs`](#load-clip-inputs). If it returns no
   clip, print "detected_events: skipped (reason)" and stop. Otherwise print the chosen window,
   write the GIF with [`make_clip_gif`](#make-clip-gif) and the still with [`save_clip_still`](#save-clip-still).

**Returns** 0 in every case.

The example writes into a temporary directory and points `data_dir` at an empty one, so the
clip is skipped.

```python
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

Output:

```text
wrote <tmp>/figures/learning_curve.png (353 KB)
wrote <tmp>/figures/results_overview.png (218 KB)
wrote <tmp>/figures/label_variants.png (295 KB)
wrote <tmp>/figures/confusion.png (256 KB)
wrote <tmp>/figures/paired_difference.png (349 KB)
detected_events: skipped (<tmp>/no_data/events_labelled.parquet missing)
return value: 0
byte-identical to the committed figures/*.png: [True, True, True, True, True]
```

The files are written without timestamps, so the same result files give the same bytes; the
last line compares the five new files with the committed ones.

**Used by:** [`main`](#main).

**Watch out:** a real call with `figures_dir=Path("figures")` overwrites the committed figures.

---

<a id="main"></a>

## `main`

*function* · [`visualize.py:1901`](../../src/tracking_events/visualize.py#L1901)

```python
def main(argv: Sequence[str] | None = None) -> int:
```

The command-line entry point of the module, behind `make figures`. It parses four options and
calls [`run`](#run).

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

```python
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

Output:

```text
wrote <tmp>/confusion.png (256 KB)
exit code: 0
unknown figure name -> argparse exits with code 2
```

**Used by:** `python -m tracking_events.visualize` (the last two lines of the module) and the
`figures` target of the Makefile.

**Watch out:** without `--figures-dir` it writes into `figures/` and replaces the committed
files.

---

<a id="tests"></a>

## Tests: `tests/test_visualize.py`

The tests build small synthetic result dicts with the same shape as the real JSON files, and a
tiny synthetic match for the clip, then check what the figures say (through [`figure_text`](#figure-text)), which
artists they contain and that the saved files are valid and deterministic. Nothing is compared
pixel by pixel, and no real result file is read.

- `_per_class` — helper: one per-class score entry (precision, recall, F1, support, interval), with hit and miss counts added for the end-to-end level.
- [`_model_block`](run_experiments.md#u-model-block) — helper: a complete model block as in `lomo_metrics.json`, with folds done and missing derived from the list of matches passed in.
- `_paired_entry` — helper: one paired-difference entry (both scores, their difference and its interval).
- `make_paired` — helper: the `paired` section for those of the three model pairs whose two models are both present.
- `make_lomo` — helper: a full synthetic `lomo_metrics.json` with a chosen set of models and, optionally, the `rawclock` variant.
- `make_curve` — helper: a synthetic `learning_curve.json` with a chosen number of repeats and models, including the stored paired differences.
- `make_recall` — helper: a synthetic `candidate_recall.json` with per-match and pooled rows for three clocks, three tolerances and three class groups.
- `_png_ok` — helper: saves a figure with [`save_figure`](#save-figure) and asserts that the file is a PNG at least 1,500 pixels wide whose size equals the returned size.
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
- `make_match` — helper: a synthetic [`MatchData`](schema.md#MatchData) with two players per team, one of them off the pitch (NaN positions).
- `_small_clip` — helper: a one-second [`ClipData`](#ClipData) with two labelled events and three predictions.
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
