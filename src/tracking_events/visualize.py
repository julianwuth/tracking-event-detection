"""P6 visualisation: result figures and an animated pitch clip, from the result files only.

Usage (``make figures``)::

    python -m tracking_events.visualize [--results-dir results] [--figures-dir figures]
        [--data-dir data] [--only NAME]

Outputs (``figures/``, committed; every file is written deterministically, no timestamps)

``learning_curve.png``
    Headline data-efficiency figure: candidate-level macro F1 (row 1) and pass F1
    (row 2) against (a) training rows on a log axis and (b) training matches, mean
    over the learning-curve repeats with a band and the repeats as faint dots; the
    region where TabPFN's context is capped is shaded. Source:
    ``learning_curve.json`` ``variants.synced.rows`` (``macro_f1``, ``f1_pass``,
    ``n_train_rows``, ``n_train_matches``), ``repeats_planned``, ``sizes``,
    ``tabpfn_context_cap``.
``results_overview.png``
    LOMO per-class F1 with bootstrap 95% intervals and macro F1, candidate level
    and end to end, ``synced`` labels. Source: ``lomo_metrics.json``
    ``variants.synced.models.<model>.{candidate,end_to_end}``.
``label_variants.png``
    Robustness check, ``synced`` vs ``rawclock`` (pass F1 and macro F1, both
    levels) and why two variants exist: candidate recall for passes and shots at
    0.5 s on the raw, per-half-offset and synchronised clocks. Sources:
    ``lomo_metrics.json`` and ``candidate_recall.json`` ``recall.<clock>`` rows
    with ``match_id == "ALL"``.
``confusion.png``
    Row-normalised LOMO confusion matrices (``synced``) with counts. Source:
    ``lomo_metrics.json`` ``variants.synced.models.<model>.candidate.confusion``.
``paired_difference.png``
    TabPFN minus XGBoost on identical splits, on a symmetric axis around zero:
    (a) LOMO paired differences with bootstrap intervals, from ``lomo_metrics.json``
    ``variants.synced.paired`` (``tabpfn_minus_xgboost``, ``tabpfn_full_minus_xgboost``,
    ``tabpfn_full_minus_tabpfn``, each shown when present;
    ``{candidate,end_to_end}_{macro,pass}_f1``: ``difference``, ``ci95``); (b, c)
    learning-curve differences in macro F1 per training size, from
    ``learning_curve.json`` ``variants.synced.paired_tabpfn_minus_xgboost``
    (``diff_mean``, ``diff_std``, ``n_repeats``, ``n_tabpfn_wins``).
``detected_events.gif`` / ``detected_events_still.png``
    A 16 s passage of a held-out match with labelled events (rings) and events
    detected by a model's out-of-sample LOMO predictions (filled dots), plus a
    two-row timeline. Sources: ``data/events_labelled.parquet``, the tracking
    (``data.load_match``) and the cached LOMO predictions
    (``run_experiments.load_lomo_predictions``). See ``select_clip_window`` for
    the selection rule.

Nothing here computes a new metric. Means / spreads over learning-curve repeats
are aggregated from the per-repeat rows of ``learning_curve.json``; every other
number is read as stored. Missing models, stages or repeats are skipped and named
in a "Partial results" footnote; nothing is invented. Nothing under ``results/``
or ``data/`` is written.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import sys
import textwrap
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.colors
import matplotlib.ticker
import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, Circle, Patch, Rectangle
from PIL import Image

from tracking_events import readme_tables
from tracking_events.evaluate import match_events_to_predictions
from tracking_events.models import TABPFN_MAX_CONTEXT
from tracking_events.schema import (
    CLASS_NAMES,
    EVENT_CLASSES,
    FPS,
    MATCH_IDS,
    TOLERANCE_S,
    MatchData,
)

# ---------------------------------------------------------------------------
# one palette for every figure (Okabe-Ito, colour-blind safe)
# ---------------------------------------------------------------------------

MODEL_ORDER: tuple[str, ...] = ("rules", "xgboost", "tabpfn", "tabpfn_full")
CORE_MODELS: tuple[str, ...] = ("rules", "xgboost", "tabpfn")
# Models the full run scores per LOMO variant (mirrors run_experiments.PLANNED_LOMO).
PLANNED_LOMO: dict[str, tuple[str, ...]] = {"synced": MODEL_ORDER, "rawclock": CORE_MODELS}
MODEL_COLORS: dict[str, str] = {
    "rules": "#999999",  # grey
    "xgboost": "#D55E00",  # vermilion
    "tabpfn": "#0072B2",  # blue
    "tabpfn_full": "#56B4E9",  # sky
}
MODEL_LABELS: dict[str, str] = {
    "rules": "Rules",
    "xgboost": "XGBoost",
    # the README's names (readme_tables.model_label); the cap is the configured default
    "tabpfn": f"TabPFN ({TABPFN_MAX_CONTEXT:,}-row context)",
    "tabpfn_full": "TabPFN (full context)",
}
MODEL_MARKERS: dict[str, str] = {"rules": "s", "xgboost": "D", "tabpfn": "o", "tabpfn_full": "^"}
CLASS_COLORS: dict[str, str] = {
    "no_event": "#BBBBBB",
    "pass": "#009E73",  # bluish green
    "shot": "#E69F00",  # orange
    "other": "#CC79A7",  # reddish purple
}
VARIANT_LABELS: dict[str, str] = {"synced": "synced labels", "rawclock": "rawclock labels"}

TEXT = "#222222"
MUTED = "#555555"
GRID = "#E6E6E6"
SHADE = "#EFEFEF"
HOME_COLOR = "#2B2B2B"
AWAY_COLOR = "#FFFFFF"
BALL_COLOR = "#F0E442"  # Okabe-Ito yellow
PITCH_BG = "#F7F8F6"
PITCH_LINE = "#A3A9A1"

DPI = 150
FIG_WIDTH_IN = 12.0  # 1,800 px at 150 dpi
FIGURE_NAMES: tuple[str, ...] = (
    "learning_curve", "results_overview", "label_variants", "confusion", "paired_difference",
    "detected_events",
)
# PLAN.md: learning curves "repeated over 10 random draws". The runner writes the
# repeats of its current invocation (3 during the staged run's first pass), so the
# plan's count is the floor for "planned" in the partial-results footnote.
PLAN_REPEATS = 10
CLIP_MODELS: tuple[str, ...] = ("tabpfn", "xgboost", "rules")  # preference order for the clip
CLIP_LEAD_S = 12.0  # clip starts this long before the chosen labelled shot
CLIP_TAIL_S = 4.0  # ... and ends this long after it
CLIP_MIN_ALIVE = 0.95  # share of frames in play required between clip start and the shot
MARKER_HOLD_S = 1.0  # event markers stay on the pitch this long, fading
TRAIL_S = 1.0  # ball trail length
GIF_MAX_BYTES = 5 * 1024 * 1024
GIF_TARGET_BYTES = 3 * 1024 * 1024
# (frame step, width px) tried in order until the GIF is under the target size
GIF_SETTINGS: tuple[tuple[int, int], ...] = ((2, 800), (3, 800), (3, 720), (3, 640), (4, 560))

_RC: dict[str, Any] = {
    "font.size": 9,
    "font.family": "DejaVu Sans",
    "text.color": TEXT,
    "axes.labelcolor": TEXT,
    "axes.edgecolor": "#555555",
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 10,
    "axes.titlelocation": "left",
    "axes.titlepad": 6,
    "xtick.color": "#444444",
    "ytick.color": "#444444",
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.frameon": False,
    "legend.fontsize": 9,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "hatch.linewidth": 0.6,
}


@contextlib.contextmanager
def _style() -> Iterator[None]:
    with matplotlib.rc_context(_RC):
        yield


def _new_figure(width: float, height: float, dpi: int = DPI) -> Figure:
    fig = Figure(figsize=(width, height), dpi=dpi, facecolor="white")
    FigureCanvasAgg(fig)
    return fig


def save_figure(fig: Figure, path: Path, dpi: int = DPI) -> int:
    """Save ``fig`` as PNG (white background, no timestamp); returns the file size."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with _style():
        fig.savefig(path, dpi=dpi, facecolor="white", metadata={"Software": None})
    return path.stat().st_size


def figure_text(fig: Figure) -> str:
    """Every text string drawn in ``fig`` (figure texts, titles, labels, legends, ticks)."""
    parts: list[str] = [t.get_text() for t in fig.texts]
    for leg in fig.legends:
        parts += [t.get_text() for t in leg.get_texts()]
    for ax in fig.axes:
        parts += [ax.get_title(loc) for loc in ("left", "center", "right")]
        parts += [ax.get_xlabel(), ax.get_ylabel()]
        parts += [t.get_text() for t in ax.texts]
        parts += [t.get_text() for t in ax.get_xticklabels() + ax.get_yticklabels()]
        leg = ax.get_legend()
        if leg is not None:
            parts += [t.get_text() for t in leg.get_texts()]
    return "\n".join(p for p in parts if p)


def _wrap(lines: Sequence[str], width: int) -> str:
    out: list[str] = []
    for line in lines:
        out += textwrap.wrap(line, width=width, subsequent_indent="  ") or [""]
    return "\n".join(out)


def _footnote(fig: Figure, lines: Sequence[str], width_chars: int = 190, y: float = 0.012) -> None:
    fig.text(0.012, y, _wrap(lines, width_chars), fontsize=7.5, color=MUTED, ha="left",
             va="bottom", linespacing=1.35)


def _titles(fig: Figure, title: str, subtitle: str, top: float = 0.975) -> None:
    fig.text(0.012, top, title, fontsize=13, fontweight="bold", ha="left", va="top")
    fig.text(0.012, top - 0.045, subtitle, fontsize=9.5, color=MUTED, ha="left", va="top")


def _empty_panel(ax: Any, message: str) -> None:
    ax.text(0.5, 0.5, message, transform=ax.transAxes, ha="center", va="center",
            fontsize=10, color=MUTED, zorder=10,
            bbox={"boxstyle": "round,pad=0.4", "fc": "white", "ec": "none"})


def _fmt_int(n: float) -> str:
    return f"{int(np.rint(n)):,}"


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


OTHER_NOTE = (
    "'other' labels (duels, clearances, tackles) stay on the per-half-aligned event clock (not "
    "moved to the kick), so that class is noisy"
)


def _partial_line(notes: Sequence[str]) -> list[str]:
    return [f"Partial results: {'; '.join(notes)}."] if notes else []


# ---------------------------------------------------------------------------
# results loading
# ---------------------------------------------------------------------------


@dataclass
class Results:
    lomo: dict[str, Any] | None
    curve: dict[str, Any] | None
    recall: dict[str, Any] | None
    run_config: dict[str, Any] | None


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return dict(json.loads(path.read_text()))
    except (json.JSONDecodeError, OSError):
        return None


def load_results(results_dir: Path) -> Results:
    """The result files that exist (``None`` for a missing or unreadable one)."""
    return Results(
        lomo=_read_json(results_dir / "lomo_metrics.json"),
        curve=_read_json(results_dir / "learning_curve.json"),
        recall=_read_json(results_dir / "candidate_recall.json"),
        run_config=_read_json(results_dir / "run_config.json"),
    )


def _variant_models(lomo: Mapping[str, Any] | None, variant: str) -> dict[str, Any]:
    if not lomo:
        return {}
    models = lomo.get("variants", {}).get(variant, {}).get("models", {}) or {}
    return {m: models[m] for m in MODEL_ORDER if m in models}


def _metric(block: Mapping[str, Any], level: str, cls: str | None) -> tuple[float | None,
                                                                            list[float] | None]:
    """(point, ci95) of F1 for class ``cls`` (None = macro) at ``level`` of a model block."""
    lev = block.get(level) or {}
    if cls is None:
        return lev.get("macro_f1"), lev.get("macro_f1_ci95")
    pc = (lev.get("per_class") or {}).get(cls) or {}
    return pc.get("f1"), pc.get("f1_ci95")


def _ci_ok(ci: Sequence[float | None] | None) -> bool:
    return ci is not None and len(ci) == 2 and ci[0] is not None and ci[1] is not None


def _draw_interval(
    ax: Any, pos: float, ci: Sequence[float], *, vertical: bool, color: str = "#333333",
    lw: float = 0.9, cap: float = 0.0, gid: str | None = None, zorder: float = 3,
) -> None:
    """Draw the stored interval ``ci`` (lo -> hi) as it is, with optional end caps.

    Unlike error bars relative to the point, nothing is clamped: a point outside
    its interval still shows the interval exactly as stored.
    """
    lo, hi = float(ci[0]), float(ci[1])
    if vertical:
        coll = ax.vlines(pos, lo, hi, colors=color, linewidths=lw, zorder=zorder)
        if cap:
            ax.hlines([lo, hi], pos - cap, pos + cap, colors=color, linewidths=lw, zorder=zorder)
    else:
        coll = ax.hlines(pos, lo, hi, colors=color, linewidths=lw, zorder=zorder)
        if cap:
            ax.vlines([lo, hi], pos - cap, pos + cap, colors=color, linewidths=lw, zorder=zorder)
    if gid:
        coll.set_gid(gid)


def _fold_note(name: str, block: Mapping[str, Any]) -> str | None:
    done = block.get("n_folds_done")
    missing = block.get("folds_missing") or []
    if not missing:
        return None
    total = (done or 0) + len(missing)
    return f"{MODEL_LABELS.get(name, name)} {done} of {total} folds"


def _model_legend_label(name: str, block: Mapping[str, Any] | None) -> str:
    label = MODEL_LABELS.get(name, name)
    if block is not None and block.get("folds_missing"):
        total = (block.get("n_folds_done") or 0) + len(block["folds_missing"])
        label += f" ({block.get('n_folds_done')}/{total} folds)"
    return label


def _lomo_partial_notes(
    lomo: Mapping[str, Any] | None, variant: str, shown: Sequence[str] | None = None,
    folds: bool = True,
) -> list[str]:
    """Missing / incomplete LOMO models of ``variant`` among the models a figure shows."""
    keep = set(shown) if shown is not None else set(MODEL_ORDER)
    models = {m: b for m, b in _variant_models(lomo, variant).items() if m in keep}
    notes: list[str] = []
    absent = [MODEL_LABELS[m] for m in PLANNED_LOMO.get(variant, ())
              if m not in models and m in keep]
    if absent:
        notes.append(f"not yet available ({variant}): {', '.join(absent)}")
    for name, block in models.items():
        note = _fold_note(name, block) if folds else None
        if note:
            notes.append(f"{note} ({variant})")
    return notes


# ---------------------------------------------------------------------------
# 1. learning curve
# ---------------------------------------------------------------------------

_CURVE_COLS = ["model", "curve", "repeat", "size_key", "x", "n_train_rows", "macro_f1", "f1_pass"]
_ALL = -1  # size key for "all rows of the training matches" (size null in the JSON)


def learning_curve_points(curve: Mapping[str, Any] | None, variant: str = "synced") -> pd.DataFrame:
    """Per-repeat learning-curve points of ``variant`` as stored (one row per JSON row).

    ``x`` is the plotting position: the actual number of training rows (curve
    ``rows``) or of training matches (curve ``matches``); ``size_key`` is the
    requested size, ``-1`` for "all rows".
    """
    rows = ((curve or {}).get("variants", {}).get(variant, {}) or {}).get("rows") or []
    if not rows:
        return pd.DataFrame(columns=_CURVE_COLS)
    df = pd.DataFrame(rows)
    df = df.loc[df["model"].isin(MODEL_ORDER)].copy()
    if df.empty:
        return pd.DataFrame(columns=_CURVE_COLS)
    df["size_key"] = [(_ALL if s is None or (isinstance(s, float) and math.isnan(s)) else int(s))
                      for s in df["size"].astype(object)]
    df["x"] = np.where(df["curve"] == "matches", df["n_train_matches"], df["n_train_rows"])
    df["x"] = df["x"].astype(float)
    df["repeat"] = df["repeat"].astype(int)
    for col in ("macro_f1", "f1_pass", "n_train_rows"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    return df[_CURVE_COLS].reset_index(drop=True)


@dataclass
class CurveSelection:
    points: pd.DataFrame  # points of complete, common repeats
    repeats: dict[str, list[int]]  # curve -> repeats used
    notes: list[str]  # partial-result notes


def select_complete_repeats(
    pts: pd.DataFrame, sizes: Mapping[str, Sequence[int | None]], planned: int | None
) -> CurveSelection:
    """Keep, per curve, the repeats that are complete for every model shown.

    A repeat is complete for a model when it has every planned size. Models with at
    least one complete repeat are shown, on the repeats complete for all of them, so
    every model is compared on the same held-out matches; points of other repeats
    are left out and named in the notes.
    """
    keep: list[pd.DataFrame] = []
    used: dict[str, list[int]] = {}
    notes: list[str] = []
    for curve in ("rows", "matches"):
        want = {(_ALL if s is None else int(s)) for s in sizes.get(curve, [])}
        cp = pts.loc[pts["curve"] == curve]
        complete: dict[str, set[int]] = {}
        for model in MODEL_ORDER:
            mp = cp.loc[cp["model"] == model]
            if mp.empty:
                continue
            have = mp.groupby("repeat")["size_key"].apply(set)
            reps = {int(r) for r, s in have.items() if want and want <= s}
            if reps:
                complete[model] = reps
            else:
                notes.append(f"{MODEL_LABELS[model]} has no complete repeat yet ({curve} curve)")
        common = sorted(set.intersection(*complete.values())) if complete else []
        used[curve] = common
        sel = cp.loc[cp["model"].isin(list(complete)) & cp["repeat"].isin(common)]
        dropped = len(cp) - len(sel)
        if dropped and complete:
            notes.append(f"{dropped} points of unfinished repeats not shown ({curve} curve)")
        for m in CORE_MODELS:
            if m not in complete and cp.loc[cp["model"] == m].empty:
                notes.append(f"{MODEL_LABELS[m]} not yet run ({curve} curve)")
        if planned is not None and complete and len(common) < planned:
            notes.append(f"{curve} curve: {len(common)} of {planned} planned repeats")
        keep.append(sel)
    points = pd.concat(keep, ignore_index=True) if keep else pts.iloc[0:0]
    return CurveSelection(points, used, notes)


def summarise_points(points: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Mean, std (ddof 1), min, max and n of ``metric`` per (model, curve, size)."""
    cols = ["model", "curve", "size_key", "x", "mean", "std", "min", "max", "n", "lo", "hi"]
    if points.empty:
        return pd.DataFrame(columns=cols)
    g = points.groupby(["model", "curve", "size_key"], sort=True)
    out = g.agg(x=("x", "mean"), mean=(metric, "mean"), std=(metric, "std"),
                min=(metric, "min"), max=(metric, "max"), n=(metric, "count")).reset_index()
    band_std = out["n"] >= 3
    band_mm = out["n"] == 2
    out["lo"] = np.where(band_std, out["mean"] - out["std"],
                         np.where(band_mm, out["min"], out["mean"]))
    out["hi"] = np.where(band_std, out["mean"] + out["std"],
                         np.where(band_mm, out["max"], out["mean"]))
    return out[cols]


def _dodge(model: str, models: Sequence[str]) -> float:
    i = list(models).index(model)
    return (i - (len(models) - 1) / 2.0)


def _curve_panel(
    ax: Any, points: pd.DataFrame, summ: pd.DataFrame, curve: str, metric: str,
    models: Sequence[str],
) -> None:
    for model in models:
        s = summ.loc[(summ["model"] == model) & (summ["curve"] == curve)].sort_values("x")
        if s.empty:
            continue
        color = MODEL_COLORS[model]
        p = points.loc[(points["model"] == model) & (points["curve"] == curve)]
        d = _dodge(model, models)
        xs = p["x"].to_numpy() * 10 ** (0.018 * d) if curve == "rows" else p["x"] + 0.09 * d
        ax.scatter(xs, p[metric], s=9, color=color, alpha=0.35, linewidths=0, zorder=2,
                   gid=f"model:{model}")
        ax.fill_between(s["x"], s["lo"], s["hi"], color=color, alpha=0.16, linewidth=0,
                        zorder=1)
        ax.plot(s["x"], s["mean"], color=color, lw=2.0, marker=MODEL_MARKERS[model], ms=5,
                zorder=3, gid=f"model:{model}", label=MODEL_LABELS[model])


def _rows_ticks(points: pd.DataFrame, sizes: Sequence[int | None]) -> tuple[list[float], list[str]]:
    pos: list[float] = []
    lab: list[str] = []
    rp = points.loc[points["curve"] == "rows"]
    for s in sizes:
        if s is None:
            allx = rp.loc[rp["size_key"] == _ALL, "x"]
            if allx.empty:
                continue
            pos.append(float(allx.mean()))
            lab.append(f"all\n(≈{allx.mean() / 1000:.1f}k)")
        else:
            pos.append(float(s))
            lab.append(_fmt_int(s))
    return pos, lab


def _matches_ticks(points: pd.DataFrame, sizes: Sequence[int]) -> tuple[list[float], list[str]]:
    mp = points.loc[points["curve"] == "matches"]
    lab = []
    for k in sizes:
        rows = mp.loc[mp["size_key"] == int(k), "n_train_rows"]
        lab.append(f"{k}\n≈{rows.mean() / 1000:.1f}k rows" if not rows.empty else f"{k}")
    return [float(k) for k in sizes], lab


def _cap_boundary_matches(points: pd.DataFrame, cap: float) -> float | None:
    """x position (training matches) where the mean training-row count crosses ``cap``."""
    mp = points.loc[points["curve"] == "matches"]
    if mp.empty:
        return None
    by = mp.groupby("size_key")["n_train_rows"].mean().sort_index()
    xs = by.index.to_numpy(dtype=float)
    ys = by.to_numpy(dtype=float)
    if ys.max() <= cap:
        return None
    if ys.min() > cap:
        return float(xs.min()) - 0.5
    return float(np.interp(cap, ys, xs))


def learning_curve_figure(curve: Mapping[str, Any] | None, variant: str = "synced") -> Figure:
    """Macro F1 and pass F1 against training rows (log) and training matches."""
    with _style():
        return _learning_curve_figure(curve, variant)


def _learning_curve_figure(curve: Mapping[str, Any] | None, variant: str) -> Figure:
    curve = curve or {}
    planned = max(int(curve.get("repeats_planned") or 0), PLAN_REPEATS)
    sizes = curve.get("sizes") or {"rows": [100, 300, 1000, 3000, None],
                                   "matches": [1, 2, 3, 4, 5, 6]}
    cap = curve.get("tabpfn_context_cap")
    pts = learning_curve_points(curve, variant)
    sel = select_complete_repeats(pts, sizes, planned)
    points = sel.points
    models = [m for m in MODEL_ORDER if m in set(points["model"])]
    # the cap only matters where a TabPFN curve is drawn
    show_cap = cap is not None and "tabpfn" in models

    fig = _new_figure(FIG_WIDTH_IN, 8.6)
    gs = fig.add_gridspec(2, 2, left=0.075, right=0.985, top=0.835, bottom=0.2,
                          hspace=0.42, wspace=0.07)
    axes = [[fig.add_subplot(gs[r, c]) for c in range(2)] for r in range(2)]
    for r in range(2):
        axes[r][1].sharey(axes[r][0])
    metrics = [("macro_f1", "Macro F1 (4 classes)"), ("f1_pass", "Pass F1")]
    n_rows_rep = len(sel.repeats.get("rows", []))
    n_match_rep = len(sel.repeats.get("matches", []))
    for r, (metric, ylabel) in enumerate(metrics):
        summ = summarise_points(points, metric)
        for c, cname in enumerate(("rows", "matches")):
            ax = axes[r][c]
            ax.set_ylim(0, 1)
            ax.set_yticks(np.linspace(0, 1, 6))
            ax.grid(axis="y", color=GRID, lw=0.7)
            ax.set_axisbelow(True)
            if cname == "rows":
                ax.set_xscale("log")
                pos, lab = _rows_ticks(points, sizes.get("rows", []))
                left = 70.0
                right = max([*pos, 16000.0]) * 1.45
                ax.set_xlim(left, right)
                ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
                if pos:
                    ax.set_xticks(pos, lab)
                if show_cap:
                    ax.axvspan(float(cap), right, color=SHADE, zorder=0, lw=0)
                    ax.axvline(float(cap), color="#777777", ls="--", lw=1.0, zorder=1)
                boundary = float(cap) if show_cap else None
                ax.set_xlabel("Training rows (log scale)")
            else:
                ks = [int(k) for k in sizes.get("matches", [])]
                pos, lab = _matches_ticks(points, ks)
                ax.set_xlim(min(ks, default=1) - 0.4, max(ks, default=6) + 0.4)
                ax.set_xticks(pos, lab)
                boundary = _cap_boundary_matches(points, float(cap)) if show_cap else None
                if boundary is not None:
                    ax.axvspan(boundary, ax.get_xlim()[1], color=SHADE, zorder=0, lw=0)
                    ax.axvline(boundary, color="#777777", ls="--", lw=1.0, zorder=1)
                ax.set_xlabel("Training matches (all their candidate rows)")
                ax.tick_params(labelleft=False)
            if r == 0 and boundary is not None and show_cap:
                ax.text(boundary, 0.035, f" TabPFN context capped:\n above {_fmt_int(cap)} rows "
                        "it sees a\n stratified subsample",
                        fontsize=7.5, color=MUTED, ha="left", va="bottom")
            if c == 0:
                ax.set_ylabel(ylabel)
            letter = "ab"[c] if r == 0 else "cd"[c]
            by = "number of training rows" if cname == "rows" else "number of training matches"
            ax.set_title(f"({letter}) {ylabel} by {by}", fontsize=10, fontweight="bold")
            if points.loc[points["curve"] == cname].empty:
                _empty_panel(ax, "no complete learning-curve repeat yet")
                continue
            _curve_panel(ax, points, summ, cname, metric, models)

    def _reps(n: int) -> str:
        return _plural(n, "repeat") if n else "no repeat yet"

    if n_rows_rep == n_match_rep:
        nrep = _reps(n_rows_rep)
    else:
        nrep = f"{_reps(n_rows_rep)} (rows) / {_reps(n_match_rep)} (matches)"
    if planned is not None and 0 < max(n_rows_rep, n_match_rep) < planned:
        nrep += f" of {planned} planned"
    _titles(
        fig,
        "How much labelled data does each model need? Leave-one-match-out learning curves",
        f"Candidate-level F1 on one held-out match per repeat ({variant} labels); line = mean "
        f"over {nrep}, faint dots = single repeats." if max(n_rows_rep, n_match_rep) else
        f"Candidate-level F1 on one held-out match per repeat ({variant} labels): no complete "
        "repeat reported yet.",
    )
    handles = [Line2D([], [], color=MODEL_COLORS[m], marker=MODEL_MARKERS[m], lw=2, ms=5,
                      label=MODEL_LABELS[m]) for m in models]
    if show_cap:
        handles.append(Patch(facecolor=SHADE, edgecolor="#777777", linestyle="--",
                             label=f"TabPFN context capped at {_fmt_int(cap)} rows"))
    if handles:
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.006, 0.905),
                   ncol=len(handles), fontsize=9, handlelength=2.2, columnspacing=1.8)
    bands = sorted(set(summarise_points(points, "macro_f1")["n"].astype(int))) if len(points) else []
    band_text = []
    if any(n >= 3 for n in bands):
        band_text.append("band = mean ± 1 std over repeats (ddof 1)")
    if 2 in bands:
        band_text.append("band = min-max of the 2 repeats")
    if 1 in bands:
        band_text.append("no band where only 1 repeat exists")
    notes = [
        "; ".join(band_text).capitalize() + "." if band_text else "",
        ("Each repeat holds out one match and draws nested training subsets from the other six, "
         "identical for every model. Rows curve: 'all' = every candidate row of the 6 training "
         "matches. Macro F1 averages no_event, pass, shot and other; " + OTHER_NOTE
         + " (see NOTES.md), which pulls macro F1 down."),
        (f"Shaded: above {_fmt_int(cap)} training rows TabPFN is fitted on a class-stratified "
         f"{_fmt_int(cap)}-row subsample (CPU limit), while XGBoost and the rules see every row."
         if show_cap else ""),
        (f"At {_join_words(same)} some repeats coincide (identical held-out match, training "
         "size and stored scores); lines and bands include every repeat."
         if (same := coinciding_sizes(curve, variant)) else ""),
        *_partial_line(
            sel.notes if not pts.empty else
            [f"learning-curve stages not reported yet (0 of {planned} planned repeats)"]
        ),
    ]
    _footnote(fig, [n for n in notes if n])
    return fig


# ---------------------------------------------------------------------------
# 2. LOMO results overview
# ---------------------------------------------------------------------------


def _bar_groups(
    ax: Any, models: dict[str, Any], level: str, groups: Sequence[str | None],
    show_values_for: set[str | None],
) -> None:
    n = max(len(models), 1)
    width = 0.8 / n
    for gi, cls in enumerate(groups):
        x0 = gi + (0.35 if cls is None else 0.0)
        for mi, (name, block) in enumerate(models.items()):
            point, ci = _metric(block, level, cls)
            if point is None:
                continue
            x = x0 + (mi - (n - 1) / 2) * width
            ax.bar(x, point, width=width * 0.92, color=MODEL_COLORS[name], zorder=2,
                   gid=f"model:{name}")
            if _ci_ok(ci):
                _draw_interval(ax, x, ci, vertical=True, cap=min(0.04, width * 0.2),
                               gid=f"ci:{name}:{level}:{cls or 'macro'}")
            if cls in show_values_for:
                top = max(point, float(ci[1])) if _ci_ok(ci) else point
                ax.text(x, top + 0.015, f"{point:.2f}", ha="center", va="bottom", fontsize=7.5,
                        rotation=90 if n > 3 else 0, color=TEXT)


def _reference_block(models: Mapping[str, Any]) -> dict[str, Any]:
    """The block of the model with the most folds done (first in MODEL_ORDER on ties)."""
    if not models:
        return {}
    name = max(models, key=lambda m: (models[m].get("n_folds_done") or 0,
                                      -MODEL_ORDER.index(m) if m in MODEL_ORDER else 0))
    return dict(models[name])


def _coverage_notes(models: Mapping[str, Any]) -> list[str]:
    """Models with folds missing: their scores cover fewer rows / events (read from the JSON)."""
    notes = []
    for name, block in models.items():
        if not block.get("folds_missing"):
            continue
        n = (block.get("candidate") or {}).get("n")
        n_ev = (block.get("end_to_end") or {}).get("n_events")
        total = (block.get("n_folds_done") or 0) + len(block["folds_missing"])
        notes.append(
            f"{MODEL_LABELS.get(name, name)} has {block.get('n_folds_done')} of {total} folds "
            "done, so its scores cover fewer rows"
            + (f" ({_fmt_int(n)} candidate rows" if n is not None else "")
            + (f", {_fmt_int(n_ev)} labelled events)" if n_ev is not None else
               (")" if n is not None else ""))
            + "; supports on the axis are those of the model with the most folds"
        )
    return notes


def _group_labels(models: dict[str, Any], level: str, groups: Sequence[str | None],
                  n_classes: int) -> tuple[list[float], list[str]]:
    pos, lab = [], []
    any_block = _reference_block(models)
    unit = "rows" if level == "candidate" else "events"
    for gi, cls in enumerate(groups):
        if cls is None:
            pos.append(gi + 0.35)
            lab.append(f"macro F1\n({n_classes} classes)")
            continue
        pc = ((any_block.get(level) or {}).get("per_class") or {}).get(cls) or {}
        support = pc.get("support")
        pos.append(float(gi))
        name = "no event" if cls == "no_event" else cls
        lab.append(f"{name}\n{_fmt_int(support)} {unit}" if support is not None else name)
    return pos, lab


def results_overview_figure(lomo: Mapping[str, Any] | None, variant: str = "synced") -> Figure:
    """Per-class and macro F1 with bootstrap intervals, candidate level and end to end."""
    with _style():
        return _results_overview_figure(lomo, variant)


def _results_overview_figure(lomo: Mapping[str, Any] | None, variant: str) -> Figure:
    models = _variant_models(lomo, variant)
    fig = _new_figure(FIG_WIDTH_IN, 6.2)
    gs = fig.add_gridspec(1, 2, width_ratios=[5.35, 4.35], left=0.06, right=0.99, top=0.78,
                          bottom=0.25, wspace=0.12)
    ax_c = fig.add_subplot(gs[0, 0])
    ax_e = fig.add_subplot(gs[0, 1], sharey=ax_c)
    cand_groups: list[str | None] = ["pass", "shot", "other", "no_event", None]
    e2e_groups: list[str | None] = ["pass", "shot", "other", None]
    any_block = _reference_block(models)
    tol = (any_block.get("end_to_end") or {}).get("tolerance_s")
    titles = {
        "candidate": "(a) Candidate level: each detected ball touch classified",
        "end_to_end": "(b) End to end: labelled events found "
                      + (f"within {tol:g} s" if tol is not None else ""),
    }
    for ax, level, groups, k in ((ax_c, "candidate", cand_groups, len(CLASS_NAMES)),
                                 (ax_e, "end_to_end", e2e_groups, len(EVENT_CLASSES))):
        ax.set_ylim(0, 1.08)
        ax.set_yticks(np.linspace(0, 1, 6))
        ax.grid(axis="y", color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        ax.set_title(titles[level], fontsize=10, fontweight="bold")
        if not models:
            _empty_panel(ax, "no LOMO results yet")
            ax.set_xticks([])
            continue
        _bar_groups(ax, models, level, groups, show_values_for={None, "pass"})
        pos, lab = _group_labels(models, level, groups, k)
        ax.set_xticks(pos, lab)
        ax.tick_params(axis="x", length=0)
        ax.axvline(len(groups) - 1 - 0.32, color="#BBBBBB", lw=0.8, ls=":")
        ax.set_xlim(-0.6, len(groups) - 1 + 0.35 + 0.6)
    ax_c.set_ylabel("F1 (leave-one-match-out)")
    ax_e.tick_params(labelleft=False)
    n_rows = (any_block.get("candidate") or {}).get("n")
    n_ev = (any_block.get("end_to_end") or {}).get("n_events")
    dataset = ((lomo or {}).get("variants", {}).get(variant, {}) or {}).get("dataset") or {}
    n_matches = dataset.get("n_matches")
    shots = (dataset.get("events_per_class") or {}).get("shot")
    if models:
        subtitle = (
            (f"{n_matches} matches" if n_matches else "Each match")
            + ", each predicted by models trained on the other matches "
            f"({variant} labels). Pass is the headline class"
            + (f"; with only {_fmt_int(shots)} labelled shots, shot scores are uncertain."
               if shots else ".")
        )
    else:
        subtitle = f"No leave-one-match-out results for the {variant} labels yet."
    _titles(fig, "Event detection from tracking data: leave-one-match-out F1 per class",
            subtitle)
    handles = [Patch(facecolor=MODEL_COLORS[m], label=_model_legend_label(m, b))
               for m, b in models.items()]
    if handles:
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.006, 0.895),
                   ncol=len(handles), fontsize=9, handlelength=1.4, columnspacing=1.8)
    boot = (lomo or {}).get("bootstrap") or {}
    nb = boot.get("n_boot")
    notes = [
        "Error bars: bootstrap 95% interval (percentile"
        + (f", {_fmt_int(nb)} resamples" if nb else "")
        + " of match halves); numbers above bars: pass and macro F1.",
        (f"Candidate level: all {_fmt_int(n_rows)} candidate rows pooled over the held-out matches,"
         " macro F1 over 4 classes. " if n_rows else "")
        + (f"End to end: {_fmt_int(n_ev)} labelled events, each matched one-to-one to a "
           f"candidate predicted as its class within {tol:g} s (events with no candidate are "
           "misses), macro F1 over the 3 event classes." if n_ev and tol is not None else ""),
        (OTHER_NOTE + " (see NOTES.md)."),
        *_partial_line(_lomo_partial_notes(lomo, variant, folds=False) + _coverage_notes(models)),
    ]
    _footnote(fig, [n for n in notes if n])
    return fig


# ---------------------------------------------------------------------------
# 3. label variants
# ---------------------------------------------------------------------------

_CLOCKS: tuple[tuple[str, str], ...] = (
    ("raw", "raw event clock"),
    ("aligned", "per-half offset\n(rawclock labels)"),
    ("synced", "moved to the kick\n(synced labels)"),
)


def candidate_recall_table(recall: Mapping[str, Any] | None, tolerance_s: float = 0.5
                           ) -> pd.DataFrame:
    """Pooled (``match_id == "ALL"``) candidate recall per clock and class, as stored."""
    cols = ["clock", "label_name", "recall", "n_events", "n_matched"]
    rec = (recall or {}).get("recall") or {}
    out = []
    for clock, _ in _CLOCKS:
        for row in rec.get(clock, []) or []:
            if (row.get("match_id") == "ALL" and row.get("label_name") in ("pass", "shot")
                    and row.get("tolerance_s") is not None
                    and abs(float(row["tolerance_s"]) - tolerance_s) < 1e-9):
                out.append({"clock": clock, **{c: row.get(c) for c in cols[1:]}})
    return pd.DataFrame(out, columns=cols)


def _zoom_range(values: Sequence[float], step: float = 0.05,
                min_width: float = 0.1) -> tuple[float, float]:
    """An x range around ``values`` on a ``step`` grid, at least ``min_width`` wide, in [0, 1]."""
    if not values:
        return 0.0, 1.0
    lo, hi = min(values), max(values)
    pad = max(0.01, 0.08 * (hi - lo))
    lo = math.floor((lo - pad) / step) * step
    hi = math.ceil((hi + pad) / step) * step
    while hi - lo < min_width - 1e-9:
        lo, hi = lo - step / 2, hi + step / 2
    lo, hi = max(0.0, lo), min(1.0, hi)
    return round(lo, 4), round(hi, 4)


def label_variants_figure(
    lomo: Mapping[str, Any] | None, recall: Mapping[str, Any] | None
) -> Figure:
    """synced vs rawclock pass / macro F1 per model, and candidate recall per label clock."""
    with _style():
        return _label_variants_figure(lomo, recall)


def _label_variants_figure(lomo: Mapping[str, Any] | None,
                           recall: Mapping[str, Any] | None) -> Figure:
    syn = _variant_models(lomo, "synced")
    raw = _variant_models(lomo, "rawclock")
    models = [m for m in MODEL_ORDER if m in raw or (m in syn and m in CORE_MODELS)]
    fig = _new_figure(FIG_WIDTH_IN, 6.9)
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.25], left=0.115, right=0.99, top=0.8,
                          bottom=0.25, hspace=0.6, wspace=0.28)
    panels = [("end_to_end", "pass", "(a) End to end: pass F1"),
              ("end_to_end", None, "(b) End to end: macro F1"),
              ("candidate", "pass", "(c) Candidate level: pass F1"),
              ("candidate", None, "(d) Candidate level: macro F1")]
    for i, (level, cls, title) in enumerate(panels):
        ax = fig.add_subplot(gs[i // 2, i % 2])
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(axis="x", color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        if not models:
            ax.set_xlim(0, 1)
            ax.set_xlabel("F1")
            _empty_panel(ax, "no LOMO results yet")
            ax.set_yticks([])
            continue
        ys = np.arange(len(models))[::-1].astype(float)
        values: list[float] = []
        for y, name in zip(ys, models, strict=True):
            color = MODEL_COLORS[name]
            for variant, blocks, dy, face in (("synced", syn, 0.17, color),
                                              ("rawclock", raw, -0.17, "white")):
                if name not in blocks:
                    continue
                point, ci = _metric(blocks[name], level, cls)
                if point is None:
                    continue
                values.append(float(point))
                if _ci_ok(ci):
                    values += [float(ci[0]), float(ci[1])]
                    _draw_interval(ax, y + dy, ci, vertical=False, color=color, lw=1.4,
                                   cap=0.07, gid=f"ci:{name}:{variant}:{level}:{cls or 'macro'}",
                                   zorder=2)
                ax.plot([point], [y + dy], color=color, marker=MODEL_MARKERS[name], ms=4.5,
                        mfc=face, mec=color, mew=1.2, ls="none", zorder=3,
                        gid=f"model:{name}")
        lo, hi = _zoom_range(values)
        ax.set_xlim(lo, hi)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
        ax.set_xlabel(f"F1 (axis zoomed to {lo:.2f}-{hi:.2f}, not from 0)", fontsize=8.5)
        # long names broken before the bracket so they fit the margin
        ax.set_yticks(ys, [MODEL_LABELS[m].replace(" (", "\n(") for m in models])
        ax.set_ylim(-0.6, len(models) - 0.4)
        # model names only on the left panel of each row (same order in both panels)
        ax.tick_params(axis="y", length=0, labelleft=i % 2 == 0)
    # recall panel
    ax = fig.add_subplot(gs[:, 2])
    ax.set_title("(e) Why two label variants: candidate recall\nat 0.5 s against each label clock",
                 fontsize=10, fontweight="bold")
    tab = candidate_recall_table(recall, 0.5)
    ax.set_ylim(0, 1.17)
    ax.set_yticks(np.linspace(0, 1, 6), [f"{v:.0%}" for v in np.linspace(0, 1, 6)])
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.set_ylabel("Labelled events with a candidate within 0.5 s")
    if tab.empty:
        _empty_panel(ax, "candidate_recall.json not available")
    else:
        width = 0.36
        for ci_, (clock, _) in enumerate(_CLOCKS):
            for j, cls in enumerate(("pass", "shot")):
                r = tab.loc[(tab["clock"] == clock) & (tab["label_name"] == cls)]
                if r.empty:
                    continue
                v = float(r["recall"].iloc[0])
                x = ci_ + (j - 0.5) * width
                ax.bar(x, v, width=width * 0.92, color=CLASS_COLORS[cls], zorder=2,
                       gid=f"class:{cls}")
                ax.text(x, v + 0.012, f"{v:.0%}", ha="center", va="bottom", fontsize=8)
        ax.axhline(0.95, color="#555555", ls="--", lw=0.9, zorder=1)
        ax.text(-0.5, 0.94, "plan target 95%", fontsize=7.5, color=MUTED, va="top")
        ax.set_xticks(range(len(_CLOCKS)), [lab for _, lab in _CLOCKS], fontsize=8)
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.55, len(_CLOCKS) - 0.45)
        ax.legend(handles=[Patch(facecolor=CLASS_COLORS["pass"], label="pass"),
                           Patch(facecolor=CLASS_COLORS["shot"], label="shot")],
                  loc="upper left", bbox_to_anchor=(0.0, 1.0), fontsize=8.5, ncol=2)
    _titles(
        fig,
        "Robustness check: do the conclusions hold on the second label variant?",
        "Leave-one-match-out F1 with synced labels (filled) and rawclock labels (hollow); "
        "the right panel shows why two variants exist.",
    )
    handles = [Line2D([], [], color="#555555", marker="o", mfc="#555555", ls="none", ms=6.5,
                      label="synced labels (primary, tolerance 0.5 s)"),
               Line2D([], [], color="#555555", marker="o", mfc="white", ls="none", ms=6.5,
                      label="rawclock labels (tolerance 1.0 s)")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.006, 0.9), ncol=2,
               fontsize=9)
    notes = [
        ("(a)-(d): horizontal lines = bootstrap 95% interval over match halves; marker colour and "
         "shape = model (same colours as in every figure). Each panel's F1 axis is zoomed to its "
         "values so the intervals are visible. The variants use different tolerances (0.5 s vs "
         "1.0 s) and "
         "different labels, so their scores are not directly comparable; what matters is whether "
         "the ranking of the models holds."),
        ("(e) Raw clock: event times as delivered. Per-half offset: a constant clock offset per "
         "match half (rawclock labels). Moved to the kick: each pass and shot moved onto the kick "
         "of the player the event names (synced labels); recall there is high partly by "
         "construction, because labels are moved onto kick-like moments the detector also "
         "finds."),
    ]
    partial = _lomo_partial_notes(lomo, "synced", CORE_MODELS) if lomo else []
    if lomo:
        partial += _lomo_partial_notes(lomo, "rawclock", CORE_MODELS)
        if not raw:
            partial.append("rawclock LOMO stage not run yet: hollow markers missing")
    else:
        partial.append("lomo_metrics.json not available")
    notes += _partial_line(partial)
    _footnote(fig, notes)
    return fig


# ---------------------------------------------------------------------------
# 4. confusion matrices
# ---------------------------------------------------------------------------


def confusion_figure(lomo: Mapping[str, Any] | None, variant: str = "synced") -> Figure:
    """Row-normalised confusion matrices (true class in rows) with counts, per model."""
    with _style():
        return _confusion_figure(lomo, variant)


def _confusion_figure(lomo: Mapping[str, Any] | None, variant: str) -> Figure:
    models = {m: b for m, b in _variant_models(lomo, variant).items()
              if (b.get("candidate") or {}).get("confusion")}
    n = max(len(models), 1)
    width = max(FIG_WIDTH_IN, 3.1 * n + 1.1)
    fig = _new_figure(width, 5.3)
    left, right = 0.075, 0.87
    gs = fig.add_gridspec(1, n, left=left, right=right, top=0.76, bottom=0.2, wspace=0.3)
    cmap = matplotlib.colormaps["Greys"]
    names = ["no event" if c == "no_event" else c for c in CLASS_NAMES]
    im = None
    if not models:
        ax = fig.add_subplot(gs[0, 0])
        ax.axis("off")
        _empty_panel(ax, "no LOMO results yet")
    for i, (name, block) in enumerate(models.items()):
        ax = fig.add_subplot(gs[0, i])
        conf = np.asarray(block["candidate"]["confusion"], dtype=float)
        rows = conf.sum(axis=1, keepdims=True)
        share = np.divide(conf, rows, out=np.zeros_like(conf), where=rows > 0)
        im = ax.imshow(share, cmap=cmap, vmin=0, vmax=1.25, aspect="equal")
        for r in range(conf.shape[0]):
            for c in range(conf.shape[1]):
                dark = share[r, c] > 0.55
                ax.text(c, r, f"{share[r, c]:.0%}\n{_fmt_int(conf[r, c])}", ha="center",
                        va="center", fontsize=8, color="white" if dark else TEXT,
                        fontweight="bold" if r == c else "normal")
        ax.set_xticks(range(len(names)), names)
        ax.set_yticks(range(len(names)), names if i == 0 else [])
        for r, total in enumerate(conf.sum(axis=1)):  # this model's own row supports
            ax.text(3.58, r, f"n={_fmt_int(total)}", ha="left", va="center", fontsize=7.5,
                    color=MUTED)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xlabel("predicted class")
        if i == 0:
            ax.set_ylabel("true class (candidate rows)")
        ax.set_title("", loc="left")
        ax.add_patch(Rectangle((-0.5, -0.6), 4.0, 0.07, color=MODEL_COLORS[name],
                               clip_on=False, gid=f"model:{name}"))
        ax.set_title(_model_legend_label(name, block).replace(" (", "\n("), fontsize=10,
                     fontweight="bold", pad=13)
    if im is not None:
        cax = fig.add_axes((right + 0.06, 0.2, 0.012, 0.56))
        cb = fig.colorbar(im, cax=cax, ticks=np.linspace(0, 1, 6))
        cb.ax.set_ylim(0, 1)
        cb.ax.set_yticklabels([f"{v:.0%}" for v in np.linspace(0, 1, 6)])
        cb.set_label("share of the true-class row")
        cb.outline.set_visible(False)
    _titles(
        fig,
        "Where the models go wrong: confusion matrices (leave-one-match-out)",
        f"Candidate level, {variant} labels, pooled over the held-out matches. Cell: share of the "
        "true-class row and number of candidates.",
    )
    notes = [
        ("Rows sum to 100%. n = number of candidates of each true class in that model's "
         "held-out folds. " + OTHER_NOTE + " (see NOTES.md)."),
        *_partial_line(_lomo_partial_notes(lomo, variant) if lomo else
                       ["lomo_metrics.json not available"]),
    ]
    _footnote(fig, notes)
    return fig


# ---------------------------------------------------------------------------
# 5. paired differences TabPFN minus XGBoost
# ---------------------------------------------------------------------------

PAIRED_LOMO: tuple[tuple[str, str, str], ...] = (
    # (key in lomo_metrics.json paired block, label, model whose colour marks it)
    ("tabpfn_minus_xgboost", f"{MODEL_LABELS['tabpfn']} minus XGBoost", "tabpfn"),
    ("tabpfn_full_minus_xgboost", f"{MODEL_LABELS['tabpfn_full']} minus XGBoost", "tabpfn_full"),
    # broken over two lines for the width of panel (a)
    ("tabpfn_full_minus_tabpfn",
     f"{MODEL_LABELS['tabpfn_full']} minus\n{MODEL_LABELS['tabpfn']}", "tabpfn_full"),
)
PAIRED_METRICS: tuple[tuple[str, str], ...] = (
    ("candidate_macro_f1", "candidate macro F1"),
    ("candidate_pass_f1", "candidate pass F1"),
    ("end_to_end_macro_f1", "end-to-end macro F1"),
    ("end_to_end_pass_f1", "end-to-end pass F1"),
)


def _symmetric_limit(values: Sequence[float], floor: float = 0.02) -> float:
    finite = [abs(v) for v in values if v is not None and math.isfinite(v)]
    m = max([*finite, floor * 0.8]) * 1.25
    return math.ceil(m * 100) / 100


def _join_words(items: Sequence[str]) -> str:
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def curve_split_counts(curve: Mapping[str, Any] | None, variant: str = "synced"
                       ) -> dict[str, dict[int, readme_tables.SplitCounts]]:
    """Repeats won per curve and size key (``_ALL`` for all rows), from the README generator
    (``readme_tables.curve_split_counts``), so the figure and the table cannot disagree."""
    out: dict[str, dict[int, readme_tables.SplitCounts]] = {}
    for cname in ("rows", "matches"):
        counts = readme_tables.curve_split_counts(dict(curve), cname, variant) if curve else {}
        out[cname] = {(_ALL if s is None else int(s)): c for s, c in counts.items()}
    return out


def coinciding_sizes(curve: Mapping[str, Any] | None, variant: str = "synced") -> list[str]:
    """Size labels ('all rows', '6 matches') at which some repeats coincide (identical
    per-repeat records for every model; ``readme_tables.duplicate_repeats``)."""
    if not curve:
        return []
    out = []
    for cname in ("rows", "matches"):
        dups = readme_tables.curve_coinciding_repeats(dict(curve), cname, variant)
        out += [readme_tables.size_label(cname, s) for s in dups]
    return out


def curve_paired_points(curve: Mapping[str, Any] | None, variant: str = "synced"
                        ) -> pd.DataFrame:
    """``paired_tabpfn_minus_xgboost`` of ``learning_curve.json`` as stored, one row per point."""
    cols = ["curve", "size_key", "n_repeats", "diff_mean", "diff_std", "n_tabpfn_wins", "n_ties"]
    block = ((curve or {}).get("variants", {}).get(variant, {}) or {})
    rows = block.get("paired_tabpfn_minus_xgboost") or []
    if not rows:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(rows)
    df["size_key"] = [_ALL if s is None or (isinstance(s, float) and math.isnan(s)) else int(s)
                      for s in df["size"].astype(object)]
    for c in ("n_ties",):
        if c not in df:
            df[c] = 0
    return df[cols].reset_index(drop=True)


def paired_difference_figure(
    lomo: Mapping[str, Any] | None, curve: Mapping[str, Any] | None, variant: str = "synced"
) -> Figure:
    """TabPFN minus XGBoost: LOMO paired differences and learning-curve differences."""
    with _style():
        return _paired_difference_figure(lomo, curve, variant)


def _paired_difference_figure(lomo: Mapping[str, Any] | None, curve: Mapping[str, Any] | None,
                              variant: str) -> Figure:
    paired = ((lomo or {}).get("variants", {}).get(variant, {}) or {}).get("paired") or {}
    present = [(k, lab, m) for k, lab, m in PAIRED_LOMO if k in paired]
    # 6 in tall up to two groups in (a); each further group adds 1.5 in of axes height
    # (title band and footnote band stay 1.2 in and 1.8 in).
    height = 6.0 + 1.5 * max(0, len(present) - 2)
    fig = _new_figure(FIG_WIDTH_IN, height)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1, 1], left=0.135, right=0.985,
                          top=1.0 - 1.2 / height, bottom=1.8 / height, wspace=0.22)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2], sharey=ax_b)
    notes: list[str] = []
    partial: list[str] = []

    # (a) LOMO paired differences
    ax_a.set_title("(a) Leave-one-match-out: paired difference", fontsize=10, fontweight="bold")
    ax_a.axvline(0, color="#555555", lw=0.9, zorder=1)
    ax_a.grid(axis="x", color=GRID, lw=0.7)
    ax_a.set_axisbelow(True)
    if not present:
        _empty_panel(ax_a, "no paired LOMO results yet")
        ax_a.set_yticks([])
        ax_a.set_xlim(-0.05, 0.05)
        partial.append("LOMO paired differences not available yet")
    else:
        ys, labels, values = [], [], []
        y = 0.0
        for gi, (key, glabel, model) in enumerate(present):
            block = paired[key]
            if gi:
                ax_a.axhline(y + 0.5, color=GRID, lw=0.8)
            extra = 0.5 * glabel.count("\n")  # a header broken over lines needs more room
            header_y = y - extra / 2
            y -= 1.1 + extra  # room for the first row's value label below the group header
            for mkey, mlabel in PAIRED_METRICS:
                entry = block.get(mkey)
                if not entry or entry.get("difference") is None:
                    continue
                d = float(entry["difference"])
                ci = entry.get("ci95")
                values.append(d)
                if _ci_ok(ci):
                    values += [float(ci[0]), float(ci[1])]
                    _draw_interval(ax_a, y, ci, vertical=False, color=MODEL_COLORS[model],
                                   lw=1.6, cap=0.16, gid=f"ci:paired:{key}:{mkey}")
                ax_a.plot([d], [y], marker=MODEL_MARKERS[model], ms=5.5, color=MODEL_COLORS[model],
                          ls="none", zorder=3, gid=f"model:{model}")
                ax_a.text(d, y + 0.3, f"{d:+.3f}".replace("-", "−"), ha="center", va="bottom",
                          fontsize=7.5)
                ys.append(y)
                labels.append(mlabel)
                y -= 1.0
            ax_a.text(0.0, header_y, glabel, transform=ax_a.get_yaxis_transform(),
                      ha="left", va="center", fontsize=8.5, fontweight="bold")
            y -= 0.4
        lim = _symmetric_limit(values)
        ax_a.set_xlim(-lim, lim)
        ax_a.set_ylim(y + 0.6, 0.6)
        ax_a.set_yticks(ys, labels)
        ax_a.tick_params(axis="y", length=0)
        ax_a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, symmetric=True))
        n_halves = next((e.get("n_halves") for k, _, _ in present
                         for e in paired[k].values() if isinstance(e, dict)
                         and e.get("n_halves")), None)
        notes.append(
            "(a) Dots: difference of the pooled F1 of two models on the same held-out matches; "
            "lines: bootstrap 95% interval of that difference (both models scored on the same "
            "resampled match halves" + (f", {n_halves} halves" if n_halves else "") + ")."
        )
        absent = [(k, lab.replace("\n", " ")) for k, lab, _ in PAIRED_LOMO if k not in paired]
        lomo_models = ((lomo or {}).get("variants", {}).get(variant, {}) or {}).get("models") or {}
        no_full = [lab for k, lab in absent
                   if k.startswith("tabpfn_full_") and "tabpfn_full" not in lomo_models]
        other = [lab for _, lab in absent if lab not in no_full]
        if no_full:
            partial.append(f"{MODEL_LABELS['tabpfn_full']} not yet run (not shown in (a): "
                           + ", ".join(no_full) + ")")
        if other:
            partial.append("no paired result yet, not shown in (a): " + ", ".join(other))
    ax_a.set_xlabel("F1 difference (first minus second model)\n"
                    "← second model better    first model better →", fontsize=8.5)

    # (b), (c) learning-curve paired differences
    cp = curve_paired_points(curve, variant)
    split_counts = curve_split_counts(curve, variant)
    pts = learning_curve_points(curve, variant)
    cap = (curve or {}).get("tabpfn_context_cap")
    planned = max(int((curve or {}).get("repeats_planned") or 0), PLAN_REPEATS)
    sizes = (curve or {}).get("sizes") or {"rows": [100, 300, 1000, 3000, None],
                                           "matches": [1, 2, 3, 4, 5, 6]}
    lim_vals = [*(cp["diff_mean"] + cp["diff_std"].fillna(0)).tolist(),
                *(cp["diff_mean"] - cp["diff_std"].fillna(0)).tolist()] if len(cp) else []
    lim = _symmetric_limit(lim_vals, floor=0.05)
    for ax, cname, letter in ((ax_b, "rows", "b"), (ax_c, "matches", "c")):
        title = "rows" if cname == "rows" else "matches"
        ax.set_title(f"({letter}) Learning curve by training {title}", fontsize=9.5,
                     fontweight="bold")
        ax.axhline(0, color="#555555", lw=0.9, zorder=1)
        ax.grid(axis="y", color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        ax.set_ylim(-lim, lim)
        sub = cp.loc[cp["curve"] == cname].copy()
        if cname == "rows":
            ax.set_xscale("log")
            all_x = pts.loc[(pts["curve"] == "rows") & (pts["size_key"] == _ALL), "x"]
            x_all = float(all_x.mean()) if len(all_x) else 12000.0
            sub["x"] = [x_all if k == _ALL else float(k) for k in sub["size_key"]]
            ticks = [x_all if s is None else float(s) for s in sizes.get("rows", [])]
            labs = [("all" + (f"\n(≈{x_all / 1000:.1f}k)" if len(all_x) else "")) if s is None
                    else _fmt_int(s) for s in sizes.get("rows", [])]
            right = max([*ticks, 16000.0]) * 1.45
            ax.set_xlim(70.0, right)
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.set_xticks(ticks, labs)
            ax.set_xlabel("Training rows (log scale)")
            boundary = float(cap) if cap is not None else None
        else:
            sub["x"] = sub["size_key"].astype(float)
            ks = [int(k) for k in sizes.get("matches", [])]
            ax.set_xlim(min(ks, default=1) - 0.5, max(ks, default=6) + 0.5)
            ax.set_xticks(ks)
            ax.set_xlabel("Training matches")
            boundary = _cap_boundary_matches(pts, float(cap)) if cap is not None else None
            ax.tick_params(labelleft=False)
        if sub.empty:
            _empty_panel(ax, "no paired learning-curve\nresults yet")
            if not cp.empty:
                partial.append(f"{cname} curve: no paired results reported yet")
            continue
        if boundary is not None:
            ax.axvspan(boundary, ax.get_xlim()[1], color=SHADE, zorder=0, lw=0)
            ax.axvline(boundary, color="#777777", ls="--", lw=1.0, zorder=1)
        sub = sub.sort_values("x")
        color = MODEL_COLORS["tabpfn"]
        for r in sub.itertuples(index=False):
            if r.diff_std is not None and math.isfinite(r.diff_std):
                _draw_interval(ax, r.x, [r.diff_mean - r.diff_std, r.diff_mean + r.diff_std],
                               vertical=True, color=color, lw=1.3,
                               cap=(r.x * 0.06 if cname == "rows" else 0.08),
                               gid=f"ci:curve:{cname}:{r.size_key}")
            # the README table's count: each distinct split once where repeats coincide
            sc = split_counts[cname].get(int(r.size_key))
            if sc is not None and sc.n_repeats == int(r.n_repeats):
                won, n = sc.wins, sc.n
            else:
                won, n = int(r.n_tabpfn_wins), int(r.n_repeats)
            ax.text(r.x, -lim * 0.93, f"{won}/{n}", ha="center", va="bottom", fontsize=7.5,
                    color=MUTED, gid=f"wins:{cname}:{int(r.size_key)}")
        ax.plot(sub["x"], sub["diff_mean"], color=color, marker=MODEL_MARKERS["tabpfn"], ms=5,
                lw=1.6, zorder=3, gid="model:tabpfn")
        n_min, n_max = int(sub["n_repeats"].min()), int(sub["n_repeats"].max())
        if n_max < planned:
            reps = f"{n_min}" if n_min == n_max else f"{n_min}-{n_max}"
            partial.append(f"{cname} curve: {reps} of {planned} planned repeats")
    ax_b.set_ylabel("Macro F1 difference")
    for ax in (ax_b,):
        # broken over two lines so it stays left of the context-cap line
        ax.text(0.02, 0.98, f"{MODEL_LABELS['tabpfn']}\nbetter ↑", transform=ax.transAxes,
                ha="left", va="top", fontsize=8, color=MUTED)
        ax.text(0.02, 0.10, "XGBoost better ↓", transform=ax.transAxes, ha="left", va="bottom",
                fontsize=8, color=MUTED)
    if cp.empty:
        partial.append("learning-curve paired differences not reported yet")
    else:
        notes.append(
            "(b), (c) Line: mean over repeats of the per-repeat difference "
            f"{MODEL_LABELS['tabpfn']} minus XGBoost in macro F1 (identical training subsets and "
            "held-out match for both models); bars: ± 1 std over repeats (none with a single "
            "repeat); k/n under each point: repeats in which TabPFN scored higher."
        )
        coincide = [(readme_tables.size_label(cn, None if k == _ALL else k), c)
                    for cn in ("rows", "matches") for k, c in split_counts[cn].items()
                    if c.n_coinciding]
        decided = [lab for lab, c in coincide if c.decided]
        undecided = [lab for lab, c in coincide if not c.decided]
        if decided:
            notes.append(f"At {_join_words(decided)} some repeats coincide (identical held-out "
                         "match, training size and stored scores): k/n there counts each "
                         "distinct split once, while line and bars stay over all stored repeats.")
        if undecided:
            notes.append(f"At {_join_words(undecided)} some repeats coincide, and the stored "
                         "scores do not decide their outcome: k/n there counts every repeat.")
        if cap is not None:
            notes.append(f"Shaded: above {_fmt_int(cap)} training rows TabPFN sees a "
                         f"class-stratified {_fmt_int(cap)}-row subsample; XGBoost sees every row.")
    _titles(
        fig,
        "TabPFN vs XGBoost: the paired differences behind the headline",
        f"Differences on identical splits ({variant} labels). The 0-1 axes elsewhere hide "
        "gaps of a few hundredths; here the axis is symmetric around zero.",
    )
    _footnote(fig, [*notes, *_partial_line(partial)])
    return fig


# ---------------------------------------------------------------------------
# 6. animated pitch clip
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ClipWindow:
    """A passage of one match half, on the tracking clock (``t`` = s since period start)."""

    match_id: str
    period_id: int
    t_start: float
    t_end: float
    t_shot: float
    n_pass: int
    n_events: int


def select_clip_window(
    events: pd.DataFrame,
    frames: Mapping[str, pd.DataFrame],
    match_order: Sequence[str] = MATCH_IDS,
    lead_s: float = CLIP_LEAD_S,
    tail_s: float = CLIP_TAIL_S,
    min_alive: float = CLIP_MIN_ALIVE,
) -> ClipWindow | None:
    """The passage shown in the clip, chosen by rule from labels and tracking only.

    Rule: every labelled shot (primary ``synced`` labels) defines the window
    ``[t_shot - lead_s, t_shot + tail_s]`` in its match half. A window is eligible
    if it lies inside the half's tracking and the ball is in play in at least
    ``min_alive`` of the frames from the window start to the shot. Among eligible
    windows the one with the most labelled passes wins; ties go to the most
    labelled events of any class, then to the earliest (match order of
    ``match_order``, period, time). Model predictions are not used, so the passage
    does not depend on which model does well on it.

    ``events``: columns ``match_id, period_id, t, label_name``. ``frames``: per
    match, columns ``period_id, t, ball_alive``.
    """
    rank = {m: i for i, m in enumerate(match_order)}
    ev = events.loc[events["label_name"].isin(EVENT_CLASSES)]
    best: tuple[tuple[Any, ...], ClipWindow] | None = None
    shots = ev.loc[ev["label_name"] == "shot"]
    for row in shots.itertuples(index=False):
        mid = str(row.match_id)
        if mid not in frames or mid not in rank:
            continue
        fr = frames[mid]
        per = fr.loc[fr["period_id"] == int(row.period_id)]
        if per.empty:
            continue
        ts = float(row.t)
        start, end = ts - lead_s, ts + tail_s
        if start < float(per["t"].min()) or end > float(per["t"].max()):
            continue
        build = per.loc[(per["t"] >= start) & (per["t"] <= ts), "ball_alive"]
        if build.empty or float(build.mean()) < min_alive:
            continue
        inside = ev.loc[(ev["match_id"].astype(str) == mid)
                        & (ev["period_id"] == int(row.period_id))
                        & (ev["t"] >= start) & (ev["t"] <= end)]
        n_pass = int((inside["label_name"] == "pass").sum())
        n_all = len(inside)
        key = (-n_pass, -n_all, rank[mid], int(row.period_id), ts)
        win = ClipWindow(mid, int(row.period_id), start, end, ts, n_pass, n_all)
        if best is None or key < best[0]:
            best = (key, win)
    return None if best is None else best[1]


def choose_clip_model(available: Mapping[str, set[str]], match_id: str) -> str | None:
    """First model of ``CLIP_MODELS`` with a cached out-of-sample fold for ``match_id``."""
    for model in CLIP_MODELS:
        if match_id in available.get(model, set()):
            return model
    return None


@dataclass
class ClipData:
    window: ClipWindow
    model: str
    title: str
    t: np.ndarray  # (n,) seconds since period start, every tracking frame of the window
    ball: np.ndarray  # (n, 2)
    alive: np.ndarray  # (n,) bool
    home: np.ndarray  # (n, n_home, 2)
    away: np.ndarray  # (n, n_away, 2)
    labelled: pd.DataFrame  # t, label_name, x, y
    detected: pd.DataFrame  # t, label_name, x, y
    home_name: str
    away_name: str
    pitch_length: float
    pitch_width: float
    note: str = ""
    n_labelled: int = 0  # labelled events in the window
    n_hits: int = 0  # of those, matched to a detection of the same class (end-to-end rule)
    n_false_alarms: int = 0  # detections in the window matched to no labelled event
    tolerance_s: float = TOLERANCE_S

    @property
    def caption(self) -> str:
        """One line with this window's counts (the end-to-end matching rule of the scores)."""
        return (f"This window: {self.n_hits} of {self.n_labelled} labelled events detected "
                f"(same class, ±{self.tolerance_s:g} s), "
                f"{_plural(self.n_false_alarms, 'false alarm')}; picked by rule (shot with most "
                "passes before it), not typical.")

    @property
    def first_alive(self) -> int:
        """Index of the first frame with the ball in play (0 if none is)."""
        alive = np.flatnonzero(self.alive)
        return int(alive[0]) if alive.size else 0


def _clock(period: int, t: float) -> str:
    total = (period - 1) * 45 * 60 + t
    return f"{int(total // 60)}:{int(total % 60):02d}"


def build_clip_data(
    match: MatchData, events: pd.DataFrame, preds: pd.DataFrame, window: ClipWindow, model: str,
    note: str = "", tolerance_s: float = TOLERANCE_S,
) -> ClipData:
    """Tracking, labelled and detected events of ``window`` in one match.

    ``events``: labelled events (``match_id, period_id, t, label_name``);
    ``preds``: out-of-sample predictions (``match_id, period_id, t, pred_name``).
    Event markers sit at the ball position of the nearest frame. The caption counts
    use ``evaluate.match_events_to_predictions`` (the end-to-end score's one-to-one
    matching) on the events and predictions inside the window.
    """
    fr = match.frames
    mask = ((fr["period_id"] == window.period_id) & (fr["t"] >= window.t_start - 1e-9)
            & (fr["t"] <= window.t_end + 1e-9)).to_numpy()
    idx = np.flatnonzero(mask)
    t = fr["t"].to_numpy(dtype=float)[idx]
    ball = fr[["ball_x", "ball_y"]].to_numpy(dtype=float)[idx]
    alive = fr["ball_alive"].to_numpy(dtype=bool)[idx]
    xy = np.asarray(match.player_xy, dtype=float)[idx]
    team = np.asarray(match.player_team).astype(str)
    home = xy[:, team == "home", :]
    away = xy[:, team == "away", :]

    def located(df: pd.DataFrame, cls_col: str) -> pd.DataFrame:
        sel = df.loc[(df["match_id"].astype(str) == window.match_id)
                     & (df["period_id"] == window.period_id)
                     & (df["t"] >= window.t_start) & (df["t"] <= window.t_end)]
        sel = sel.loc[sel[cls_col].isin(EVENT_CLASSES)].sort_values("t")
        if sel.empty or t.size == 0:
            return pd.DataFrame(columns=["t", "label_name", "x", "y"])
        pos = np.clip(np.searchsorted(t, sel["t"].to_numpy(dtype=float)), 0, t.size - 1)
        prev = np.clip(pos - 1, 0, t.size - 1)
        use_prev = np.abs(t[prev] - sel["t"].to_numpy()) < np.abs(t[pos] - sel["t"].to_numpy())
        near = np.where(use_prev, prev, pos)
        return pd.DataFrame({
            "t": sel["t"].to_numpy(dtype=float),
            "label_name": sel[cls_col].astype(str).to_numpy(),
            "x": ball[near, 0],
            "y": ball[near, 1],
        })

    labelled = located(events, "label_name")
    detected = located(preds, "pred_name")
    key = {"match_id": window.match_id, "period_id": window.period_id}
    outcomes = match_events_to_predictions(
        labelled[["t", "label_name"]].assign(**key),
        detected[["t", "label_name"]].rename(columns={"label_name": "pred_name"}).assign(**key),
        tolerance_s,
    )
    counts = outcomes["outcome"].value_counts() if len(outcomes) else pd.Series(dtype=int)
    meta = match.meta or {}
    home_name = str(meta.get("home_team") or "home")
    away_name = str(meta.get("away_team") or "away")
    half = "1st" if window.period_id == 1 else "2nd"
    title = (f"{home_name} vs {away_name} ({window.match_id}), {half} half, "
             f"{_clock(window.period_id, window.t_start)}-{_clock(window.period_id, window.t_end)}")
    return ClipData(window, model, title, t, ball, alive, home, away, labelled, detected,
                    home_name, away_name, match.pitch_length, match.pitch_width, note,
                    n_labelled=len(labelled), n_hits=int(counts.get("tp", 0)),
                    n_false_alarms=int(counts.get("fp", 0)), tolerance_s=tolerance_s)


def draw_pitch(ax: Any, length: float = 105.0, width: float = 68.0) -> None:
    """Pitch markings in metres, origin at the centre (IFAB dimensions)."""
    L, W = length / 2.0, width / 2.0
    kw: dict[str, Any] = {"color": PITCH_LINE, "lw": 1.1, "zorder": 1}
    ax.add_patch(Rectangle((-L, -W), length, width, facecolor=PITCH_BG, edgecolor="none",
                           zorder=0))
    ax.plot([-L, L, L, -L, -L], [-W, -W, W, W, -W], **kw)
    ax.plot([0, 0], [-W, W], **kw)
    ax.add_patch(Circle((0, 0), 9.15, fill=False, ec=PITCH_LINE, lw=1.1, zorder=1))
    ax.add_patch(Circle((0, 0), 0.35, color=PITCH_LINE, zorder=1))
    for s in (-1, 1):
        gx = s * L
        pa_d, pa_w = 16.5, 40.32 / 2
        ga_d, ga_w = 5.5, 18.32 / 2
        ax.plot([gx, gx - s * pa_d, gx - s * pa_d, gx], [-pa_w, -pa_w, pa_w, pa_w], **kw)
        ax.plot([gx, gx - s * ga_d, gx - s * ga_d, gx], [-ga_w, -ga_w, ga_w, ga_w], **kw)
        spot = gx - s * 11.0
        ax.add_patch(Circle((spot, 0), 0.3, color=PITCH_LINE, zorder=1))
        # penalty arc: part of the 9.15 m circle around the spot outside the area
        half_angle = math.degrees(math.acos((pa_d - 11.0) / 9.15))
        centre = 180.0 if s > 0 else 0.0
        ax.add_patch(Arc((spot, 0), 18.3, 18.3, theta1=centre - half_angle,
                         theta2=centre + half_angle, ec=PITCH_LINE, lw=1.1, zorder=1))
        ax.plot([gx, gx + s * 1.6, gx + s * 1.6, gx], [-3.66, -3.66, 3.66, 3.66], **kw)
        for cy in (-1, 1):
            t1 = {(1, 1): 180, (1, -1): 90, (-1, 1): 270, (-1, -1): 0}[(s, cy)]
            ax.add_patch(Arc((gx, cy * W), 2.0, 2.0, theta1=t1, theta2=t1 + 90,
                             ec=PITCH_LINE, lw=1.1, zorder=1))
    ax.set_xlim(-L - 3.0, L + 3.0)
    ax.set_ylim(-W - 2.5, W + 2.5)
    ax.set_aspect("equal")
    ax.axis("off")


_LAB_SIZE = 330.0  # ring marker area (pt^2)
_DET_SIZE = 120.0  # filled marker area


class ClipRenderer:
    """Matplotlib figure of the clip; ``draw(i)`` updates it to tracking frame ``i``."""

    def __init__(self, clip: ClipData, dpi: float = 100.0) -> None:
        self.clip = clip
        width_in = 8.0
        height_in = 7.6
        with _style():
            self.fig = _new_figure(width_in, height_in, dpi=round(dpi))
            self._build()

    def _build(self) -> None:
        clip, fig = self.clip, self.fig
        L, W = clip.pitch_length / 2.0, clip.pitch_width / 2.0
        fig.text(0.015, 0.985, clip.title, fontsize=10.5, fontweight="bold", va="top")
        model = MODEL_LABELS.get(clip.model, clip.model)
        sub = (f"Rings: labelled events. Filled: events detected by {model} "
               "(out-of-sample, this match held out).")
        if clip.note:
            sub += f" {clip.note}"
        sub_text = _wrap([sub], 115)
        fig.text(0.015, 0.957, sub_text, fontsize=8.5, color=MUTED, va="top")
        cap_y = 0.957 - 0.0215 * (sub_text.count("\n") + 1)
        cap_text = fig.text(0.015, cap_y, clip.caption, fontsize=8, color=TEXT, va="top")
        renderer = fig.canvas.get_renderer()
        while (cap_text.get_window_extent(renderer).x1 > 0.99 * fig.bbox.width
               and cap_text.get_fontsize() > 6):  # one line that fits the width
            cap_text.set_fontsize(cap_text.get_fontsize() - 0.25)
        top = cap_y - 0.03
        ax = fig.add_axes((0.01, 0.30, 0.98, top - 0.30))
        draw_pitch(ax, clip.pitch_length, clip.pitch_width)
        ax.annotate("", xy=(L * 0.32, -W - 1.6), xytext=(-L * 0.32, -W - 1.6),
                    arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 0.9},
                    annotation_clip=False)
        ax.text(0, -W - 1.0, f"{clip.home_name} attacks", fontsize=7.5, color=MUTED,
                ha="center", va="bottom")
        self.ax = ax
        self.trail, = ax.plot([], [], color="#7A6F00", lw=1.4, alpha=0.55, zorder=4,
                              solid_capstyle="round")
        self.home = ax.scatter([], [], s=46, c=HOME_COLOR, edgecolors=HOME_COLOR, linewidths=0.8,
                               zorder=5)
        self.away = ax.scatter([], [], s=46, c=AWAY_COLOR, edgecolors=HOME_COLOR, linewidths=1.0,
                               zorder=5)
        self.ball = ax.scatter([], [], s=70, c=BALL_COLOR, edgecolors="#000000", linewidths=1.3,
                               zorder=8)
        self.lab = ax.scatter([], [], s=_LAB_SIZE, facecolors="none", linewidths=2.4, zorder=6)
        self.det = ax.scatter([], [], s=_DET_SIZE, linewidths=0.8, edgecolors="white", zorder=7)
        self.texts: list[Any] = []
        # timeline
        tl = fig.add_axes((0.12, 0.14, 0.85, 0.115))
        dur = float(clip.t[-1] - clip.t[0]) if clip.t.size else 1.0
        t0 = float(clip.t[0]) if clip.t.size else 0.0
        self.t0 = t0
        tl.set_xlim(-0.2, dur + 0.2)
        tl.set_ylim(-0.7, 1.7)
        tl.set_yticks([1, 0], ["labelled", "detected"])
        tl.tick_params(axis="y", length=0, labelsize=8.5)
        tl.tick_params(axis="x", labelsize=8)
        tl.set_xlabel("seconds into the clip", fontsize=8.5)
        tl.spines["left"].set_visible(False)
        tl.grid(axis="x", color=GRID, lw=0.6)
        tl.set_axisbelow(True)
        dead = ~clip.alive
        if dead.any():
            edges = np.flatnonzero(np.diff(np.r_[0, dead.astype(int), 0]))
            for a, b in zip(edges[::2], edges[1::2], strict=True):
                tl.axvspan(clip.t[a] - t0, clip.t[b - 1] - t0 + 1.0 / FPS, color=SHADE, lw=0,
                           zorder=0)
        for df, y, filled in ((clip.labelled, 1, False), (clip.detected, 0, True)):
            if df.empty:
                continue
            cols = [CLASS_COLORS[c] for c in df["label_name"]]
            if filled:
                tl.scatter(df["t"] - t0, np.full(len(df), y), s=58, c=cols, edgecolors="white",
                           linewidths=0.6, zorder=3)
            else:
                tl.scatter(df["t"] - t0, np.full(len(df), y), s=80, facecolors="none",
                           edgecolors=cols, linewidths=1.8, zorder=3)
        self.cursor = tl.axvline(0, color=TEXT, lw=1.2, zorder=4)
        self.tl = tl
        handles = [
            Line2D([], [], marker="o", ls="none", mfc=HOME_COLOR, mec=HOME_COLOR, ms=6,
                   label=clip.home_name),
            Line2D([], [], marker="o", ls="none", mfc=AWAY_COLOR, mec=HOME_COLOR, ms=6,
                   label=clip.away_name),
            Line2D([], [], marker="o", ls="none", mfc=BALL_COLOR, mec="black", ms=7,
                   label="ball"),
            Line2D([], [], marker="o", ls="none", mfc="none", mec="#555555", mew=2, ms=10,
                   label="labelled event"),
            Line2D([], [], marker="o", ls="none", mfc="#555555", mec="white", ms=8,
                   label="detected event"),
            *[Patch(facecolor=CLASS_COLORS[c], label=c) for c in EVENT_CLASSES],
            Patch(facecolor=SHADE, label="ball out of play"),
        ]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=5,
                   fontsize=8, handlelength=1.4, columnspacing=1.2, handletextpad=0.5)

    def _events_at(self, df: pd.DataFrame, now: float) -> pd.DataFrame:
        if df.empty:
            return df
        age = now - df["t"].to_numpy()
        keep = (age >= -1e-9) & (age < MARKER_HOLD_S)
        out = df.loc[keep].copy()
        out["alpha"] = 1.0 - 0.75 * np.clip(age[keep] / MARKER_HOLD_S, 0, 1)
        return out.loc[np.isfinite(out["x"]) & np.isfinite(out["y"])]

    @staticmethod
    def _rgba(names: Sequence[str], alphas: Sequence[float]) -> np.ndarray:
        cols = [matplotlib.colors.to_rgba(CLASS_COLORS[n], a) for n, a in zip(names, alphas,
                                                                                strict=True)]
        return np.asarray(cols).reshape(-1, 4)

    def draw(self, i: int) -> None:
        clip = self.clip
        now = float(clip.t[i])
        self.cursor.set_xdata([now - self.t0, now - self.t0])

        def offsets(a: np.ndarray) -> np.ndarray:
            ok = np.isfinite(a).all(axis=1)
            return a[ok] if ok.any() else np.empty((0, 2))

        self.home.set_offsets(offsets(clip.home[i]))
        self.away.set_offsets(offsets(clip.away[i]))
        self.ball.set_offsets(offsets(clip.ball[i:i + 1]))
        lo = max(0, i - round(TRAIL_S * FPS))
        tr = clip.ball[lo:i + 1]
        tr = tr[np.isfinite(tr).all(axis=1)]
        self.trail.set_data(tr[:, 0], tr[:, 1])
        for txt in self.texts:
            txt.remove()
        self.texts = []
        lab = self._events_at(clip.labelled, now)
        det = self._events_at(clip.detected, now)
        self.lab.set_offsets(lab[["x", "y"]].to_numpy() if len(lab) else np.empty((0, 2)))
        self.lab.set_edgecolors(self._rgba(list(lab["label_name"]), list(lab["alpha"])))
        self.det.set_offsets(det[["x", "y"]].to_numpy() if len(det) else np.empty((0, 2)))
        self.det.set_facecolors(self._rgba(list(det["label_name"]), list(det["alpha"])))
        for df, dy, va, prefix in ((lab, 2.6, "bottom", "labelled"),
                                   (det, -2.6, "top", "detected")):
            for r in df.itertuples(index=False):
                self.texts.append(self.ax.text(
                    r.x, r.y + dy, f"{prefix}: {r.label_name}", fontsize=8, ha="center", va=va,
                    color=TEXT, alpha=float(r.alpha), zorder=9,
                    bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none",
                          "alpha": 0.75 * float(r.alpha)},
                ))

    def rgb(self, i: int) -> np.ndarray:
        with _style():
            self.draw(i)
            self.fig.canvas.draw()
            buf = np.asarray(self.fig.canvas.buffer_rgba())
        return np.array(buf[:, :, :3])


KEY_COLORS: tuple[str, ...] = (
    "#FFFFFF", TEXT, MUTED, PITCH_BG, PITCH_LINE, SHADE, HOME_COLOR, BALL_COLOR,
    *CLASS_COLORS.values(), *MODEL_COLORS.values(),
)


def write_gif(
    frames: Sequence[np.ndarray], path: Path, fps: float, colors: int = 96,
    key_colors: Sequence[str] = KEY_COLORS,
) -> int:
    """Write RGB frames as a looping GIF with one shared palette; returns the file size.

    The palette is built from a few sample frames plus large swatches of
    ``key_colors``, so the class, team and background colours survive quantisation.
    """
    if not frames:
        raise ValueError("no frames to write")
    images = [Image.fromarray(f) for f in frames]
    sample_idx = sorted(set(np.linspace(0, len(images) - 1, min(8, len(images))).astype(int)))
    h, w = images[0].height, images[0].width
    swatch_h = 64
    montage = Image.new("RGB", (w, h * len(sample_idx) + swatch_h * len(key_colors)), "white")
    for k, j in enumerate(sample_idx):
        montage.paste(images[j], (0, k * h))
    for k, col in enumerate(key_colors):
        rgb = tuple(round(255 * v) for v in matplotlib.colors.to_rgb(col))
        montage.paste(Image.new("RGB", (w, swatch_h), rgb),
                      (0, h * len(sample_idx) + k * swatch_h))
    palette = montage.quantize(colors=colors, method=Image.Quantize.MEDIANCUT,
                               dither=Image.Dither.NONE)
    quant = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in images]
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    quant[0].save(buf, format="GIF", save_all=True, append_images=quant[1:],
                  duration=round(1000.0 / fps), loop=0, optimize=False, disposal=1)
    path.write_bytes(buf.getvalue())
    return path.stat().st_size


@dataclass
class ClipResult:
    path: Path
    size_bytes: int
    step: int
    width_px: int
    fps: float
    n_frames: int


def make_clip_gif(
    clip: ClipData, path: Path, settings: Sequence[tuple[int, int]] = GIF_SETTINGS,
    target_bytes: int = GIF_TARGET_BYTES, max_bytes: int = GIF_MAX_BYTES,
) -> ClipResult:
    """Render the clip as a GIF, lowering frame rate / size until it is under ``target_bytes``.

    Raises ``RuntimeError`` if even the smallest setting is ``max_bytes`` or larger.
    """
    best: ClipResult | None = None
    for step, width in settings:
        renderer = ClipRenderer(clip, dpi=width / 8.0)
        idx = list(range(clip.first_alive, clip.t.size, step))  # skip leading dead-ball frames
        frames = [renderer.rgb(i) for i in idx]
        size = write_gif(frames, path, fps=FPS / step)
        res = ClipResult(path, size, step, frames[0].shape[1], FPS / step, len(frames))
        if best is None or size < best.size_bytes:
            best = res
        if size < target_bytes:
            break
    assert best is not None
    if best.size_bytes != path.stat().st_size:  # the last attempt was not the smallest
        renderer = ClipRenderer(clip, dpi=best.width_px / 8.0)
        frames = [renderer.rgb(i) for i in range(clip.first_alive, clip.t.size, best.step)]
        write_gif(frames, path, fps=best.fps)
    if path.stat().st_size >= max_bytes:
        raise RuntimeError(f"GIF {path} is {path.stat().st_size} bytes, over {max_bytes}")
    return best


def save_clip_still(clip: ClipData, path: Path, at_t: float | None = None,
                    width_px: int = 1200) -> int:
    """One frame of the clip as PNG (default: 0.3 s after the chosen shot)."""
    target = (clip.window.t_shot + 0.3) if at_t is None else at_t
    i = int(np.argmin(np.abs(clip.t - target))) if clip.t.size else 0
    renderer = ClipRenderer(clip, dpi=width_px / 8.0)
    with _style():
        renderer.draw(i)
    return save_figure(renderer.fig, path, dpi=round(width_px / 8.0))


def load_clip_inputs(
    results_dir: Path, data_dir: Path
) -> tuple[ClipData | None, str]:
    """Select the passage, the model and load everything for the clip from the real files."""
    from tracking_events import run_experiments as rx
    from tracking_events.data import load_match

    ev_path = data_dir / "events_labelled.parquet"
    if not ev_path.exists():
        return None, f"{ev_path} missing"
    events = pd.read_parquet(ev_path, columns=["match_id", "period_id", "t", "label_name"])
    events = events.loc[events["label_name"].isin(EVENT_CLASSES)].reset_index(drop=True)
    frames: dict[str, pd.DataFrame] = {}
    for mid in MATCH_IDS:
        try:
            m = load_match(mid, data_dir)
        except FileNotFoundError:
            continue
        frames[mid] = m.frames[["period_id", "t", "ball_alive"]].copy()
        del m
    window = select_clip_window(events, frames, MATCH_IDS)
    if window is None:
        return None, "no eligible window (labelled shot with the ball in play)"
    cfg = rx.Config(data_dir=data_dir, results_dir=results_dir, cache_dir=results_dir / "cache")
    data = rx.load_variant(cfg, "synced")
    if data is None:
        return None, "synced dataset missing"
    available: dict[str, set[str]] = {}
    preds_by_model: dict[str, pd.DataFrame] = {}
    for model in CLIP_MODELS:
        p = rx.load_lomo_predictions(model, "synced", cfg=cfg, data=data)
        preds_by_model[model] = p
        available[model] = set(p["match_id"].astype(str)) if len(p) else set()
    model = choose_clip_model(available, window.match_id)
    if model is None:
        return None, f"no model has a cached LOMO fold for {window.match_id} yet"
    note = ""
    if model != CLIP_MODELS[0]:
        note = (f"(Partial: the {MODEL_LABELS[CLIP_MODELS[0]]} fold for this match was not "
                f"cached yet, so {MODEL_LABELS[model]} is shown.)")
    preds = preds_by_model[model]
    preds = preds.loc[preds["match_id"].astype(str) == window.match_id]
    match = load_match(window.match_id, data_dir)
    clip = build_clip_data(match, events, preds, window, model, note)
    return clip, ""


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _report(path: Path) -> None:
    print(f"wrote {path} ({path.stat().st_size / 1024:.0f} KB)")


def run(results_dir: Path, figures_dir: Path, data_dir: Path, only: str | None = None) -> int:
    res = load_results(results_dir)
    builders: dict[str, Callable[[], Figure]] = {
        "learning_curve": lambda: learning_curve_figure(res.curve),
        "results_overview": lambda: results_overview_figure(res.lomo),
        "label_variants": lambda: label_variants_figure(res.lomo, res.recall),
        "confusion": lambda: confusion_figure(res.lomo),
        "paired_difference": lambda: paired_difference_figure(res.lomo, res.curve),
    }
    for name, build in builders.items():
        if only and name != only:
            continue
        path = figures_dir / f"{name}.png"
        save_figure(build(), path)
        _report(path)
    if only in (None, "detected_events"):
        clip, why = load_clip_inputs(results_dir, data_dir)
        if clip is None:
            print(f"detected_events: skipped ({why})")
            return 0
        w = clip.window
        print(
            f"detected_events: match {w.match_id} period {w.period_id} "
            f"t={w.t_start:.2f}-{w.t_end:.2f} s (match clock {_clock(w.period_id, w.t_start)}-"
            f"{_clock(w.period_id, w.t_end)}), shot at t={w.t_shot:.2f} s, {w.n_pass} labelled "
            f"passes, {w.n_events} labelled events, {len(clip.detected)} detected events, "
            f"model {clip.model}"
        )
        gif = make_clip_gif(clip, figures_dir / "detected_events.gif")
        print(f"  gif: {gif.n_frames} frames at {gif.fps:g} fps, {gif.width_px} px wide")
        _report(gif.path)
        still = figures_dir / "detected_events_still.png"
        save_clip_still(clip, still)
        _report(still)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Figures and the pitch animation -> figures/")
    p.add_argument("--results-dir", type=Path, default=Path("results"))
    p.add_argument("--figures-dir", type=Path, default=Path("figures"))
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--only", choices=list(FIGURE_NAMES), default=None)
    a = p.parse_args(argv)
    return run(a.results_dir, a.figures_dir, a.data_dir, a.only)


if __name__ == "__main__":
    sys.exit(main())
