"""P6 visualisation tests on small synthetic result dicts and a tiny synthetic match."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure
from PIL import Image

from tracking_events import visualize as vz
from tracking_events.schema import CLASS_NAMES, EVENT_CLASSES, FPS, MatchData

MATCHES = ["J03WPY", "J03WMX", "J03WN1", "J03WOH", "J03WOY", "J03WQQ", "J03WR9"]


# ---------------------------------------------------------------------------
# synthetic results shaped like the real JSON files
# ---------------------------------------------------------------------------


def _per_class(f1: float, support: int, e2e: bool = False) -> dict[str, Any]:
    block: dict[str, Any] = {"precision": f1, "recall": f1, "f1": f1, "support": support,
                             "f1_ci95": [f1 - 0.03, f1 + 0.02]}
    if e2e:
        block.update({"tp": 1, "fp": 1, "fn": 1})
    return block


def _model_block(base: float, folds_done: list[str] | None = None) -> dict[str, Any]:
    done = folds_done if folds_done is not None else MATCHES
    missing = [m for m in MATCHES if m not in done]
    support = {"no_event": 9047, "pass": 5713, "shot": 138, "other": 1363}
    conf = [[8000, 500, 20, 527], [300, 5300, 10, 103], [30, 20, 80, 8], [1000, 200, 3, 160]]
    return {
        "cache_name": f"x-{base}",
        "complete": not missing,
        "n_folds_done": len(done),
        "folds_done": done,
        "folds_missing": missing,
        "candidate": {
            "macro_f1": base, "macro_f1_ci95": [base - 0.02, base + 0.02], "accuracy": 0.8,
            "n": 16261,
            "per_class": {c: _per_class(min(base + 0.1 * i, 0.95), support[c])
                          for i, c in enumerate(CLASS_NAMES)},
            "confusion": conf,
            "confusion_note": "confusion[i][j] = rows of true class i predicted as class j",
        },
        "end_to_end": {
            "tolerance_s": 0.5, "macro_f1": base - 0.1,
            "macro_f1_ci95": [base - 0.13, base - 0.08], "n_events": 9316,
            "per_class": {c: _per_class(base, n, e2e=True)
                          for c, n in zip(EVENT_CLASSES, (6062, 171, 3083), strict=True)},
        },
        "per_fold": {},
        "fit_seconds_total": 1.0,
    }


def _paired_entry(a: str, b: str, diff: float) -> dict[str, Any]:
    return {a: 0.6 + diff, b: 0.6, "difference": diff, "ci95": [diff - 0.02, diff + 0.015],
            "n_halves": 14}


def make_paired(models: tuple[str, ...]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for a, b in (("tabpfn", "xgboost"), ("tabpfn_full", "tabpfn"), ("tabpfn_full", "xgboost")):
        if a in models and b in models:
            out[f"{a}_minus_{b}"] = {
                "comparison": f"{a} minus {b}", "folds": MATCHES,
                **{f"{lev}_{m}_f1": _paired_entry(a, b, d)
                   for lev in ("candidate", "end_to_end")
                   for m, d in (("macro", -0.003), ("pass", 0.002))},
            }
    return out


def make_lomo(models: tuple[str, ...] = ("rules", "xgboost", "tabpfn", "tabpfn_full"),
              rawclock: bool = True) -> dict[str, Any]:
    base = {"rules": 0.55, "xgboost": 0.65, "tabpfn": 0.66, "tabpfn_full": 0.67}
    dataset = {"n_rows": 16261, "n_matches": 7, "tolerance_s": 0.5,
               "events_per_class": {"pass": 6062, "shot": 171, "other": 3083}}
    out: dict[str, Any] = {
        "class_names": list(CLASS_NAMES),
        "bootstrap": {"unit": "match half", "n_boot": 1000, "seed": 0,
                      "interval": "percentile 2.5-97.5"},
        "variants": {"synced": {"dataset": dataset,
                                "models": {m: _model_block(base[m]) for m in models},
                                "paired": make_paired(models)}},
    }
    if rawclock:
        out["variants"]["rawclock"] = {
            "dataset": {**dataset, "tolerance_s": 1.0},
            "models": {m: _model_block(base[m] - 0.05) for m in models if m != "tabpfn_full"},
            "paired": {},
        }
    return out


def make_curve(repeats: int = 3, models: tuple[str, ...] = ("rules", "xgboost", "tabpfn"),
               planned: int = 10) -> dict[str, Any]:
    rows = []
    rng = np.random.default_rng(0)
    for model in models:
        for rep in range(repeats):
            for curve, sizes in (("rows", [100, 300, 1000, 3000, None]),
                                 ("matches", [1, 2, 3, 4, 5, 6])):
                for s in sizes:
                    if curve == "rows":
                        n, nm = (s if s else 13900 + rep), 6
                    else:
                        n, nm = 2300 * s, s
                    v = 0.5 + 0.05 * np.log10(n / 100) + rng.normal(0, 0.01)
                    rows.append({
                        "model": model, "curve": curve, "seed": 0, "repeat": rep,
                        "n_train_matches": nm, "n_train_rows": n,
                        "n_train_rows_requested": s if curve == "rows" else None,
                        "test_match": MATCHES[rep % 7], "n_test_rows": 2300, "macro_f1": v,
                        "f1_no_event": 0.9, "f1_pass": v + 0.3, "f1_shot": 0.5, "f1_other": 0.1,
                        "accuracy": 0.8, "fit_seconds": 1.0, "model_cache_name": f"{model}-c",
                        "size": s,
                    })
    paired = [
        {"curve": c, "size": s, "n_repeats": repeats, "diff_mean": 0.01 * (i % 3 - 1),
         "diff_std": 0.01 if repeats > 1 else None, "n_tabpfn_wins": repeats // 2, "n_ties": 0}
        for c, sizes in (("rows", [100, 300, 1000, 3000, None]), ("matches", [1, 2, 3, 4, 5, 6]))
        for i, s in enumerate(sizes)
    ] if repeats and {"tabpfn", "xgboost"} <= set(models) else []
    return {
        "repeats_planned": planned,
        "sizes": {"rows": [100, 300, 1000, 3000, None], "matches": [1, 2, 3, 4, 5, 6]},
        "tabpfn_context_cap": 3000,
        "variants": {"synced": {"models": {}, "rows": rows, "summary": [],
                                "paired_tabpfn_minus_xgboost": paired}} if rows else {},
    }


def make_recall() -> dict[str, Any]:
    rec: dict[str, list[dict[str, Any]]] = {}
    for clock, v in (("raw", 0.65), ("aligned", 0.68), ("synced", 0.95)):
        rec[clock] = [
            {"tolerance_s": tol, "label_name": cls, "n_events": 100, "n_matched": 50,
             "match_id": mid, "recall": v - (0.1 if cls == "shot" else 0.0)}
            for tol in (0.25, 0.5, 1.0) for cls in ("pass", "shot", "pass+shot")
            for mid in ("J03WPY", "ALL")
        ]
    return {"recall": rec}


def _png_ok(fig: Figure, tmp_path: Path, name: str) -> Path:
    path = tmp_path / f"{name}.png"
    size = vz.save_figure(fig, path)
    assert size > 1000 and path.stat().st_size == size
    with Image.open(path) as im:
        assert im.format == "PNG"
        assert im.width >= 1500
    return path


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------


def test_every_figure_renders(tmp_path: Path) -> None:
    lomo, curve, recall = make_lomo(), make_curve(repeats=10), make_recall()
    figs = {
        "learning_curve": vz.learning_curve_figure(curve),
        "results_overview": vz.results_overview_figure(lomo),
        "label_variants": vz.label_variants_figure(lomo, recall),
        "confusion": vz.confusion_figure(lomo),
        "paired_difference": vz.paired_difference_figure(lomo, curve),
    }
    for name, fig in figs.items():
        assert isinstance(fig, Figure)
        _png_ok(fig, tmp_path, name)
    # complete inputs: no partial footnote, and no stale wording about the 'other' clock
    for name, fig in figs.items():
        text = vz.figure_text(fig)
        assert "Partial results" not in text, name
        assert "uncorrected" not in text, name
    for name in ("learning_curve", "results_overview", "confusion"):
        assert "per-half-aligned event clock" in vz.figure_text(figs[name]), name


def test_png_output_is_deterministic(tmp_path: Path) -> None:
    lomo = make_lomo()
    a = _png_ok(vz.results_overview_figure(lomo), tmp_path, "a")
    b = _png_ok(vz.results_overview_figure(lomo), tmp_path, "b")
    assert a.read_bytes() == b.read_bytes()


@pytest.mark.parametrize("case", ["missing_model", "missing_rawclock", "partial_folds", "none"])
def test_lomo_figures_handle_partial_results(tmp_path: Path, case: str) -> None:
    lomo: dict[str, Any] | None
    if case == "missing_model":
        lomo = make_lomo(models=("rules", "xgboost"))
    elif case == "missing_rawclock":
        lomo = make_lomo(rawclock=False)
    elif case == "partial_folds":
        lomo = make_lomo()
        lomo["variants"]["synced"]["models"]["tabpfn"] = _model_block(0.6, MATCHES[:3])
    else:
        lomo = None
    for name, fig in (("overview", vz.results_overview_figure(lomo)),
                      ("variants", vz.label_variants_figure(lomo, make_recall())),
                      ("confusion", vz.confusion_figure(lomo))):
        _png_ok(fig, tmp_path, f"{case}_{name}")
        text = vz.figure_text(fig)
        if case == "missing_rawclock" and name != "variants":
            continue  # the synced-only figures are complete
        assert "Partial results" in text, (case, name)
    if case == "partial_folds":
        text = vz.figure_text(vz.results_overview_figure(lomo))
        assert "3/7 folds" in text
        assert ("TabPFN (3,000-row context) has 3 of 7 folds done, so its scores cover fewer "
                "rows") in " ".join(text.split())
    if case == "missing_model":
        assert "TabPFN" in vz.figure_text(vz.results_overview_figure(lomo))


def test_label_variants_without_recall_file(tmp_path: Path) -> None:
    fig = vz.label_variants_figure(make_lomo(), None)
    _png_ok(fig, tmp_path, "variants_no_recall")
    assert "candidate_recall.json not available" in vz.figure_text(fig)


def test_candidate_recall_table_reads_pooled_rows() -> None:
    tab = vz.candidate_recall_table(make_recall(), 0.5)
    assert len(tab) == 6  # 3 clocks x pass, shot
    assert set(tab["label_name"]) == {"pass", "shot"}
    syn = tab.loc[(tab["clock"] == "synced") & (tab["label_name"] == "pass"), "recall"]
    assert syn.iloc[0] == pytest.approx(0.95)


@pytest.mark.parametrize("repeats", [0, 1, 2, 3])
def test_learning_curve_partial(tmp_path: Path, repeats: int) -> None:
    curve = make_curve(repeats=repeats)
    fig = vz.learning_curve_figure(curve)
    _png_ok(fig, tmp_path, f"curve_{repeats}")
    text = vz.figure_text(fig)
    assert "Partial results" in text
    if repeats:
        assert f"{repeats} of 10 planned repeats" in text
    else:
        assert "no complete learning-curve repeat yet" in text
    if repeats == 1:
        assert "no band where only 1 repeat exists" in text.lower()
    if repeats == 2:
        assert "min-max" in text
    if repeats == 3:
        assert "± 1 std" in text


def test_learning_curve_none_and_missing_model(tmp_path: Path) -> None:
    _png_ok(vz.learning_curve_figure(None), tmp_path, "curve_none")
    fig = vz.learning_curve_figure(make_curve(repeats=3, models=("rules", "xgboost")))
    text = vz.figure_text(fig)
    assert "TabPFN (3,000-row context) not yet run" in text
    assert "0 of 10 planned" in vz.figure_text(vz.learning_curve_figure(make_curve(repeats=0)))


def test_incomplete_repeats_are_left_out() -> None:
    curve = make_curve(repeats=3)
    rows = curve["variants"]["synced"]["rows"]
    # drop one point of tabpfn repeat 2: that repeat is no longer complete for tabpfn,
    # so repeat 2 is left out for every model
    curve["variants"]["synced"]["rows"] = [
        r for r in rows
        if not (r["model"] == "tabpfn" and r["repeat"] == 2 and r["curve"] == "rows"
                and r["size"] == 3000)
    ]
    pts = vz.learning_curve_points(curve)
    sel = vz.select_complete_repeats(pts, curve["sizes"], 10)
    assert sel.repeats["rows"] == [0, 1]
    assert sel.repeats["matches"] == [0, 1, 2]
    assert set(sel.points.loc[sel.points["curve"] == "rows", "repeat"]) == {0, 1}
    assert any("not shown" in n for n in sel.notes)


def test_summary_band_rules() -> None:
    pts = pd.DataFrame({
        "model": ["xgboost"] * 3 + ["rules"] * 2 + ["tabpfn"],
        "curve": ["rows"] * 6, "size_key": [100] * 6, "x": [100.0] * 6,
        "macro_f1": [0.5, 0.6, 0.7, 0.4, 0.6, 0.3], "repeat": [0, 1, 2, 0, 1, 0],
    })
    s = vz.summarise_points(pts, "macro_f1").set_index("model")
    assert s.loc["xgboost", "lo"] == pytest.approx(0.5)  # mean 0.6 - std 0.1
    assert s.loc["xgboost", "hi"] == pytest.approx(0.7)
    assert (s.loc["rules", "lo"], s.loc["rules", "hi"]) == (0.4, 0.6)  # min-max
    assert s.loc["tabpfn", "lo"] == s.loc["tabpfn", "hi"] == 0.3  # no band


def _model_colors_in(fig: Figure) -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}

    def add(gid: str | None, colors: Any) -> None:
        if not gid or not gid.startswith("model:"):
            return
        arr = np.atleast_2d(np.asarray(colors, dtype=float))
        for c in arr:
            if c.size >= 3 and (c.size < 4 or c[3] > 0):
                found.setdefault(gid[6:], set()).add(mcolors.to_hex(c[:3]))

    for ax in fig.axes:
        for line in ax.lines:
            add(line.get_gid(), [mcolors.to_rgba(line.get_color())])
        for coll in ax.collections:
            add(coll.get_gid(), coll.get_facecolors())
        for patch in ax.patches:
            add(patch.get_gid(), [patch.get_facecolor()])
    return found


def test_model_colours_are_consistent_across_figures() -> None:
    lomo, curve, recall = make_lomo(), make_curve(repeats=3), make_recall()
    figs = [vz.learning_curve_figure(curve), vz.results_overview_figure(lomo),
            vz.label_variants_figure(lomo, recall), vz.confusion_figure(lomo),
            vz.paired_difference_figure(lomo, curve)]
    seen: dict[str, set[str]] = {}
    for fig in figs:
        cols = _model_colors_in(fig)
        assert cols, "no model-tagged artists found"
        for model, c in cols.items():
            assert c == {vz.MODEL_COLORS[model].lower()}, (model, c)
            seen.setdefault(model, set()).update(c)
    assert set(seen) == set(vz.MODEL_ORDER)
    assert len({v.lower() for v in vz.MODEL_COLORS.values()}) == len(vz.MODEL_COLORS)
    assert not set(vz.MODEL_COLORS.values()) & set(vz.CLASS_COLORS.values())


# ---------------------------------------------------------------------------
# clip
# ---------------------------------------------------------------------------


def make_frames(seconds: float = 60.0, alive_until: float | None = None) -> pd.DataFrame:
    n = int(seconds * FPS)
    t = np.round(np.arange(n) / FPS, 4)
    alive = np.ones(n, dtype=bool) if alive_until is None else t < alive_until
    return pd.DataFrame({"frame_idx": np.arange(n), "period_id": 1, "t": t,
                         "ball_x": np.linspace(-30, 40, n), "ball_y": np.sin(t / 3) * 10,
                         "ball_z": 0.1, "ball_alive": alive, "ball_owning_team": None})


def make_events() -> pd.DataFrame:
    ev = [
        ("A", 1, 20.0, "shot"), ("A", 1, 10.0, "pass"), ("A", 1, 12.0, "pass"),
        ("A", 1, 40.0, "shot"), ("A", 1, 30.0, "pass"), ("A", 1, 33.0, "pass"),
        ("A", 1, 36.0, "pass"), ("A", 1, 38.0, "other"),
        ("B", 1, 40.0, "shot"), ("B", 1, 30.0, "pass"), ("B", 1, 33.0, "pass"),
        ("B", 1, 36.0, "pass"), ("B", 1, 37.0, "other"), ("B", 1, 38.0, "other"),
        ("A", 1, 5.0, "shot"),  # too early for a 12 s lead
    ]
    return pd.DataFrame(ev, columns=["match_id", "period_id", "t", "label_name"])


def test_clip_selection_rule_is_deterministic() -> None:
    events = make_events()
    frames = {"A": make_frames(), "B": make_frames()}
    w = vz.select_clip_window(events, frames, ["A", "B"])
    assert w is not None
    # A@40 and B@40 both have 3 passes; B has more events in total -> B wins
    assert (w.match_id, w.period_id, w.t_shot, w.n_pass, w.n_events) == ("B", 1, 40.0, 3, 6)
    assert (w.t_start, w.t_end) == (28.0, 44.0)
    # shuffled input order and repeated calls give the same window
    for seed in range(3):
        shuffled = events.sample(frac=1.0, random_state=seed)
        assert vz.select_clip_window(shuffled, frames, ["A", "B"]) == w
    # ties on passes and events go to the earlier match in match order
    ev2 = events.loc[~((events["match_id"] == "B") & (events["t"] == 37.0))]
    w2 = vz.select_clip_window(ev2, frames, ["A", "B"])
    assert w2 is not None and w2.match_id == "A" and w2.t_shot == 40.0
    # ball out of play during the build-up makes a window ineligible
    frames_dead = {"A": make_frames(alive_until=29.0), "B": make_frames(alive_until=29.0)}
    w3 = vz.select_clip_window(events, frames_dead, ["A", "B"])
    assert w3 is not None and w3.t_shot == 20.0
    assert vz.select_clip_window(events.iloc[0:0], frames, ["A", "B"]) is None


def test_choose_clip_model_falls_back() -> None:
    assert vz.choose_clip_model({"tabpfn": {"A"}, "xgboost": {"A"}}, "A") == "tabpfn"
    assert vz.choose_clip_model({"tabpfn": {"B"}, "xgboost": {"A"}}, "A") == "xgboost"
    assert vz.choose_clip_model({"rules": {"A"}}, "A") == "rules"
    assert vz.choose_clip_model({}, "A") is None


def make_match(seconds: float = 20.0) -> MatchData:
    frames = make_frames(seconds)
    n = len(frames)
    rng = np.random.default_rng(1)
    pxy = rng.uniform(-40, 40, size=(n, 4, 2)).astype(np.float32)
    pxy[:, 3] = np.nan  # a player not on the pitch
    return MatchData("SYN", frames, pxy, ("h1", "h2", "a1", "a2"),
                     np.array(["home", "home", "away", "away"]), pd.DataFrame(),
                     {"home_team": "Home FC", "away_team": "Away FC", "pitch_length": 105.0,
                      "pitch_width": 68.0})


def _small_clip() -> vz.ClipData:
    match = make_match(20.0)
    window = vz.ClipWindow("SYN", 1, 2.0, 3.0, 2.4, 1, 2)
    events = pd.DataFrame({"match_id": "SYN", "period_id": 1, "t": [2.2, 2.4],
                           "label_name": ["pass", "shot"]})
    preds = pd.DataFrame({"match_id": "SYN", "period_id": 1, "t": [2.24, 2.5, 2.6],
                          "pred_name": ["pass", "no_event", "other"]})
    return vz.build_clip_data(match, events, preds, window, "xgboost")


def test_build_clip_data() -> None:
    clip = _small_clip()
    assert clip.t[0] == pytest.approx(2.0) and clip.t[-1] == pytest.approx(3.0)
    assert clip.home.shape[1] == 2 and clip.away.shape[1] == 2
    assert list(clip.labelled["label_name"]) == ["pass", "shot"]
    assert list(clip.detected["label_name"]) == ["pass", "other"]  # no_event is not drawn
    i = int(np.argmin(np.abs(clip.t - 2.24)))
    assert clip.detected["x"].iloc[0] == pytest.approx(clip.ball[i, 0])
    assert "XGBoost" not in clip.title and "Home FC vs Away FC" in clip.title


def test_clip_gif_and_still(tmp_path: Path) -> None:
    clip = _small_clip()
    res = vz.make_clip_gif(clip, tmp_path / "clip.gif", settings=((5, 400),))
    assert res.path.exists() and 0 < res.size_bytes < vz.GIF_MAX_BYTES
    with Image.open(res.path) as im:
        assert im.format == "GIF"
        assert im.n_frames == res.n_frames == len(range(0, clip.t.size, 5))
        assert im.width == 400
    a = (tmp_path / "clip.gif").read_bytes()
    vz.make_clip_gif(clip, tmp_path / "clip2.gif", settings=((5, 400),))
    assert (tmp_path / "clip2.gif").read_bytes() == a  # deterministic
    size = vz.save_clip_still(clip, tmp_path / "still.png", width_px=600)
    assert size > 1000


def test_clip_gif_reduces_size_until_under_target(tmp_path: Path) -> None:
    clip = _small_clip()
    res = vz.make_clip_gif(clip, tmp_path / "clip.gif", settings=((5, 400), (10, 240)),
                           target_bytes=1, max_bytes=vz.GIF_MAX_BYTES)
    # nothing gets under 1 byte, so the smallest attempt is kept
    assert res.width_px == 240 and res.step == 10
    assert (tmp_path / "clip.gif").stat().st_size == res.size_bytes
    with pytest.raises(RuntimeError):
        vz.make_clip_gif(clip, tmp_path / "big.gif", settings=((10, 240),), max_bytes=10)


def test_draw_pitch_has_equal_aspect() -> None:
    fig = Figure()
    ax = fig.add_subplot()
    vz.draw_pitch(ax)
    assert ax.get_aspect() == 1.0
    assert ax.get_xlim()[0] < -52.5 and ax.get_xlim()[1] > 52.5
    assert ax.get_ylim()[0] < -34 and ax.get_ylim()[1] > 34


def test_load_results_tolerates_missing_files(tmp_path: Path) -> None:
    (tmp_path / "lomo_metrics.json").write_text('{"variants": {}}')
    (tmp_path / "learning_curve.json").write_text("{broken")
    res = vz.load_results(tmp_path)
    assert res.lomo == {"variants": {}} and res.curve is None and res.recall is None


def test_main_with_empty_results_dir(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    figs = tmp_path / "figs"
    rc = vz.main(["--results-dir", str(tmp_path / "res"), "--figures-dir", str(figs),
                  "--data-dir", str(tmp_path / "nodata")])
    assert rc == 0
    for name in ("learning_curve", "results_overview", "label_variants", "confusion",
                 "paired_difference"):
        assert (figs / f"{name}.png").stat().st_size > 1000
    assert "detected_events: skipped" in capsys.readouterr().out


def test_lomo_input_is_not_modified() -> None:
    lomo = make_lomo()
    before = copy.deepcopy(lomo)
    vz.results_overview_figure(lomo)
    vz.label_variants_figure(lomo, make_recall())
    vz.confusion_figure(lomo)
    assert lomo == before


def test_planned_repeats_never_below_plan() -> None:
    # the staged run reports repeats_planned = 3 during its first pass; the plan asks for 10
    fig = vz.learning_curve_figure(make_curve(repeats=3, planned=3))
    assert "3 of 10 planned repeats" in vz.figure_text(fig)
    fig = vz.learning_curve_figure(make_curve(repeats=10, planned=10))
    assert "Partial results" not in vz.figure_text(fig)


# ---------------------------------------------------------------------------
# review fixes
# ---------------------------------------------------------------------------


def _segments(fig: Figure, gid: str) -> list[np.ndarray]:
    return [np.asarray(seg) for ax in fig.axes for coll in ax.collections
            if coll.get_gid() == gid for seg in coll.get_segments()]


def test_intervals_are_drawn_as_stored_even_if_point_is_outside() -> None:
    lomo = make_lomo()
    block = lomo["variants"]["synced"]["models"]["xgboost"]["candidate"]["per_class"]["pass"]
    block["f1"], block["f1_ci95"] = 0.5, [0.6, 0.7]  # point below its interval
    fig = vz.results_overview_figure(lomo)
    segs = _segments(fig, "ci:xgboost:candidate:pass")
    assert len(segs) == 1
    assert sorted(segs[0][:, 1]) == pytest.approx([0.6, 0.7])
    fig = vz.label_variants_figure(lomo, make_recall())
    segs = _segments(fig, "ci:xgboost:synced:candidate:pass")
    assert len(segs) == 1 and sorted(segs[0][:, 0]) == pytest.approx([0.6, 0.7])


def test_label_variants_notes_name_only_shown_models() -> None:
    lomo = make_lomo(models=("rules", "xgboost", "tabpfn"))  # no tabpfn_full anywhere
    text = vz.figure_text(vz.label_variants_figure(lomo, make_recall()))
    assert "no context cap" not in text
    assert "zoomed" in text  # zoomed F1 axes say so


def test_zoom_range() -> None:
    assert vz._zoom_range([0.88, 0.9, 0.91]) == (0.85, 0.95)
    lo, hi = vz._zoom_range([0.5])
    assert lo <= 0.5 <= hi and hi - lo >= 0.1 - 1e-9
    assert vz._zoom_range([0.0, 1.0]) == (0.0, 1.0)
    assert vz._zoom_range([]) == (0.0, 1.0)


def test_learning_curve_singular_and_cap_only_with_tabpfn() -> None:
    text = vz.figure_text(vz.learning_curve_figure(make_curve(repeats=1)))
    assert "1 repeat of 10" in text and "1 repeats" not in text
    assert "above 3,000 rows" in text
    no_tab = vz.figure_text(vz.learning_curve_figure(make_curve(repeats=3,
                                                                models=("rules", "xgboost"))))
    assert "context capped" not in no_tab


def test_paired_difference_partial(tmp_path: Path) -> None:
    for name, lomo, curve, expect in (
        ("none", None, None, ["LOMO paired differences not available yet",
                              "learning-curve paired differences not reported yet"]),
        ("lomo_only", make_lomo(models=("rules", "xgboost", "tabpfn")), make_curve(repeats=0),
         ["TabPFN (full context) not yet run",
          "learning-curve paired differences not reported yet"]),
        ("few_repeats", make_lomo(), make_curve(repeats=2), ["2 of 10 planned repeats"]),
    ):
        fig = vz.paired_difference_figure(lomo, curve)
        _png_ok(fig, tmp_path, f"paired_{name}")
        text = " ".join(vz.figure_text(fig).split())  # footnote lines are wrapped
        assert "Partial results" in text, name
        for e in expect:
            assert e in text, (name, e)
    full = vz.figure_text(vz.paired_difference_figure(make_lomo(), make_curve(repeats=10)))
    assert "TabPFN (3,000-row context)\nbetter" in full and "XGBoost better" in full
    assert "−0.003" in full and "+0.002" in full  # values as stored
    pts = vz.curve_paired_points(make_curve(repeats=3))
    assert len(pts) == 11 and (pts["size_key"] == -1).sum() == 1


def test_paired_difference_with_and_without_full_vs_xgboost(tmp_path: Path) -> None:
    key = "tabpfn_full_minus_xgboost"
    label = "TabPFN (full context) minus XGBoost"
    curve = make_curve(repeats=10)
    # with the pair: three groups in (a), the new one in the uncapped model's colour
    lomo = make_lomo()
    entry = lomo["variants"]["synced"]["paired"][key]["end_to_end_pass_f1"]
    entry["difference"], entry["ci95"] = 0.0056, [0.0022, 0.0092]
    fig = vz.paired_difference_figure(lomo, curve)
    _png_ok(fig, tmp_path, "paired_three")
    text = vz.figure_text(fig)
    for _, glabel, _ in vz.PAIRED_LOMO:
        assert glabel in text
    assert "Partial results" not in text
    for mkey, _ in vz.PAIRED_METRICS:
        segs = _segments(fig, f"ci:paired:{key}:{mkey}")
        assert len(segs) == 1
        assert mcolors.to_hex(next(
            c for ax in fig.axes for c in ax.collections
            if c.get_gid() == f"ci:paired:{key}:{mkey}").get_color()[0]) \
            == vz.MODEL_COLORS["tabpfn_full"].lower()
    seg = _segments(fig, f"ci:paired:{key}:end_to_end_pass_f1")[0]
    assert sorted(seg[:, 0]) == pytest.approx([0.0022, 0.0092])
    assert "+0.006" in text
    three_height = fig.get_figheight()

    # without it (e.g. a results file written before the pair existed): skipped, named
    lomo = make_lomo()
    del lomo["variants"]["synced"]["paired"][key]
    fig = vz.paired_difference_figure(lomo, curve)
    _png_ok(fig, tmp_path, "paired_two")
    text = " ".join(vz.figure_text(fig).split())  # footnote lines are wrapped
    assert label not in text.replace(f"not shown in (a): {label}", "")
    assert f"Partial results: no paired result yet, not shown in (a): {label}." in text
    assert "TabPFN (full context) minus TabPFN (3,000-row context)" in text
    assert not _segments(fig, f"ci:paired:{key}:candidate_macro_f1")
    assert len(_segments(fig, "ci:paired:tabpfn_full_minus_tabpfn:candidate_macro_f1")) == 1
    assert fig.get_figheight() == 6.0 < three_height

    # without the uncapped model at all: both of its pairs are named as not yet run
    fig = vz.paired_difference_figure(make_lomo(models=("rules", "xgboost", "tabpfn")), curve)
    text = " ".join(vz.figure_text(fig).split())
    assert ("TabPFN (full context) not yet run (not shown in (a): TabPFN (full context) minus "
            "XGBoost, TabPFN (full context) minus TabPFN (3,000-row context))") in text
    assert "TabPFN (3,000-row context) minus XGBoost" in text
    assert "no context cap" not in text and "without cap" not in text


def test_clip_caption_counts() -> None:
    clip = _small_clip()
    # labelled pass 2.2 + shot 2.4; detected pass 2.24 (hit) and other 2.6 (false alarm)
    assert (clip.n_labelled, clip.n_hits, clip.n_false_alarms) == (2, 1, 1)
    assert clip.caption.startswith("This window: 1 of 2 labelled events detected")
    assert "1 false alarm;" in clip.caption and "picked by rule" in clip.caption


def test_clip_gif_skips_leading_dead_ball_frames(tmp_path: Path) -> None:
    clip = _small_clip()
    clip.alive[:10] = False  # first 0.4 s out of play
    assert clip.first_alive == 10
    res = vz.make_clip_gif(clip, tmp_path / "clip.gif", settings=((5, 400),))
    assert res.n_frames == len(range(10, clip.t.size, 5))


def test_model_labels_are_the_readme_names() -> None:
    from tracking_events import readme_tables as rt

    for m in ("rules", "xgboost", "tabpfn", "tabpfn_full"):
        assert vz.MODEL_LABELS[m] == rt.model_label(m)
    for _, label, _ in vz.PAIRED_LOMO:
        assert "without cap" not in label and "no context cap" not in label


def _curve_with_coinciding_repeats() -> dict[str, Any]:
    """10 repeats; at all rows and 6 matches repeats 7, 8, 9 repeat 0, 1, 2 exactly."""
    curve = make_curve(repeats=10)
    rows = curve["variants"]["synced"]["rows"]
    idx = {(r["model"], r["curve"], r["size"], r["repeat"]): r for r in rows}
    for cname, size in (("rows", None), ("matches", 6)):
        for later, earlier in ((7, 0), (8, 1), (9, 2)):
            for m in ("rules", "xgboost", "tabpfn"):
                rec = dict(idx[(m, cname, size, earlier)], repeat=later, fit_seconds=3.0)
                idx[(m, cname, size, later)].clear()
                idx[(m, cname, size, later)].update(rec)
    return curve


def _win_labels(fig: Figure) -> dict[str, str]:
    return {t.get_gid(): t.get_text() for ax in fig.axes for t in ax.texts
            if (t.get_gid() or "").startswith("wins:")}


@pytest.mark.parametrize("coinciding", [True, False])
def test_paired_difference_wins_match_the_readme_table(coinciding: bool) -> None:
    from tracking_events import readme_tables as rt

    curve = _curve_with_coinciding_repeats() if coinciding else make_curve(repeats=10)
    fig = vz.paired_difference_figure(make_lomo(), curve)
    labels = _win_labels(fig)
    assert len(labels) == 11
    expected = {}
    for cname in ("rows", "matches"):
        for size, sc in rt.curve_split_counts(curve, cname).items():
            key = -1 if size is None else size
            expected[f"wins:{cname}:{key}"] = f"{sc.wins}/{sc.n}"
            assert sc.n == (7 if coinciding and size in (None, 6) else 10)
    assert labels == expected
    text = " ".join(vz.figure_text(fig).split())
    lc_text = " ".join(vz.figure_text(vz.learning_curve_figure(curve)).split())
    if coinciding:
        assert labels["wins:rows:-1"].endswith("/7") and labels["wins:matches:6"].endswith("/7")
        assert labels["wins:rows:3000"].endswith("/10")
        assert ("At all rows and 6 matches some repeats coincide (identical held-out match, "
                "training size and stored scores): k/n there counts each distinct split once") \
            in text
        assert "At all rows and 6 matches some repeats coincide" in lc_text
        assert "lines and bands include every repeat" in lc_text
    else:
        assert set(labels.values()) == {"5/10"}  # the stored counts
        assert "coincide" not in text and "coincide" not in lc_text
