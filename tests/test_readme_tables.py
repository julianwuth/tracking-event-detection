"""Tests for tracking_events.readme_tables (P7): README blocks rendered from result JSON."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

import pytest

from tracking_events import readme_tables as rt

MATCHES = ["J03WPY", "J03WMX", "J03WN1", "J03WOH", "J03WOY", "J03WQQ", "J03WR9"]
ROW_SIZES: list[int | None] = [100, 300, 1000, 3000, None]
MATCH_SIZES = [1, 2, 3, 4, 5, 6]
REPO = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# synthetic result files, shaped like the real ones
# ---------------------------------------------------------------------------


def _cls(f1: float, support: int, e2e: bool = False) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "precision": f1, "recall": f1, "f1": f1, "support": support,
        "f1_ci95": [round(f1 - 0.02, 4), round(f1 + 0.02, 4)],
    }
    if e2e:
        rec.update({"tp": 1, "fp": 1, "fn": 1})
    return rec


def model_block(base: float, folds_done: list[str] | None = None) -> dict[str, Any]:
    folds = MATCHES if folds_done is None else folds_done
    missing = [m for m in MATCHES if m not in folds]
    return {
        "cache_name": f"model-{base}",
        "complete": not missing,
        "n_folds_done": len(folds),
        "folds_done": list(folds),
        "folds_missing": missing,
        "candidate": {
            "macro_f1": base, "macro_f1_ci95": [base - 0.02, base + 0.02], "accuracy": 0.85,
            "n": 16261,
            "per_class": {
                "no_event": _cls(0.89, 9047), "pass": _cls(base + 0.25, 5713),
                "shot": _cls(base + 0.05, 138), "other": _cls(0.1, 1363),
            },
            "confusion": [[1, 0, 0, 0]] * 4,
        },
        "end_to_end": {
            "tolerance_s": 0.5, "macro_f1": base - 0.1,
            "macro_f1_ci95": [base - 0.12, base - 0.08], "n_events": 9316,
            "per_class": {
                "pass": _cls(base + 0.23, 6062, True), "shot": _cls(base, 171, True),
                "other": _cls(0.05, 3083, True),
            },
        },
        "per_fold": {},
        "fit_seconds_total": 1.0,
    }


def paired_block(diff: float, ci: tuple[float, float], folds: list[str] | None = None,
                 a: str = "tabpfn", b: str = "xgboost") -> dict[str, Any]:
    rec = {a: 0.9, b: 0.9 - diff, "difference": diff, "ci95": list(ci), "n_halves": 14}
    return {
        "comparison": f"{a} minus {b}", "folds": MATCHES if folds is None else folds,
        **{k: dict(rec) for k in ("candidate_macro_f1", "candidate_pass_f1",
                                   "end_to_end_macro_f1", "end_to_end_pass_f1")},
    }


def dataset_block(tol: float) -> dict[str, Any]:
    return {
        "files": [], "n_rows": 16261, "n_matches": 7, "matches": MATCHES,
        "rows_per_match": dict.fromkeys(MATCHES, 2323),
        "class_counts": {"no_event": 9047, "pass": 5713, "shot": 138, "other": 1363},
        "n_events": 9316, "events_per_class": {"pass": 6062, "shot": 171, "other": 3083},
        "tolerance_s": tol,
    }


def make_lomo(models: tuple[str, ...] = ("rules", "xgboost", "tabpfn", "tabpfn_full"),
              rawclock: tuple[str, ...] = ("rules", "xgboost", "tabpfn"),
              diff: float = 0.002, ci: tuple[float, float] = (-0.003, 0.006)) -> dict[str, Any]:
    base = {"rules": 0.59, "xgboost": 0.65, "tabpfn": 0.652, "tabpfn_full": 0.66}
    synced: dict[str, Any] = {
        "dataset": dataset_block(0.5),
        "models": {m: model_block(base[m]) for m in models},
        "paired": {},
    }
    if {"tabpfn", "xgboost"} <= set(models):
        synced["paired"]["tabpfn_minus_xgboost"] = paired_block(diff, ci)
    if {"tabpfn_full", "tabpfn"} <= set(models):
        synced["paired"]["tabpfn_full_minus_tabpfn"] = paired_block(
            0.01, (0.001, 0.02), a="tabpfn_full", b="tabpfn"
        )
    raw = {
        "dataset": dataset_block(1.0),
        "models": {m: model_block(base[m] - 0.05) for m in rawclock},
        "paired": {},
    }
    return {
        "class_names": ["no_event", "pass", "shot", "other"],
        "bootstrap": {"unit": "match half", "n_boot": 1000, "seed": 0, "interval": "p"},
        "smoke": False,
        "variants": {"synced": synced, "rawclock": raw},
        "missing": [],
    }


def curve_rows(repeats: dict[str, int], curve: str = "rows",
               tabpfn_shift: float = 0.0) -> list[dict[str, Any]]:
    """Rows for each model: repeats[model] complete repeats, macro F1 rising with size."""
    sizes = ROW_SIZES if curve == "rows" else MATCH_SIZES
    base = {"rules": 0.58, "xgboost": 0.50, "tabpfn": 0.55}
    out = []
    for model, n in repeats.items():
        for rep in range(n):
            for i, s in enumerate(sizes):
                gain = 0.03 * i
                f1 = base[model] + gain + (tabpfn_shift if model == "tabpfn" else 0.0)
                if model == "xgboost":
                    f1 += 0.02 * i  # xgboost catches up with size
                f1 += 0.001 * rep
                out.append({
                    "model": model, "curve": curve, "seed": 0, "repeat": rep,
                    "n_train_matches": s if curve == "matches" else 6,
                    "n_train_rows": (s if s is not None else 13900) if curve == "rows"
                    else 2300 * s,
                    "n_train_rows_requested": s if curve == "rows" else None,
                    "test_match": MATCHES[rep % 7], "n_test_rows": 2300,
                    "macro_f1": round(f1, 4), "f1_no_event": 0.9,
                    "f1_pass": round(f1 + 0.3, 4), "f1_shot": 0.5, "f1_other": 0.1,
                    "accuracy": 0.8, "fit_seconds": 1.0, "model_cache_name": model,
                    "size": s,
                })
    return out


def make_curve(rows_reps: dict[str, int] | None = None,
               match_reps: dict[str, int] | None = None,
               tabpfn_shift: float = 0.0, repeats_planned: int = 3) -> dict[str, Any]:
    rows_reps = {"rules": 3, "xgboost": 3, "tabpfn": 3} if rows_reps is None else rows_reps
    match_reps = {"rules": 3, "xgboost": 3, "tabpfn": 3} if match_reps is None else match_reps
    rows = curve_rows(rows_reps, "rows", tabpfn_shift) + curve_rows(
        match_reps, "matches", tabpfn_shift
    )
    return {
        "seed": 0, "repeats_planned": repeats_planned,
        "sizes": {"rows": ROW_SIZES, "matches": MATCH_SIZES},
        "tabpfn_context_cap": 3000, "smoke": False,
        "variants": {"synced": {"models": {}, "rows": rows, "summary": [],
                                "paired_tabpfn_minus_xgboost": []}} if rows else {},
        "missing": [],
    }


def make_config() -> dict[str, Any]:
    return {
        "generated_at": "2026-11-30T16:08:24+00:00",
        "versions": {"python": "3.13.18", "xgboost": "3.4.1", "tabpfn": "10.3.0"},
        "platform": {"system": "Linux", "machine": "x86_64"},
        "feature_names": [f"f{i}" for i in range(33)],
        "tabpfn": {"package": "10.3.0", "model_version": "v3.5",
                   "weights": "tabpfn-v3.5-20260909", "device": "cpu",
                   "constructor": "TabPFNClassifier(...)", "context_cap": 3000,
                   "context_cap_rule": "stratified"},
        "xgboost": {"grid": [{"max_depth": 3, "learning_rate": 0.1, "n_estimators": 300}],
                    "fixed_params": {"n_jobs": 4}, "selection": "3-fold CV"},
        "rules": {"rules": ["a", "b", "c", "d"], "grid": {"x": [1, 2], "y": [1, 2, 3]},
                  "selection": "grid"},
        "seeds": {"model_seed": 0},
        "learning_curve": {"repeats": 10, "row_sizes": ROW_SIZES, "match_sizes": MATCH_SIZES},
        "tolerances_s": {"synced": 0.5, "rawclock": 1.0},
        "bootstrap": {"n_boot": 1000, "unit": "match half"},
        "stage_wall_seconds": {"lomo": {"runs": 1, "total_seconds": 1475.1,
                                        "last_finished": "2026-11-30T16:08:21+00:00"}},
        "missing": ["lomo/synced/tabpfn_full: no fold cached"],
    }


def _recall_rows(values: dict[tuple[str, float], float],
                 n_events: int = 100) -> list[dict[str, Any]]:
    return [{"tolerance_s": t, "label_name": lab, "n_events": n_events, "n_matched": 90,
             "match_id": "ALL", "recall": v} for (lab, t), v in values.items()]


def make_recall() -> dict[str, Any]:
    return {
        "variant_tolerance_s": {"synced": 0.5, "rawclock": 1.0},
        "variants": {
            "synced": {"tolerance_s": 0.5, "rows": [
                {"measure": "matching_rate", "tolerance_s": 0.5, "label_name": "other",
                 "n_events": 3083, "n_matched": 1363, "match_id": "ALL", "recall": 0.442},
            ]},
            "agreement": {"n_synced_pass_shot": 80, "n_matched_synced": 75},
            "sync": {"counts": {"pass": {"n": 6062, "n_synced": 5555},
                                "shot": {"n": 171, "n_synced": 127}},
                     "share_synced": {"pass": 0.916364, "shot": 0.74269}},
        },
        "recall": {
            "raw": _recall_rows({("pass+shot", 0.5): 0.652, ("pass+shot", 1.0): 0.882}),
            "aligned": _recall_rows({("pass+shot", 0.5): 0.678, ("pass+shot", 1.0): 0.888})
            + _recall_rows({("pass", 0.5): 0.683768, ("pass", 1.0): 0.893764}, n_events=6062),
            "synced": _recall_rows({("pass+shot", 0.5): 0.951, ("pass+shot", 1.0): 0.97,
                                    ("shot", 0.5): 0.813, ("shot", 1.0): 0.85}),
        },
        "matching": {
            "aligned": _recall_rows({("pass+shot", 0.5): 0.664, ("pass+shot", 1.0): 0.863}),
            "synced": _recall_rows({("pass+shot", 0.5): 0.939, ("pass+shot", 1.0): 0.957}),
        },
        "sweep": [{"setting": "chosen (default)", "kick_recall_0.12": 0.962,
                   "kick_recall_0.25": 0.9875}],
        "clock_crossfit": [
            {"clock": "none", "n_events": 6062, "recall_0.5": 0.656549, "recall_1.0": 0.888486},
            {"clock": "per match", "n_events": 6062, "recall_0.5": 0.66, "recall_1.0": 0.89},
            {"clock": "per period (chosen)", "n_events": 6062, "recall_0.5": 0.665457,
             "recall_1.0": 0.892775},
        ],
        "per_match": [{"match_id": m, "n_candidates": 2323,
                       "events_per_class": {"pass": 866, "other": 440, "shot": 24},
                       "offsets_s": {"1": -0.4, "2": 1.2} if m == "J03WOH"
                       else {"1": 0.1, "2": -0.2}}
                      for m in MATCHES],
    }


def make_data() -> dict[str, Any]:
    return {
        "matches": [{"match_id": m, "home_team": "Home", "away_team": "Away",
                     "n_frames": 143000, "n_events": 1566} for m in MATCHES],
        "totals": {"n_matches": 7, "n_frames": 1002644, "n_frames_alive": 553105,
                   "n_events": 10964},
    }


def make_errors() -> dict[str, Any]:
    return {
        "available": True, "folds": MATCHES, "n_rows": 16261, "agreement_rate": 0.9522,
        "accuracy": {"xgboost": 0.853, "tabpfn": 0.8569},
        "table_2x2": {"both_right": 13582, "only_xgboost_right": 289,
                      "only_tabpfn_right": 352, "both_wrong": 2038},
        "table_2x2_by_true_class": {"pass": {"both_right": 1, "only_xgboost_right": 2,
                                             "only_tabpfn_right": 3, "both_wrong": 4}},
        "top_disagreement_triples": [
            {"true": "no_event", "xgboost": "other", "tabpfn": "no_event", "count": 132}],
        "feature_shift": {
            "only_xgboost_right": [{"feature": "ball_z", "std_diff": 1.176}],
            "only_tabpfn_right": [{"feature": "n_players_within_3m", "std_diff": 0.86}],
        },
    }


def full_files(**overrides: Any) -> dict[str, Any]:
    files: dict[str, Any] = {
        "lomo": make_lomo(), "curve": make_curve(), "errors": make_errors(),
        "config": make_config(), "recall": make_recall(), "data": make_data(),
    }
    files.update(overrides)
    return files


def results(**overrides: Any) -> rt.Results:
    return rt.Results(full_files(**overrides))


def write_results(d: Path, files: dict[str, Any]) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    for key, name in rt.RESULT_FILES.items():
        if files.get(key) is not None:
            (d / name).write_text(json.dumps(files[key]))
    return d


def skeleton(names: list[str] | None = None, prose: str = "Prose 0.5 s.\n") -> str:
    names = list(rt.BLOCKS) if names is None else names
    parts = ["# Title\n\nIntro text, kept as is.  \n\n"]
    for n in names:
        parts.append(f"## {n}\n\n{prose}\n<!-- BEGIN GENERATED: {n} -->\nstale\n"
                     f"<!-- END GENERATED: {n} -->\n\ntrailing {n} text\n")
    return "".join(parts)


# ---------------------------------------------------------------------------
# blocks render, and render partial inputs honestly
# ---------------------------------------------------------------------------


def test_every_block_renders_from_complete_inputs() -> None:
    blocks = rt.render_blocks(results(curve=make_curve(repeats_planned=10)))
    assert set(blocks) == set(rt.BLOCKS)
    for name, text in blocks.items():
        assert text.strip(), name
        assert "n/a" not in text, (name, text)
    assert "not yet run" not in blocks["lomo_table"]
    assert "TabPFN (3,000-row context)" in blocks["lomo_table"]
    assert "0.88 [0.86, 0.90]" in blocks["lomo_table"]  # xgboost e2e pass F1 with interval
    assert "3 of 10 planned repeats" in blocks["learning_curve_table"]


def test_rendering_is_deterministic() -> None:
    a = rt.render_blocks(results())
    b = rt.render_blocks(rt.Results(copy.deepcopy(full_files())))
    assert a == b


def test_missing_files_render_not_yet_available() -> None:
    res = rt.Results(dict.fromkeys(rt.RESULT_FILES))
    blocks = rt.render_blocks(res)
    for name, text in blocks.items():
        assert "not yet" in text.lower() or "Not yet" in text, (name, text)


def test_missing_model_and_tabpfn_full_absent() -> None:
    res = results(lomo=make_lomo(models=("rules", "xgboost")))
    blocks = rt.render_blocks(res)
    lomo = blocks["lomo_table"]
    assert "| TabPFN (3,000-row context) | not yet run |" in lomo
    assert "| TabPFN (full context) | not yet run |" in lomo
    assert "not yet run: TabPFN (3,000-row context) and TabPFN (full context)" in lomo
    assert "not yet run" in blocks["paired_table"]
    assert "paired comparison not yet run" in blocks["headline"]


def test_partial_folds_are_marked_running() -> None:
    lomo = make_lomo()
    lomo["variants"]["synced"]["models"]["tabpfn_full"] = model_block(0.66, MATCHES[:3])
    text = rt.block_lomo_table(results(lomo=lomo))
    assert "running: 3 of 7 folds" in text
    assert "incomplete: TabPFN (full context) (running: 3 of 7 folds)" in text


def test_rawclock_missing_renders_not_yet_run() -> None:
    text = rt.block_variants_table(results(lomo=make_lomo(rawclock=())))
    assert "| Rules | `rawclock` (1.0 s) | not yet run |" in text
    assert "Partial results (`rawclock`)" in text
    assert "| Rules | `synced` (0.5 s) | 0.82 |" in text  # e2e pass = 0.59 + 0.23


def test_learning_curve_zero_repeats() -> None:
    res = results(curve=make_curve({}, {}))
    lc = rt.block_learning_curve_table(res)
    assert "By training rows:** not yet run (0 of 10 planned repeats" in lc
    assert "not yet run (0 of 10 planned repeats complete for every model)" in rt.block_headline(res)


def test_learning_curve_one_repeat_has_no_std() -> None:
    reps = {"rules": 1, "xgboost": 1, "tabpfn": 1}
    lc = rt.block_learning_curve_table(results(curve=make_curve(reps, reps)))
    assert "1 of 10 planned repeats" in lc
    assert "±" not in lc
    assert "1 of 1" in lc  # wins column


def test_learning_curve_three_repeats_and_plan_target() -> None:
    lc = rt.block_learning_curve_table(results(curve=make_curve(repeats_planned=3)))
    assert "3 of 10 planned repeats" in lc  # the plan's 10, not the file's 3
    assert "±" in lc


def test_repeat_finished_by_only_some_models_is_left_out() -> None:
    curve = make_curve({"rules": 4, "xgboost": 4, "tabpfn": 3}, {"rules": 3, "xgboost": 3,
                                                                  "tabpfn": 3})
    # a fourth tabpfn repeat with only two sizes: incomplete, must not count
    extra = [r for r in curve_rows({"tabpfn": 4}, "rows") if r["repeat"] == 3][:2]
    curve["variants"]["synced"]["rows"] += extra
    st = rt.curve_stats(rt.Results(full_files(curve=curve)), "rows")
    assert st is not None
    assert st.repeats == [0, 1, 2]
    assert st.models == ["rules", "xgboost", "tabpfn"]
    mean, _ = st.macro[("xgboost", 100)]
    assert mean == pytest.approx((0.50 + 0.501 + 0.502) / 3)  # repeat 3 of xgboost excluded


def test_model_without_complete_repeat_is_named() -> None:
    curve = make_curve({"rules": 3, "xgboost": 3}, {"rules": 3, "xgboost": 3})
    curve["variants"]["synced"]["rows"] += curve_rows({"tabpfn": 1}, "rows")[:2]
    res = rt.Results(full_files(curve=curve))
    st = rt.curve_stats(res, "rows")
    assert st is not None and st.models == ["rules", "xgboost"]
    assert "TabPFN: no complete repeat yet" in st.notes
    lc = rt.block_learning_curve_table(res)
    assert "TabPFN (3,000-row context) macro F1" not in lc
    assert "TabPFN: no complete repeat yet" in lc
    assert "not yet available for both TabPFN and XGBoost" in rt.block_headline(res)


def test_json_summary_used_only_when_it_covers_the_same_repeats() -> None:
    curve = make_curve()
    vb = curve["variants"]["synced"]
    # A summary over a different number of repeats (the L1 issue) must be ignored ...
    vb["summary"] = [{"model": "xgboost", "curve": "rows", "size": 100, "macro_f1_mean": 0.9,
                      "macro_f1_std": 0.0, "n": 4}]
    vb["paired_tabpfn_minus_xgboost"] = [{"curve": "rows", "size": 100, "n_repeats": 4,
                                          "diff_mean": 0.5, "diff_std": 0.1,
                                          "n_tabpfn_wins": 4, "n_ties": 0}]
    st = rt.curve_stats(rt.Results(full_files(curve=curve)), "rows")
    assert st is not None
    assert st.macro[("xgboost", 100)][0] == pytest.approx(0.501)
    assert st.paired[100][0] == pytest.approx(0.05)
    # ... and quoted verbatim when it covers exactly the repeats used.
    vb["summary"][0]["n"] = 3
    vb["paired_tabpfn_minus_xgboost"][0]["n_repeats"] = 3
    st = rt.curve_stats(rt.Results(full_files(curve=curve)), "rows")
    assert st is not None
    assert st.macro[("xgboost", 100)][0] == 0.9
    assert st.paired[100][:2] == (0.5, 4)


# ---------------------------------------------------------------------------
# headline wording rules
# ---------------------------------------------------------------------------


SIX = "(leave-one-match-out):**"


def _six_line(text: str) -> str:
    return text.split(SIX)[1].split("\n")[0]


def test_headline_interval_containing_zero_says_no_clear_difference() -> None:
    text = rt.block_headline(results(lomo=make_lomo(diff=0.002, ci=(-0.003, 0.006))))
    assert "- **Trained on the six other matches (leave-one-match-out):**" in text
    assert "All six training matches" not in text
    six = _six_line(text)
    assert "TabPFN (3,000-row context) and XGBoost show no clear difference" in six
    assert "statistically indistinguishable" not in text
    assert "+0.002 [-0.003, +0.006]" in six
    assert "ahead" not in six.split("Without the cap")[0]
    assert ("Without the cap, against the capped model: the uncapped model is ahead on "
            "end-to-end pass F1 by 0.010 [+0.001, +0.020]") in six
    # tabpfn_full is complete but the JSON has no full-vs-XGBoost pair yet
    assert "TabPFN (full context) and XGBoost: not compared as a pair yet." in six
    assert "Full training size" not in text


@pytest.mark.parametrize(
    ("diff", "ci", "winner"),
    [(0.02, (0.005, 0.035), "TabPFN ahead on end-to-end pass F1 by 0.020 [+0.005, +0.035]"),
     # the interval is printed in the orientation of the model named as ahead
     (-0.02, (-0.035, -0.005), "XGBoost ahead on end-to-end pass F1 by 0.020 [+0.005, +0.035]")],
)
def test_headline_interval_excluding_zero_names_the_model_ahead(
    diff: float, ci: tuple[float, float], winner: str
) -> None:
    text = rt.block_headline(results(lomo=make_lomo(diff=diff, ci=ci)))
    six = _six_line(text).split("Without the cap")[0]
    assert winner in six
    assert "no clear difference" not in six
    assert "[-0.035, -0.005]" not in six


def test_paired_sentence_groups_metrics_and_brief_mode() -> None:
    blk = paired_block(0.01, (0.001, 0.02), a="tabpfn_full", b="tabpfn")
    blk["candidate_macro_f1"]["ci95"] = [-0.01, 0.02]
    blk["end_to_end_macro_f1"]["ci95"] = [-0.01, 0.02]
    full = rt.paired_sentence(blk, "A", "B", "a", "b")
    assert full.startswith("A minus B, paired on the 7 held-out matches both have: a ahead on")
    assert "no clear difference on either macro F1." in full
    assert "both macro F1s" not in full
    brief = rt.paired_sentence(blk, "A", "B", "a", "b", brief=True)
    assert brief.startswith("a is ahead on end-to-end pass F1 by 0.010 [+0.001, +0.020] and "
                            "candidate-level pass F1 by 0.010")
    quiet = rt.paired_sentence(paired_block(0.0, (-0.01, 0.01)), "A", "B", "a", "b",
                               show_folds=False)
    assert quiet.startswith("A and B show no clear difference: the paired 95% interval")
    behind = rt.paired_sentence(paired_block(-0.01, (-0.02, -0.001)), "A", "B", "a", "b",
                                brief=True)
    assert behind.startswith("b is ahead on end-to-end pass F1 by 0.010 [+0.001, +0.020]")


def test_paired_sentence_either_wording_for_every_level_group() -> None:
    blk = paired_block(0.01, (0.001, 0.02))
    for k in ("candidate_pass_f1", "end_to_end_pass_f1"):
        blk[k]["ci95"] = [-0.01, 0.02]
    assert "no clear difference on either pass F1." in rt.paired_sentence(blk, "A", "B", "a", "b")
    blk = paired_block(0.01, (0.001, 0.02))
    blk["end_to_end_macro_f1"]["ci95"] = [-0.01, 0.02]
    one = rt.paired_sentence(blk, "A", "B", "a", "b")
    assert "no clear difference on end-to-end macro F1." in one and "either" not in one
    blk["candidate_pass_f1"]["ci95"] = [-0.01, 0.02]
    two = rt.paired_sentence(blk, "A", "B", "a", "b")
    assert "no clear difference on end-to-end macro F1 and candidate-level pass F1." in two
    assert "either" not in two


PASS_LABELS = ("`synced` labels: event-feed passes moved onto the named player's kick in "
               "the tracking")


def _set_pass(lomo: dict[str, Any], name: str, f1: float, ci: tuple[float, float],
              variant: str = "synced") -> None:
    rec = lomo["variants"][variant]["models"][name]["end_to_end"]["per_class"]["pass"]
    rec["f1"], rec["f1_ci95"] = f1, list(ci)


def _with_full_vs_xgboost(diff: float, ci: tuple[float, float]) -> dict[str, Any]:
    lomo = make_lomo()
    lomo["variants"]["synced"]["paired"]["tabpfn_full_minus_xgboost"] = paired_block(
        diff, ci, a="tabpfn_full", b="xgboost"
    )
    return lomo


def _pass_line(lomo: dict[str, Any]) -> str:
    return next(x for x in rt.block_headline(results(lomo=lomo)).splitlines()
                if x.startswith("- **Passes"))


def test_headline_pass_lists_every_overlapping_model() -> None:
    line = _pass_line(make_lomo())
    assert PASS_LABELS in line
    # e2e pass F1: full 0.89 [0.87, 0.91], capped 0.882, xgboost 0.88, all intervals overlap
    assert ("all learned models reach end-to-end F1 0.88–0.89 (TabPFN (full context) 0.89 "
            "[0.87, 0.91], TabPFN (3,000-row context) 0.88 [0.86, 0.90], XGBoost 0.88 "
            "[0.86, 0.90]); the rules reach 0.82.") in line
    assert ("TabPFN (full context) is highest, 0.008 above the next model, TabPFN (3,000-row "
            "context):") in line
    assert "paired lead over TabPFN (3,000-row context) +0.010 [+0.001, +0.020]" in line
    # the JSON pairs full with capped but not full with XGBoost: no verdict on that pair
    assert "not compared as a pair with XGBoost (marginal intervals overlap)" in line
    assert "no clear difference" not in line
    assert "the highest-scoring model," not in line


def test_headline_pass_full_vs_xgboost_pair_contains_zero() -> None:
    line = _pass_line(_with_full_vs_xgboost(0.01, (-0.002, 0.02)))
    assert "no clear difference from XGBoost (paired difference +0.010 [-0.002, +0.020])" in line
    assert "not compared as a pair" not in line


def test_headline_pass_full_vs_xgboost_pair_excludes_zero_full_ahead() -> None:
    lomo = _with_full_vs_xgboost(0.01, (0.004, 0.016))
    line = _pass_line(lomo)
    assert "paired lead over XGBoost +0.010 [+0.004, +0.016]" in line
    assert "no clear difference" not in line and "not compared as a pair" not in line
    six = _six_line(rt.block_headline(results(lomo=lomo)))
    assert ("Without the cap, against XGBoost: the uncapped model is ahead on end-to-end pass "
            "F1 by 0.010 [+0.004, +0.016]") in six


def test_headline_pass_full_vs_xgboost_pair_excludes_zero_xgboost_ahead() -> None:
    # XGBoost best by point estimate: the record (full minus XGBoost) is read from its side
    lomo = _with_full_vs_xgboost(-0.01, (-0.016, -0.004))
    _set_pass(lomo, "xgboost", 0.90, (0.88, 0.92))
    line = _pass_line(lomo)
    assert "XGBoost is highest, 0.010 above the next model, TabPFN (full context):" in line
    assert "paired lead over TabPFN (full context) +0.010 [+0.004, +0.016]" in line
    six = _six_line(rt.block_headline(results(lomo=lomo)))
    assert ("Without the cap, against XGBoost: XGBoost is ahead on end-to-end pass F1 by 0.010 "
            "[+0.004, +0.016]") in six
    # a paired record that disagrees with the point ranking is still read the right way round
    line = _pass_line(_with_full_vs_xgboost(-0.01, (-0.016, -0.004)))
    assert "XGBoost ahead when paired, by +0.010 [+0.004, +0.016]" in line


def test_headline_pass_paired_interval_with_zero_says_no_clear_difference() -> None:
    line = _pass_line(make_lomo(models=("rules", "xgboost", "tabpfn")))
    assert "all learned models reach end-to-end F1 0.88 (TabPFN (3,000-row context)" in line
    assert ("TabPFN (3,000-row context) is highest, 0.002 above the next model, XGBoost: no "
            "clear difference from XGBoost (paired difference +0.002 [-0.003, +0.006])") in line


def test_headline_pass_non_overlapping_model_is_below() -> None:
    lomo = make_lomo()
    _set_pass(lomo, "xgboost", 0.70, (0.68, 0.72))
    line = _pass_line(lomo)
    assert "all learned models" not in line
    assert ("TabPFN (full context) reaches end-to-end F1 0.89 [0.87, 0.91], TabPFN (3,000-row "
            "context) 0.88 [0.86, 0.90] overlaps with it, and XGBoost 0.70 [0.68, 0.72] is "
            "below (the marginal intervals do not overlap)") in line
    assert "no clear difference from XGBoost" not in line
    assert "pair with XGBoost" not in line


def test_headline_pass_gap_is_to_the_second_best_model() -> None:
    # the reviewer's case: second-best does not overlap the best, third does
    lomo = make_lomo()
    _set_pass(lomo, "tabpfn_full", 0.90, (0.895, 0.905))
    _set_pass(lomo, "tabpfn", 0.89, (0.885, 0.894))
    _set_pass(lomo, "xgboost", 0.86, (0.80, 0.92))
    line = _pass_line(lomo)
    assert "TabPFN (full context) is highest, 0.010 above the next model, TabPFN (3,000-row " \
           "context):" in line
    assert "0.040" not in line
    assert "not compared as a pair with XGBoost (marginal intervals overlap)" in line


def test_headline_pass_exact_tie_is_level() -> None:
    lomo = make_lomo()
    _set_pass(lomo, "tabpfn_full", 0.89, (0.87, 0.91))
    _set_pass(lomo, "tabpfn", 0.89, (0.87, 0.91))
    lomo["variants"]["synced"]["paired"]["tabpfn_full_minus_tabpfn"] = paired_block(
        0.0, (-0.005, 0.005), a="tabpfn_full", b="tabpfn"
    )
    line = _pass_line(lomo)
    assert ("TabPFN (3,000-row context) and TabPFN (full context) are level on the point "
            "estimate") in line
    assert "highest" not in line
    assert "by 0.000" not in line


def test_headline_pass_rules_best_still_lists_the_learned_models() -> None:
    lomo = make_lomo()
    _set_pass(lomo, "rules", 0.95, (0.93, 0.97))
    line = _pass_line(lomo)
    assert ("the rule baseline scores highest, end-to-end F1 0.95 [0.93, 0.97]; the learned "
            "models reach TabPFN (full context) 0.89 [0.87, 0.91], TabPFN (3,000-row context) "
            "0.88 [0.86, 0.90] and XGBoost 0.88 [0.86, 0.90].") in line


def test_headline_pass_paired_difference_is_read_from_the_best_models_side() -> None:
    lomo = make_lomo()
    _set_pass(lomo, "tabpfn_full", 0.87, (0.85, 0.89))  # capped TabPFN (0.882) is now best
    lomo["variants"]["synced"]["paired"]["tabpfn_full_minus_tabpfn"] = paired_block(
        -0.012, (-0.02, -0.004), a="tabpfn_full", b="tabpfn"
    )
    line = _pass_line(lomo)
    assert "TabPFN (3,000-row context) is highest, 0.002 above the next model, XGBoost" in line
    assert "paired lead over TabPFN (full context) +0.012 [+0.004, +0.020]" in line
    assert "no clear difference from XGBoost (paired difference +0.002 [-0.003, +0.006])" in line


def _eff_line(head: str) -> str:
    return next(x for x in head.splitlines() if x.startswith("- **Data efficiency"))


def test_headline_data_efficiency_clean_switch() -> None:
    line = _eff_line(rt.block_headline(results()))
    assert "learning curves, candidate level, 3 of 10 planned repeats" in line
    # TabPFN starts higher and XGBoost catches up (see curve_rows)
    assert ("With up to 1,000 rows or 3 matches, TabPFN (3,000-row context) has the higher mean "
            "macro F1 (9 of 9 and 9 of 9 repeats won); from 3,000 rows or 4 matches on, XGBoost "
            "does (TabPFN wins 0 of 6 and 0 of 9).") in line
    assert ("In pass F1 TabPFN is above with up to 1,000 rows or 3 matches and below from "
            "3,000 rows or 4 matches on.") in line
    assert ("From 2 matches on (more than 3,000 training rows) TabPFN sees only a 3,000-row "
            "subsample, while XGBoost sees every row.") in line
    assert "95% of its own best" not in line


def test_headline_data_efficiency_above_everywhere_and_below_everywhere() -> None:
    line = _eff_line(rt.block_headline(results(curve=make_curve(tabpfn_shift=0.2))))
    assert ("At every training size TabPFN (3,000-row context) has the higher mean macro F1 "
            "(15 of 15 and 18 of 18 repeats won).") in line
    assert "In pass F1 TabPFN is above at every size." in line
    assert "XGBoost does" not in line and "up to" not in line
    line = _eff_line(rt.block_headline(results(curve=make_curve(tabpfn_shift=-0.2))))
    assert ("At every training size XGBoost has the higher mean macro F1 (TabPFN wins 0 of 15 "
            "and 0 of 18).") in line
    assert "In pass F1 TabPFN is below at every size." in line


def _stats(curve: str, diffs: list[float], pass_diffs: list[float] | None = None) -> rt.CurveStats:
    sizes: list[int | None] = list(ROW_SIZES) if curve == "rows" else list(MATCH_SIZES)
    st = rt.CurveStats(curve=curve, sizes=sizes, planned=10,
                       models=["rules", "xgboost", "tabpfn"], repeats=[0, 1, 2])
    for s, d, p in zip(sizes, diffs, pass_diffs or diffs, strict=True):
        st.paired[s] = (d, 3 if d > 0 else 0, 3, 0.01)
        st.paired_pass[s] = (p, 3 if p > 0 else 0, 3, 0.01)
        st.rows_mean[s] = float(s or 13900) if curve == "rows" else 2300.0 * (s or 0)
    return st


def test_headline_data_efficiency_non_monotone_lists_sizes() -> None:
    rows = _stats("rows", [0.02, -0.01, 0.01, -0.005, -0.003])  # above, below, above, below, below
    line = rt.data_efficiency_line([rows], 3000)
    assert ("By rows, TabPFN (3,000-row context) has the higher mean macro F1 at 100 rows and "
            "1,000 rows (6 of 6 repeats won) and XGBoost at 300 rows, 3,000 rows and all rows "
            "(TabPFN wins 0 of 9).") in line
    assert "up to" not in line and " on," not in line
    assert ("In pass F1, by rows, TabPFN is above at 100 rows and 1,000 rows and below at 300 "
            "rows, 3,000 rows and all rows.") in line
    assert "Beyond 3,000 training rows TabPFN sees only a 3,000-row subsample" in line


def test_headline_data_efficiency_level_and_different_patterns_per_curve() -> None:
    rows = _stats("rows", [0.02, 0.01, 0.0002, -0.01, -0.02], [0.01] * 5)  # a level size
    matches = _stats("matches", [0.02, -0.01, -0.01, -0.01, -0.01, -0.01], [0.01] * 6)
    line = rt.data_efficiency_line([rows, matches], 3000)
    assert ("By rows, TabPFN (3,000-row context) has the higher mean macro F1 at 100 rows and "
            "300 rows (6 of 6 repeats won), XGBoost at 3,000 rows and all rows (TabPFN wins 0 of "
            "6) and the two are level at 1,000 rows (TabPFN wins 3 of 3); by matches, TabPFN "
            "(3,000-row context) has the higher mean macro F1 at 1 match (3 of 3 repeats won) "
            "and XGBoost at 2 matches, 3 matches, 4 matches, 5 matches and 6 matches (TabPFN "
            "wins 0 of 15).") in line
    assert "In pass F1 TabPFN is above at every size." in line
    assert "From 2 matches on (more than 3,000 training rows)" in line


def test_curve_pattern() -> None:
    assert rt.curve_pattern(_stats("matches", [0.01, -0.01, -0.02, -0.01, -0.03, -0.01]))[:2] == (
        "tabpfn_first", [1])
    assert rt.curve_pattern(_stats("matches", [-0.01, 0.01, 0.02, 0.01, 0.03, 0.01]))[0] == \
        "xgboost_first"
    assert rt.curve_pattern(_stats("matches", [0.01, -0.01, 0.01, 0.01, 0.01, 0.01]))[0] == "mixed"
    assert rt.curve_pattern(_stats("matches", [0.01] * 6))[0] == "above"
    assert rt.curve_pattern(_stats("matches", [-0.01] * 6))[0] == "below"
    assert rt.curve_pattern(_stats("matches", [0.01, 0.0, -0.01, -0.01, -0.01, -0.01]))[0] == \
        "mixed"


def test_headline_data_efficiency_xgboost_first_switch() -> None:
    rows = _stats("rows", [-0.02, -0.01, 0.01, 0.02, 0.01])
    matches = _stats("matches", [-0.02, 0.01, 0.01, 0.02, 0.01, 0.01])
    line = rt.data_efficiency_line([rows, matches], 3000)
    assert ("With up to 300 rows or 1 match, XGBoost has the higher mean macro F1 (TabPFN wins 0 "
            "of 6 and 0 of 3); from 1,000 rows or 2 matches on, TabPFN (3,000-row context) does "
            "(9 of 9 and 15 of 15 repeats won).") in line


def test_compare_sizes_above_and_below() -> None:
    st = rt.curve_stats(results(), "rows")
    assert st is not None
    cmp = rt.compare_sizes(st)
    assert cmp["above"] == [100, 300, 1000] and cmp["below"] == [3000, None]
    st = rt.curve_stats(results(curve=make_curve(tabpfn_shift=-0.2)), "rows")
    assert st is not None and rt.compare_sizes(st)["above"] == []


def test_size_group_wording() -> None:
    rows: list[int | None] = list(ROW_SIZES)
    assert rt._size_group("rows", [100, 300], rows) == "up to 300 rows"
    assert rt._size_group("rows", [1000, 3000, None], rows) == "from 1,000 rows on"
    assert rt._size_group("rows", [300], rows) == "at 300 rows"
    assert rt._size_group("rows", [100, 1000], rows) == "at 100 rows and 1,000 rows"
    assert rt._size_group("rows", rows, rows) == "at every size by rows"
    assert rt._size_group("matches", [2, 3, 4, 5, 6], MATCH_SIZES) == "from 2 matches on"
    assert rt._size_group("matches", [1], MATCH_SIZES) == "at 1 match"


def test_reach_size_rule() -> None:
    st = rt.curve_stats(results(), "rows")
    assert st is not None
    # tabpfn means rise by 0.03 per size from 0.551: best 0.671, 95% = 0.637 -> reached at 3,000
    assert rt.reach_size(st, "tabpfn") == 3000
    # xgboost rises by 0.05 per size from 0.501: best 0.701, 95% = 0.666 -> only at "all"
    assert rt.reach_size(st, "xgboost") is None


def _set_other(lomo: dict[str, Any], values: dict[str, float],
               recalls: dict[str, float] | None = None) -> None:
    """Set end-to-end F1 (and recall, by default equal to F1) of the class "other"."""
    for name, f1 in values.items():
        rec = lomo["variants"]["synced"]["models"][name]["end_to_end"]["per_class"]["other"]
        rec["f1"] = f1
        rec["recall"] = (recalls or {}).get(name, f1)


def _other_line(lomo: dict[str, Any]) -> str:
    return next(x for x in rt.block_headline(results(lomo=lomo)).splitlines()
                if x.startswith('- **"Other"'))


def test_headline_other_class_essentially_undetected() -> None:
    lomo = make_lomo()
    _set_other(lomo, {"rules": 0.24, "xgboost": 0.09, "tabpfn": 0.05, "tabpfn_full": 0.06},
               {"rules": 0.21, "xgboost": 0.05, "tabpfn": 0.03, "tabpfn_full": 0.03})
    line = _other_line(lomo)
    assert ("(duels, tackles, clearances, recoveries, deflections and other ball contacts) are "
            "essentially undetected by the learned models:** end-to-end recall 0.03–0.05 (F1 "
            "0.05–0.09); the rule baseline reaches recall 0.21 (F1 0.24).") in line
    assert "weak" not in line


def test_headline_other_class_is_decided_by_recall_not_f1() -> None:
    # high precision, low recall: F1 above 0.2 but almost nothing found -> undetected
    lomo = make_lomo()
    _set_other(lomo, {"rules": 0.24, "xgboost": 0.25, "tabpfn": 0.05, "tabpfn_full": 0.06},
               {"xgboost": 0.08, "tabpfn": 0.03, "tabpfn_full": 0.03})
    assert "essentially undetected" in _other_line(lomo)
    # F1 below 0.2 but recall 0.12 for one learned model -> not undetected
    lomo = make_lomo()
    _set_other(lomo, {"rules": 0.24, "xgboost": 0.15, "tabpfn": 0.05, "tabpfn_full": 0.06},
               {"xgboost": 0.12, "tabpfn": 0.03, "tabpfn_full": 0.03})
    line = _other_line(lomo)
    assert "essentially undetected" not in line
    assert "are weak:** the best end-to-end F1 is 0.24, from the rule baseline." in line


@pytest.mark.parametrize(
    ("values", "expected"),
    [({"rules": 0.24, "xgboost": 0.2, "tabpfn": 0.05, "tabpfn_full": 0.06},
      "are weak:** the best end-to-end F1 is 0.24, from the rule baseline."),
     ({"rules": 0.24, "xgboost": 0.25, "tabpfn": 0.3, "tabpfn_full": 0.06},
      "are weak:** the best end-to-end F1 is 0.30, from TabPFN (3,000-row context)."),
     ({"rules": 0.24, "xgboost": 0.5, "tabpfn": 0.3, "tabpfn_full": 0.06},
      "are moderate:** the best end-to-end F1 is 0.50, from XGBoost.")],
)
def test_headline_other_class_weak_or_moderate(values: dict[str, float], expected: str) -> None:
    lomo = make_lomo()
    _set_other(lomo, values)
    line = _other_line(lomo)
    assert expected in line
    assert "essentially undetected" not in line


# ---------------------------------------------------------------------------
# variants block: ranking, clock checks, synchronisation counts
# ---------------------------------------------------------------------------

ALL_TABPFN = ("TabPFN (3,000-row context) on end-to-end pass F1, end-to-end macro F1, candidate "
              "pass F1 and candidate macro F1")


def test_ranking_learned_models_lead_on_both_variants() -> None:
    text = rt.ranking_sentence(results())
    assert text.startswith("Ranking by point estimate (to 3 decimals). ")
    assert f"On the `synced` labels a learned model scores highest on all 4 metrics ({ALL_TABPFN})." \
        in text
    assert ("On the `rawclock` labels the ranking is the same: a learned model scores highest on "
            f"all 4 metrics ({ALL_TABPFN}).") in text
    assert "reverses" not in text


def test_ranking_reverses_only_when_rules_lead_on_every_rawclock_metric() -> None:
    lomo = make_lomo()
    lomo["variants"]["rawclock"]["models"]["rules"] = model_block(0.80)
    text = rt.block_variants_table(results(lomo=lomo))
    assert ("On the `rawclock` labels the ranking reverses: the rule baseline scores above both "
            "learned models on 4 of 4 metrics.") in text
    # rules ahead on two metrics only: partly reverses
    lomo = make_lomo()
    raw_rules = lomo["variants"]["rawclock"]["models"]["rules"]
    raw_rules["end_to_end"]["per_class"]["pass"]["f1"] = 0.99
    raw_rules["candidate"]["per_class"]["pass"]["f1"] = 0.99
    text = rt.ranking_sentence(results(lomo=lomo))
    assert ("On the `rawclock` labels the ranking partly reverses: the rule baseline scores above "
            "both learned models on 2 of 4 metrics (end-to-end pass F1 and candidate pass F1); a "
            "learned model scores highest on 2 of 4 metrics (TabPFN (3,000-row context) on "
            "end-to-end macro F1 and candidate macro F1).") in text
    assert "ranking reverses" not in text


def test_ranking_without_reversal_when_rules_lead_on_both() -> None:
    lomo = make_lomo()
    lomo["variants"]["synced"]["models"]["rules"] = model_block(0.80)
    lomo["variants"]["rawclock"]["models"]["rules"] = model_block(0.80)
    text = rt.ranking_sentence(results(lomo=lomo))
    assert "On the `synced` labels the rule baseline scores above both learned models on 4 of 4" in text
    assert "On the `rawclock` labels the rule baseline scores above both learned models on 4 of 4" in text
    assert "reverses" not in text and "the same" not in text


def test_ranking_ties_never_name_the_rules_as_a_learned_leader() -> None:
    lomo = make_lomo()
    # rule baseline exactly level with the best learned model on candidate macro F1
    lomo["variants"]["synced"]["models"]["rules"]["candidate"]["macro_f1"] = 0.652
    text = rt.ranking_sentence(results(lomo=lomo))
    assert ("On the `synced` labels the rule baseline is level with the best learned model on "
            "candidate macro F1; a learned model scores highest on 3 of 4 metrics (TabPFN "
            "(3,000-row context) on end-to-end pass F1, end-to-end macro F1 and candidate pass "
            "F1).") in text
    assert "Rules on" not in text
    # synced is not led by a learned model everywhere, so no "reverses" / "the same" on rawclock
    assert "On the `rawclock` labels a learned model scores highest on all 4 metrics" in text
    # two learned models level with each other are both named
    lomo = make_lomo()
    lomo["variants"]["synced"]["models"]["xgboost"]["candidate"]["macro_f1"] = 0.652
    text = rt.ranking_sentence(results(lomo=lomo))
    assert "XGBoost and TabPFN (3,000-row context) (level) on candidate macro F1" in text


def test_ranking_not_available_without_rawclock() -> None:
    text = rt.ranking_sentence(results(lomo=make_lomo(rawclock=())))
    assert "On the `rawclock` labels: ranking not yet available." in text


HELD_OUT = (
    "- Held-out check of the per-half offset, passes only so that the three numbers are "
    "comparable (each of the 6,062 passes scored once): with the offset fitted on every other "
    "pass and scored on the rest, both ways round, 66.5% / 89.3% of passes have a candidate "
    "within 0.5 s / 1.0 s; with the offset fitted on all passes (in sample) 68.4% / 89.4%; with "
    "no offset 65.7% / 88.8%."
)


def test_variants_block_clock_lines() -> None:
    text = rt.block_variants_table(results())
    assert "| Candidate recall, raw event clock (detector-independent) |" in text
    assert ("| Candidate recall, per-half offset (`rawclock` labels; offset fitted to candidates) "
            "| 67.8% | 88.8% |") in text
    assert "detector-independent) | 67.8%" not in text
    assert (HELD_OUT + " Fitting the offset to the candidates adds little, so the per-half-offset "
            "recall is nearly, but not strictly, detector-independent.") in text
    assert ("Per-half clock offsets range from -0.40 s to +1.20 s; the two halves of one match "
            "differ by up to 1.60 s.") in text
    assert ("Of the 20 passes and shots that could not be synchronised, 15 are still matched to "
            "a candidate by time") in text


def test_heldout_offset_line_rules() -> None:
    rec = make_recall()
    for r in rec["recall"]["aligned"]:
        if r["label_name"] == "pass" and r["tolerance_s"] == 0.5:
            r["recall"] = 0.75  # in sample 8.5 points above held out
    line = rt.heldout_offset_line(rec)
    assert line is not None
    assert line.endswith("Fitting the offset to the candidates adds up to 8.5 percentage points, "
                         "so the per-half-offset recall is not detector-independent.")
    # in-sample value over a different set of passes: not shown, and no conclusion drawn
    rec = make_recall()
    for r in rec["recall"]["aligned"]:
        if r["label_name"] == "pass":
            r["n_events"] = 6000
    line = rt.heldout_offset_line(rec)
    assert line is not None
    assert "in sample" not in line and "detector-independent" not in line
    assert line.endswith("with no offset 65.7% / 88.8%.")


def test_variants_block_omits_lines_whose_inputs_are_missing() -> None:
    rec = make_recall()
    del rec["clock_crossfit"]
    del rec["variants"]["agreement"]
    for pm in rec["per_match"]:
        del pm["offsets_s"]
    text = rt.block_variants_table(results(recall=rec))
    assert "Held-out check" not in text
    assert "Per-half clock offsets" not in text
    assert "could not be synchronised" not in text
    assert "n/a" not in text


def test_paired_table_full_vs_xgboost_present_and_absent() -> None:
    text = rt.block_paired_table(results(lomo=_with_full_vs_xgboost(0.01, (0.004, 0.016))))
    assert ("| TabPFN (full context) minus XGBoost | end-to-end pass F1 | 0.900 | 0.890 | +0.010 "
            "| [+0.004, +0.016] | full context ahead |") in text
    assert "Difference: first minus second." in text
    assert "*Based on the folds listed" in text
    text = rt.block_paired_table(results())
    assert "| TabPFN (full context) minus XGBoost | all | not yet computed |" in text
    assert ("*Partial: TabPFN (full context) minus XGBoost: not yet computed (no "
            "`paired.tabpfn_full_minus_xgboost` in `results/lomo_metrics.json`).*") in text
    text = rt.block_paired_table(results(lomo=make_lomo(models=("rules", "xgboost", "tabpfn"))))
    assert "| TabPFN (full context) minus XGBoost | all | not yet run |" in text


def test_unsynced_matched_derivation() -> None:
    rec = make_recall()
    assert rt.unsynced_matched(rec) == (20, 15)
    rec["variants"]["agreement"]["n_matched_synced"] = 95  # more than all matched: inconsistent
    assert rt.unsynced_matched(rec) is None


# ---------------------------------------------------------------------------
# per-class block and learning-curve tables
# ---------------------------------------------------------------------------


def test_per_class_block() -> None:
    text = rt.block_per_class_table(results())
    assert "Each cell: precision / recall / F1." in text
    assert ("| Class (support) | Rules | XGBoost | TabPFN (3,000-row context) | "
            "TabPFN (full context) |") in text
    assert "| pass (6,062) | 0.82 / 0.82 / 0.82 | 0.88 / 0.88 / 0.88 |" in text
    assert "| no event (9,047) | 0.89 / 0.89 / 0.89 |" in text
    assert "| other (1,363) |" in text and "| shot (171) |" in text
    assert text.index("**End to end:**") < text.index("**Candidate level:**")
    lomo = make_lomo()
    lomo["variants"]["synced"]["models"]["tabpfn_full"] = model_block(0.66, MATCHES[:3])
    text = rt.block_per_class_table(results(lomo=lomo))
    assert "| pass (6,062) | 0.82 / 0.82 / 0.82 | 0.88 / 0.88 / 0.88 | 0.88 / 0.88 / 0.88 | " \
           "running: 3 of 7 folds |" in text
    assert "incomplete: TabPFN (full context)" in text
    assert "not yet available" in rt.block_per_class_table(rt.Results(dict.fromkeys(rt.RESULT_FILES))).lower()


def test_learning_curve_tables_name_the_capped_model_and_the_cap() -> None:
    lc = rt.block_learning_curve_table(results())
    assert "| TabPFN (3,000-row context) macro F1 |" in lc
    assert "TabPFN (3,000-row context) minus XGBoost (macro)" in lc
    assert "Repeats won by TabPFN (3,000-row context)" in lc
    assert "| TabPFN macro F1" not in lc and "| TabPFN pass F1" not in lc
    rows_part, matches_part = lc.split("**By training matches**")
    assert "*Beyond 3,000 training rows TabPFN is fitted on a class-stratified" in rows_part
    assert ("*From 2 matches on (more than 3,000 training rows) TabPFN is fitted on a "
            "class-stratified 3,000-row subsample") in matches_part


# repeats that coincide (same held-out match and training set) in the learning curves
CORE = ("rules", "xgboost", "tabpfn")
DUP_DELTAS = [0.01, -0.01, -0.02, 0.02, -0.01, -0.01, 0.03]  # TabPFN minus XGBoost, repeats 0-6


def curve_with_duplicates(deltas: list[float] | None = None,
                          paired_json: dict[tuple[str, int | None], int] | None = None
                          ) -> dict[str, Any]:
    """10 repeats; at all rows and at 6 matches repeats 7, 8, 9 repeat 0, 1, 2 exactly.

    Elsewhere repeats 7-9 hold out the same match as 0-2 (``curve_rows``) but score
    differently, as with different training draws. ``paired_json`` adds the file's own
    ``paired_tabpfn_minus_xgboost`` entries ((curve, size) -> n_tabpfn_wins).
    """
    deltas = DUP_DELTAS if deltas is None else deltas
    reps = dict.fromkeys(CORE, 10)
    curve = make_curve(reps, reps, repeats_planned=10)
    vb = curve["variants"]["synced"]
    idx = {(r["model"], r["curve"], r["size"], r["repeat"]): r for r in vb["rows"]}
    for cname, size in (("rows", None), ("matches", 6)):
        for rep, d in enumerate(deltas):
            x = idx[("xgboost", cname, size, rep)]["macro_f1"]
            idx[("tabpfn", cname, size, rep)]["macro_f1"] = round(x + d, 4)
        for later, earlier in ((7, 0), (8, 1), (9, 2)):
            for m in CORE:
                rec = dict(idx[(m, cname, size, earlier)], repeat=later, fit_seconds=2.5)
                idx[(m, cname, size, later)].clear()
                idx[(m, cname, size, later)].update(rec)
    for (cname, size), wins in (paired_json or {}).items():
        vb["paired_tabpfn_minus_xgboost"].append({
            "curve": cname, "size": size, "n_repeats": 10, "diff_mean": -0.001,
            "diff_std": 0.02, "n_tabpfn_wins": wins, "n_ties": 0})
    return curve


def test_duplicate_repeats_detected_only_where_records_are_identical() -> None:
    res = results(curve=curve_with_duplicates())
    rows = rt.curve_stats(res, "rows")
    matches = rt.curve_stats(res, "matches")
    assert rows is not None and matches is not None
    assert rows.duplicates == {None: [(7, 0), (8, 1), (9, 2)]}
    assert matches.duplicates == {6: [(7, 0), (8, 1), (9, 2)]}  # not at 1-5 matches
    # wins counted from the rows: repeats 0, 3, 6 and 7 (= 0) -> 4 of 10, 3 of 7 distinct
    assert rows.paired[None][1:3] == (4, 10)
    assert rows.paired_distinct == {None: (3, 7)}
    assert rt.split_counts(rows, None) == (3, 7) and rt.split_counts(rows, 100) == (10, 10)
    # identical scores but another held-out match, or one score differing: not a duplicate
    rec = {"test_match": "A", "n_train_rows": 10, "macro_f1": 0.5, "fit_seconds": 1.0}
    recs = {"m": {0: rec, 1: dict(rec, test_match="B"), 2: dict(rec, macro_f1=0.6),
                  3: dict(rec, fit_seconds=9.0)}}
    assert rt.duplicate_repeats(recs, [0, 1, 2, 3]) == [(3, 0)]
    # one model differing is enough to keep the repeat
    recs2 = {"a": {0: rec, 1: dict(rec)}, "b": {0: rec, 1: dict(rec, macro_f1=0.7)}}
    assert rt.duplicate_repeats(recs2, [0, 1]) == []


def test_duplicate_repeats_table_footnote_and_cells() -> None:
    lc = rt.block_learning_curve_table(results(curve=curve_with_duplicates()))
    rows_part, matches_part = lc.split("**By training matches**")
    assert "| 3 of 7 distinct |" in rows_part and "| 10 of 10 |" in rows_part
    assert ("*Repeated splits. At all rows, repeats 7, 8 and 9 coincide with repeats 0, 1 and 2 "
            "respectively (identical held-out match, training size and stored scores for every "
            "model), so this size has 7 distinct splits; TabPFN (3,000-row context) wins 3 of "
            "the 7 distinct splits. The means ± std in that row are over all 10 repeats and so "
            "include the 3 repeated splits.*") in rows_part
    assert "At 6 matches, repeats 7, 8 and 9 coincide with repeats 0, 1 and 2" in matches_part
    assert "At 5 matches" not in matches_part
    assert matches_part.count("distinct |") == 1


def test_duplicate_repeats_headline_counts_distinct_splits() -> None:
    line = _eff_line(rt.block_headline(results(curve=curve_with_duplicates())))
    assert ("With up to 1,000 rows or 3 matches, TabPFN (3,000-row context) has the higher mean "
            "macro F1 (30 of 30 and 30 of 30 repeats won); from 3,000 rows or 4 matches on, "
            "XGBoost does (TabPFN wins 3 of 17 and 3 of 27).") in line
    assert ("At all rows and 6 matches some repeats coincide, and repeats won count each "
            "distinct split once (see the learning-curve table).") in line


def test_no_duplicate_footnote_without_duplicates() -> None:
    res = results(curve=make_curve(dict.fromkeys(CORE, 10), dict.fromkeys(CORE, 10),
                                   repeats_planned=10))
    assert all(not s.duplicates for c in rt.CURVES if (s := rt.curve_stats(res, c)))
    assert "Repeated splits" not in rt.block_learning_curve_table(res)
    assert "distinct" not in rt.block_learning_curve_table(res)
    assert "coincide" not in rt.block_headline(res)


def test_duplicate_wins_from_the_json_and_undecidable_ties() -> None:
    # the file's own count is used and the dropped repeats' wins subtracted
    curve = curve_with_duplicates(paired_json={("rows", None): 4})
    st = rt.curve_stats(results(curve=curve), "rows")
    assert st is not None and st.paired_distinct == {None: (3, 7)}
    # repeat 0 (and so 7) tie at 4 decimals: the file's count (here 4) is not decidable
    tied = [0.0, *DUP_DELTAS[1:]]
    curve = curve_with_duplicates(tied, paired_json={("rows", None): 4})
    res = results(curve=curve)
    st = rt.curve_stats(res, "rows")
    assert st is not None and st.paired_distinct == {None: (None, 7)}
    assert rt.split_counts(st, None) == (4, 10)
    lc = rt.block_learning_curve_table(res)
    assert "| 4 of 10, incl. repeated splits |" in lc
    assert "is not decided by the stored scores" in lc and "wins 3 of the 7" not in lc
    assert ("At 6 matches some repeats coincide, and repeats won count each distinct split "
            "once; at all rows repeats coincide, and repeats won count every repeat (see the "
            "learning-curve table).") in _eff_line(rt.block_headline(res))
    # without the file's count a tie is no win, the same rule as the count itself
    st = rt.curve_stats(results(curve=curve_with_duplicates(tied)), "rows")
    assert st is not None and st.paired[None][1] == 2 and st.paired_distinct == {None: (2, 7)}


def test_setup_total_so_far_only_while_items_are_missing() -> None:
    cfg = make_config()
    assert cfg["missing"]
    assert "*Total so far: " in rt.block_setup_table(results(config=cfg))
    cfg["missing"] = []
    text = rt.block_setup_table(results(config=cfg))
    assert "*Total: " in text and "so far" not in text
    del cfg["missing"]  # falls back to lomo_metrics.json's list, as the headline does
    assert "*Total: " in rt.block_setup_table(results(config=cfg))
    lomo = make_lomo()
    lomo["missing"] = ["lomo/synced/tabpfn_full: no fold cached"]
    assert "*Total so far: " in rt.block_setup_table(results(config=cfg, lomo=lomo))
    assert "Still missing: 1 item(s)" in rt.block_headline(results(config=cfg, lomo=lomo))


# ---------------------------------------------------------------------------
# README regions and CLI
# ---------------------------------------------------------------------------


def test_text_outside_markers_is_preserved_byte_for_byte(tmp_path: Path) -> None:
    text = skeleton() + "\nTail without newline ± \t"
    rep = rt.update_text(text, rt.render_blocks(results()))
    assert rt.outside_regions(rep.text) == rt.outside_regions(text)
    assert rep.text.startswith("# Title\n\nIntro text, kept as is.  \n\n")
    assert rep.text.endswith("\nTail without newline ± \t")
    assert sorted(rep.changed) == sorted(rt.BLOCKS)
    assert rep.missing_markers == [] and rep.unknown_markers == []
    # A second pass changes nothing.
    again = rt.update_text(rep.text, rt.render_blocks(results()))
    assert again.text == rep.text and again.changed == []


def test_check_detects_stale_region_and_passes_after_regeneration(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    res_dir = write_results(tmp_path / "results", full_files())
    readme = tmp_path / "README.md"
    readme.write_text(skeleton())
    assert rt.main(["--readme", str(readme), "--results-dir", str(res_dir), "--check"]) == 1
    out = capsys.readouterr().out
    assert "out of date" in out and "lomo_table" in out
    assert readme.read_text() == skeleton()  # --check writes nothing
    assert rt.main(["--readme", str(readme), "--results-dir", str(res_dir)]) == 0
    assert rt.main(["--readme", str(readme), "--results-dir", str(res_dir), "--check"]) == 0
    # A changed result file makes the README stale again.
    files = full_files()
    files["lomo"]["variants"]["synced"]["models"]["rules"]["candidate"]["macro_f1"] = 0.123
    write_results(res_dir, files)
    assert rt.main(["--readme", str(readme), "--results-dir", str(res_dir), "--check"]) == 1


def test_missing_marker_is_reported(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    res_dir = write_results(tmp_path / "results", full_files())
    readme = tmp_path / "README.md"
    readme.write_text(skeleton([n for n in rt.BLOCKS if n != "setup_table"]))
    assert rt.main(["--readme", str(readme), "--results-dir", str(res_dir)]) == 1
    assert "no marker for block(s): setup_table" in capsys.readouterr().out
    # the other regions were still written
    assert "<!-- BEGIN GENERATED: lomo_table -->\n\nLeave-one-match-out" in readme.read_text()


def test_unknown_and_malformed_markers(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    res_dir = write_results(tmp_path / "results", full_files())
    readme = tmp_path / "README.md"
    readme.write_text(skeleton() + skeleton(["bogus"], prose=""))
    assert rt.main(["--readme", str(readme), "--results-dir", str(res_dir)]) == 1
    assert "unknown block(s): bogus" in capsys.readouterr().out
    readme.write_text("<!-- BEGIN GENERATED: headline -->\nno end\n")
    assert rt.main(["--readme", str(readme), "--results-dir", str(res_dir)]) == 2
    readme.write_text(skeleton(["headline", "headline"]))
    assert rt.main(["--readme", str(readme), "--results-dir", str(res_dir)]) == 2
    assert rt.main(["--readme", str(tmp_path / "nope.md"), "--results-dir", str(res_dir)]) == 2


# ---------------------------------------------------------------------------
# the real README: no result numbers outside the generated regions
# ---------------------------------------------------------------------------

# Fixed facts that are not results (PLAN.md, the data, versions, citation). Each is a phrase
# with its context, so that the same number used as a result ("recall 95%") is still caught.
ALLOWED = [
    "0.5 s", "1.0 s", "0.3 s", "105 x 68", "Python 3.13", "3.19.1", "tabpfn-v3.5-20260909",
    "tabpfn-3-5-license-v1.0", "TABPFN-3.5", "v3.5", "Attribution 4.0", "CC-BY 4.0",
    "Apache 2.0", "2. Bundesliga", "12, 195 (2025)",
    # the plan's recall target and the interval level
    "95% of passes and shots", "95% candidate-recall target", "95% interval",
    # the TabPFN context cap
    "3,000-row context", "3,000-row subsample", "capped at 3,000 rows",
]
NUMBER_RE = re.compile(
    r"\d+(?:\.\d+)?\s?%"  # percentages such as 95.1%
    r"|\d{1,3}(?:,\d{3})+"  # thousands such as 9,316
    r"|\d+\.\d+"  # decimals such as 0.88
    r"|(?<![\w-])\d{3,}(?![\w-])"  # counts of 100 or more
)
# Small integers followed by a result noun ("12 shots", "3 repeats won"), with the design
# integers of the study allowed explicitly.
SMALL_COUNT_RE = re.compile(
    r"(?<![\w.,±-])(\d{1,2})\s+(?:(?:labelled|training|held-out|event|planned)\s+)?"
    r"(shots?|pass(?:es)?|events?|repeats?(?:\s+won)?|match(?:es)?|halves|features|classes"
    r"|fps|folds|rows|candidates|metrics)\b"
)
DESIGN_COUNTS = {
    ("7", "matches"), ("14", "halves"), ("33", "features"), ("10", "repeats"),
    ("6", "matches"), ("4", "classes"), ("3", "classes"), ("25", "fps"),
}


def result_like_tokens(text: str) -> list[str]:
    prose = rt.outside_regions(text)
    prose = re.sub(r"\]\([^)]*\)", "]()", prose)  # link targets
    prose = re.sub(r"https?://\S+", "", prose)  # bare URLs
    for allowed in ALLOWED:
        prose = prose.replace(allowed, "")
    found = {m.group(0) for m in NUMBER_RE.finditer(prose)}
    for m in SMALL_COUNT_RE.finditer(prose):
        if (m.group(1), m.group(2)) not in DESIGN_COUNTS:
            found.add(re.sub(r"\s+", " ", m.group(0)))
    return sorted(found)


def test_result_number_scan_catches_numbers() -> None:
    text = ("F1 0.88 and 95.1% of 9,316 events, 171 shots, recall 95%, 12 shots, 3 repeats won "
            "and 3,000 rows; 0.5 s, the 95% interval, a 3,000-row context and the plan's 95% of "
            "passes and shots are fine.")
    assert result_like_tokens(text) == [
        "0.88", "12 shots", "171", "3 repeats won", "3,000", "9,316", "95%", "95.1%",
    ]


def test_result_number_scan_allows_design_integers_only() -> None:
    design = ("7 matches, 14 halves, 33 features, 10 repeats planned, 6 training matches, "
              "4 classes, 3 event classes and 25 fps.")
    assert result_like_tokens(design) == []
    assert result_like_tokens("TabPFN won 2 repeats; 8 matches; 5 labelled shots.") == [
        "2 repeats", "5 labelled shots", "8 matches",
    ]


def test_real_readme_has_no_result_numbers_outside_generated_regions() -> None:
    readme = REPO / "README.md"
    if not readme.exists():
        pytest.skip("README.md not written yet")
    text = readme.read_text(encoding="utf-8")
    names = [r.name for r in rt.find_regions(text)]
    assert sorted(names) == sorted(rt.BLOCKS)
    assert result_like_tokens(text) == []


# ---------------------------------------------------------------------------
# summary block and the absence of run timestamps
# ---------------------------------------------------------------------------


def test_no_block_shows_a_run_timestamp() -> None:
    cfg = make_config()
    blocks = rt.render_blocks(results(config=cfg))
    for name, text in blocks.items():
        assert cfg["generated_at"] not in text, name
        assert cfg["stage_wall_seconds"]["lomo"]["last_finished"] not in text, name
        assert "generated 20" not in text and "Last finished" not in text, name
    assert blocks["headline"].startswith("*Brackets: bootstrap 95% intervals")
    assert rt.block_headline(results(config=None)).startswith(
        "*Result files: no `run_config.json` yet. Brackets:")


def test_summary_has_setup_table_and_takeaways() -> None:
    text = rt.block_summary(results())
    assert text.startswith("**Setup**\n\n- **Task:**")
    assert "33 features" in text and "3,000-row context" in text and "within 0.5 s" in text
    assert "| Model | Pass | Shot | Other |" in text
    for name in rt.LOMO_MODELS:
        assert f"| {rt.model_label(name)} | " in text
    assert "- **Caveat:**" in text
    assert "[" not in text.split("**Main results**")[1].split("\n- ")[0]  # table: no intervals


def test_summary_without_lomo_results_says_not_yet_run() -> None:
    assert rt.block_summary(results(lomo=None)) == "*Leave-one-match-out results: not yet run.*"


def test_summary_partial_model_shows_its_state_in_the_table() -> None:
    text = rt.block_summary(results(lomo=make_lomo(models=("rules", "xgboost", "tabpfn"))))
    assert "| TabPFN (full context) | not yet run | not yet run | not yet run |" in text


def test_summary_paired_takeaway_follows_the_interval_rule() -> None:
    lomo = make_lomo()
    paired = lomo["variants"]["synced"]["paired"]["tabpfn_minus_xgboost"]
    for key, _ in rt.PAIRED_METRICS:
        paired[key].update(difference=0.001, ci95=[-0.01, 0.01])
    assert "**TabPFN and XGBoost are level with all training data:**" in rt.block_summary(
        results(lomo=lomo))
    paired["end_to_end_pass_f1"].update(difference=0.02, ci95=[0.01, 0.03])
    text = rt.block_summary(results(lomo=lomo))
    assert "level with all training data" not in text
    assert "differ on some metrics" in text and "(#paired-differences)" in text
