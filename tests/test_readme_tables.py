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


def _recall_rows(values: dict[tuple[str, float], float]) -> list[dict[str, Any]]:
    return [{"tolerance_s": t, "label_name": lab, "n_events": 100, "n_matched": 90,
             "match_id": "ALL", "recall": v} for (lab, t), v in values.items()]


def make_recall() -> dict[str, Any]:
    return {
        "variant_tolerance_s": {"synced": 0.5, "rawclock": 1.0},
        "variants": {
            "synced": {"tolerance_s": 0.5, "rows": [
                {"measure": "matching_rate", "tolerance_s": 0.5, "label_name": "other",
                 "n_events": 3083, "n_matched": 1363, "match_id": "ALL", "recall": 0.442},
            ]},
            "sync": {"counts": {"pass": {"n": 6062, "n_synced": 5555},
                                "shot": {"n": 171, "n_synced": 127}},
                     "share_synced": {"pass": 0.916364, "shot": 0.74269}},
        },
        "recall": {
            "raw": _recall_rows({("pass+shot", 0.5): 0.652, ("pass+shot", 1.0): 0.882}),
            "aligned": _recall_rows({("pass+shot", 0.5): 0.678, ("pass+shot", 1.0): 0.888}),
            "synced": _recall_rows({("pass+shot", 0.5): 0.951, ("pass+shot", 1.0): 0.97,
                                    ("shot", 0.5): 0.813, ("shot", 1.0): 0.85}),
        },
        "matching": {
            "aligned": _recall_rows({("pass+shot", 0.5): 0.664, ("pass+shot", 1.0): 0.863}),
            "synced": _recall_rows({("pass+shot", 0.5): 0.939, ("pass+shot", 1.0): 0.957}),
        },
        "sweep": [{"setting": "chosen (default)", "kick_recall_0.12": 0.962,
                   "kick_recall_0.25": 0.9875}],
        "per_match": [{"match_id": m, "n_candidates": 2323,
                       "events_per_class": {"pass": 866, "other": 440, "shot": 24}}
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
    assert "TabPFN macro F1" not in lc and "TabPFN: no complete repeat yet" in lc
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


def test_headline_interval_containing_zero_says_indistinguishable() -> None:
    text = rt.block_headline(results(lomo=make_lomo(diff=0.002, ci=(-0.003, 0.006))))
    assert "statistically indistinguishable" in text
    assert "+0.002 [-0.003, +0.006]" in text
    assert "ahead by" not in text.split("Without the context cap")[0]
    assert "full context ahead by 0.010 [+0.001, +0.020]" in text
    # uncapped TabPFN is clearly ahead of capped TabPFN in this fixture: it alone is named
    assert "the highest-scoring model, TabPFN (full context), finds" in text


def test_headline_pass_sentence_names_tied_models() -> None:
    text = rt.block_headline(results(lomo=make_lomo(models=("rules", "xgboost", "tabpfn"))))
    assert "the two highest-scoring models, TabPFN (3,000-row context) and XGBoost, find" in text
    assert "the paired interval of their difference contains 0" in text
    lomo = make_lomo()
    lomo["variants"]["synced"]["paired"]["tabpfn_full_minus_tabpfn"] = paired_block(
        0.004, (-0.002, 0.01), a="tabpfn_full", b="tabpfn"
    )
    text = rt.block_headline(results(lomo=lomo))
    assert "the two highest-scoring models, TabPFN (full context) and TabPFN (3,000-row" in text


@pytest.mark.parametrize(
    ("diff", "ci", "winner"),
    [(0.02, (0.005, 0.035), "TabPFN ahead by 0.020"),
     (-0.02, (-0.035, -0.005), "XGBoost ahead by 0.020")],
)
def test_headline_interval_excluding_zero_names_the_model_ahead(
    diff: float, ci: tuple[float, float], winner: str
) -> None:
    text = rt.block_headline(results(lomo=make_lomo(diff=diff, ci=ci)))
    assert winner in text
    assert "statistically indistinguishable" not in text.split("Full training size")[1].split(
        "Without the context cap")[0]
    assert "the highest-scoring model," in text


def test_headline_tabpfn_above_and_below_on_learning_curve() -> None:
    # TabPFN starts higher and XGBoost catches up (see curve_rows): above at small sizes.
    st = rt.curve_stats(results(), "rows")
    assert st is not None
    cmp = rt.compare_sizes(st)
    assert cmp["above"] == [100, 300, 1000] and cmp["below"] == [3000, None]
    head = rt.block_headline(results())
    assert ("Mean macro F1 of TabPFN vs XGBoost: above at 100 rows (3/3), 300 rows (3/3) and "
            "1,000 rows (3/3); below at 3,000 rows (0/3) and all rows (0/3)") in head
    # Shift TabPFN down: below everywhere, and the sentence says so.
    low = results(curve=make_curve(tabpfn_shift=-0.2))
    st = rt.curve_stats(low, "rows")
    assert st is not None and rt.compare_sizes(st)["above"] == []
    head = rt.block_headline(low)
    assert "Mean macro F1 of TabPFN vs XGBoost: below at 100 rows (0/3)" in head
    assert "above at" not in head.split("Mean macro F1")[1].split("Mean pass F1")[0]


def test_reach_size_rule() -> None:
    st = rt.curve_stats(results(), "rows")
    assert st is not None
    # tabpfn means rise by 0.03 per size from 0.551: best 0.671, 95% = 0.637 -> reached at 3,000
    assert rt.reach_size(st, "tabpfn") == 3000
    # xgboost rises by 0.05 per size from 0.501: best 0.701, 95% = 0.666 -> only at "all"
    assert rt.reach_size(st, "xgboost") is None


def test_headline_other_class_rule_baseline_note() -> None:
    lomo = make_lomo()
    for name, f1 in (("rules", 0.24), ("xgboost", 0.09), ("tabpfn", 0.05), ("tabpfn_full", 0.06)):
        lomo["variants"]["synced"]["models"][name]["end_to_end"]["per_class"]["other"]["f1"] = f1
    text = rt.block_headline(results(lomo=lomo))
    assert "are weak:** the best end-to-end F1 is 0.24, from the rule baseline" in text
    assert "the rule baseline beats both learned models" in text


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

# Fixed facts that are not results (PLAN.md, the data, versions, citation).
ALLOWED = [
    "0.5 s", "1.0 s", "0.3 s", "3,000", "105 x 68", "Python 3.13", "3.19.1", "tabpfn-v3.5-20260909",
    "tabpfn-3-5-license-v1.0", "TABPFN-3.5", "v3.5", "Attribution 4.0", "CC-BY 4.0",
    "Apache 2.0", "2. Bundesliga", "95%", "12, 195 (2025)",
]
NUMBER_RE = re.compile(
    r"\d+(?:\.\d+)?\s?%"  # percentages such as 95.1%
    r"|\d{1,3}(?:,\d{3})+"  # thousands such as 9,316
    r"|\d+\.\d+"  # decimals such as 0.88
    r"|(?<![\w-])\d{3,}(?![\w-])"  # counts of 100 or more
)


def result_like_tokens(text: str) -> list[str]:
    prose = rt.outside_regions(text)
    prose = re.sub(r"\]\([^)]*\)", "]()", prose)  # link targets
    prose = re.sub(r"https?://\S+", "", prose)  # bare URLs
    for allowed in ALLOWED:
        prose = prose.replace(allowed, "")
    return sorted({m.group(0) for m in NUMBER_RE.finditer(prose)})


def test_result_number_scan_catches_numbers() -> None:
    text = "F1 0.88 and 95.1% of 9,316 events, 171 shots; 0.5 s and 3,000 rows are fine."
    assert result_like_tokens(text) == ["0.88", "171", "9,316", "95.1%"]


def test_real_readme_has_no_result_numbers_outside_generated_regions() -> None:
    readme = REPO / "README.md"
    if not readme.exists():
        pytest.skip("README.md not written yet")
    text = readme.read_text(encoding="utf-8")
    names = [r.name for r in rt.find_regions(text)]
    assert sorted(names) == sorted(rt.BLOCKS)
    assert result_like_tokens(text) == []
