"""P5 runner tests: every stage on a small synthetic dataset with fast fake models."""
from __future__ import annotations

import json
import logging
import os
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import pytest

from tracking_events import evaluate
from tracking_events import run_experiments as rx
from tracking_events.features import FEATURE_NAMES
from tracking_events.schema import CLASS_NAMES, EVENT_CLASSES, KEY_COLUMNS

MATCHES = ("J03WPY", "J03WMX", "J03WN1", "J03WOH")
N_PER_MATCH = 48
K = len(CLASS_NAMES)


# ---------------------------------------------------------------------------
# synthetic data
# ---------------------------------------------------------------------------


def make_dataset(seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Candidate table with keys, labels, cand_* diagnostics and FEATURE_NAMES; events."""
    rng = np.random.default_rng(seed)
    rows, events = [], []
    pattern = np.array([0, 0, 1, 1, 0, 2, 3, 1, 0, 3, 0, 1])
    for m in MATCHES:
        n = N_PER_MATCH
        period = np.where(np.arange(n) < n // 2, 1, 2)
        t = np.where(period == 1, np.arange(n), np.arange(n) - n // 2) * 3.0 + 1.0
        label = pattern[np.arange(n) % pattern.size]
        feats = rng.normal(size=(n, len(FEATURE_NAMES)))
        df = pd.DataFrame(feats, columns=list(FEATURE_NAMES))
        df["ball_speed_after"] = 10.0 * label + rng.normal(scale=4.0, size=n)
        df.insert(0, "match_id", m)
        df.insert(1, "period_id", period)
        df.insert(2, "frame_idx", np.arange(n) * 75)
        df.insert(3, "t", t)
        df.insert(4, "cand_accel", rng.normal(size=n) * 1e6)  # must never reach a model
        df.insert(5, "cand_rule", 1)
        df["label"] = label
        df["label_name"] = np.asarray(CLASS_NAMES, dtype=object)[label]
        df["event_id"] = [f"{m}-{i}" if lab else None for i, lab in enumerate(label)]
        df["event_dt"] = np.where(label > 0, 0.1, np.nan)
        rows.append(df)
        for i in np.flatnonzero(label > 0):
            events.append((m, f"{m}-{i}", int(period[i]), float(t[i] + 0.1), CLASS_NAMES[label[i]]))
        # two labelled events without any candidate: always misses
        events.append((m, f"{m}-miss1", 1, 200.5, "pass"))
        events.append((m, f"{m}-miss2", 2, 201.5, "other"))
    table = pd.concat(rows, ignore_index=True)
    ev = pd.DataFrame(events, columns=["match_id", "event_id", "period_id", "t", "label_name"])
    return table, ev


def write_data(data_dir: Path, rawclock: bool = False) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    table, ev = make_dataset()
    table.to_parquet(data_dir / "dataset.parquet", index=False)
    ev.to_parquet(data_dir / "events_labelled.parquet", index=False)
    if rawclock:
        raw = table.copy()
        flip = np.arange(len(raw)) % 5 == 0
        raw.loc[flip, "label"] = 0
        raw.loc[flip, "label_name"] = "no_event"
        raw.to_parquet(data_dir / "dataset_rawclock.parquet", index=False)
        ev.to_parquet(data_dir / "events_labelled_rawclock.parquet", index=False)


# ---------------------------------------------------------------------------
# fake models
# ---------------------------------------------------------------------------


class FitLog:
    fits: ClassVar[list[dict[str, Any]]] = []


class FakeModel:
    """Deterministic, cheap; predictions depend on the model name so models disagree."""

    def __init__(self, name: str, seed: int, cap: int | None) -> None:
        self.name = name
        cap_s = "none" if name == "tabpfn_full" or cap is None else str(cap)
        self.cache_name = f"fake-{name}-cap{cap_s}-s{seed}"
        self.info: dict[str, Any] = {}
        self.offset = {"rules": 0.0, "xgboost": 1.0, "tabpfn": -1.0, "tabpfn_full": 0.5}[name]

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> FakeModel:
        FitLog.fits.append({"model": self.name, "columns": list(X.columns), "n": len(X)})
        self.info = {"n_train": len(X), "prior": np.bincount(y, minlength=K).tolist()}
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        FitLog.fits[-1]["test_columns"] = list(X.columns)
        score = (X["ball_speed_after"].to_numpy() + self.offset * X["ball_z"].to_numpy()) / 10.0
        pred = np.clip(np.round(score), 0, K - 1).astype(int)
        out = np.full((len(X), K), 0.1 / (K - 1))
        out[np.arange(len(X)), pred] = 0.9
        return out


@pytest.fixture
def fake_models(monkeypatch):
    FitLog.fits = []

    def make(name: str, seed: int = 0, *, tabpfn_max_context: int | None = 3000) -> FakeModel:
        if name not in ("rules", "xgboost", "tabpfn", "tabpfn_full"):
            raise ValueError(name)
        return FakeModel(name, seed, tabpfn_max_context)

    monkeypatch.setattr(rx.mdl, "make_model", make)
    return FitLog


def make_cfg(tmp_path: Path, **kw: Any) -> rx.Config:
    base = rx.Config(
        data_dir=tmp_path / "data",
        results_dir=tmp_path / "results",
        cache_dir=tmp_path / "cache",
        log_path=tmp_path / "logs" / "experiments.log",
        repeats=2,
        row_sizes=(30, 80, None),
        match_sizes=(1, 2, 3),
        n_boot=200,
    )
    return replace(base, **kw)


def read(cfg: rx.Config, name: str) -> dict[str, Any]:
    return json.loads((cfg.results_dir / name).read_text())


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------


def test_all_stages_write_documented_results(tmp_path, fake_models) -> None:
    write_data(tmp_path / "data", rawclock=True)
    cfg = make_cfg(tmp_path)
    rx.setup_logging(cfg.log_path)
    rx.run(cfg, "all")

    lomo = read(cfg, "lomo_metrics.json")
    assert set(lomo) >= {"description", "class_names", "bootstrap", "variants", "missing"}
    assert lomo["missing"] == []
    assert set(lomo["variants"]) == {"synced", "rawclock"}
    syn = lomo["variants"]["synced"]
    assert set(syn["models"]) == {"rules", "xgboost", "tabpfn", "tabpfn_full"}
    assert set(lomo["variants"]["rawclock"]["models"]) == {"rules", "xgboost", "tabpfn"}
    ds = syn["dataset"]
    assert ds["n_rows"] == len(MATCHES) * N_PER_MATCH and ds["n_matches"] == len(MATCHES)
    assert set(ds["class_counts"]) == set(CLASS_NAMES)
    assert set(ds["events_per_class"]) == set(EVENT_CLASSES)
    block = syn["models"]["tabpfn"]
    assert block["complete"] and block["n_folds_done"] == len(MATCHES)
    assert set(block) >= {"cache_name", "candidate", "end_to_end", "per_fold", "fit_seconds_total"}
    cand = block["candidate"]
    assert set(cand) >= {"macro_f1", "macro_f1_ci95", "per_class", "confusion", "accuracy"}
    for c in CLASS_NAMES:
        assert set(cand["per_class"][c]) >= {"precision", "recall", "f1", "support", "f1_ci95"}
    e2e = block["end_to_end"]
    assert e2e["tolerance_s"] == 0.5
    assert lomo["variants"]["rawclock"]["models"]["tabpfn"]["end_to_end"]["tolerance_s"] == 1.0
    assert set(e2e["per_class"]) == set(EVENT_CLASSES)
    assert set(block["per_fold"]) == set(MATCHES)
    assert set(syn["paired"]) == {"tabpfn_minus_xgboost", "tabpfn_full_minus_tabpfn",
                                  "tabpfn_full_minus_xgboost"}
    assert set(lomo["variants"]["rawclock"]["paired"]) == {"tabpfn_minus_xgboost"}
    for key in syn["paired"]:
        pair = syn["paired"][key]
        for metric in ("candidate_macro_f1", "candidate_pass_f1", "end_to_end_macro_f1",
                       "end_to_end_pass_f1"):
            assert set(pair[metric]) >= {"difference", "ci95", "n_halves"}
            assert pair[metric]["n_halves"] == 2 * len(MATCHES)
    p = syn["paired"]["tabpfn_minus_xgboost"]["candidate_macro_f1"]
    assert p["difference"] == pytest.approx(p["tabpfn"] - p["xgboost"], abs=2e-4)
    assert p["tabpfn"] == syn["models"]["tabpfn"]["candidate"]["macro_f1"]

    curve = read(cfg, "learning_curve.json")
    v = curve["variants"]["synced"]
    assert set(v) >= {"models", "rows", "summary", "paired_tabpfn_minus_xgboost"}
    n_points = 3 * cfg.repeats * (len(cfg.row_sizes) + len(cfg.match_sizes))
    assert len(v["rows"]) == n_points
    assert {r["model"] for r in v["rows"]} == {"rules", "xgboost", "tabpfn"}
    assert len(v["paired_tabpfn_minus_xgboost"]) == len(cfg.row_sizes) + len(cfg.match_sizes)
    for s in v["summary"]:
        assert s["n"] == cfg.repeats
    # every model has the same repeats: the common-repeat summary equals the summary
    assert [{k: x for k, x in s.items() if k != "repeats"} for s in v["summary_common_repeats"]] \
        == v["summary"]
    assert all(s["repeats"] == list(range(cfg.repeats)) for s in v["summary_common_repeats"])
    assert curve["repeats_cached_beyond_planned"] == 0

    err = read(cfg, "error_analysis.json")
    assert err["available"]
    assert set(err) >= {"agreement_rate", "table_2x2", "table_2x2_by_true_class",
                        "top_disagreement_triples", "feature_shift", "examples"}
    assert sum(err["table_2x2"].values()) == err["n_rows"] == len(MATCHES) * N_PER_MATCH
    assert set(err["examples"]) == {"both_right", "only_xgboost_right", "only_tabpfn_right",
                                    "both_wrong"}
    for g in ("only_xgboost_right", "only_tabpfn_right"):
        assert len(err["feature_shift"][g]) <= rx.TOP_FEATURES

    run_cfg = read(cfg, "run_config.json")
    assert set(run_cfg) >= {"versions", "tabpfn", "xgboost", "rules", "chosen_per_fold", "seeds",
                            "tolerances_s", "stage_wall_seconds", "generated_at"}
    assert set(run_cfg["stage_wall_seconds"]) == {"lomo", "curve_rows", "curve_matches",
                                                  "rawclock", "tabpfn_full"}
    assert set(run_cfg["chosen_per_fold"]["synced"]["xgboost"]) == set(MATCHES)
    token = os.environ.get("TABPFN_TOKEN", "")
    leaked = bool(token) and any(
        token in (cfg.results_dir / f).read_text() for f in os.listdir(cfg.results_dir)
    )
    assert leaked is False, "a secret reached the result files"

    # the runner never hands a model anything but FEATURE_NAMES
    assert fake_models.fits
    for fit in fake_models.fits:
        assert fit["columns"] == list(FEATURE_NAMES)
        assert fit["test_columns"] == list(FEATURE_NAMES)


def test_lomo_metrics_match_recomputation_from_cache(tmp_path, fake_models) -> None:
    write_data(tmp_path / "data")
    cfg = make_cfg(tmp_path)
    rx.run_stage(cfg, "lomo")
    lomo = read(cfg, "lomo_metrics.json")
    _, ev = make_dataset()
    for name in ("rules", "xgboost", "tabpfn"):
        files = sorted((cfg.cache_dir / "lomo_synced").glob(f"fake-{name}-*__*.parquet"))
        assert len(files) == len(MATCHES)
        preds = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        block = lomo["variants"]["synced"]["models"][name]
        cand = evaluate.classification_metrics(preds["label"].to_numpy(), preds["pred"].to_numpy())
        assert block["candidate"]["macro_f1"] == round(cand["macro_f1"], 4)
        assert block["candidate"]["confusion"] == cand["confusion"]
        for c in CLASS_NAMES:
            for k in ("precision", "recall", "f1", "support"):
                assert block["candidate"]["per_class"][c][k] == round(cand["per_class"][c][k], 4)
        lo, hi = block["candidate"]["macro_f1_ci95"]
        assert lo <= block["candidate"]["macro_f1"] <= hi
        e2e = evaluate.end_to_end_metrics(
            ev[["match_id", "period_id", "t", "label_name"]], preds, tolerance_s=0.5
        )
        assert block["end_to_end"]["macro_f1"] == round(e2e["macro_f1"], 4)
        assert block["end_to_end"]["n_events"] == len(ev)
        for c in EVENT_CLASSES:
            for k in ("precision", "recall", "f1", "support", "tp", "fp", "fn"):
                assert block["end_to_end"]["per_class"][c][k] == round(e2e["per_class"][c][k], 4)
        for m in MATCHES:
            fold = preds.loc[preds["match_id"] == m]
            f1 = evaluate.classification_metrics(fold["label"], fold["pred"])["macro_f1"]
            assert block["per_fold"][m]["candidate_macro_f1"] == round(f1, 4)
        # the public loader returns the same predictions, in table order
        loaded = rx.load_lomo_predictions(name, "synced", cfg=cfg)
        assert len(loaded) == len(MATCHES) * N_PER_MATCH
        assert "_fingerprint" not in loaded.columns
        table, _ = make_dataset()
        np.testing.assert_array_equal(loaded["frame_idx"], table["frame_idx"])


def test_second_run_performs_no_fits(tmp_path, fake_models) -> None:
    write_data(tmp_path / "data", rawclock=True)
    cfg = make_cfg(tmp_path)
    rx.run(cfg, "all")
    first = len(fake_models.fits)
    expected = (
        3 * len(MATCHES)  # lomo
        + 3 * cfg.repeats * (len(cfg.row_sizes) + len(cfg.match_sizes))  # curves
        + 3 * len(MATCHES)  # rawclock
        + len(MATCHES)  # tabpfn_full
    )
    assert first == expected
    before = (cfg.results_dir / "lomo_metrics.json").read_text()
    rx.run(cfg, "all")
    assert len(fake_models.fits) == first
    after = (cfg.results_dir / "lomo_metrics.json").read_text()
    assert json.loads(before)["variants"] == json.loads(after)["variants"]


def test_more_repeats_only_fit_the_new_ones(tmp_path, fake_models) -> None:
    write_data(tmp_path / "data")
    cfg = make_cfg(tmp_path, repeats=1)
    rx.run_stage(cfg, "curve_rows")
    n1 = len(fake_models.fits)
    assert n1 == 3 * len(cfg.row_sizes)
    rx.run_stage(replace(cfg, repeats=2), "curve_rows")
    assert len(fake_models.fits) == 2 * n1
    # order: repeat by repeat, cheapest model first
    order = [f["model"] for f in fake_models.fits[n1:]]
    assert order == ["rules"] * 3 + ["xgboost"] * 3 + ["tabpfn"] * 3


def test_report_on_partial_caches_lists_missing(tmp_path, fake_models) -> None:
    write_data(tmp_path / "data")
    cfg = make_cfg(tmp_path, models=("rules", "tabpfn"))
    rx.run_stage(cfg, "lomo")
    # drop one tabpfn fold: the model is reported as incomplete, not dropped
    victim = next((cfg.cache_dir / "lomo_synced").glob("fake-tabpfn-*__J03WMX.parquet"))
    victim.unlink()
    n_fits = len(fake_models.fits)
    rx.report(cfg)
    assert len(fake_models.fits) == n_fits, "report must never fit"
    lomo = read(cfg, "lomo_metrics.json")
    models = lomo["variants"]["synced"]["models"]
    assert set(models) == {"rules", "tabpfn"}
    assert models["rules"]["complete"]
    assert not models["tabpfn"]["complete"]
    assert models["tabpfn"]["folds_missing"] == ["J03WMX"]
    missing = "\n".join(lomo["missing"])
    for item in ("lomo/synced/xgboost", "lomo/synced/tabpfn_full", "lomo/rawclock",
                 "curve_rows/synced/tabpfn", "curve_matches/synced/rules", "error_analysis",
                 "folds missing ['J03WMX']"):
        assert item in missing
    assert lomo["variants"]["synced"]["paired"] == {}
    assert read(cfg, "error_analysis.json")["available"] is False
    assert read(cfg, "learning_curve.json")["variants"] == {}
    # the end-to-end score only uses events of the folds that are done
    n_events = models["tabpfn"]["end_to_end"]["n_events"]
    _, ev = make_dataset()
    assert n_events == int((ev["match_id"] != "J03WMX").sum())


PAIR_METRICS = ("candidate_macro_f1", "candidate_pass_f1", "end_to_end_macro_f1",
                "end_to_end_pass_f1")


def _direct_scores(cfg: rx.Config, name: str) -> dict[str, float]:
    """Pooled LOMO scores of one model recomputed from its cached fold files."""
    files = sorted((cfg.cache_dir / "lomo_synced").glob(f"fake-{name}-*__*.parquet"))
    preds = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    _, ev = make_dataset()
    ev = ev.loc[ev["match_id"].isin(set(preds["match_id"]))]
    cand = evaluate.classification_metrics(preds["label"].to_numpy(), preds["pred"].to_numpy())
    e2e = evaluate.end_to_end_metrics(
        ev[["match_id", "period_id", "t", "label_name"]], preds, tolerance_s=0.5
    )
    return {
        "candidate_macro_f1": cand["macro_f1"],
        "candidate_pass_f1": cand["per_class"]["pass"]["f1"],
        "end_to_end_macro_f1": e2e["macro_f1"],
        "end_to_end_pass_f1": e2e["per_class"]["pass"]["f1"],
    }


def test_tabpfn_full_minus_xgboost_pair(tmp_path, fake_models) -> None:
    write_data(tmp_path / "data")
    cfg = make_cfg(tmp_path)
    rx.run_stage(cfg, "lomo")
    rx.run_stage(cfg, "tabpfn_full")
    lomo = read(cfg, "lomo_metrics.json")
    syn = lomo["variants"]["synced"]
    pair = syn["paired"]["tabpfn_full_minus_xgboost"]
    assert "tabpfn_full_minus_xgboost" in lomo["description"]
    # same structure as the existing pairs
    old = syn["paired"]["tabpfn_minus_xgboost"]
    assert set(pair) == set(old) == {"comparison", "folds", *PAIR_METRICS}
    assert pair["comparison"] == "tabpfn_full minus xgboost"
    assert pair["folds"] == list(MATCHES)
    full, xgb = _direct_scores(cfg, "tabpfn_full"), _direct_scores(cfg, "xgboost")
    for m in PAIR_METRICS:
        e = pair[m]
        assert set(e) == {"tabpfn_full", "xgboost", "difference", "ci95", "n_halves"}
        assert e["n_halves"] == 2 * len(MATCHES)
        assert e["tabpfn_full"] == round(full[m], 4) and e["xgboost"] == round(xgb[m], 4)
        assert e["difference"] == round(full[m] - xgb[m], 4)
        assert e["difference"] != 0  # the fake models disagree, so the check is not vacuous
        lo, hi = e["ci95"]
        assert lo <= e["difference"] <= hi
    # the pair's model values are the models' own pooled scores
    assert pair["candidate_macro_f1"]["tabpfn_full"] == \
        syn["models"]["tabpfn_full"]["candidate"]["macro_f1"]
    assert pair["end_to_end_pass_f1"]["xgboost"] == \
        syn["models"]["xgboost"]["end_to_end"]["per_class"]["pass"]["f1"]

    # only the folds both models have: one xgboost fold missing
    next((cfg.cache_dir / "lomo_synced").glob("fake-xgboost-*__J03WMX.parquet")).unlink()
    rx.report(cfg)
    pair = read(cfg, "lomo_metrics.json")["variants"]["synced"]["paired"][
        "tabpfn_full_minus_xgboost"]
    assert pair["folds"] == [m for m in MATCHES if m != "J03WMX"]
    assert pair["candidate_macro_f1"]["n_halves"] == 2 * (len(MATCHES) - 1)

    # absent (not an error) when either model is missing
    for f in (cfg.cache_dir / "lomo_synced").glob("fake-xgboost-*.parquet"):
        f.unlink()
    rx.report(cfg)
    paired = read(cfg, "lomo_metrics.json")["variants"]["synced"]["paired"]
    assert set(paired) == {"tabpfn_full_minus_tabpfn"}
    for f in (cfg.cache_dir / "lomo_synced").glob("fake-tabpfn_full-*.parquet"):
        f.unlink()
    rx.report(cfg)
    assert read(cfg, "lomo_metrics.json")["variants"]["synced"]["paired"] == {}


def test_summary_common_repeats_on_partial_run(tmp_path, fake_models) -> None:
    """The reviewer's L1 scenario: 2 repeats for all models, a third for rules and xgboost."""
    write_data(tmp_path / "data")
    cfg = make_cfg(tmp_path, repeats=2)
    rx.run_stage(cfg, "curve_matches")
    cfg3 = replace(cfg, repeats=3)
    rx.run_stage(replace(cfg3, models=("rules", "xgboost")), "curve_matches")
    rx.report(cfg3)
    v = read(cfg3, "learning_curve.json")["variants"]["synced"]
    n = {s["model"]: s["n"] for s in v["summary"]}
    assert n == {"rules": 3, "xgboost": 3, "tabpfn": 2}  # unchanged: own repeats per model
    common = v["summary_common_repeats"]
    assert len(common) == 3 * len(cfg.match_sizes)
    rows = pd.DataFrame(v["rows"])
    for s in common:
        assert s["n"] == 2 and s["repeats"] == [0, 1]
        sel = rows.loc[(rows["model"] == s["model"]) & (rows["curve"] == "matches")
                       & (rows["size"] == s["size"]) & (rows["repeat"] < 2), "macro_f1"]
        assert len(sel) == 2
        assert s["macro_f1_mean"] == pytest.approx(sel.mean(), abs=1e-4)
        assert s["macro_f1_std"] == pytest.approx(sel.std(ddof=1), abs=1e-4)
    # the paired block already used common repeats only
    assert all(p["n_repeats"] == 2 for p in v["paired_tabpfn_minus_xgboost"])
    assert "summary_common_repeats" in read(cfg3, "learning_curve.json")["description"]

    # a size one model lacks entirely has no common repeat and is left out
    df = rows.loc[~((rows["model"] == "tabpfn") & (rows["size"] == 3))]
    sizes = {(s["model"], s["size"]) for s in rx._common_repeat_summary(df)}
    assert sizes == {(m, k) for m in ("rules", "xgboost", "tabpfn") for k in (1, 2)}


def test_report_covers_only_planned_repeats_and_sizes(tmp_path, fake_models) -> None:
    write_data(tmp_path / "data")
    cfg = make_cfg(tmp_path, repeats=3)
    rx.run_stage(cfg, "curve_rows")
    n_sizes = len(cfg.row_sizes)

    # fewer repeats than cached: repeat 2 left out and counted
    cfg2 = replace(cfg, repeats=2)
    rx.report(cfg2)
    curve = read(cfg2, "learning_curve.json")
    v = curve["variants"]["synced"]
    assert curve["repeats_planned"] == 2
    assert curve["repeats_cached_beyond_planned"] == 3 * n_sizes
    assert len(v["rows"]) == 3 * 2 * n_sizes
    assert {r["repeat"] for r in v["rows"]} == {0, 1}
    assert all(s["n"] == 2 for s in v["summary"])
    assert all(p["n_repeats"] == 2 for p in v["paired_tabpfn_minus_xgboost"])
    assert not any(m.startswith("curve_rows/") for m in curve["missing"])

    # a size that is no longer configured is left out and counted
    cfg_sizes = replace(cfg, row_sizes=(30, None))
    rx.report(cfg_sizes)
    curve = read(cfg_sizes, "learning_curve.json")
    v = curve["variants"]["synced"]
    assert curve["repeats_cached_beyond_planned"] == 3 * 3 * 1
    assert {r["size"] for r in v["rows"]} == {30, None}
    assert {s["size"] for s in v["summary"]} == {30, None}

    # report with the cached repeats and sizes: nothing left out
    rx.report(cfg)
    curve = read(cfg, "learning_curve.json")
    assert curve["repeats_cached_beyond_planned"] == 0
    assert len(curve["variants"]["synced"]["rows"]) == 3 * 3 * n_sizes


def test_report_with_nothing_cached(tmp_path, fake_models) -> None:
    write_data(tmp_path / "data")
    cfg = make_cfg(tmp_path)
    rx.report(cfg)
    assert not fake_models.fits
    for f in ("lomo_metrics.json", "learning_curve.json", "error_analysis.json",
              "run_config.json"):
        assert (cfg.results_dir / f).exists()
    assert len(read(cfg, "lomo_metrics.json")["missing"]) > 5


def test_stale_cache_is_not_reported(tmp_path, fake_models) -> None:
    write_data(tmp_path / "data")
    cfg = make_cfg(tmp_path, models=("rules",))
    rx.run_stage(cfg, "lomo")
    # the dataset changes (new labels): old folds no longer count
    table = pd.read_parquet(cfg.data_dir / "dataset.parquet")
    table.loc[0, "label"] = (table.loc[0, "label"] + 1) % K
    table.to_parquet(cfg.data_dir / "dataset.parquet", index=False)
    rx.report(cfg)
    assert "rules" not in read(cfg, "lomo_metrics.json")["variants"]["synced"]["models"]


def test_rawclock_stage_skipped_with_warning(tmp_path, fake_models, caplog) -> None:
    write_data(tmp_path / "data", rawclock=False)
    cfg = make_cfg(tmp_path)
    with caplog.at_level(logging.WARNING, logger=rx.LOG.name):
        rx.run_stage(cfg, "rawclock")
    assert not fake_models.fits
    assert any("rawclock" in r.getMessage() and r.levelno == logging.WARNING
               for r in caplog.records)
    assert "lomo/rawclock: dataset files missing" in read(cfg, "lomo_metrics.json")["missing"]


def test_guard_rejects_forbidden_columns(tmp_path, fake_models) -> None:
    cfg = make_cfg(tmp_path)
    guard = rx.GuardedFitPredict(cfg, "rules", "test", pending=1)
    table, _ = make_dataset()
    X = table[list(FEATURE_NAMES)]
    y = table["label"].to_numpy()
    assert guard(X, y, X).shape == (len(X), K)
    for bad in (table[[*FEATURE_NAMES, "cand_accel"]], table[["match_id", *FEATURE_NAMES]],
                table[[*FEATURE_NAMES, "label"]]):
        with pytest.raises(AssertionError):
            guard(bad, y, X)
        with pytest.raises(AssertionError):
            guard(X, y, bad)


def test_model_table_has_only_keys_label_and_features(tmp_path) -> None:
    write_data(tmp_path / "data")
    data = rx.load_variant(make_cfg(tmp_path), "synced")
    assert data is not None
    assert list(data.table.columns) == [*KEY_COLUMNS, "label", *FEATURE_NAMES]
    assert not any(c.startswith("cand_") for c in data.table.columns)


def test_smoke_subset(tmp_path) -> None:
    write_data(tmp_path / "data", rawclock=True)
    cfg = rx.smoke_config(replace(make_cfg(tmp_path), smoke_rows_per_match=20))
    assert cfg.tabpfn_cap == rx.SMOKE_TABPFN_CAP and cfg.repeats == 2
    syn = rx.load_variant(cfg, "synced")
    raw = rx.load_variant(cfg, "rawclock")
    assert syn is not None and raw is not None
    assert syn.table["match_id"].nunique() == rx.SMOKE_MATCHES
    assert (syn.table.groupby("match_id").size() == 20).all()
    for _, g in syn.table.groupby("match_id"):
        assert set(g["label"]) == set(range(K))
    pd.testing.assert_frame_equal(
        syn.table[list(KEY_COLUMNS)], raw.table[list(KEY_COLUMNS)]
    )
    assert set(syn.events["match_id"]) == set(syn.table["match_id"])


def test_cli_parses_smoke_defaults() -> None:
    cfg, stage = rx.parse_args(["--smoke", "--stage", "report"])
    assert stage == "report" and cfg.smoke
    assert cfg.results_dir == Path("results/smoke")
    assert cfg.cache_dir == Path("results/cache_smoke")
    cfg, stage = rx.parse_args([])
    assert stage == "all" and not cfg.smoke and cfg.repeats == 10
    assert cfg.results_dir == Path("results") and cfg.cache_dir == Path("results/cache")
    assert cfg.models == ("rules", "xgboost", "tabpfn")
    with pytest.raises(SystemExit):
        rx.parse_args(["--models", "rules,lightgbm"])


def test_main_logs_to_file(tmp_path, fake_models) -> None:
    write_data(tmp_path / "data")
    log = tmp_path / "logs" / "x.log"
    rc = rx.main([
        "--stage", "lomo", "--models", "rules", "--data-dir", str(tmp_path / "data"),
        "--results-dir", str(tmp_path / "res"), "--cache-dir", str(tmp_path / "cache"),
        "--log", str(log),
    ])
    assert rc == 0
    text = log.read_text()
    assert "[lomo] rules fit 1/4" in text and "[report] wrote" in text
    shutil.rmtree(tmp_path / "res")
