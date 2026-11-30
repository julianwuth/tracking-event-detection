"""P3 ``make dataset``: candidates + labels (+ features) for every match.

    python -m tracking_events.build_dataset [--matches J03WPY,J03WMX] [--tolerance 0.5]
                                            [--no-features] [--no-sweep]

Per match: ``load_match`` -> ``find_candidates`` -> ``estimate_time_offsets`` (per period,
player-aware) -> ``labelled_events`` -> ``label_candidates`` -> ``features.build_features``
(only when P4's features are available). Writes

* ``data/dataset.parquet``: one row per candidate (KEY_COLUMNS, label, label_name,
  event_id, event_dt, cand_* diagnostics, feature columns when available);
* ``data/events_labelled.parquet``: every scoring event on the aligned tracking clock;
* ``results/candidate_recall.json`` and ``results/candidate_recall.md``: candidate recall
  before / after clock alignment, one-to-one label matching rate, offsets, label
  distribution, the threshold trade-off and an analysis of the misses.

Diagnostics that are NOT used for the labels (reported so the coordinator can decide):
a slowly varying offset (``estimate_local_offsets``), and per-event snapping of each
event to its own player's kick (``labels.snap_event_times``).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tracking_events import labels as L
from tracking_events.candidates import CandidateConfig, find_candidates
from tracking_events.schema import KEY_COLUMNS, MATCH_IDS, TOLERANCE_S, MatchData

log = logging.getLogger("tracking_events.build_dataset")

DATA_DIR = Path("data")
RESULTS_DIR = Path("results")
LOG_PATH = Path("logs/p3_build_dataset.log")
TOLERANCES: tuple[float, ...] = (0.25, 0.5, 1.0)
MATCHING_TOLERANCES: tuple[float, ...] = (0.5, 1.0)
REPORT_CLASSES: tuple[str, ...] = ("pass", "shot", "pass+shot", "other", "all")
SNAP_WINDOW_S = 3.0
OFFSET_CHUNK_S = 600.0
LOCAL_HALF_WINDOW_S = 300.0

# Threshold trade-off reported in results/candidate_recall.md (first entry = chosen config).
SWEEP: tuple[tuple[str, dict[str, Any]], ...] = (
    ("chosen (default)", {}),
    ("accel >= 15", {"accel_threshold": 15.0}),
    ("accel >= 25", {"accel_threshold": 25.0}),
    ("accel >= 10, player <= 3 m", {"max_player_dist_m": 3.0}),
    (
        "accel >= 7, dir >= 20 deg, player <= 3 m",
        {
            "accel_threshold": 7.0,
            "direction_change_deg": 20.0,
            "min_speed": 1.5,
            "max_player_dist_m": 3.0,
        },
    ),
    ("no ball-in-play filter", {"alive_margin_s": 10_000.0}),
    ("merge within 0.2 s", {"merge_within_s": 0.2}),
)


# ---------------------------------------------------------------------------
# Per match
# ---------------------------------------------------------------------------


def _features_available() -> bool:
    from tracking_events import features

    return len(features.FEATURE_NAMES) > 0


def _add_features(match: MatchData, table: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    """Append P4 features when available; returns (table, added)."""
    from tracking_events import features

    if not features.FEATURE_NAMES:
        return table, False
    try:
        feats = features.build_features(match, table[list(KEY_COLUMNS)])
    except NotImplementedError:
        return table, False
    clash = [c for c in feats.columns if c in table.columns]
    if clash:
        raise ValueError(f"feature columns clash with candidate/label columns: {clash}")
    return pd.concat([table, feats.set_axis(table.index)], axis=1), True


def _label_and_events(
    match: MatchData, cand: pd.DataFrame, tolerance_s: float
) -> tuple[pd.DataFrame, pd.DataFrame, dict[int, float]]:
    offsets = L.estimate_time_offsets(cand, match.events, tolerance_s, match=match)
    ev = L.labelled_events(match.events, match.match_id, offsets, match.frames)
    table = L.label_candidates(cand, ev, tolerance_s)
    return table, ev, offsets


def build_match_table(
    match: MatchData,
    config: CandidateConfig | None = None,
    tolerance_s: float = TOLERANCE_S,
    with_features: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(candidate table, labelled events) for one match.

    The candidate table has KEY_COLUMNS, the cand_* diagnostics, label, label_name,
    event_id, event_dt and, if ``with_features`` and P4's features are available, the
    feature columns. Labelled events are on the tracking clock (per-period offsets).
    """
    cand = find_candidates(match, config)
    table, ev, _ = _label_and_events(match, cand, tolerance_s)
    if with_features:
        table, _ = _add_features(match, table)
    return table, ev


def _recall_rows(
    cand: pd.DataFrame, ev: pd.DataFrame, tolerances: Sequence[float]
) -> list[dict[str, Any]]:
    """Candidate recall per class (incl. pass+shot) for each tolerance."""
    rows = []
    for tol in tolerances:
        rc = L.candidate_recall(cand, ev, tol).set_index("label_name")
        ps = L.candidate_recall(cand, ev[ev["label_name"].isin(["pass", "shot"])], tol)
        rc.loc["pass+shot"] = ps.set_index("label_name").loc["all"]
        for c in REPORT_CLASSES:
            rows.append(
                {
                    "tolerance_s": tol,
                    "label_name": c,
                    "n_events": int(rc.loc[c, "n_events"]),
                    "n_matched": int(rc.loc[c, "n_matched"]),
                }
            )
    return rows


def _matching_rows(
    cand: pd.DataFrame, ev: pd.DataFrame, tolerances: Sequence[float]
) -> list[dict[str, Any]]:
    """One-to-one label matching rate per class (incl. pass+shot) for each tolerance."""
    rows = []
    for tol in tolerances:
        lab = L.label_candidates(cand, ev, tol)
        mr = L.matching_rate(lab, ev).set_index("label_name")
        ps = L.matching_rate(lab, ev[ev["label_name"].isin(["pass", "shot"])])
        mr.loc["pass+shot"] = ps.set_index("label_name").loc["all"]
        for c in REPORT_CLASSES:
            rows.append(
                {
                    "tolerance_s": tol,
                    "label_name": c,
                    "n_events": int(mr.loc[c, "n_events"]),
                    "n_matched": int(mr.loc[c, "n_matched"]),
                }
            )
    return rows


def _restart_rows(match: MatchData, cand: pd.DataFrame, ev: pd.DataFrame) -> list[dict[str, Any]]:
    """Per pass/shot event: restart type, candidate hits (aligned clock) and the lag to the
    nearest moment the ball comes back into play (dead -> alive) within [-3 s, +5 s]."""
    ps = ev[ev["label_name"].isin(["pass", "shot"])]
    c_period = cand["period_id"].to_numpy()
    c_t = cand["t"].to_numpy(dtype=np.float64)
    d = L._nearest_abs_dt(c_period, c_t, ps["period_id"].to_numpy(), ps["t"].to_numpy(np.float64))
    fr = match.frames
    alive = fr["ball_alive"].to_numpy().astype(np.int8)
    per = fr["period_id"].to_numpy()
    first_alive = np.flatnonzero((np.diff(alive) == 1) & (per[1:] == per[:-1])) + 1
    tr_p = per[first_alive]
    tr_t = fr["t"].to_numpy(dtype=np.float64)[first_alive]
    rows = []
    for (p, t, sp), dd in zip(
        ps[["period_id", "t", "set_piece_type"]].itertuples(index=False, name=None),
        d,
        strict=True,
    ):
        lags = tr_t[tr_p == p] - t
        lags = lags[(lags >= -3.0) & (lags <= 5.0)]
        lag = float(lags[np.argmin(np.abs(lags))]) if lags.size else np.nan
        cand_at_restart = bool(
            np.isfinite(lag) and np.any((c_period == p) & (np.abs(c_t - (t + lag)) <= 0.25))
        )
        rows.append(
            {
                "set_piece_type": "open play" if sp is None or pd.isna(sp) else str(sp),
                "hit_0.5": bool(dd <= 0.5 + 1e-6),
                "hit_1.0": bool(dd <= 1.0 + 1e-6),
                "restart_lag_s": lag,
                "cand_at_restart": cand_at_restart,
            }
        )
    return rows


def _miss_analysis(
    match: MatchData, cand: pd.DataFrame, ev: pd.DataFrame, snapped: pd.DataFrame, tol: float
) -> list[dict[str, Any]]:
    """One row per pass/shot event without a candidate within tol (aligned clock)."""
    ps = ev[ev["label_name"].isin(["pass", "shot"])]
    d = L._nearest_abs_dt(
        cand["period_id"].to_numpy(),
        cand["t"].to_numpy(dtype=np.float64),
        ps["period_id"].to_numpy(),
        ps["t"].to_numpy(dtype=np.float64),
    )
    miss = ps[d > tol + 1e-6].copy()
    if len(miss) == 0:
        return []
    miss["nearest_cand_s"] = d[d > tol + 1e-6]
    sn = snapped.set_index("event_id")
    miss["kick_found"] = miss["event_id"].map(sn["snapped"]).fillna(False).astype(bool)
    miss["kick_t"] = miss["event_id"].map(sn["t"]).astype(np.float64)
    kick_d = L._nearest_abs_dt(
        cand["period_id"].to_numpy(),
        cand["t"].to_numpy(dtype=np.float64),
        miss["period_id"].to_numpy(),
        miss["kick_t"].to_numpy(dtype=np.float64),
    )
    miss["cand_at_kick"] = miss["kick_found"].to_numpy() & (kick_d <= 0.25)
    miss["kick_offset_s"] = miss["kick_t"] - miss["t"]
    z = match.frames["ball_z"].to_numpy(dtype=np.float64)
    kf = miss["event_id"].map(sn["frame_idx"]).to_numpy()
    miss["kick_ball_z"] = [
        float(z[int(f)]) if ok else np.nan for f, ok in zip(kf, miss["kick_found"], strict=True)
    ]
    cols = [
        "match_id",
        "event_id",
        "period_id",
        "t",
        "label_name",
        "set_piece_type",
        "nearest_cand_s",
        "kick_found",
        "cand_at_kick",
        "kick_offset_s",
        "kick_ball_z",
    ]
    return miss[cols].to_dict("records")


def _clock_crossfit(
    match: MatchData, cand: pd.DataFrame, tolerance_s: float
) -> list[dict[str, Any]]:
    """Held-out check of the label-clock models: fit on every other pass, score the rest.

    For both halves of the passes (alternating by time), the offsets are estimated from one
    half and the candidate recall at 0.5 / 1.0 s is counted on the other half.
    """
    ev = match.events
    passes = ev[ev["event_type"] == "pass"].sort_values(["period_id", "t"])
    half = pd.Series(np.arange(len(passes)) % 2, index=passes.index)
    rows = []
    for k in (0, 1):
        fit_ev = ev.drop(index=half.index[half != k])
        test_ids = set(passes.loc[half.index[half != k], "event_id"])
        models: dict[str, Any] = {
            "none": None,
            "per match": L.estimate_time_offsets(
                cand, fit_ev, tolerance_s, match=match, per_period=False
            ),
            "per period (chosen)": L.estimate_time_offsets(cand, fit_ev, tolerance_s, match=match),
            "per period, time only": L.estimate_time_offsets(cand, fit_ev, tolerance_s),
            "slowly varying": L.estimate_local_offsets(
                cand, fit_ev, tolerance_s, LOCAL_HALF_WINDOW_S, match=match
            ),
        }
        for name, spec in models.items():
            le = L.labelled_events(ev, match.match_id, spec, match.frames)
            te = le[le["event_id"].isin(test_ids) & (le["label_name"] == "pass")]
            row: dict[str, Any] = {"clock": name, "half": k, "n_events": len(te)}
            for tol in (0.5, 1.0):
                r = L.candidate_recall(cand, te, tol).set_index("label_name").loc["all"]
                row[f"n_matched_{tol}"] = int(r["n_matched"])
            rows.append(row)
    return rows


def process_match(
    match: MatchData,
    config: CandidateConfig | None = None,
    tolerance_s: float = TOLERANCE_S,
    with_features: bool = True,
    sweep: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """build_match_table plus the report entries for one match."""
    t0 = time.time()
    cfg = config or CandidateConfig()
    mid = match.match_id
    cand = find_candidates(match, cfg)
    t_cand = time.time() - t0
    table, ev, offsets = _label_and_events(match, cand, tolerance_s)
    features_added = False
    if with_features:
        table, features_added = _add_features(match, table)

    ev_raw = L.labelled_events(match.events, mid, None, match.frames)
    n_scoring_all = int(L.event_classes(match.events).notna().sum())
    n_scoring_unmerged = len(L.labelled_events(match.events, mid, None, match.frames, -1))

    # clock diagnostics
    off_time = L.estimate_time_offsets(cand, match.events, tolerance_s)
    off_match = L.estimate_time_offsets(
        cand, match.events, tolerance_s, match=match, per_period=False
    )
    profile = L.offset_profile(cand, match.events, tolerance_s, OFFSET_CHUNK_S, match=match)
    local = L.estimate_local_offsets(
        cand, match.events, tolerance_s, LOCAL_HALF_WINDOW_S, match=match
    )
    ev_local = L.labelled_events(match.events, mid, local, match.frames)
    ev_time = L.labelled_events(match.events, mid, off_time, match.frames)
    snapped = L.snap_event_times(ev, match, window_s=SNAP_WINDOW_S)

    recall = {
        "raw": _recall_rows(cand, ev_raw, TOLERANCES),
        "aligned": _recall_rows(cand, ev, TOLERANCES),
        "diag_aligned_time_only": _recall_rows(cand, ev_time, TOLERANCES),
        "diag_local_offset": _recall_rows(cand, ev_local, TOLERANCES),
        "diag_snapped": _recall_rows(cand, snapped, TOLERANCES),
    }
    matching = {
        "raw": _matching_rows(cand, ev_raw, MATCHING_TOLERANCES),
        "aligned": _matching_rows(cand, ev, MATCHING_TOLERANCES),
        "diag_snapped": _matching_rows(cand, snapped, MATCHING_TOLERANCES),
    }
    ps_snapped = snapped[snapped["label_name"].isin(["pass", "shot"])]
    kick = snapped[snapped["snapped"] & snapped["label_name"].isin(["pass", "shot"])]

    sweep_rows = []
    if sweep:
        ev_ps = ev[ev["label_name"].isin(["pass", "shot"])]
        for name, kw in SWEEP:
            c = cand if not kw else find_candidates(match, replace(cfg, **kw))
            row: dict[str, Any] = {"setting": name, "config": kw, "n_candidates": len(c)}
            for tol in (0.5, 1.0):
                r = L.candidate_recall(c, ev_ps, tol).set_index("label_name").loc["all"]
                row[f"n_matched_{tol}"] = int(r["n_matched"])
            row["n_events"] = len(ev_ps)
            for tol in (0.12, 0.25):
                r = L.candidate_recall(c, kick, tol).set_index("label_name").loc["all"]
                row[f"n_kick_matched_{tol}"] = int(r["n_matched"])
            row["n_kicks"] = len(kick)
            sweep_rows.append(row)

    report: dict[str, Any] = {
        "match_id": mid,
        "n_frames": match.n_frames,
        "n_candidates": len(cand),
        "candidates_per_label": {k: int(v) for k, v in table["label_name"].value_counts().items()},
        "events_per_type": {
            k: int(v) for k, v in match.events["event_type"].value_counts().items()
        },
        "n_scoring_events_before_merge_and_range_check": n_scoring_all,
        "n_scoring_events_outside_frame_range": n_scoring_all - n_scoring_unmerged,
        "n_scoring_events_merged_into_cotimed": n_scoring_unmerged - len(ev),
        "n_scoring_events": len(ev),
        "events_per_class": {k: int(v) for k, v in ev["label_name"].value_counts().items()},
        "offsets_s": {str(k): v for k, v in offsets.items()},
        "offsets_time_only_s": {str(k): v for k, v in off_time.items()},
        "offset_per_match_s": next(iter(off_match.values()), 0.0),
        "offset_profile": profile.to_dict("records"),
        "local_offset_range_s": {
            str(p): [float(np.min(v)), float(np.max(v))] for p, (_, v) in local.items()
        },
        "recall": recall,
        "matching": matching,
        "snap_share_pass_shot": float(ps_snapped["snapped"].mean()) if len(ps_snapped) else 0.0,
        "snap_dt_median_s": float(kick["snap_dt"].median()) if len(kick) else 0.0,
        "sweep": sweep_rows,
        "clock_crossfit": _clock_crossfit(match, cand, tolerance_s),
        "misses": _miss_analysis(match, cand, ev, snapped, tolerance_s),
        "restarts": _restart_rows(match, cand, ev),
        "features_added": features_added,
        "seconds_candidates": round(t_cand, 2),
        "seconds_total": round(time.time() - t0, 2),
    }
    return table, ev, report


# ---------------------------------------------------------------------------
# Aggregation and report
# ---------------------------------------------------------------------------


def _sum_rows(reports: list[dict[str, Any]], kind: str, clock: str) -> pd.DataFrame:
    rows = [r2 | {"match_id": r["match_id"]} for r in reports for r2 in r[kind][clock]]
    df = pd.DataFrame(rows)
    agg = df.groupby(["tolerance_s", "label_name"], sort=False)[["n_events", "n_matched"]].sum()
    agg = agg.reset_index()
    agg["match_id"] = "ALL"
    df = pd.concat([df, agg], ignore_index=True)
    df["recall"] = np.where(
        df["n_events"] > 0, df["n_matched"] / df["n_events"].clip(lower=1), np.nan
    )
    return df


def summarise(
    reports: list[dict[str, Any]], tolerance_s: float, config: CandidateConfig
) -> dict[str, Any]:
    recall = {c: _sum_rows(reports, "recall", c) for c in reports[0]["recall"]}
    matching = {c: _sum_rows(reports, "matching", c) for c in reports[0]["matching"]}

    def pick(df: pd.DataFrame, mid: str, tol: float, cls: str) -> float:
        sel = df[
            (df["match_id"] == mid) & np.isclose(df["tolerance_s"], tol) & (df["label_name"] == cls)
        ]
        return float(sel["recall"].iloc[0]) if len(sel) else float("nan")

    mr05 = pick(matching["aligned"], "ALL", 0.5, "pass+shot")
    mr10 = pick(matching["aligned"], "ALL", 1.0, "pass+shot")
    rule = {
        "rule": "if the one-to-one label matching rate for passes and shots at 0.5 s after "
        "clock alignment is under 80%, widen the tolerance to 1 s (PLAN fallback)",
        "matching_rate_pass_shot_0.5": mr05,
        "matching_rate_pass_shot_1.0": mr10,
        "triggered": bool(mr05 < 0.8),
        "recommended_tolerance_s": 1.0 if mr05 < 0.8 else 0.5,
    }
    cf = pd.DataFrame([x for r in reports for x in r["clock_crossfit"]])
    crossfit = []
    if len(cf):
        for name, g in cf.groupby("clock", sort=False):
            crossfit.append(
                {
                    "clock": name,
                    "n_events": int(g["n_events"].sum()),
                    "recall_0.5": float(g["n_matched_0.5"].sum() / g["n_events"].sum()),
                    "recall_1.0": float(g["n_matched_1.0"].sum() / g["n_events"].sum()),
                }
            )
    sweep = pd.DataFrame([s | {"match_id": r["match_id"]} for r in reports for s in r["sweep"]])
    sweep_summary = []
    if len(sweep):
        for name, g in sweep.groupby("setting", sort=False):
            sweep_summary.append(
                {
                    "setting": name,
                    "config": g["config"].iloc[0],
                    "candidates_per_match_mean": float(g["n_candidates"].mean()),
                    "candidates_per_match_max": int(g["n_candidates"].max()),
                    "recall_pass_shot_0.5": float(g["n_matched_0.5"].sum() / g["n_events"].sum()),
                    "recall_pass_shot_1.0": float(g["n_matched_1.0"].sum() / g["n_events"].sum()),
                    "kick_recall_0.12": float(g["n_kick_matched_0.12"].sum() / g["n_kicks"].sum()),
                    "kick_recall_0.25": float(g["n_kick_matched_0.25"].sum() / g["n_kicks"].sum()),
                }
            )
    misses = pd.DataFrame([m for r in reports for m in r["misses"]])
    restarts = pd.DataFrame([x for r in reports for x in r["restarts"]])
    restart_summary = []
    if len(restarts):
        for k, g in restarts.groupby("set_piece_type"):
            has = g["restart_lag_s"].notna()
            restart_summary.append(
                {
                    "set_piece_type": k,
                    "n_events": len(g),
                    "recall_0.5": float(g["hit_0.5"].mean()),
                    "recall_1.0": float(g["hit_1.0"].mean()),
                    "share_with_restart_within_-3..+5s": float(has.mean()),
                    "restart_lag_median_s": float(g.loc[has, "restart_lag_s"].median())
                    if has.any()
                    else float("nan"),
                    "share_candidate_at_restart": float(g.loc[has, "cand_at_restart"].mean())
                    if has.any()
                    else float("nan"),
                }
            )
    return {
        "tolerance_s": tolerance_s,
        "candidate_config": asdict(config),
        "label_clock": "per-period constant offset, player-aware (estimate_time_offsets with "
        "match=...)",
        "event_type_to_class": L.EVENT_TYPE_TO_CLASS,
        "decision_rule": rule,
        "recall": {c: df.to_dict("records") for c, df in recall.items()},
        "matching": {c: df.to_dict("records") for c, df in matching.items()},
        "sweep": sweep_summary,
        "misses_summary": _miss_summary(misses),
        "recall_by_restart_type": restart_summary,
        "clock_crossfit": crossfit,
        "per_match": [
            {
                k: v
                for k, v in r.items()
                if k not in ("recall", "matching", "misses", "sweep", "restarts", "clock_crossfit")
            }
            for r in reports
        ],
        "_recall_frames": recall,
        "_matching_frames": matching,
    }


def _miss_summary(misses: pd.DataFrame) -> dict[str, Any]:
    if len(misses) == 0:
        return {"n": 0}
    sp = misses["set_piece_type"].fillna("open play")
    kick = misses["kick_found"]
    header = kick & (misses["kick_ball_z"] > 1.2)
    return {
        "n": len(misses),
        "by_class": {k: int(v) for k, v in misses["label_name"].value_counts().items()},
        "by_set_piece": {k: int(v) for k, v in sp.value_counts().items()},
        "kick_found_within_3s": int(kick.sum()),
        "kick_found_and_candidate_at_kick": int(misses["cand_at_kick"].sum()),
        "kick_found_no_candidate_at_kick": int((kick & ~misses["cand_at_kick"]).sum()),
        "no_kick_by_event_player_within_3s": int((~kick).sum()),
        "kick_offset_abs_median_s": float(misses.loc[kick, "kick_offset_s"].abs().median())
        if kick.any()
        else float("nan"),
        "headers_or_aerial_at_kick": int(header.sum()),
        "nearest_candidate_s_quantiles": {
            q: float(misses["nearest_cand_s"].quantile(q)) for q in (0.25, 0.5, 0.75, 0.9)
        },
    }


def _pct(x: float) -> str:
    return "n/a" if not np.isfinite(x) else f"{100 * x:.1f}%"


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + " --- |" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def _recall_matrix(df: pd.DataFrame, cls: str, tols: Sequence[float]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for mid in [*MATCH_IDS, "ALL"]:
        sub = df[(df["match_id"] == mid) & (df["label_name"] == cls)]
        if len(sub) == 0:
            continue
        out[mid] = [
            _pct(float(sub.loc[np.isclose(sub["tolerance_s"], t), "recall"].iloc[0])) for t in tols
        ]
    return out


def render_markdown(summary: dict[str, Any]) -> str:
    rec = summary["_recall_frames"]
    mat = summary["_matching_frames"]
    rule = summary["decision_rule"]
    per = {r["match_id"]: r for r in summary["per_match"]}
    out = ["# Candidate recall (P3)", ""]
    out.append(
        "Generated by `python -m tracking_events.build_dataset`. Candidate recall = share of "
        "labelled events with at least one candidate within the tolerance (not one-to-one). "
        "Label matching rate = share of events that receive their own candidate in the "
        "one-to-one matching of `label_candidates` (unmatched events are end-to-end misses). "
        "*Raw* = event clock as delivered; *aligned* = per-period constant offset added to "
        "the event clock (player-aware estimate, see offsets below). Target: 95% of passes "
        "and shots within 0.5 s."
    )
    out += [
        "",
        f"Labelling tolerance used for `data/dataset.parquet`: {summary['tolerance_s']} s.",
        "",
    ]
    out += ["## Headline: passes and shots, all 7 matches", ""]
    rows = []
    for clock in ("raw", "aligned"):
        r = _recall_matrix(rec[clock], "pass+shot", TOLERANCES)["ALL"]
        rows.append(
            {
                "clock": clock,
                "measure": "candidate recall",
                **dict(zip([f"{t} s" for t in TOLERANCES], r, strict=True)),
            }
        )
    for clock in ("raw", "aligned"):
        r = _recall_matrix(mat[clock], "pass+shot", MATCHING_TOLERANCES)["ALL"]
        rows.append(
            {
                "clock": clock,
                "measure": "label matching rate (1:1)",
                "0.25 s": "",
                **dict(zip([f"{t} s" for t in MATCHING_TOLERANCES], r, strict=True)),
            }
        )
    out += [_md_table(pd.DataFrame(rows).fillna("")), ""]
    verdict = "TRIGGERED" if rule["triggered"] else "not triggered"
    out += [
        (
            f"**Tolerance decision rule** ({rule['rule']}): matching rate at 0.5 s = "
            f"{_pct(rule['matching_rate_pass_shot_0.5'])}, at 1.0 s = "
            f"{_pct(rule['matching_rate_pass_shot_1.0'])} -> {verdict}; recommended tolerance "
            f"{rule['recommended_tolerance_s']} s."
        ),
        "",
    ]

    out += ["## Passes and shots per match: candidate recall", ""]
    rows = []
    raw = _recall_matrix(rec["raw"], "pass+shot", TOLERANCES)
    al = _recall_matrix(rec["aligned"], "pass+shot", TOLERANCES)
    mr = _recall_matrix(mat["aligned"], "pass+shot", MATCHING_TOLERANCES)
    for mid in raw:
        n = per[mid]["n_candidates"] if mid in per else sum(r["n_candidates"] for r in per.values())
        rows.append(
            {
                "match": mid,
                "candidates": f"{n:,}",
                **{f"raw {t}s": v for t, v in zip(TOLERANCES, raw[mid], strict=True)},
                **{f"aligned {t}s": v for t, v in zip(TOLERANCES, al[mid], strict=True)},
                **{
                    f"1:1 aligned {t}s": v
                    for t, v in zip(MATCHING_TOLERANCES, mr[mid], strict=True)
                },
            }
        )
    out += [_md_table(pd.DataFrame(rows)), ""]

    out += ["## Per class, all matches", ""]
    rows = []
    for cls in REPORT_CLASSES:
        sub = rec["aligned"][
            (rec["aligned"]["match_id"] == "ALL") & (rec["aligned"]["label_name"] == cls)
        ]
        n_ev = int(sub["n_events"].iloc[0])
        r_raw = _recall_matrix(rec["raw"], cls, TOLERANCES)["ALL"]
        r_al = _recall_matrix(rec["aligned"], cls, TOLERANCES)["ALL"]
        m_al = _recall_matrix(mat["aligned"], cls, MATCHING_TOLERANCES)["ALL"]
        rows.append(
            {
                "class": cls,
                "events": f"{n_ev:,}",
                **{f"raw {t}s": v for t, v in zip(TOLERANCES, r_raw, strict=True)},
                **{f"aligned {t}s": v for t, v in zip(TOLERANCES, r_al, strict=True)},
                **{f"1:1 aligned {t}s": v for t, v in zip(MATCHING_TOLERANCES, m_al, strict=True)},
            }
        )
    out += [_md_table(pd.DataFrame(rows)), ""]

    out += ["## Clock offsets (seconds added to the event clock)", ""]
    out.append(
        "*Chosen*: per period, the offset on a -2..+2 s grid (0.04 s steps, ties towards 0) "
        "that maximises the number of passes with a candidate within the tolerance at which "
        "the passer is within 2 m of the ball. *Time only*: same without the passer check "
        "(pulled towards receptions). *Per match*: one player-aware offset for both halves. "
        "*10-min blocks*: the chosen estimate per 10-minute block (stability check). "
        "*Local range*: min..max of the slowly varying estimate (5-min half window, knots "
        "every minute), a diagnostic only."
    )
    out.append("")
    rows = []
    for mid, r in per.items():
        prof = pd.DataFrame(r["offset_profile"])
        blocks = (
            {
                p: " / ".join(f"{v:+.2f}" for v in g["best_offset_s"])
                for p, g in prof.groupby("period_id")
            }
            if len(prof)
            else {}
        )
        rows.append(
            {
                "match": mid,
                "chosen P1": f"{r['offsets_s'].get('1', 0.0):+.2f}",
                "chosen P2": f"{r['offsets_s'].get('2', 0.0):+.2f}",
                "time only P1/P2": f"{r['offsets_time_only_s'].get('1', 0.0):+.2f} / "
                f"{r['offsets_time_only_s'].get('2', 0.0):+.2f}",
                "per match": f"{r['offset_per_match_s']:+.2f}",
                "10-min blocks P1": blocks.get(1, ""),
                "10-min blocks P2": blocks.get(2, ""),
                "local range P1": "{:+.2f}..{:+.2f}".format(
                    *r["local_offset_range_s"].get("1", [0, 0])
                ),
                "local range P2": "{:+.2f}..{:+.2f}".format(
                    *r["local_offset_range_s"].get("2", [0, 0])
                ),
            }
        )
    out += [_md_table(pd.DataFrame(rows)), ""]

    out += ["## Diagnostics not used for the labels (passes and shots, all matches)", ""]
    out.append(
        "*Time-only offset*: per-period offset without the passer check. *Local offset*: "
        "slowly varying offset (in-sample; see the held-out check below). *Snapped*: each pass/shot moved to the strongest kick by its "
        "own player (player within 1.8 m of the ball, ball leaves at >= 5 m/s and is "
        f">= 2.5 m further away 0.6 s later) within {SNAP_WINDOW_S} s of the aligned time; "
        "events without such a kick keep the aligned time. Snapping is a per-event move "
        "of the label clock and is NOT used for the dataset."
    )
    out.append("")
    rows = []
    for clock, label in (
        ("aligned", "aligned (used)"),
        ("diag_aligned_time_only", "time-only offset"),
        ("diag_local_offset", "local offset"),
        ("diag_snapped", "snapped"),
    ):
        r = _recall_matrix(rec[clock], "pass+shot", TOLERANCES)["ALL"]
        rows.append(
            {
                "label clock": label,
                **{f"recall {t}s": v for t, v in zip(TOLERANCES, r, strict=True)},
            }
        )
    out += [_md_table(pd.DataFrame(rows)), ""]
    share = np.mean([r["snap_share_pass_shot"] for r in per.values()])
    out += [f"Share of passes and shots for which snapping found a kick: {_pct(share)}.", ""]
    if summary["clock_crossfit"]:
        out += ["### Held-out check of the clock models (passes, all matches)", ""]
        out.append(
            "Offsets fitted on every other pass (alternating in time) and scored on the "
            "remaining passes, both ways round. In-sample numbers flatter the more flexible "
            "models; this is the fair comparison."
        )
        out.append("")
        rows = [
            {
                "label clock": r["clock"],
                "held-out passes": f"{r['n_events']:,}",
                "recall 0.5 s": _pct(r["recall_0.5"]),
                "recall 1.0 s": _pct(r["recall_1.0"]),
            }
            for r in summary["clock_crossfit"]
        ]
        out += [_md_table(pd.DataFrame(rows)), ""]

    out += ["## Threshold trade-off (passes and shots, all matches, aligned clock)", ""]
    out.append(
        "*Kick recall*: share of the snapped kicks (tracking moments where the event's own "
        "player kicks the ball, see above) that have a candidate within 0.12 / 0.25 s; it "
        "measures the detector independently of the label timestamp noise."
    )
    out.append("")
    rows = []
    for s in summary["sweep"]:
        rows.append(
            {
                "setting": s["setting"],
                "candidates/match (mean)": f"{s['candidates_per_match_mean']:,.0f}",
                "max": f"{s['candidates_per_match_max']:,}",
                "recall 0.5 s": _pct(s["recall_pass_shot_0.5"]),
                "recall 1.0 s": _pct(s["recall_pass_shot_1.0"]),
                "kick recall 0.12 s": _pct(s["kick_recall_0.12"]),
                "kick recall 0.25 s": _pct(s["kick_recall_0.25"]),
            }
        )
    out += [_md_table(pd.DataFrame(rows)), ""]
    cfg = summary["candidate_config"]
    out += ["Chosen `CandidateConfig`: " + ", ".join(f"`{k}={v}`" for k, v in cfg.items()), ""]

    out += ["## Candidates and labels per match", ""]
    rows = []
    for mid, r in per.items():
        c = r["candidates_per_label"]
        e = r["events_per_class"]
        rows.append(
            {
                "match": mid,
                "candidates": f"{r['n_candidates']:,}",
                **{f"cand {k}": c.get(k, 0) for k in ("no_event", "pass", "shot", "other")},
                **{f"events {k}": e.get(k, 0) for k in ("pass", "shot", "other")},
                "merged co-timed": r["n_scoring_events_merged_into_cotimed"],
                "outside frames": r["n_scoring_events_outside_frame_range"],
            }
        )
    out += [_md_table(pd.DataFrame(rows)), ""]

    rs = summary["recall_by_restart_type"]
    if rs:
        out += ["## Passes and shots by restart type (aligned clock)", ""]
        out.append(
            "*Restart*: the nearest frame within -3..+5 s of the event at which the tracking "
            "feed switches the ball from dead to in play. *Lag*: restart time minus event time "
            "(positive = the event is logged before the ball is played). *Candidate at "
            "restart*: a candidate within 0.25 s of that frame."
        )
        out.append("")
        rows = [
            {
                "restart type": r["set_piece_type"],
                "events": r["n_events"],
                "recall 0.5 s": _pct(r["recall_0.5"]),
                "recall 1.0 s": _pct(r["recall_1.0"]),
                "with restart": _pct(r["share_with_restart_within_-3..+5s"]),
                "median lag (s)": f"{r['restart_lag_median_s']:+.2f}"
                if np.isfinite(r["restart_lag_median_s"])
                else "n/a",
                "candidate at restart": _pct(r["share_candidate_at_restart"]),
            }
            for r in rs
        ]
        out += [_md_table(pd.DataFrame(rows)), ""]
    ms = summary["misses_summary"]
    if ms.get("n"):
        out += [
            (
                f"## Misses: passes and shots without a candidate within "
                f"{summary['tolerance_s']} s (aligned clock)"
            ),
            "",
        ]
        out += [
            f"- {ms['n']} misses ({ms['by_class']}); by restart type: {ms['by_set_piece']}.",
            (
                f"- {ms['kick_found_within_3s']} have a kick by the event's own player within "
                f"{SNAP_WINDOW_S} s; for {ms['kick_found_and_candidate_at_kick']} of them a "
                "candidate sits at that kick (<= 0.25 s), i.e. the miss is timestamp noise "
                f"(median |kick - event| = {ms['kick_offset_abs_median_s']:.2f} s); "
                f"{ms['kick_found_no_candidate_at_kick']} have no candidate at the kick."
            ),
            (
                f"- {ms['no_kick_by_event_player_within_3s']} have no kick by the event's player "
                f"within {SNAP_WINDOW_S} s (timestamp far off, or a touch the kick rule does not "
                "see: blocked shots, soft touches, player not tracked)."
            ),
            f"- {ms['headers_or_aerial_at_kick']} of the found kicks are aerial (ball > 1.2 m).",
            f"- nearest candidate quantiles (s): {ms['nearest_candidate_s_quantiles']}",
            "",
        ]
    out += ["## Event type -> class", ""]
    m = pd.DataFrame(
        [
            {"event_type": k, "class": v or "(dropped)"}
            for k, v in summary["event_type_to_class"].items()
        ]
    )
    out += [_md_table(m), ""]
    return "\n".join(out)


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, list | tuple):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating | float):
        f = float(obj)
        return None if not np.isfinite(f) else round(f, 6)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if obj is pd.NA:
        return None
    return obj


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------


def load_dataset(data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(dataset, labelled events) as written by ``main``."""
    data_dir = Path(data_dir)
    return (
        pd.read_parquet(data_dir / "dataset.parquet"),
        pd.read_parquet(data_dir / "events_labelled.parquet"),
    )


def _setup_logging(log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(log_path, mode="w")):
        h.setFormatter(fmt)
        log.addHandler(h)
    log.propagate = False


def run(
    match_ids: Sequence[str] = MATCH_IDS,
    tolerance_s: float = TOLERANCE_S,
    with_features: bool = True,
    sweep: bool = True,
    data_dir: Path = DATA_DIR,
    results_dir: Path = RESULTS_DIR,
    config: CandidateConfig | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Build and write the dataset; matches are read from data_dir, outputs go to out_dir
    (default data_dir) and results_dir."""
    from tracking_events.data import load_match

    out_dir = Path(data_dir if out_dir is None else out_dir)

    cfg = config or CandidateConfig()
    if with_features and not _features_available():
        log.warning(
            "WARNING: features.FEATURE_NAMES is empty (P4 not available); "
            "writing the dataset WITHOUT feature columns"
        )
    tables, events, reports = [], [], []
    for mid in match_ids:
        match = load_match(mid, data_dir)
        table, ev, rep = process_match(match, cfg, tolerance_s, with_features, sweep)
        if with_features and not rep["features_added"]:
            log.warning(
                "WARNING: %s: features unavailable (NotImplementedError); no feature columns", mid
            )
        tables.append(table)
        events.append(ev)
        reports.append(rep)
        al = pd.DataFrame(rep["recall"]["aligned"])
        raw = pd.DataFrame(rep["recall"]["raw"])

        def r(df: pd.DataFrame, tol: float) -> float:
            s = df[np.isclose(df["tolerance_s"], tol) & (df["label_name"] == "pass+shot")]
            return float(s["n_matched"].iloc[0] / max(int(s["n_events"].iloc[0]), 1))

        log.info(
            "%s: %d candidates (%.1fs), offsets %s, pass+shot recall@0.5 raw %.1f%% "
            "aligned %.1f%%, @1.0 aligned %.1f%%, labels %s",
            mid,
            rep["n_candidates"],
            rep["seconds_candidates"],
            rep["offsets_s"],
            100 * r(raw, 0.5),
            100 * r(al, 0.5),
            100 * r(al, 1.0),
            rep["candidates_per_label"],
        )
        del match

    dataset = pd.concat(tables, ignore_index=True)
    ev_all = pd.concat(events, ignore_index=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset.to_parquet(out_dir / "dataset.parquet", index=False)
    ev_all.to_parquet(out_dir / "events_labelled.parquet", index=False)
    log.info(
        "wrote %s (%d rows, %d columns) and %s (%d events)",
        out_dir / "dataset.parquet",
        len(dataset),
        dataset.shape[1],
        out_dir / "events_labelled.parquet",
        len(ev_all),
    )

    summary = summarise(reports, tolerance_s, cfg)
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "candidate_recall.json").write_text(
        json.dumps(_jsonable(summary), indent=1, default=str)
    )
    md = render_markdown(summary)
    (results_dir / "candidate_recall.md").write_text(md)
    log.info(
        "wrote %s and %s",
        results_dir / "candidate_recall.json",
        results_dir / "candidate_recall.md",
    )
    _print_recall_table(summary)
    return summary


def _print_recall_table(summary: dict[str, Any]) -> None:
    rec = summary["_recall_frames"]
    mat = summary["_matching_frames"]
    raw = _recall_matrix(rec["raw"], "pass+shot", TOLERANCES)
    al = _recall_matrix(rec["aligned"], "pass+shot", TOLERANCES)
    mr = _recall_matrix(mat["aligned"], "pass+shot", MATCHING_TOLERANCES)
    log.info("Candidate recall for passes and shots (target 95% at 0.5 s)")
    log.info(
        "%-7s | %-23s | %-23s | %-15s",
        "match",
        "raw 0.25/0.5/1.0 s",
        "aligned 0.25/0.5/1.0 s",
        "1:1 aligned 0.5/1.0",
    )
    for mid in raw:
        log.info(
            "%-7s | %-23s | %-23s | %-15s",
            mid,
            " ".join(raw[mid]),
            " ".join(al[mid]),
            " ".join(mr[mid]),
        )
    rule = summary["decision_rule"]
    log.info(
        "Decision rule: 1:1 matching rate pass+shot @0.5 s = %s -> %s (recommended "
        "tolerance %.1f s)",
        _pct(rule["matching_rate_pass_shot_0.5"]),
        "TRIGGERED" if rule["triggered"] else "not triggered",
        rule["recommended_tolerance_s"],
    )


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--matches", default=",".join(MATCH_IDS), help="comma-separated match ids (default: all 7)"
    )
    ap.add_argument(
        "--tolerance",
        type=float,
        default=TOLERANCE_S,
        help="labelling tolerance in seconds (default schema.TOLERANCE_S)",
    )
    ap.add_argument("--no-features", action="store_true", help="skip P4 features")
    ap.add_argument("--no-sweep", action="store_true", help="skip the threshold trade-off")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    ap.add_argument("--log", type=Path, default=LOG_PATH)
    args = ap.parse_args(argv)
    _setup_logging(args.log)
    t0 = time.time()
    run(
        [m.strip() for m in args.matches.split(",") if m.strip()],
        args.tolerance,
        not args.no_features,
        not args.no_sweep,
        args.data_dir,
        args.results_dir,
    )
    log.info("done in %.0fs", time.time() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
