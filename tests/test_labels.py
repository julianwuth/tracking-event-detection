"""P3 labels: class mapping, clock offsets, one-to-one matching, recall."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tracking_events import labels as L
from tracking_events.schema import CLASS_TO_INT, EVENT_CLASSES, FPS, MATCH_IDS


def cands(times: list[float], period: int | list[int] = 1) -> pd.DataFrame:
    periods = [period] * len(times) if isinstance(period, int) else period
    t = np.asarray(times, dtype=float)
    return pd.DataFrame(
        {
            "match_id": "SYN",
            "period_id": periods,
            "frame_idx": np.round(t * FPS).astype(int) + 10_000 * (np.asarray(periods) - 1),
            "t": t,
        }
    )


def events(times: list[float], names: list[str], period: int | list[int] = 1) -> pd.DataFrame:
    periods = [period] * len(times) if isinstance(period, int) else period
    return pd.DataFrame(
        {
            "match_id": "SYN",
            "event_id": [f"e{i}" for i in range(len(times))],
            "period_id": periods,
            "t": np.asarray(times, dtype=float),
            "label_name": names,
        }
    )


def raw_events(times: list[float], types: list[str], period: int = 1) -> pd.DataFrame:
    t = np.asarray(times, dtype=float)
    return pd.DataFrame(
        {
            "event_id": [f"r{i}" for i in range(len(t))],
            "period_id": period,
            "t": t,
            "frame_idx": np.round(t * FPS).astype(int),
            "event_type": types,
            "team": "home",
            "player_id": None,
            "x": 0.0,
            "y": 0.0,
            "result": None,
            "set_piece_type": None,
        }
    )


# --------------------------------------------------------------------------- classes


def test_event_classes_basic() -> None:
    ev = raw_events([1, 2, 3, 4, 5], ["pass", "shot", "TacklingGame", "Delete", "ball_out"])
    assert list(L.event_classes(ev)) == ["pass", "shot", "other", None, None]
    assert {v for v in L.EVENT_TYPE_TO_CLASS.values() if v} == set(EVENT_CLASSES)


def test_unknown_type_maps_to_none_with_warning(caplog: pytest.LogCaptureFixture) -> None:
    ev = raw_events([1.0], ["SomethingNew"])
    with caplog.at_level("WARNING"):
        out = L.event_classes(ev)
    assert out.iloc[0] is None
    assert "SomethingNew" in caplog.text


@pytest.mark.skipif(not Path("data/J03WPY/events.parquet").exists(), reason="cache missing")
def test_mapping_covers_every_cached_event_type() -> None:
    types: set[str] = set()
    for mid in MATCH_IDS:
        p = Path("data") / mid / "events.parquet"
        if p.exists():
            types |= set(pd.read_parquet(p, columns=["event_type"])["event_type"].unique())
    missing = types - set(L.EVENT_TYPE_TO_CLASS)
    assert not missing, missing


# --------------------------------------------------------------------------- matching


def test_exact_hit_and_tolerance_edges() -> None:
    c = cands([10.0, 20.0, 30.0])
    e = events([10.0, 20.5, 30.52], ["pass", "pass", "pass"])
    out = L.label_candidates(c, e, 0.5)
    assert list(out["label_name"]) == ["pass", "pass", "no_event"]
    assert list(out["event_id"]) == ["e0", "e1", None]
    assert out["event_dt"].iloc[0] == 0.0
    assert out["event_dt"].iloc[1] == pytest.approx(-0.5)
    assert np.isnan(out["event_dt"].iloc[2])
    assert list(out["label"]) == [CLASS_TO_INT["pass"], CLASS_TO_INT["pass"], 0]


def test_two_events_one_candidate_priority() -> None:
    c = cands([10.0])
    # equal |dt|: shot beats pass beats other
    out = L.label_candidates(c, events([9.8, 10.2, 10.2], ["other", "pass", "shot"]), 0.5)
    assert out["label_name"].iloc[0] == "shot"
    out = L.label_candidates(c, events([9.8, 10.2], ["other", "pass"]), 0.5)
    assert out["label_name"].iloc[0] == "pass"
    # unequal |dt|: the nearer event wins regardless of class
    out = L.label_candidates(c, events([10.1, 10.3], ["other", "shot"]), 0.5)
    assert out["label_name"].iloc[0] == "other"


def test_two_candidates_one_event_nearest_wins() -> None:
    out = L.label_candidates(cands([10.0, 10.3]), events([10.2], ["pass"]), 0.5)
    assert list(out["label_name"]) == ["no_event", "pass"]


def test_matching_maximises_number_of_pairs() -> None:
    # nearest-first would give candidate 10.6 to event 10.45 (0.15 s) and leave event 11.0
    # without a candidate; the optimum matches both pairs
    c = cands([10.0, 10.6])
    e = events([10.45, 11.0], ["pass", "pass"])
    out = L.label_candidates(c, e, 0.5)
    assert list(out["event_id"]) == ["e0", "e1"]


def test_no_cross_period_matches() -> None:
    c = cands([10.0, 10.0], period=[1, 2])
    e = events([10.0], ["pass"], period=2)
    out = L.label_candidates(c, e, 0.5)
    assert list(out["label_name"]) == ["no_event", "pass"]
    assert out.loc[out["period_id"] == 2, "event_id"].iloc[0] == "e0"


def test_label_candidates_keeps_columns_and_order() -> None:
    c = cands([3.0, 1.0, 2.0])
    c["cand_x"] = [1, 2, 3]
    out = L.label_candidates(c, events([2.0], ["shot"]), 0.5)
    assert list(out["t"]) == [3.0, 1.0, 2.0]
    assert list(out["cand_x"]) == [1, 2, 3]
    assert list(out["label_name"]) == ["no_event", "no_event", "shot"]


def test_large_component_is_one_to_one() -> None:
    rng = np.random.default_rng(1)
    ct = np.sort(rng.uniform(0, 60, 200))
    et = np.sort(rng.uniform(0, 60, 120))
    out = L.label_candidates(cands(list(ct)), events(list(et), ["pass"] * 120), 0.5)
    m = out.dropna(subset=["event_id"])
    assert m["event_id"].is_unique
    assert (m["event_dt"].abs() <= 0.5 + 1e-9).all()
    # matching is maximum: compare with brute-force augmenting-path cardinality
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching

    adj = csr_matrix((np.abs(ct[:, None] - et[None, :]) <= 0.5).astype(int))
    best = (maximum_bipartite_matching(adj, perm_type="column") >= 0).sum()
    assert len(m) == best


# --------------------------------------------------------------------------- recall


def test_candidate_recall_known_values() -> None:
    c = cands([10.0, 20.0, 30.0])
    e = events([10.1, 10.2, 20.6, 30.0, 50.0], ["pass", "pass", "shot", "other", "pass"])
    r = L.candidate_recall(c, e, 0.5).set_index("label_name")
    assert list(r.index) == ["pass", "shot", "other", "all"]
    assert r.loc["pass", "n_events"] == 3 and r.loc["pass", "n_matched"] == 2
    assert r.loc["shot", "recall"] == 0.0
    assert r.loc["other", "recall"] == 1.0
    assert r.loc["all", "recall"] == pytest.approx(3 / 5)
    # one-to-one: the two passes near 10.0 share one candidate
    lab = L.label_candidates(c, e, 0.5)
    mr = L.matching_rate(lab, e).set_index("label_name")
    assert mr.loc["pass", "n_matched"] == 1
    assert mr.loc["all", "n_matched"] == 2


# --------------------------------------------------------------------------- clock


def test_estimate_time_offsets_recovers_shift() -> None:
    rng = np.random.default_rng(0)
    ct1 = np.sort(rng.uniform(0, 2000, 800))
    ct2 = np.sort(rng.uniform(0, 2000, 800))
    c = pd.concat([cands(list(ct1), 1), cands(list(ct2), 2)], ignore_index=True)
    # events are true touches, logged 1.0 s early in period 1 and 0.4 s late in period 2
    t1 = rng.choice(ct1, 300, replace=False) - 1.0 + rng.normal(0, 0.05, 300)
    t2 = rng.choice(ct2, 300, replace=False) + 0.4 + rng.normal(0, 0.05, 300)
    ev = pd.concat(
        [raw_events(list(t1), ["pass"] * 300, 1), raw_events(list(t2), ["pass"] * 300, 2)],
        ignore_index=True,
    )
    off = L.estimate_time_offsets(c, ev, tolerance_s=0.12)
    assert off[1] == pytest.approx(1.0, abs=0.041)
    assert off[2] == pytest.approx(-0.4, abs=0.041)
    one = L.estimate_time_offsets(c, ev, tolerance_s=0.12, per_period=False)
    assert one[1] == one[2]
    # slowly varying estimate is flat for a constant shift
    loc = L.estimate_local_offsets(c, ev, tolerance_s=0.12, half_window_s=400)
    _knots, vals = loc[1]
    assert np.all(np.abs(vals - 1.0) <= 0.081)


def test_offset_ties_go_towards_zero() -> None:
    c = cands([10.0])
    ev = raw_events([10.0], ["pass"])
    assert L.estimate_time_offsets(c, ev, tolerance_s=0.5) == {1: 0.0}


def test_labelled_events_applies_offsets_and_merges() -> None:
    ev = raw_events([1.0, 1.0, 2.0, 3.0, 50.0], ["recovery", "pass", "Delete", "shot", "pass"])
    frames = pd.DataFrame(
        {"frame_idx": np.arange(40 * FPS), "period_id": 1, "t": np.arange(40 * FPS) / FPS}
    )
    out = L.labelled_events(ev, "SYN", {1: -0.5}, frames)
    # Delete dropped, recovery merged into the co-timed pass, event at 50 s is outside frames
    assert list(out["event_type"]) == ["pass", "shot"]
    assert out["merged_event_ids"].iloc[0] == "r0"
    assert list(out["t_raw"]) == [1.0, 3.0]
    assert list(out["t"]) == pytest.approx([0.5, 2.5])
    assert list(out["frame_idx"]) == [round(0.5 * FPS), round(2.5 * FPS)]
    assert (out["match_id"] == "SYN").all()
    # a shift beyond the start clamps to the first frame of the period
    out2 = L.labelled_events(ev, "SYN", {1: -2.0}, frames)
    assert out2["frame_idx"].iloc[0] == 0
    # piecewise-linear offsets
    out3 = L.labelled_events(ev, "SYN", {1: (np.array([0.0, 4.0]), np.array([0.0, 1.0]))})
    assert list(out3["t"]) == pytest.approx([1.25, 3.75, 51.0])  # no frames: no range check


def test_offset_at() -> None:
    spec = {1: 0.5, 2: (np.array([0.0, 100.0]), np.array([-1.0, 1.0]))}
    got = L.offset_at(spec, np.array([1, 2, 2, 2, 3]), np.array([5.0, 0.0, 50.0, 500.0, 1.0]))
    assert list(got) == pytest.approx([0.5, -1.0, 0.0, 1.0, 0.0])
