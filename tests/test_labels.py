"""P3 labels: class mapping, clock offsets, one-to-one matching, recall."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tracking_events import labels as L
from tracking_events.schema import CLASS_TO_INT, EVENT_CLASSES, FPS, MATCH_IDS, MatchData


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


# --------------------------------------------------------------------------- synchronisation

SYN_N = 500  # frames per period (20 s)


def _sync_match(ball_periods: list[np.ndarray], players_periods: list[np.ndarray]) -> MatchData:
    """MatchData from per-period ball paths (n, 2) and player positions (n, n_players, 2)."""
    frames = []
    for p, b in enumerate(ball_periods, start=1):
        frames.append(
            pd.DataFrame(
                {
                    "period_id": p,
                    "t": np.arange(len(b)) / FPS,
                    "ball_x": b[:, 0],
                    "ball_y": b[:, 1],
                    "ball_z": 0.0,
                    "ball_alive": True,
                    "ball_owning_team": "home",
                }
            )
        )
    fr = pd.concat(frames, ignore_index=True)
    fr.insert(0, "frame_idx", np.arange(len(fr)))
    pxy = np.concatenate(players_periods).astype(np.float32)
    return MatchData(
        match_id="SYN",
        frames=fr,
        player_xy=pxy,
        player_ids=("P0", "P1"),
        player_team=np.array(["home", "away"]),
        events=pd.DataFrame(),
        meta={},
    )


def _path(vel_changes: dict[int, tuple[float, float]], n: int = SYN_N) -> np.ndarray:
    vel = np.zeros((n, 2))
    for f in sorted(vel_changes):
        vel[f:] = vel_changes[f]
    return np.vstack([np.zeros((1, 2)), np.cumsum(vel[:-1] / FPS, axis=0)])


def _sync_events(
    rows: list[tuple[str, int, float, str, str]], frames: pd.DataFrame
) -> pd.DataFrame:
    """Aligned labelled events from (event_id, period, t, label_name, player_id)."""
    ev = pd.DataFrame(rows, columns=["event_id", "period_id", "t", "label_name", "player_id"])
    raw = pd.DataFrame(
        {
            "event_id": ev["event_id"],
            "period_id": ev["period_id"],
            "t": ev["t"],
            "frame_idx": 0,
            "event_type": ev["label_name"].map(
                {"pass": "pass", "shot": "shot", "other": "TacklingGame"}
            ),
            "team": "home",
            "player_id": ev["player_id"],
            "x": np.nan,
            "y": np.nan,
            "result": None,
            "set_piece_type": None,
        }
    )
    return L.labelled_events(raw, "SYN", None, frames)


def _one_kick_match(kick_frame: int = 125, kicker: int = 0) -> MatchData:
    """Ball at rest, kicked at kick_frame (10 m/s along +x) by player `kicker`; the other
    player stands 20 m away."""
    ball = _path({kick_frame: (10.0, 0.0), kick_frame + 75: (0.0, 0.0)})
    p = np.zeros((SYN_N, 2, 2))
    p[:, kicker] = ball[kick_frame] - [0.4, 0.0]
    p[:, 1 - kicker] = ball[kick_frame] + [0.0, 20.0]
    return _sync_match([ball], [p])


def test_sync_moves_late_event_onto_kick() -> None:
    m = _one_kick_match(125)
    ev = _sync_events([("e0", 1, 125 / FPS + 1.2, "pass", "P0")], m.frames)
    out = L.synchronise_events(ev, m)
    r = out.iloc[0]
    assert bool(r["synced"])
    assert abs(r["frame_idx"] - 125) <= 1
    assert r["t"] == pytest.approx(r["frame_idx"] / FPS)
    assert r["t_aligned"] == pytest.approx(125 / FPS + 1.2)
    assert r["sync_shift_s"] == pytest.approx(r["t"] - r["t_aligned"])
    assert r["t_raw"] == pytest.approx(125 / FPS + 1.2)
    for c in ("match_id", "event_id", "period_id", "t", "t_raw", "t_aligned", "sync_shift_s"):
        assert c in out.columns


def test_sync_ignores_kick_by_other_player_and_other_class() -> None:
    m = _one_kick_match(125, kicker=1)  # P1 kicks, P0 is 20 m away
    ev = _sync_events([("e0", 1, 5.4, "pass", "P0"), ("e1", 1, 5.6, "other", "P1")], m.frames)
    out = L.synchronise_events(ev, m).set_index("event_id")
    assert not out["synced"].any()
    assert out.loc["e0", "t"] == pytest.approx(5.4) and out.loc["e0", "sync_shift_s"] == 0.0
    assert out.loc["e1", "t"] == pytest.approx(5.6)


def test_sync_no_kick_keeps_time() -> None:
    ball = _path({})  # ball never moves
    p = np.zeros((SYN_N, 2, 2))
    p[:, 1] = [30.0, 0.0]
    m = _sync_match([ball], [p])
    ev = _sync_events(
        [("e0", 1, 7.0, "shot", "P0"), ("e1", 1, 9.0, "pass", "NOT_TRACKED")], m.frames
    )
    out = L.synchronise_events(ev, m)
    assert not out["synced"].any()
    assert list(out["t"]) == pytest.approx([7.0, 9.0])
    assert (out["sync_shift_s"] == 0.0).all()


def test_sync_two_passes_same_player_two_kicks() -> None:
    # kick 1 at frame 125 (+x), kick 2 at frame 162 (redirect to +y) by the same player,
    # who stands at the ball for each kick
    ball = _path({125: (10.0, 0.0), 162: (0.0, 10.0), 240: (0.0, 0.0)})
    p = np.zeros((SYN_N, 2, 2))
    p[:144, 0] = ball[125] - [0.3, 0.0]
    p[144:, 0] = ball[162] + [0.3, 0.0]
    p[:, 1] = [-30.0, 30.0]
    m = _sync_match([ball], [p])
    k1, k2 = 125 / FPS, 162 / FPS
    # both logged 1.2 s late: the first event's nearest kick is the second kick
    ev = _sync_events(
        [("a", 1, k1 + 1.2, "pass", "P0"), ("b", 1, k2 + 1.2, "pass", "P0")], m.frames
    )
    out = L.synchronise_events(ev, m).set_index("event_id")
    assert out["synced"].all()
    assert abs(out.loc["a", "frame_idx"] - 125) <= 1
    assert abs(out.loc["b", "frame_idx"] - 162) <= 1
    assert out["frame_idx"].is_unique


def test_sync_one_kick_two_players_moves_only_one() -> None:
    m = _one_kick_match(125)
    pxy = m.player_xy.copy()
    pxy[:, 1] = pxy[:, 0] + np.array([0.0, 0.5], dtype=np.float32)  # P1 also at the ball
    m2 = MatchData(m.match_id, m.frames, pxy, m.player_ids, m.player_team, m.events, m.meta)
    ev = _sync_events(
        [("e0", 1, 125 / FPS + 0.3, "pass", "P0"), ("e1", 1, 125 / FPS + 1.0, "pass", "P1")],
        m2.frames,
    )
    out = L.synchronise_events(ev, m2).set_index("event_id")
    assert bool(out.loc["e0", "synced"]) and not bool(out.loc["e1", "synced"])
    assert out.loc["e1", "t"] == pytest.approx(125 / FPS + 1.0)


def test_sync_never_crosses_period_boundary() -> None:
    still = _path({})
    p1 = np.zeros((SYN_N, 2, 2))
    p1[:, 1] = [30.0, 0.0]
    kicked = _path({125: (10.0, 0.0), 200: (0.0, 0.0)})
    p2 = np.zeros((SYN_N, 2, 2))
    p2[:, 0] = kicked[125] - [0.3, 0.0]
    p2[:, 1] = [30.0, 0.0]
    m = _sync_match([still, kicked], [p1, p2])
    # an event in period 1 at the period-relative time of the period-2 kick
    ev = _sync_events(
        [("p1", 1, 125 / FPS + 0.5, "pass", "P0"), ("p2", 2, 125 / FPS + 0.5, "pass", "P0")],
        m.frames,
    )
    out = L.synchronise_events(ev, m).set_index("event_id")
    assert not bool(out.loc["p1", "synced"])
    assert out.loc["p1", "t"] == pytest.approx(125 / FPS + 0.5)
    assert bool(out.loc["p2", "synced"])
    assert out.loc["p2", "frame_idx"] >= SYN_N  # a period-2 frame


def test_sync_has_no_access_to_candidates(monkeypatch: pytest.MonkeyPatch) -> None:
    import inspect

    import tracking_events.candidates as C

    assert list(inspect.signature(L.synchronise_events).parameters) == [
        "events",
        "match",
        "window_s",
    ]
    m = _one_kick_match(125)
    ev = _sync_events([("e0", 1, 125 / FPS + 1.2, "pass", "P0")], m.frames)
    before = L.synchronise_events(ev, m)

    def boom(*_a: object, **_k: object) -> None:
        raise AssertionError("candidate detector used")

    monkeypatch.setattr(C, "find_candidates", boom)
    monkeypatch.setattr(C, "ball_kinematics", boom)
    after = L.synchronise_events(ev, m)
    pd.testing.assert_frame_equal(before, after)
    src = inspect.getsource(L)
    assert (
        "tracking_events.candidates" not in src
        and "cand_" not in src.split("def synchronise_events")[1].split("def ")[0]
    )


def test_labelled_events_sync_columns_default() -> None:
    ev = raw_events([1.0, 2.0], ["pass", "TacklingGame"])
    out = L.labelled_events(ev, "SYN", {1: 0.5})
    assert list(out["t_aligned"]) == pytest.approx(list(out["t"]))
    assert (out["sync_shift_s"] == 0.0).all() and not out["synced"].any()


# --------------------------------------------------------------------------- review fixes


def test_cotimed_passes_of_different_players_are_not_merged() -> None:
    ev = raw_events(
        [10.000, 10.016, 20.0, 20.0, 30.0, 30.02],
        ["pass"] * 2 + ["pass", "shot"] + ["pass", "TacklingGame"],
    )
    ev["player_id"] = ["A", "B", "C", "C", "D", None]
    out = L.labelled_events(ev, "SYN")
    # two players' passes 16 ms apart: both kept
    assert {"r0", "r1"} <= set(out["event_id"])
    # same player's pass and shot at the same instant: one touch, the shot is kept
    assert "r3" in set(out["event_id"]) and "r2" not in set(out["event_id"])
    assert out.set_index("event_id").loc["r3", "merged_event_ids"] == "r2"
    # an "other" event co-timed with a pass is still absorbed into it
    assert "r5" not in set(out["event_id"])
    assert out.set_index("event_id").loc["r4", "merged_event_ids"] == "r5"
    assert len(out) == 4


def test_cotimed_other_into_highest_priority_of_several_players() -> None:
    ev = raw_events([5.0, 5.0, 5.0], ["pass", "shot", "OtherBallAction"])
    ev["player_id"] = ["A", "B", "C"]
    out = L.labelled_events(ev, "SYN").set_index("event_id")
    assert list(out.index) == ["r0", "r1"]
    assert out.loc["r1", "merged_event_ids"] == "r2"  # shot is the highest priority
    assert out.loc["r0", "merged_event_ids"] == ""


def test_estimate_time_offsets_player_aware_recovers_shift() -> None:
    rng = np.random.default_rng(3)
    n = 250 * FPS  # 250 s, one period
    touches = np.sort(rng.choice(np.arange(50, n - 50, 60), 80, replace=False))
    decoys = touches - 25  # 1.0 s before each touch another player is at the ball
    fr = pd.DataFrame(
        {
            "frame_idx": np.arange(n),
            "period_id": 1,
            "t": np.arange(n) / FPS,
            "ball_x": 0.0,
            "ball_y": 0.0,
            "ball_z": 0.0,
            "ball_alive": True,
            "ball_owning_team": "home",
        }
    )
    pxy = np.full((n, 2, 2), 30.0, dtype=np.float32)
    pxy[touches, 0] = 0.5  # P0 at the ball only at its own touches
    pxy[decoys, 1] = 0.5  # P1 at the ball at the decoys
    m = MatchData("SYN", fr, pxy, ("P0", "P1"), np.array(["home", "away"]), pd.DataFrame(), {})
    frames = np.sort(np.concatenate([touches, decoys]))
    c = pd.DataFrame({"match_id": "SYN", "period_id": 1, "frame_idx": frames, "t": frames / FPS})
    # P0's passes are logged 0.6 s early (true offset +0.6 s), with small jitter
    t_ev = touches / FPS - 0.6 + rng.normal(0, 0.03, touches.size)
    ev = raw_events(list(t_ev), ["pass"] * touches.size)
    ev["player_id"] = "P0"
    off = L.estimate_time_offsets(c, ev, tolerance_s=0.12, match=m)
    assert off[1] == pytest.approx(0.6, abs=0.041)
    # with decoys 1 s before every touch the time-only estimate is ambiguous; the
    # player-aware one must not land on the decoys (offset -0.4)
    assert abs(off[1] + 0.4) > 0.2


def _brute_force_best(ct: np.ndarray, et: np.ndarray, prio: np.ndarray, tol: float) -> tuple:
    """Best (count, total |dt| on the 0.1 ms grid, total priority) over all matchings."""
    import itertools

    best = None
    options = [
        [None] + [j for j in range(ct.size) if abs(ct[j] - et[i]) <= tol + 1e-6]
        for i in range(et.size)
    ]
    for assign in itertools.product(*options):
        used = [a for a in assign if a is not None]
        if len(used) != len(set(used)):
            continue
        cnt = len(used)
        dt = sum(round(abs(ct[a] - et[i]) * 1e4) for i, a in enumerate(assign) if a is not None)
        pr = sum(int(prio[i]) for i, a in enumerate(assign) if a is not None)
        key = (-cnt, dt, pr)
        if best is None or key < best:
            best = key
    return best


def test_label_candidates_matches_brute_force_with_ties() -> None:
    rng = np.random.default_rng(7)
    names = np.array(["shot", "pass", "other"])
    for case in range(300):
        nc, ne = int(rng.integers(1, 6)), int(rng.integers(1, 6))
        # coarse grids make exact ties in |dt| common
        ct = np.sort(rng.integers(0, 12, nc) * 0.1)
        et = rng.integers(0, 24, ne) * 0.05
        lab = names[rng.integers(0, 3, ne)]
        tol = float(rng.choice([0.1, 0.2, 0.3]))
        c = cands(list(ct))
        c["frame_idx"] = np.arange(nc)  # unique keys even for equal times
        e = events(list(et), list(lab))
        out = L.label_candidates(c, e, tol)
        m = out.dropna(subset=["event_id"])
        assert m["event_id"].is_unique
        e_idx = {eid: i for i, eid in enumerate(e["event_id"])}
        prio = np.array([L.CLASS_PRIORITY[x] for x in lab])
        got = (
            -len(m),
            sum(
                round(abs(t - et[e_idx[i]]) * 1e4)
                for t, i in zip(m["t"], m["event_id"], strict=True)
            ),
            sum(int(prio[e_idx[i]]) for i in m["event_id"]),
        )
        assert (np.abs(m["event_dt"]) <= tol + 1e-6).all()
        assert got == _brute_force_best(ct, et, prio, tol), (case, ct, et, lab, tol)
