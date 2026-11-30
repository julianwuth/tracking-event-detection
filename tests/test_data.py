"""Tests for the P1 data layer.

Unit tests use small synthetic inputs and need no network. Integration tests run only for
matches already cached under data/ (``make data``).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tracking_events import data
from tracking_events.data import (
    RAW_EVENT_COLUMNS,
    RawTracking,
    build_match_data,
    count_frame_gaps,
    nearest_frame_idx,
    normalized_to_metres,
)
from tracking_events.schema import EVENT_COLUMNS, FPS, FRAME_COLUMNS, MATCH_IDS, MatchData

L, W = 105.0, 68.0


# ---------------------------------------------------------------------------
# synthetic fixtures
# ---------------------------------------------------------------------------


def _raw_tracking(n_per_period: int = 50, shuffle: bool = False) -> RawTracking:
    """Two periods. Players: home GK, home outfield, away GK, away outfield, home sub.

    Period 1: home stands in the right half (normalised x > 0.5) -> home attacks -x raw, so the
    data layer must rotate period 1. Period 2: home in the left half, no rotation needed.
    """
    n = 2 * n_per_period
    period = np.repeat([1, 2], n_per_period)
    frame_id = np.concatenate([10000 + np.arange(n_per_period), 100000 + np.arange(n_per_period)])
    t = np.concatenate([np.arange(n_per_period), np.arange(n_per_period)]) / FPS
    pxy = np.full((n, 5, 2), np.nan, dtype=np.float32)
    p1 = period == 1
    p2 = ~p1
    # period 1: home on the right (x > 0.5), away on the left
    pxy[p1, 0] = (0.95, 0.5)  # home GK near right goal
    pxy[p1, 1] = (0.75, 0.25)  # home outfield, upper half in kloppy (y down) = y > 0 in metres
    pxy[p1, 2] = (0.05, 0.5)  # away GK
    pxy[p1, 3] = (0.30, 0.60)
    # period 2: sides switched
    pxy[p2, 0] = (0.05, 0.5)
    pxy[p2, 1] = (0.25, 0.75)
    pxy[p2, 2] = (0.95, 0.5)
    pxy[p2, 3] = (0.70, 0.40)
    # substitute appears halfway through period 2
    late = np.flatnonzero(p2)[n_per_period // 2 :]
    pxy[late, 4] = (0.40, 0.50)
    ball = np.zeros((n, 3))
    ball[:, 0] = 0.5
    ball[:, 1] = 0.5
    ball[:, 2] = 0.1
    ball[p1, 0] = 0.75  # ball at the home outfield player's feet in period 1
    ball[p1, 1] = 0.25
    alive = np.ones(n, dtype=bool)
    alive[n_per_period - 5 : n_per_period] = False
    owning = np.array(["home"] * n, dtype=object)
    owning[:3] = None
    raw = RawTracking(
        frame_id=frame_id,
        period_id=period,
        t=t,
        ball_xyz=ball,
        ball_alive=alive,
        ball_owning_team=owning,
        player_xy=pxy,
        player_ids=["H_GK", "H_1", "A_GK", "A_1", "H_SUB"],
        player_team=["home", "home", "away", "away", "home"],
    )
    if shuffle:
        rng = np.random.default_rng(0)
        perm = rng.permutation(n)
        raw.frame_id = raw.frame_id[perm]
        raw.period_id = raw.period_id[perm]
        raw.t = raw.t[perm]
        raw.ball_xyz = raw.ball_xyz[perm]
        raw.ball_alive = raw.ball_alive[perm]
        raw.ball_owning_team = raw.ball_owning_team[perm]
        raw.player_xy = raw.player_xy[perm]
    return raw


def _raw_events() -> pd.DataFrame:
    rows = [
        # period 2 event listed first: output must be sorted by (period, t)
        ("e3", 2, 0.50, "shot", "home", "H_1", 0.25, 0.75, "GOAL", None),
        ("e1", 1, 0.41, "pass", "home", "H_1", 0.75, 0.25, "COMPLETE", "KICK_OFF"),
        ("e2", 1, 99.0, "ball_out", None, None, np.nan, np.nan, None, None),  # after period end
        ("e4", 2, -1.0, "TacklingGame", None, None, 0.5, 0.5, None, None),  # before period start
    ]
    return pd.DataFrame(rows, columns=list(RAW_EVENT_COLUMNS))


@pytest.fixture
def match() -> MatchData:
    return build_match_data("SYNTH", _raw_tracking(), _raw_events(), L, W, extra_meta={
        "home_team": "Home FC", "away_team": "Away FC"})


# ---------------------------------------------------------------------------
# pure helpers
# ---------------------------------------------------------------------------


def test_normalized_to_metres_corners() -> None:
    x, y = normalized_to_metres(np.array([0.0, 1.0, 0.5]), np.array([0.0, 1.0, 0.5]), L, W)
    np.testing.assert_allclose(x, [-L / 2, L / 2, 0.0])
    # kloppy y points down, ours up: normalised y=0 (top) is +W/2
    np.testing.assert_allclose(y, [W / 2, -W / 2, 0.0])


def test_nearest_frame_idx_same_period_and_ties() -> None:
    fp = np.array([1, 1, 1, 2, 2, 2])
    ft = np.array([0.0, 0.04, 0.08, 0.0, 0.04, 0.08])
    ep = np.array([1, 1, 1, 2, 2, 3])
    et = np.array([0.02, 0.05, 50.0, -3.0, 0.07, 0.0])
    out = nearest_frame_idx(fp, ft, ep, et)
    # tie at 0.02 -> earlier frame; 50 s snaps to the last frame of period 1, not period 2;
    # -3 s snaps to the first frame of period 2; unknown period -> -1
    np.testing.assert_array_equal(out, [0, 1, 2, 3, 5, -1])


def test_count_frame_gaps() -> None:
    fid = np.array([10, 11, 12, 15, 16, 100, 101, 103])
    per = np.array([1, 1, 1, 1, 1, 2, 2, 2])
    assert count_frame_gaps(fid, per) == (2, 3)


def test_reassign_periods_uses_wall_clock() -> None:
    starts = {1: 0.0, 2: 3720.0}
    ends = {1: 2800.0, 2: 6800.0}
    per = np.array([1, 2, 2, 2, 1])
    t = np.array([10.0, 5.0, -3653.0, -30.0, 2830.0])
    new_p, new_t = data.reassign_periods(per, t, starts, ends)
    # a period-2 event at -3653 s is a period-1 event at 67 s; small offsets stay put
    np.testing.assert_array_equal(new_p, [1, 2, 1, 2, 1])
    np.testing.assert_allclose(new_t, [10.0, 5.0, 67.0, -30.0, 2830.0])


def test_enum_value_handles_tuple_values() -> None:
    class Pos:
        value = ("Goalkeeper", "GK", None)

    assert data._enum_value(Pos()) == "Goalkeeper"
    assert data._enum_value(None) is None


def test_period_signs_need_home_positions() -> None:
    with pytest.raises(ValueError):
        data._period_signs(np.array([1, 1]), np.array([np.nan, np.nan]))


# ---------------------------------------------------------------------------
# build_match_data
# ---------------------------------------------------------------------------


def test_columns_and_time_base(match: MatchData) -> None:
    assert tuple(match.frames.columns) == FRAME_COLUMNS
    assert tuple(match.events.columns) == EVENT_COLUMNS
    np.testing.assert_array_equal(match.frames["frame_idx"], np.arange(match.n_frames))
    assert isinstance(match.frames.index, pd.RangeIndex)
    p1 = match.frames[match.frames["period_id"] == 1]
    np.testing.assert_allclose(np.diff(p1["t"]), 1 / FPS)
    assert match.frames["ball_alive"].dtype == bool
    assert match.frames["ball_owning_team"].iloc[0] is None
    assert match.meta["n_frame_gaps"] == 0


def test_shuffled_input_is_sorted() -> None:
    a = build_match_data("S", _raw_tracking(), _raw_events(), L, W)
    b = build_match_data("S", _raw_tracking(shuffle=True), _raw_events(), L, W)
    pd.testing.assert_frame_equal(a.frames, b.frames)
    np.testing.assert_array_equal(a.player_xy, b.player_xy)


def test_home_attacks_plus_x_in_both_periods(match: MatchData) -> None:
    per = match.frames["period_id"].to_numpy()
    home = match.player_team == "home"
    for p in (1, 2):
        xs = match.player_xy[per == p][:, home, 0]
        assert np.nanmean(xs) < 0, p
        xa = match.player_xy[per == p][:, ~home, 0]
        assert np.nanmean(xa) > 0, p
    signs = match.meta["orientation_checks"]["home_attack_sign_per_period"]
    assert signs == {"1": -1, "2": 1}
    assert match.meta["orientation_checks"]["goalkeepers"]["ok"]


def test_flip_is_a_rotation_not_a_mirror(match: MatchData) -> None:
    per = match.frames["period_id"].to_numpy()
    # home outfield player: raw normalised (0.75, 0.25) in period 1 -> unflipped (26.25, 17)
    # -> rotated (-26.25, -17)
    np.testing.assert_allclose(match.player_xy[per == 1][0, 1], [-26.25, -17.0], atol=1e-4)
    # period 2: (0.25, 0.75) -> (-26.25, -17), not rotated
    np.testing.assert_allclose(match.player_xy[per == 2][0, 1], [-26.25, -17.0], atol=1e-4)
    # ball follows the same transform
    f0 = match.frames.iloc[0]
    assert (f0.ball_x, f0.ball_y) == pytest.approx((-26.25, -17.0))


def test_events_converted_like_tracking(match: MatchData) -> None:
    ev = match.events
    assert list(ev["event_id"]) == ["e1", "e2", "e4", "e3"]  # sorted by (period, t)
    e1 = ev.set_index("event_id").loc["e1"]
    assert (e1.x, e1.y) == pytest.approx((-26.25, -17.0))  # same rotation as period-1 frames
    e3 = ev.set_index("event_id").loc["e3"]
    assert (e3.x, e3.y) == pytest.approx((-26.25, -17.0))
    fr = match.frames
    # nearest frame in the same period
    for _, e in ev.iterrows():
        assert fr.loc[e.frame_idx, "period_id"] == e.period_id
    assert ev.set_index("event_id").loc["e1", "frame_idx"] == 10  # t=0.41 -> frame at 0.40
    assert ev.set_index("event_id").loc["e2", "frame_idx"] == 49  # last frame of period 1
    assert ev.set_index("event_id").loc["e4", "frame_idx"] == 50  # first frame of period 2
    assert match.meta["n_events_outside_frames"] == 2
    assert ev.set_index("event_id").loc["e2", "team"] is None
    assert np.isnan(ev.set_index("event_id").loc["e2", "x"])


def test_substitute_is_nan_until_he_appears(match: MatchData) -> None:
    j = match.player_ids.index("H_SUB")
    per = match.frames["period_id"].to_numpy()
    assert np.isnan(match.player_xy[per == 1, j]).all()
    assert np.isfinite(match.player_xy[per == 2, j]).any()
    assert match.player_xy.dtype == np.float32
    assert match.player_xy.shape == (match.n_frames, 5, 2)


def test_event_location_check(match: MatchData) -> None:
    res = data.event_location_check(match)
    assert res["n"] == 2 and res["median_m"] == pytest.approx(0.0, abs=1e-3) and res["ok"]


def test_time_sync_finds_known_offset() -> None:
    raw = _raw_tracking(n_per_period=200)
    per = raw.period_id
    # ball sits at the passer's feet only at t = 2.0 s in period 1, elsewhere 20 m away
    raw.ball_xyz[per == 1, 0] = 0.95
    hit = np.flatnonzero((per == 1) & np.isclose(raw.t, 2.0))
    raw.ball_xyz[hit, 0] = 0.75
    raw.ball_xyz[hit, 1] = 0.25
    ev = pd.DataFrame(
        [("p1", 1, 1.6, "pass", "home", "H_1", 0.75, 0.25, "COMPLETE", None)],
        columns=list(RAW_EVENT_COLUMNS),
    )
    m = build_match_data("S", raw, ev, L, W)
    res = data.time_sync_diagnostic(m)
    assert res["n"] == 1
    assert res["best_offset_s"] == pytest.approx(0.4)
    assert res["median_m_at_best_offset"] == pytest.approx(0.0, abs=1e-3)
    assert res["median_m"] > 10


# ---------------------------------------------------------------------------
# cache round trip and summary
# ---------------------------------------------------------------------------


def test_cache_round_trip(match: MatchData, tmp_path: Path) -> None:
    data.write_cache(match, tmp_path)
    assert data.is_cached("SYNTH", tmp_path)
    assert not list(tmp_path.glob(".*tmp"))
    back = data.load_match("SYNTH", tmp_path)
    pd.testing.assert_frame_equal(back.frames, match.frames)
    pd.testing.assert_frame_equal(back.events, match.events)
    np.testing.assert_array_equal(back.player_xy, match.player_xy)
    assert back.player_ids == match.player_ids
    np.testing.assert_array_equal(back.player_team, match.player_team)
    assert back.frames["ball_owning_team"].iloc[0] is None
    assert back.events["team"].isna().sum() == 2
    assert all(v is None or isinstance(v, str) for v in back.events["player_id"])
    assert back.meta["pitch_length"] == L and back.meta["home_team"] == "Home FC"
    # parquet for tracking and events
    files = {p.name for p in (tmp_path / "SYNTH").iterdir()}
    assert {"frames.parquet", "player_xy.parquet", "events.parquet", "meta.json"} <= files


def test_load_missing_match_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        data.load_match("NOPE", tmp_path)


def test_download_is_noop_when_cached(match: MatchData, tmp_path: Path) -> None:
    data.write_cache(match, tmp_path)
    data.download_match("SYNTH", tmp_path)  # must not touch the network
    assert data.is_cached("SYNTH", tmp_path)


def test_summary_table_and_files(match: MatchData, tmp_path: Path) -> None:
    data.write_cache(match, tmp_path)
    df = data.summary_table(["SYNTH"], tmp_path)
    row = df.iloc[0]
    assert row["n_frames"] == 100 and row["n_frames_p1"] == 50 and row["n_frames_p2"] == 50
    assert row["n_frames_alive"] == 95
    assert row["n_events"] == 4 and row["pass"] == 1 and row["shot"] == 1
    assert row["share_ball_tracked"] == 1.0
    sync = data.time_sync_table(["SYNTH"], tmp_path)
    md = data.write_summary(df, sync, tmp_path / "results")
    assert "SYNTH" in md
    assert (tmp_path / "results" / "data_summary.json").exists()


# ---------------------------------------------------------------------------
# integration tests on the real cache
# ---------------------------------------------------------------------------

def _cached_ids() -> list[str]:
    on_disk = (
        {p.parent.name for p in data.DATA_DIR.glob("*/meta.json")} if data.DATA_DIR.exists() else set()
    )
    return sorted(set(MATCH_IDS) | on_disk)


CACHED = [m for m in _cached_ids() if data.is_cached(m, data.DATA_DIR)]


@pytest.mark.skipif(not CACHED, reason="no match cached under data/ (run `make data`)")
@pytest.mark.parametrize("match_id", _cached_ids())
def test_cached_match_contract(match_id: str) -> None:
    if not data.is_cached(match_id, data.DATA_DIR):
        pytest.skip(f"{match_id} not cached")
    m = data.load_match(match_id)
    fr, ev = m.frames, m.events
    assert tuple(fr.columns) == FRAME_COLUMNS
    assert tuple(ev.columns) == EVENT_COLUMNS
    np.testing.assert_array_equal(fr["frame_idx"].to_numpy(), np.arange(len(fr)))
    assert m.player_xy.shape == (len(fr), len(m.player_ids), 2)
    assert m.player_xy.dtype == np.float32
    assert len(m.player_team) == len(m.player_ids) == len(set(m.player_ids))
    assert set(m.player_team) == {"home", "away"}
    assert fr["ball_alive"].dtype == bool
    assert set(fr["ball_owning_team"].dropna()) <= {"home", "away"}
    assert set(ev["team"].dropna()) <= {"home", "away"}
    for key in ("pitch_length", "pitch_width", "fps", "home_team", "away_team"):
        assert key in m.meta
    # periods are contiguous blocks in order, 1/25 s spacing within a period
    per = fr["period_id"].to_numpy()
    assert np.all(np.diff(per) >= 0)
    for p in np.unique(per):
        dt = np.diff(fr.loc[per == p, "t"].to_numpy())
        assert np.median(dt) == pytest.approx(1 / FPS)
    # home attacks +x: home team in the left half at every kick-off, goalkeeper checks
    home = m.player_team == "home"
    for p in np.unique(per):
        start = np.flatnonzero(per == p)[:25]
        assert np.nanmean(m.player_xy[start][:, home, 0]) < 0
        assert np.nanmean(m.player_xy[start][:, ~home, 0]) > 0
    assert m.meta["orientation_checks"]["goalkeepers"]["ok"]
    assert m.meta["orientation_checks"]["event_vs_tracking"]["ok"]
    # events: sorted, nearest frame in the same period
    assert (ev["frame_idx"] >= 0).all()
    assert (fr["period_id"].to_numpy()[ev["frame_idx"].to_numpy()] == ev["period_id"]).all()
    # after the wall-clock period fix, passes and shots lie inside their period's frames, and
    # only half-time substitutions lie far outside (they happen between the periods)
    for p in np.unique(per):
        tf = fr.loc[per == p, "t"]
        pe = ev[ev["period_id"] == p]
        on_ball = pe[pe["event_type"].isin(["pass", "shot"])]
        assert on_ball["t"].between(tf.min() - 0.5, tf.max() + 0.5).all()
        far = pe[~pe["t"].between(tf.min() - 60, tf.max() + 60)]
        assert set(far["event_type"]) <= {"substitution"}, far
    order = ev.sort_values(["period_id", "t"], kind="stable").index
    assert list(order) == list(range(len(ev)))
    # coordinates within the pitch (with a margin for run-off areas)
    assert np.nanmax(np.abs(fr["ball_x"])) < m.pitch_length / 2 + 10
    assert np.nanmax(np.abs(fr["ball_y"])) < m.pitch_width / 2 + 10
