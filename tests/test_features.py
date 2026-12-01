"""P4 acceptance tests: features read only the [-2 s, +2 s] window of their own period,
never labels or annotated possession, and are finite, ordered and independent per row."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from tracking_events import features as features_module
from tracking_events.features import (
    BACK,
    BALL_ACCEL_CAP_MPS2,
    BALL_SPEED_CAP_MPS,
    FEATURE_DESCRIPTIONS,
    FEATURE_NAMES,
    FWD,
    NEXT_TOUCH_NONE_S,
    PLAYER_SPEED_CAP_MPS,
    build_features,
)
from tracking_events.schema import EVENT_COLUMNS, FPS, KEY_COLUMNS, MatchData

DT = 1.0 / FPS
REAL_MATCH = "J03WPY"


# ---------------------------------------------------------------------------
# synthetic matches
# ---------------------------------------------------------------------------


def _frames(period_lengths: tuple[int, ...]) -> pd.DataFrame:
    period = np.concatenate([np.full(n, p + 1) for p, n in enumerate(period_lengths)])
    t = np.concatenate([np.arange(n) * DT for n in period_lengths])
    n = len(period)
    return pd.DataFrame(
        {
            "frame_idx": np.arange(n),
            "period_id": period,
            "t": t,
            "ball_x": np.zeros(n),
            "ball_y": np.zeros(n),
            "ball_z": np.zeros(n),
            "ball_alive": np.ones(n, dtype=bool),
            "ball_owning_team": np.where(np.arange(n) % 2 == 0, "home", "away").astype(object),
        }
    )


def _events(rng: np.random.Generator, frames: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    rows = np.sort(rng.choice(len(frames), size=n, replace=False))
    return pd.DataFrame(
        {
            "event_id": [f"e{i}" for i in range(n)],
            "period_id": frames["period_id"].to_numpy()[rows],
            "t": frames["t"].to_numpy()[rows],
            "frame_idx": rows,
            "event_type": rng.choice(["pass", "shot", "TacklingGame"], size=n),
            "team": rng.choice(["home", "away"], size=n),
            "player_id": [f"p{i % 6}" for i in range(n)],
            "x": rng.uniform(-50, 50, n),
            "y": rng.uniform(-30, 30, n),
            "result": None,
            "set_piece_type": None,
        }
    )[list(EVENT_COLUMNS)]


def random_match(seed: int = 0, period_lengths: tuple[int, ...] = (400, 360)) -> MatchData:
    """Two periods, 3 + 3 players with substitutions (NaN gaps), a random smooth ball."""
    rng = np.random.default_rng(seed)
    frames = _frames(period_lengths)
    n = len(frames)
    vel = np.cumsum(rng.normal(0, 0.6, size=(n, 2)), axis=0) * 0.02
    kicks = rng.random(n) < 0.04
    vel[kicks] = rng.normal(0, 0.8, size=(kicks.sum(), 2))
    pos = np.clip(np.cumsum(vel, axis=0), [-50, -32], [50, 32])
    frames["ball_x"] = pos[:, 0]
    frames["ball_y"] = pos[:, 1]
    frames["ball_z"] = np.abs(rng.normal(0, 0.8, n))
    frames["ball_alive"] = (np.arange(n) // 37) % 5 != 0
    n_players = 6
    walk = np.cumsum(rng.normal(0, 0.15, size=(n, n_players, 2)), axis=0)
    start = rng.uniform(-10, 10, size=(1, n_players, 2))
    pxy = (start + walk).astype(np.float32)
    # players follow the ball loosely so that touches happen
    pxy[:, :2, :] = (pos[:, None, :] + 0.3 * walk[:, :2, :]).astype(np.float32)
    pxy[:150, 2, :] = np.nan  # home sub comes on at frame 150
    pxy[600:, 5, :] = np.nan  # away player sent off at frame 600
    pxy[395:405, 4, :] = np.nan  # short tracking gap across the period boundary
    return MatchData(
        match_id="SYN",
        frames=frames,
        player_xy=pxy,
        player_ids=tuple(f"p{i}" for i in range(n_players)),
        player_team=np.array(["home", "home", "home", "away", "away", "away"]),
        events=_events(rng, frames),
        meta={"pitch_length": 105.0, "pitch_width": 68.0, "fps": FPS},
    )


def candidates_for(match: MatchData, frame_idx: np.ndarray | list[int]) -> pd.DataFrame:
    fi = np.asarray(frame_idx, dtype=np.int64)
    f = match.frames
    return pd.DataFrame(
        {
            "match_id": match.match_id,
            "period_id": f["period_id"].to_numpy()[fi],
            "frame_idx": fi,
            "t": f["t"].to_numpy()[fi],
        }
    )


def period_edges(match: MatchData) -> list[int]:
    """Frames at and near both edges of every period."""
    out: list[int] = []
    for _, g in match.frames.groupby("period_id"):
        a, b = int(g["frame_idx"].min()), int(g["frame_idx"].max())
        out += [a, a + 1, a + 7, a + 49, a + 50, a + 51, b - 51, b - 50, b - 49, b - 7, b - 1, b]
    return out


def scramble_outside(match: MatchData, lo: int, hi: int, rng: np.random.Generator) -> MatchData:
    """Replace ALL tracking outside frames [lo, hi] with garbage (including NaN)."""
    n = match.n_frames
    out = np.ones(n, dtype=bool)
    out[max(lo, 0) : min(hi, n - 1) + 1] = False
    k = int(out.sum())
    frames = match.frames.copy()

    def junk(size: int | tuple[int, ...], scale: float) -> np.ndarray:
        g = rng.uniform(-scale, scale, size)
        g[rng.random(size) < 0.1] = np.nan
        return g

    frames.loc[out, "ball_x"] = junk(k, 80)
    frames.loc[out, "ball_y"] = junk(k, 80)
    frames.loc[out, "ball_z"] = junk(k, 30)
    frames.loc[out, "ball_alive"] = rng.random(k) < 0.5
    frames.loc[out, "ball_owning_team"] = rng.choice(["home", "away"], k)
    pxy = match.player_xy.copy()
    pxy[out] = junk((k, pxy.shape[1], 2), 80).astype(np.float32)
    return dataclasses.replace(match, frames=frames, player_xy=pxy)


def set_frame(match: MatchData, row: int, rng: np.random.Generator) -> MatchData:
    """Change ball and players at a single frame."""
    frames = match.frames.copy()
    frames.loc[row, ["ball_x", "ball_y", "ball_z"]] = rng.uniform(5, 30, 3)
    frames.loc[row, "ball_alive"] = not bool(frames.loc[row, "ball_alive"])
    pxy = match.player_xy.copy()
    pxy[row] = rng.uniform(-40, 40, pxy[row].shape).astype(np.float32)
    return dataclasses.replace(match, frames=frames, player_xy=pxy)


def assert_same(a: pd.DataFrame, b: pd.DataFrame) -> None:
    pd.testing.assert_frame_equal(a, b, check_exact=True)


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def syn() -> MatchData:
    return random_match()


@pytest.fixture(scope="module")
def syn_cands(syn: MatchData) -> pd.DataFrame:
    fi = np.unique(np.r_[np.arange(0, syn.n_frames, 7), period_edges(syn)])
    return candidates_for(syn, fi)


@pytest.fixture(scope="module")
def syn_feats(syn: MatchData, syn_cands: pd.DataFrame) -> pd.DataFrame:
    return build_features(syn, syn_cands)


@pytest.fixture(scope="module")
def real() -> MatchData:
    from tracking_events.data import is_cached, load_match

    if not is_cached(REAL_MATCH):
        pytest.skip(f"match {REAL_MATCH} is not cached under data/")
    return load_match(REAL_MATCH)


@pytest.fixture(scope="module")
def real_cands(real: MatchData) -> pd.DataFrame:
    fi = np.unique(np.r_[np.arange(0, real.n_frames, 40), period_edges(real)])
    return candidates_for(real, fi)


@pytest.fixture(scope="module")
def real_feats(real: MatchData, real_cands: pd.DataFrame) -> pd.DataFrame:
    return build_features(real, real_cands)


# ---------------------------------------------------------------------------
# window (acceptance check)
# ---------------------------------------------------------------------------


def _window_check(match: MatchData, cands: pd.DataFrame, feats: pd.DataFrame, rows: list[int]):
    rng = np.random.default_rng(7)
    for i in rows:
        fi = int(cands["frame_idx"].iloc[i])
        garbled = scramble_outside(match, fi - BACK, fi + FWD, rng)
        got = build_features(garbled, cands.iloc[[i]])
        assert_same(got, feats.iloc[[i]])


def test_window_synthetic_many_candidates(syn, syn_cands, syn_feats):
    edges = set(period_edges(syn))
    rows = [i for i, fi in enumerate(syn_cands["frame_idx"]) if fi in edges]
    rows += list(range(0, len(syn_cands), 5))
    assert len(rows) > 30
    _window_check(syn, syn_cands, syn_feats, sorted(set(rows)))


def test_window_real_match(real, real_cands, real_feats):
    edges = set(period_edges(real))
    rows = [i for i, fi in enumerate(real_cands["frame_idx"]) if fi in edges]
    rows += list(np.linspace(0, len(real_cands) - 1, 12).astype(int))
    _window_check(real, real_cands, real_feats, sorted(set(rows)))


@pytest.mark.parametrize("which", ["syn", "real"])
def test_window_boundary_is_tight(which, request):
    """A frame at +51 / -51 changes nothing; a frame at +50 or -50 does change something."""
    match: MatchData = request.getfixturevalue(which)
    rng = np.random.default_rng(3)
    # mid-period candidates of period 1, far from both edges
    p1_end = int(match.frames.loc[match.frames["period_id"] == 1, "frame_idx"].max())
    for fi in (120, 200, p1_end - 120):
        cand = candidates_for(match, [fi])
        base = build_features(match, cand)
        for off in (BACK + 1, -(BACK + 1)):
            assert_same(build_features(set_frame(match, fi + off, rng), cand), base)
        for off in (FWD, -BACK):
            changed = build_features(set_frame(match, fi + off, rng), cand)
            diff = (changed.to_numpy() != base.to_numpy())[0]
            assert diff.any(), f"changing offset {off} changed nothing (vacuous window test)"


def test_other_period_never_read(syn, syn_cands, syn_feats):
    rng = np.random.default_rng(11)
    period = syn.frames["period_id"].to_numpy()
    for p in (1, 2):
        rows_p = np.flatnonzero(period == p)
        garbled = scramble_outside(syn, int(rows_p.min()), int(rows_p.max()), rng)
        mask = (syn_cands["period_id"] == p).to_numpy()
        assert_same(build_features(garbled, syn_cands[mask]), syn_feats[mask])


def test_other_period_never_read_real(real, real_cands, real_feats):
    rng = np.random.default_rng(12)
    edges = set(period_edges(real))
    mask = real_cands["frame_idx"].isin(edges).to_numpy()
    period = real.frames["period_id"].to_numpy()
    for p in (1, 2):
        rows_p = np.flatnonzero(period == p)
        garbled = scramble_outside(real, int(rows_p.min()), int(rows_p.max()), rng)
        m = mask & (real_cands["period_id"] == p).to_numpy()
        assert m.sum() >= 10
        assert_same(build_features(garbled, real_cands[m]), real_feats[m])


# ---------------------------------------------------------------------------
# no labels, no annotated possession
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("which", ["syn", "real"])
def test_labels_and_possession_flag_not_read(which, request):
    match: MatchData = request.getfixturevalue(which)
    cands = request.getfixturevalue(f"{which}_cands")
    feats = request.getfixturevalue(f"{which}_feats")
    rng = np.random.default_rng(5)
    empty = match.events.iloc[0:0]
    shuffled = match.events.sample(frac=1.0, random_state=1).reset_index(drop=True)
    shuffled["event_type"] = rng.permutation(shuffled["event_type"].to_numpy())
    shuffled["frame_idx"] = rng.permutation(shuffled["frame_idx"].to_numpy())
    frames = match.frames.copy()
    frames["ball_owning_team"] = rng.choice(
        np.array(["home", "away", None], dtype=object), len(frames)
    )
    for variant in (
        dataclasses.replace(match, events=empty),
        dataclasses.replace(match, events=shuffled),
        dataclasses.replace(match, frames=frames),
        dataclasses.replace(match, frames=frames.drop(columns=["ball_owning_team"]), events=empty),
    ):
        assert_same(build_features(variant, cands), feats)


def test_identity_columns_not_used(syn, syn_cands, syn_feats):
    """t, player ids and the match id carry no information into the features."""
    cands = syn_cands.copy()
    cands["t"] = 1e6
    renamed = dataclasses.replace(syn, player_ids=tuple(f"x{i}" for i in range(6)))
    assert_same(build_features(renamed, cands), syn_feats)
    frames = syn.frames.copy()
    frames["t"] = -5.0
    assert_same(build_features(dataclasses.replace(syn, frames=frames), syn_cands), syn_feats)
    for name in FEATURE_NAMES:
        assert not any(bad in name for bad in ("match_id", "frame_idx", "period", "owning"))


# ---------------------------------------------------------------------------
# shape, order, finiteness, independence
# ---------------------------------------------------------------------------


def test_feature_names_and_descriptions():
    assert 25 <= len(FEATURE_NAMES) <= 40
    assert len(set(FEATURE_NAMES)) == len(FEATURE_NAMES)
    assert list(FEATURE_DESCRIPTIONS) == list(FEATURE_NAMES)
    assert all(isinstance(v, str) and v for v in FEATURE_DESCRIPTIONS.values())
    assert not set(FEATURE_NAMES) & set(KEY_COLUMNS)
    for required in (
        "same_player_nearest_1s",
        "same_team_nearest_1s",
        "same_player_nearest_2s",
        "same_team_nearest_2s",
        "ball_speed_after",
        "ball_speed_to_goal_after",
        "goal_dist",
    ):
        assert required in FEATURE_NAMES


@pytest.mark.parametrize("which", ["syn", "real"])
def test_finite_and_shape(which, request):
    cands = request.getfixturevalue(f"{which}_cands")
    feats = request.getfixturevalue(f"{which}_feats")
    assert list(feats.columns) == list(FEATURE_NAMES)
    assert feats.index.equals(cands.index)
    assert (feats.dtypes == np.float64).all()
    assert np.isfinite(feats.to_numpy()).all()


def test_order_shuffle_duplicates_and_custom_index(syn, syn_cands, syn_feats):
    perm = np.random.default_rng(0).permutation(len(syn_cands))
    shuffled = syn_cands.iloc[perm]
    assert_same(build_features(syn, shuffled), syn_feats.iloc[perm])

    dup = pd.concat([syn_cands.iloc[:10], syn_cands.iloc[3:6], syn_cands.iloc[:2]])
    got = build_features(syn, dup)
    assert got.index.equals(dup.index)
    assert_same(got, pd.concat([syn_feats.iloc[:10], syn_feats.iloc[3:6], syn_feats.iloc[:2]]))

    custom = syn_cands.iloc[:20].copy()
    custom.index = [f"c{i}" for i in range(20)][::-1]
    got = build_features(syn, custom)
    assert list(got.index) == list(custom.index)
    np.testing.assert_array_equal(got.to_numpy(), syn_feats.iloc[:20].to_numpy())


def test_empty_candidates(syn, syn_cands):
    got = build_features(syn, syn_cands.iloc[0:0])
    assert got.shape == (0, len(FEATURE_NAMES))
    assert list(got.columns) == list(FEATURE_NAMES)
    assert (got.dtypes == np.float64).all()


def test_independence_alone_vs_together(syn, syn_cands, syn_feats):
    for i in range(0, len(syn_cands), 9):
        assert_same(build_features(syn, syn_cands.iloc[[i]]), syn_feats.iloc[[i]])
    # also against a different subset and a single large block spanning chunks
    sub = syn_cands.iloc[::3]
    assert_same(build_features(syn, sub), syn_feats.iloc[::3])


def test_independence_across_chunks(real, real_cands, real_feats):
    """Rows near chunk boundaries (1024) agree with single-row computation."""
    for i in (0, 1023, 1024, 1025, 2047, 2048, len(real_cands) - 1):
        assert_same(build_features(real, real_cands.iloc[[i]]), real_feats.iloc[[i]])


def test_deterministic(syn, syn_cands, syn_feats):
    assert_same(build_features(syn, syn_cands), syn_feats)


def test_input_validation(syn, syn_cands):
    bad = syn_cands.iloc[:3].copy()
    bad["period_id"] = 3 - bad["period_id"]
    with pytest.raises(ValueError):
        build_features(syn, bad)
    bad = syn_cands.iloc[:3].copy()
    bad["match_id"] = "OTHER"
    with pytest.raises(ValueError):
        build_features(syn, bad)
    bad = syn_cands.iloc[:3].copy()
    bad["frame_idx"] = syn.n_frames + 5
    with pytest.raises(ValueError):
        build_features(syn, bad)


# ---------------------------------------------------------------------------
# known values on hand-built situations
# ---------------------------------------------------------------------------

C = 150  # candidate frame (period 1 has 300 frames)


def scene(
    ball: np.ndarray,
    players: dict[str, tuple[str, np.ndarray]],
    alive: np.ndarray | None = None,
    z: np.ndarray | None = None,
) -> MatchData:
    """Two periods of 300 frames. ``ball`` is (600, 2); players map id -> (team, (600, 2))."""
    frames = _frames((300, 300))
    frames["ball_x"] = ball[:, 0]
    frames["ball_y"] = ball[:, 1]
    if z is not None:
        frames["ball_z"] = z
    if alive is not None:
        frames["ball_alive"] = alive
    ids = tuple(players)
    pxy = np.stack([players[p][1] for p in ids], axis=1).astype(np.float32)
    return MatchData(
        match_id="SCENE",
        frames=frames,
        player_xy=pxy,
        player_ids=ids,
        player_team=np.array([players[p][0] for p in ids]),
        events=_events(np.random.default_rng(0), frames, 5),
        meta={"pitch_length": 105.0, "pitch_width": 68.0},
    )


def kink(v_before: tuple[float, float], v_after: tuple[float, float], at: int = C) -> np.ndarray:
    """Ball path through (0, 0) at frame ``at`` with constant velocities before / after."""
    k = (np.arange(600) - at) * DT
    vb, va = np.array(v_before), np.array(v_after)
    return np.where(k[:, None] <= 0, k[:, None] * vb, k[:, None] * va)


def still(x: float, y: float) -> np.ndarray:
    return np.tile(np.array([x, y], dtype=float), (600, 1))


def one(match: MatchData, fi: int = C) -> pd.Series:
    return build_features(match, candidates_for(match, [fi])).iloc[0]


def test_speed_and_direction_change_90_degrees():
    m = scene(kink((10.0, 0.0), (0.0, 5.0)), {"a": ("home", still(0.5, 0.0))})
    f = one(m)
    assert f["ball_speed_before"] == pytest.approx(10.0)
    assert f["ball_speed_after"] == pytest.approx(5.0)
    assert f["ball_direction_change_deg"] == pytest.approx(90.0)
    assert f["ball_accel_peak"] > 0
    assert f["ball_speed_peak_after_1s"] == pytest.approx(5.0)


def test_straight_line_has_no_direction_change_or_acceleration():
    m = scene(kink((8.0, 6.0), (8.0, 6.0)), {"a": ("home", still(0.5, 0.0))})
    f = one(m)
    assert f["ball_speed_before"] == pytest.approx(10.0)
    assert f["ball_speed_after"] == pytest.approx(10.0)
    assert f["ball_direction_change_deg"] == pytest.approx(0.0, abs=1e-6)
    assert f["ball_accel_peak"] == pytest.approx(0.0, abs=1e-6)
    assert f["ball_displacement_2s"] == pytest.approx(20.0)


def test_nearest_player_and_opponent_distances():
    ball = still(10.0, 5.0)
    m = scene(
        ball,
        {
            "h1": ("home", still(11.5, 5.0)),
            "h2": ("home", still(10.0, 7.5)),
            "a1": ("away", still(10.0, 1.0)),
            "a2": ("away", np.full((600, 2), np.nan)),  # not on the pitch
        },
    )
    f = one(m)
    assert f["nearest_player_dist"] == pytest.approx(1.5)
    assert f["nearest_player_is_home"] == 1.0
    assert f["nearest_opponent_dist"] == pytest.approx(4.0)
    assert f["n_players_within_3m"] == 2.0
    assert f["n_opponents_within_5m"] == 1.0
    assert f["nearest_player_speed"] == pytest.approx(0.0)


def test_nearest_player_speed():
    k = (np.arange(600) - C) * DT
    runner = np.stack([1.0 + 6.0 * k, np.zeros(600)], axis=1)
    m = scene(still(0.0, 0.0), {"r": ("away", runner), "far": ("home", still(30.0, 0.0))})
    f = one(m)
    assert f["nearest_player_speed"] == pytest.approx(6.0, rel=1e-5)
    assert f["nearest_player_is_home"] == 0.0


def test_same_player_after_1s_true_for_a_dribble():
    k = (np.arange(600) - C) * DT
    ball = np.stack([3.0 * k, np.zeros(600)], axis=1)
    dribbler = ball + np.array([0.4, 0.0])
    m = scene(
        ball,
        {"d": ("home", dribbler), "mate": ("home", still(20, 10)), "foe": ("away", still(-20, 10))},
    )
    f = one(m)
    assert f["same_player_nearest_1s"] == 1.0
    assert f["same_team_nearest_1s"] == 1.0
    assert f["same_player_nearest_2s"] == 1.0
    assert f["nearest_player_dist_1s"] == pytest.approx(0.4, abs=1e-5)
    assert f["next_other_touch_teammate"] == 0.0
    assert f["next_other_touch_opponent"] == 0.0
    assert f["next_other_touch_time_s"] == NEXT_TOUCH_NONE_S


def test_pass_to_teammate_then_interception():
    """Ball passed from A (home, at the origin) to B (home, 10 m away) in 0.8 s."""
    k = np.arange(600) - C
    x = np.clip(k, 0, 20) * 0.5  # 12.5 m/s for 20 frames, then stops at B
    ball = np.stack([x, np.zeros(600)], axis=1)
    m = scene(
        ball,
        {
            "A": ("home", still(-0.5, 0.0)),
            "B": ("home", still(10.5, 0.0)),
            "C": ("away", still(0.0, 15.0)),
        },
    )
    f = one(m)
    assert f["same_player_nearest_1s"] == 0.0
    assert f["same_team_nearest_1s"] == 1.0
    assert f["same_team_nearest_2s"] == 1.0
    assert f["next_other_touch_teammate"] == 1.0
    assert f["next_other_touch_opponent"] == 0.0
    # B is within 1.5 m once the ball reaches x >= 9.0, i.e. 18 frames after the kick
    assert f["next_other_touch_time_s"] == pytest.approx(18 * DT)
    assert f["ball_speed_after"] == pytest.approx(12.5)

    # same pass, but B is an opponent: possession changes
    m2 = scene(
        ball,
        {
            "A": ("home", still(-0.5, 0.0)),
            "B": ("away", still(10.5, 0.0)),
            "C": ("away", still(0.0, 15.0)),
        },
    )
    f2 = one(m2)
    assert f2["same_team_nearest_1s"] == 0.0
    assert f2["next_other_touch_opponent"] == 1.0
    assert f2["next_other_touch_teammate"] == 0.0


def test_goal_distance_and_direction_home_vs_away():
    ball = still(40.0, 0.0)
    home = one(scene(ball, {"h": ("home", still(40.5, 0.0)), "a": ("away", still(30.0, 0))}))
    away = one(scene(ball, {"h": ("home", still(30.0, 0.0)), "a": ("away", still(40.5, 0))}))
    assert home["goal_dist"] == pytest.approx(12.5)
    assert away["goal_dist"] == pytest.approx(92.5)
    assert home["ball_x_attacking"] == pytest.approx(40.0)
    assert away["ball_x_attacking"] == pytest.approx(-40.0)
    assert home["goal_angle_deg"] == pytest.approx(np.degrees(2 * np.arctan(3.66 / 12.5)))
    assert away["goal_angle_deg"] == pytest.approx(np.degrees(2 * np.arctan(3.66 / 92.5)))


def test_speed_towards_goal_sign():
    k = (np.arange(600) - C) * DT
    ball = np.stack([20.0 + np.where(k > 0, 20.0 * k, 0.0), np.zeros(600)], axis=1)  # shot to +x
    home = one(scene(ball, {"h": ("home", still(19.5, 0.0)), "a": ("away", still(0.0, 20))}))
    away = one(scene(ball, {"h": ("home", still(0.0, 20.0)), "a": ("away", still(19.5, 0))}))
    assert home["ball_speed_to_goal_after"] == pytest.approx(20.0)
    assert away["ball_speed_to_goal_after"] == pytest.approx(-20.0)
    assert home["ball_heading_to_goal_deg"] == pytest.approx(0.0, abs=1e-6)
    assert away["ball_heading_to_goal_deg"] == pytest.approx(180.0)
    # within 2 s the ball reaches the home team's attacked goal line (x = 52.5) and beyond
    assert home["goal_dist_min_after"] < 1.0
    assert away["goal_dist_min_after"] == pytest.approx(away["goal_dist"])


def test_ball_alive_flags_and_height():
    alive = np.ones(600, dtype=bool)
    alive[C + 30] = False
    alive[C - 25 : C] = False
    z = np.zeros(600)
    z[C + 10] = 4.0
    m = scene(still(0.0, 0.0), {"a": ("home", still(1.0, 0.0))}, alive=alive, z=z)
    f = one(m)
    assert f["ball_alive"] == 1.0
    assert f["ball_alive_frac_before"] == pytest.approx(0.5)
    assert f["ball_goes_dead_within_2s"] == 1.0
    assert f["ball_z"] == 0.0
    assert f["ball_z_max_after_2s"] == 4.0
    # at C + 80 the dead frame C + 30 is exactly 2 s back: inside the history window
    g = one(m, C + 80)
    assert g["ball_goes_dead_within_2s"] == 0.0
    assert g["ball_alive_frac_before"] == pytest.approx(49 / 50)


def test_period_edge_clamps_instead_of_crossing():
    """At the last frame of period 1 the ball is frozen (edge padding), not read from period 2."""
    k = (np.arange(600) - 299) * DT
    ball = np.stack([10.0 * k, np.zeros(600)], axis=1)
    ball[300:] = [[40.0, 30.0]]  # period 2 elsewhere entirely
    m = scene(ball, {"a": ("home", still(0.0, 0.5))})
    last = one(m, 299)
    assert last["ball_speed_before"] == pytest.approx(10.0)
    assert last["ball_speed_after"] == 0.0
    assert last["ball_displacement_2s"] == 0.0
    first = one(m, 300)
    assert first["ball_speed_before"] == 0.0
    assert np.isfinite(
        build_features(m, candidates_for(m, [0, 1, 298, 299, 300, 599])).to_numpy()
    ).all()


def test_no_player_on_pitch_is_finite():
    m = scene(still(0.0, 0.0), {"a": ("home", np.full((600, 2), np.nan))})
    f = one(m)
    assert np.isfinite(f.to_numpy()).all()
    assert f["same_player_nearest_1s"] == 0.0
    assert f["nearest_player_dist"] == 100.0


def test_nan_ball_is_filled_within_window():
    ball = still(5.0, 2.0)
    ball[C - 3 : C + 4] = np.nan
    m = scene(ball, {"a": ("home", still(5.0, 3.0))})
    f = one(m)
    assert np.isfinite(f.to_numpy()).all()
    assert f["nearest_player_dist"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# real match sanity (part of the acceptance check)
# ---------------------------------------------------------------------------


def test_real_match_table(real_cands, real_feats):
    assert len(real_feats) >= 3000
    assert np.isfinite(real_feats.to_numpy()).all()
    constant = [c for c in FEATURE_NAMES if real_feats[c].nunique() <= 1]
    assert not constant, constant
    # plausibility: most touches have a player near the ball, both teams appear
    assert 0.2 < real_feats["nearest_player_is_home"].mean() < 0.8
    assert real_feats["nearest_player_dist"].median() < 5.0


# ---------------------------------------------------------------------------
# zero-length velocity chords (review defect D1)
# ---------------------------------------------------------------------------

QUADRANTS = [(3.0, 4.0), (-3.0, 4.0), (-3.0, -4.0), (3.0, -4.0)]


@pytest.mark.parametrize("team", ["home", "away"])
@pytest.mark.parametrize("v_after", QUADRANTS)
def test_direction_change_zero_when_still_before_kick(v_after, team):
    """Restart kick: ball still before, moving after, in any quadrant -> exactly 0 deg."""
    m = scene(kink((0.0, 0.0), v_after), {"a": (team, still(0.0, 0.5))})
    f = one(m)
    assert f["ball_speed_before"] == 0.0
    assert f["ball_speed_after"] == pytest.approx(5.0)
    assert f["ball_direction_change_deg"] == 0.0


@pytest.mark.parametrize("team", ["home", "away"])
@pytest.mark.parametrize("v_before", QUADRANTS)
def test_direction_change_zero_when_moving_ball_stops(v_before, team):
    """Ball goes dead / is stopped: moving before, still after -> 0 deg; heading exactly 90."""
    m = scene(kink(v_before, (0.0, 0.0)), {"a": (team, still(0.0, 0.5))})
    f = one(m)
    assert f["ball_speed_before"] == pytest.approx(5.0)
    assert f["ball_speed_after"] == 0.0
    assert f["ball_direction_change_deg"] == 0.0
    assert f["ball_heading_to_goal_deg"] == 90.0
    assert f["ball_speed_to_goal_after"] == 0.0


def test_direction_change_zero_at_period_edges():
    """Edge padding freezes the ball: one chord is zero at the first / last frame of a period."""
    k = (np.arange(600) - 299) * DT
    ball = np.stack([-10.0 * k, -7.0 * k], axis=1)  # third quadrant, both periods
    m = scene(ball, {"a": ("home", still(0.0, 0.5))})
    f = build_features(m, candidates_for(m, [0, 299, 300, 599]))
    assert (f["ball_direction_change_deg"] == 0.0).all()


def test_direction_change_real_restart_frame():
    """Review reproduction: J03WMX frame 54044, ball moving then frozen as it goes dead."""
    from tracking_events.data import is_cached, load_match

    if not is_cached("J03WMX"):
        pytest.skip("match J03WMX is not cached under data/")
    m = load_match("J03WMX")
    f = one(m, 54044)
    assert f["ball_speed_before"] == pytest.approx(5.259, abs=1e-3)
    assert f["ball_speed_after"] == 0.0
    assert f["ball_direction_change_deg"] == 0.0


def _mirror(match: MatchData) -> MatchData:
    """Negate all x and y coordinates of ball and players (rotation by 180 deg), nothing else."""
    frames = match.frames.copy()
    frames["ball_x"] = -frames["ball_x"]
    frames["ball_y"] = -frames["ball_y"]
    return dataclasses.replace(match, frames=frames, player_xy=-match.player_xy)


def test_direction_change_mirror_symmetry(syn, syn_cands, syn_feats):
    col = "ball_direction_change_deg"
    got = build_features(_mirror(syn), syn_cands)
    pd.testing.assert_series_equal(got[col], syn_feats[col], check_exact=True)
    for v in QUADRANTS:
        for m in (
            scene(kink((0.0, 0.0), v), {"a": ("home", still(0.0, 0.5))}),
            scene(kink(v, (0.0, 0.0)), {"a": ("away", still(0.0, 0.5))}),
            scene(kink(v, (v[1], -v[0])), {"a": ("home", still(0.0, 0.5))}),
        ):
            assert one(_mirror(m))[col] == one(m)[col]


# ---------------------------------------------------------------------------
# caps on non-physical speeds / accelerations (tracking teleports at restarts)
# ---------------------------------------------------------------------------

CAPPED = {
    "ball_speed_before": BALL_SPEED_CAP_MPS,
    "ball_speed_after": BALL_SPEED_CAP_MPS,
    "ball_speed_peak_after_1s": BALL_SPEED_CAP_MPS,
    "ball_accel_peak": BALL_ACCEL_CAP_MPS2,
    "nearest_player_speed": PLAYER_SPEED_CAP_MPS,
    "ball_speed_to_goal_after": BALL_SPEED_CAP_MPS,  # symmetric: clipped to +-cap
}


def teleport(at: int, to: tuple[float, float]) -> np.ndarray:
    """Ball still at the origin before frame ``at``, still at ``to`` from ``at`` on."""
    ball = still(0.0, 0.0)
    ball[at:] = to
    return ball


@pytest.mark.parametrize("team", ["home", "away"])
def test_teleporting_ball_and_player_hit_the_caps(team):
    other = "away" if team == "home" else "home"
    tp = C + 5
    runner = still(0.5, 0.0)
    runner[C - 3 + 5 :] = [[10.5, 0.0]]  # player jumps 10 m between offsets +3 and +5 of C - 3
    players = {"a": (team, runner), "b": (other, still(-30.0, 30.0))}
    m = scene(teleport(tp, (40.0, 0.0)), players)
    sign = 1.0 if team == "home" else -1.0

    # candidate 3 frames before the jump: the after-chord and peak speed span it
    before_jump = one(m, tp - 3)
    assert before_jump["ball_speed_after"] == BALL_SPEED_CAP_MPS
    assert before_jump["ball_speed_peak_after_1s"] == BALL_SPEED_CAP_MPS
    assert before_jump["ball_speed_to_goal_after"] == sign * BALL_SPEED_CAP_MPS
    assert before_jump["ball_accel_peak"] == BALL_ACCEL_CAP_MPS2
    assert before_jump["nearest_player_speed"] == PLAYER_SPEED_CAP_MPS
    assert before_jump["ball_speed_before"] == 0.0
    # directions still come from the unclipped vectors
    assert before_jump["ball_heading_to_goal_deg"] == pytest.approx(
        0.0 if team == "home" else 180.0
    )
    assert before_jump["ball_direction_change_deg"] == 0.0

    # candidate 5 frames after the jump: the before-chord spans it
    after_jump = one(m, tp + 5)
    assert after_jump["ball_speed_before"] == BALL_SPEED_CAP_MPS
    assert after_jump["ball_accel_peak"] == BALL_ACCEL_CAP_MPS2
    assert after_jump["ball_speed_after"] == 0.0


def test_ordinary_values_below_the_caps_are_exact():
    """A hard 40 m/s shot and an 11 m/s sprinter are reported unchanged."""
    k = (np.arange(600) - C) * DT
    ball = np.stack([np.where(k > 0, 40.0 * k, 0.0), np.zeros(600)], axis=1)
    runner = np.stack([0.5 + 11.0 * k, np.zeros(600)], axis=1)
    f = one(scene(ball, {"r": ("home", runner), "far": ("away", still(-30.0, 30.0))}))
    assert f["ball_speed_after"] == pytest.approx(40.0)
    assert f["ball_speed_peak_after_1s"] == pytest.approx(40.0)
    assert f["ball_speed_to_goal_after"] == pytest.approx(40.0)
    assert f["nearest_player_speed"] == pytest.approx(11.0, rel=1e-5)
    assert f["ball_accel_peak"] == pytest.approx(40.0 * 3 * DT / (3 * DT) ** 2)  # 333 m/s^2


@pytest.mark.parametrize("which", ["syn", "real"])
def test_caps_only_change_values_above_the_cap(which, request, monkeypatch):
    """Against an uncapped run: values below a cap are bit-identical, values above it equal
    the cap, and every other feature (angles included) is untouched."""
    match: MatchData = request.getfixturevalue(which)
    cands = request.getfixturevalue(f"{which}_cands")
    feats = request.getfixturevalue(f"{which}_feats")
    for name in ("BALL_SPEED_CAP_MPS", "PLAYER_SPEED_CAP_MPS", "BALL_ACCEL_CAP_MPS2"):
        monkeypatch.setattr(features_module, name, np.inf)
    raw = build_features(match, cands)
    others = [c for c in FEATURE_NAMES if c not in CAPPED]
    assert_same(feats[others], raw[others])
    for col, cap in CAPPED.items():
        expected = raw[col].clip(-cap if col == "ball_speed_to_goal_after" else None, cap)
        pd.testing.assert_series_equal(feats[col], expected, check_exact=True)
        below = raw[col].abs() < cap
        assert below.mean() > 0.9, col
