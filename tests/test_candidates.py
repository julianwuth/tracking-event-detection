"""P3 candidate generation on tiny synthetic matches."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from tracking_events.candidates import CandidateConfig, find_candidates
from tracking_events.schema import EVENT_COLUMNS, FPS, KEY_COLUMNS, MatchData

N = 500  # frames per period (20 s)


def path_from_velocities(start: tuple[float, float], vel: np.ndarray) -> np.ndarray:
    """Positions (n, 2) from per-frame velocities in m/s (n, 2), starting at ``start``."""
    steps = vel / FPS
    pos = np.vstack([np.zeros((1, 2)), np.cumsum(steps[:-1], axis=0)])
    return pos + np.asarray(start)


def make_match(
    ball_xy: list[np.ndarray],
    players: list[np.ndarray] | None = None,
    events: pd.DataFrame | None = None,
    owning: str = "home",
) -> MatchData:
    """MatchData with one period per entry of ball_xy; players: (n_total, n_players, 2)."""
    period = np.concatenate([np.full(len(b), i + 1) for i, b in enumerate(ball_xy)])
    t = np.concatenate([np.arange(len(b)) / FPS for b in ball_xy])
    xy = np.concatenate(ball_xy)
    n = len(xy)
    frames = pd.DataFrame(
        {
            "frame_idx": np.arange(n),
            "period_id": period,
            "t": t,
            "ball_x": xy[:, 0],
            "ball_y": xy[:, 1],
            "ball_z": np.zeros(n),
            "ball_alive": np.ones(n, dtype=bool),
            "ball_owning_team": owning,
        }
    )
    pxy = (
        np.full((n, 2, 2), 40.0, dtype=np.float32)
        if players is None
        else np.asarray(players, dtype=np.float32)
    )
    if events is None:
        events = pd.DataFrame({c: pd.Series(dtype=object) for c in EVENT_COLUMNS})
    return MatchData(
        match_id="SYN",
        frames=frames,
        player_xy=pxy,
        player_ids=tuple(f"P{i}" for i in range(pxy.shape[1])),
        player_team=np.array(["home", "away"][: pxy.shape[1]] * (pxy.shape[1] // 2 + 1))[
            : pxy.shape[1]
        ],
        events=events,
        meta={"pitch_length": 105.0, "pitch_width": 68.0},
    )


def player_at(xy: np.ndarray, n_total: int) -> np.ndarray:
    """Player 0 standing at xy for the whole match, player 1 far away."""
    p = np.full((n_total, 2, 2), 40.0, dtype=np.float32)
    p[:, 0] = xy
    return p


def kink_path(kinks: dict[int, tuple[float, float]], v0=(10.0, 0.0), start=(-20.0, 0.0)):
    """Ball path of N frames with velocity changes at the given frames."""
    vel = np.tile(np.asarray(v0, dtype=float), (N, 1))
    for f in sorted(kinks):
        vel[f:] = kinks[f]
    return path_from_velocities(start, vel)


def test_straight_line_no_candidate() -> None:
    ball = kink_path({})
    players = np.full((N, 2, 2), 40.0, dtype=np.float32)
    players[:, 0] = ball + 0.5  # a player runs right next to the ball all the time
    out = find_candidates(make_match([ball], list(players)))
    assert len(out) == 0


def test_kink_next_to_player_gives_one_candidate() -> None:
    ball = kink_path({250: (0.0, 10.0)})
    m = make_match([ball], list(player_at(ball[250] + [0.3, 0.0], N)))
    out = find_candidates(m)
    assert len(out) == 1
    assert abs(int(out["frame_idx"].iloc[0]) - 250) <= 2
    assert out["cand_player_dist"].iloc[0] <= 2.0
    assert 60 <= out["cand_dir_change_deg"].iloc[0] <= 120


def test_kink_without_player_gives_none() -> None:
    ball = kink_path({250: (0.0, 10.0)})
    m = make_match([ball], list(player_at(ball[250] + [10.0, 10.0], N)))
    assert len(find_candidates(m)) == 0


def test_kicked_from_rest() -> None:
    ball = kink_path({200: (12.0, 0.0)}, v0=(0.0, 0.0))
    m = make_match([ball], list(player_at(ball[200] - [0.5, 0.0], N)))
    out = find_candidates(m)
    assert len(out) == 1 and abs(int(out["frame_idx"].iloc[0]) - 200) <= 2


def test_two_kinks_0p2s_apart_merge() -> None:
    ball = kink_path({250: (0.0, 10.0), 255: (10.0, 0.0)})
    m = make_match([ball], list(player_at(ball[252], N)))
    out = find_candidates(m)
    assert len(out) == 1
    assert 248 <= int(out["frame_idx"].iloc[0]) <= 257


def test_two_kinks_1s_apart_stay_separate() -> None:
    ball = kink_path({200: (0.0, 10.0), 225: (10.0, 0.0)})
    players = player_at(ball[200], N)
    players[:, 1] = ball[225]
    out = find_candidates(make_match([ball], list(players)))
    assert len(out) == 2


def test_no_candidate_across_period_boundary() -> None:
    # period 1 ends with the ball moving +x; period 2 starts elsewhere moving -y;
    # players stand at the ball at the boundary of both periods
    b1 = kink_path({})
    b2 = kink_path({}, v0=(0.0, -10.0), start=(5.0, 20.0))
    p = np.full((2 * N, 2, 2), 40.0, dtype=np.float32)
    p[:N, 0] = b1[-1]
    p[N:, 0] = b2[0]
    p[:, 1] = np.concatenate([b1, b2]) + 0.2  # and one player escorts the ball throughout
    out = find_candidates(make_match([b1, b2], list(p)))
    assert len(out) == 0


def test_output_columns_and_order() -> None:
    ball = kink_path({100: (0.0, 10.0), 300: (-10.0, 0.0)})
    players = player_at(ball[100], N)
    players[:, 1] = ball[300]
    b2 = kink_path({150: (5.0, 5.0)})
    p2 = player_at(b2[150], N)
    out = find_candidates(make_match([ball, b2], list(np.concatenate([players, p2]))))
    assert list(out.columns[:4]) == list(KEY_COLUMNS)
    assert all(c.startswith("cand_") for c in out.columns[4:])
    assert out["frame_idx"].is_monotonic_increasing and out["frame_idx"].is_unique
    assert isinstance(out.index, pd.RangeIndex)
    assert set(out["period_id"]) == {1, 2}
    assert len(out) == 3
    assert (out["match_id"] == "SYN").all()
    # t is the frame's time within its period
    np.testing.assert_allclose(out["t"].to_numpy(), (out["frame_idx"] % N).to_numpy() / FPS)


def _three_kink_match(events: pd.DataFrame | None = None, owning: str = "home") -> MatchData:
    ball = kink_path({100: (0.0, 10.0), 250: (-10.0, 0.0), 400: (0.0, -10.0)})
    p = np.full((N, 3, 2), 40.0, dtype=np.float32)
    p[:, 0] = ball[100]
    p[:, 1] = ball[250]
    p[:, 2] = ball[400]
    return make_match([ball], list(p), events=events, owning=owning)


def test_label_free() -> None:
    base = find_candidates(_three_kink_match())
    ev = pd.DataFrame(
        {
            "event_id": ["e1", "e2"],
            "period_id": [1, 1],
            "t": [3.0, 9.0],
            "frame_idx": [75, 225],
            "event_type": ["pass", "shot"],
            "team": ["home", "away"],
            "player_id": ["P0", "P1"],
            "x": [0.0, 1.0],
            "y": [0.0, 1.0],
            "result": [None, None],
            "set_piece_type": [None, None],
        }
    )
    other = find_candidates(_three_kink_match(events=ev, owning="away"))
    pd.testing.assert_frame_equal(base, other)
    assert len(base) == 3


def test_locality_two_seconds() -> None:
    m = _three_kink_match()
    base = find_candidates(m)
    row = base[(base["frame_idx"] - 250).abs() <= 2]
    assert len(row) == 1
    f = int(row["frame_idx"].iloc[0])
    far = np.abs(np.arange(N) - f) > 2 * FPS
    rng = np.random.default_rng(0)
    fr = m.frames.copy()
    fr.loc[far, ["ball_x", "ball_y"]] += rng.normal(0, 3.0, size=(int(far.sum()), 2))
    fr.loc[far, "ball_alive"] = rng.random(int(far.sum())) > 0.5
    pxy = m.player_xy.copy()
    pxy[far] += rng.normal(0, 3.0, size=pxy[far].shape).astype(np.float32)
    changed = replace(m, frames=fr, player_xy=pxy)
    out = find_candidates(changed)
    hit = out[out["frame_idx"] == f]
    assert len(hit) == 1
    pd.testing.assert_frame_equal(
        hit.reset_index(drop=True), row.reset_index(drop=True), check_exact=True
    )


def test_deterministic_and_config_thresholds() -> None:
    m = _three_kink_match()
    a = find_candidates(m)
    pd.testing.assert_frame_equal(a, find_candidates(m))
    strict = find_candidates(m, CandidateConfig(accel_threshold=1e6, direction_change_deg=181.0))
    assert len(strict) == 0


def test_missing_ball_positions_do_not_crash() -> None:
    m = _three_kink_match()
    fr = m.frames.copy()
    fr.loc[240:260, ["ball_x", "ball_y"]] = np.nan
    out = find_candidates(replace(m, frames=fr))
    assert not ((out["frame_idx"] >= 235) & (out["frame_idx"] <= 265)).any()
    f = out["frame_idx"].to_numpy()
    assert (np.abs(f - 100) <= 2).sum() == 1
    assert (np.abs(f - 400) <= 2).sum() == 1


@pytest.mark.skipif(
    not __import__("pathlib").Path("data/J03WPY/frames.parquet").exists(),
    reason="match cache missing",
)
def test_real_match_budget() -> None:
    from tracking_events.data import load_match

    out = find_candidates(load_match("J03WPY"))
    assert 1000 <= len(out) <= 5000
    assert out["frame_idx"].is_unique
