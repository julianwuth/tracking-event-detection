"""P4 features: about 30 tabular features per candidate, from tracking only.

Interface fixed in P0. Implemented by package P4. Must not read match.events,
and must not read tracking outside [t - HISTORY_WINDOW_S, t + OUTCOME_WINDOW_S]
of each candidate, nor across a period boundary.

How the window is enforced
--------------------------
For every candidate at frame row ``r`` the code builds one index matrix
``r + k`` for the offsets ``k = -50 .. +50`` (2 s back, 2 s forward at 25 fps),
clamped to the first / last frame of the candidate's period, and gathers the
ball and player tracking *only* through that matrix. Every feature is then a
function of the gathered ``(n_candidates, 101)`` window, so no kernel, smoothing
or derivative can reach outside it: velocities are chords between two frames
of the window (for example ``p[+10] - p[+2]``), never centred differences on the
full trajectory.

Period edges: when the window would cross the start or end of the candidate's
period, the missing offsets repeat the first / last frame of the period
(edge padding). Positions are therefore frozen there, which reads as zero
velocity. Within 2 s of the end of a period, the outcome-window features
(everything that reads after the candidate, e.g. ``ball_goes_dead_within_2s``,
``same_player_nearest_2s``, ``ball_displacement_2s``) therefore describe the
padded last frame of the period, not what happened next; likewise the history
features within 2 s of the start of a period describe the padded first frame.

Angles: an angle involving a zero-length vector (a ball that is still over a
velocity chord) is exactly 0 (``ball_direction_change_deg``), whatever the
quadrant of the other vector; ``ball_heading_to_goal_deg`` is exactly 90 when the
after-velocity is zero.

Caps on non-physical values: when play restarts, the tracking feed moves the
frozen ball to its new position in one frame ("teleport"), which produces chord
speeds of over 100 m/s and accelerations of thousands of m/s^2. The output
values of the speed and acceleration features are therefore clipped to
physically plausible caps: ball speeds to ``BALL_SPEED_CAP_MPS`` (45 m/s; the
signed speed towards goal to +-45 m/s), the nearest player's speed to
``PLAYER_SPEED_CAP_MPS`` (12 m/s) and the ball acceleration to
``BALL_ACCEL_CAP_MPS2`` (500 m/s^2). Only the reported values are clipped: all
directions and angles, and every other feature, are computed from the unclipped
vectors. On the 7 cached matches (every 10th frame, ball in play at the
candidate) each cap touches at most 0.6% of rows, almost all of them restart
frames whose window spans a teleport (at most 0.03% of rows whose whole window
is in play).

Missing data: a player whose position is NaN at a window frame (not on the
pitch) is ignored at that frame. If no player at all is on the pitch, distances
are set to ``NO_PLAYER_DIST_M``, the "home" flag defaults to home, and the
same-player / same-team flags are 0. NaN ball coordinates (none in the cached
matches) are filled with the nearest earlier valid value in the window, then the
nearest later one, then 0 (pitch centre / ground).

Not read, by design: ``match.events`` (labels), ``frames.ball_owning_team``
(operator-annotated possession), ``frames.t``, ``match_id``, ``period_id`` and
player identities. Team enters only as the home flag of the nearest player and
as "same team as at the candidate"; positions and directions are expressed in
the attacking frame of the nearest player's team, so "towards goal" means the
same for home and away.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from tracking_events.schema import (
    FPS,
    HISTORY_WINDOW_S,
    OUTCOME_WINDOW_S,
    TEAM_HOME,
    MatchData,
)

# ---------------------------------------------------------------------------
# window geometry (all offsets in frames relative to the candidate frame)
# ---------------------------------------------------------------------------

BACK: int = round(HISTORY_WINDOW_S * FPS)  # 50
FWD: int = round(OUTCOME_WINDOW_S * FPS)  # 50
OFFSETS: np.ndarray = np.arange(-BACK, FWD + 1)  # -50 .. +50
ONE_S: int = FPS  # +1 s offset

# ball velocity chords: before = p[-2] - p[-10], after = p[+10] - p[+2]
VEL_NEAR: int = 2
VEL_FAR: int = 10
# acceleration: second difference with step ACC_STEP, centred on -ACC_SPAN .. +ACC_SPAN
ACC_STEP: int = 3
ACC_SPAN: int = 6
# nearest-player speed chord: p[+2] - p[-2]
PLAYER_VEL_HALF: int = 2
# "next touch by another player": ball within this distance and below this height,
# searched from offset NEXT_TOUCH_FIRST to +2 s
NEXT_TOUCH_DIST_M: float = 1.5
NEXT_TOUCH_MAX_Z_M: float = 2.5
NEXT_TOUCH_FIRST: int = 3
NEXT_TOUCH_NONE_S: float = OUTCOME_WINDOW_S + 0.5  # fill when no other player touches it

CLOSE_PLAYERS_M: float = 3.0
PRESSURE_M: float = 5.0
GOAL_HALF_WIDTH_M: float = 3.66
NO_PLAYER_DIST_M: float = 100.0

CHUNK: int = 1024  # candidates per vectorised block (bounds memory)

# Caps on the output values of speed / acceleration features (see module docstring).
# In-play ball chord speeds: 99.9th percentile 27-36 m/s on the 7 cached matches;
# 45 m/s (162 km/h) is above any plausible shot.
BALL_SPEED_CAP_MPS: float = 45.0
# Top sprint speeds are about 10-11 m/s; in-play 99.99th percentile 11.5 m/s.
PLAYER_SPEED_CAP_MPS: float = 12.0
# The acceleration estimator (second difference, 0.12 s step) reaches 375 m/s^2 for
# a kick from rest to 45 m/s and 500 m/s^2 for a full reversal of a 30 m/s ball.
BALL_ACCEL_CAP_MPS2: float = 500.0

_END = " Within 2 s of the period end, frames past it repeat the period's last frame."
_START = " Within 2 s of the period start, frames before it repeat the period's first frame."
_BOTH = " Near a period start / end, frames outside the period repeat its first / last frame."

FEATURE_DESCRIPTIONS: dict[str, str] = {
    # ball
    "ball_speed_before": (
        "Ball speed over the chord from -0.40 s to -0.08 s before the candidate (m/s; "
        "clipped to 45)." + _START
    ),
    "ball_speed_after": (
        "Ball speed over the chord from +0.08 s to +0.40 s after the candidate (m/s; "
        "clipped to 45)." + _END
    ),
    "ball_direction_change_deg": (
        "Angle between the ball's before and after velocity chords (deg, 0-180; 0 if the "
        "ball is still over either chord)." + _BOTH
    ),
    "ball_accel_peak": (
        "Peak 2D ball acceleration within +-0.24 s (second difference, 0.12 s step) "
        "(m/s^2; clipped to 500)." + _BOTH
    ),
    "ball_speed_peak_after_1s": (
        "Peak ball speed over 0.12 s chords in the first 1 s after the candidate (m/s; "
        "clipped to 45)." + _END
    ),
    "ball_z": "Ball height at the candidate (m).",
    "ball_z_max_after_2s": "Maximum ball height from the candidate to +2 s (m)." + _END,
    "ball_x_attacking": "Ball x towards the goal the nearest player's team attacks; +52.5 = that goal line (m).",
    # nearest player
    "nearest_player_dist": "2D distance from the ball to the nearest player at the candidate (m).",
    "nearest_player_speed": (
        "Speed of that nearest player over -0.08 s .. +0.08 s (m/s; clipped to 12)." + _BOTH
    ),
    "nearest_player_is_home": "1 if the nearest player is on the home team, else 0.",
    "nearest_opponent_dist": "Distance from the ball to the nearest player of the other team (m).",
    "n_players_within_3m": "Number of players (both teams) within 3 m of the ball at the candidate.",
    "n_opponents_within_5m": "Number of opponents of the nearest player within 5 m of the ball (pressure).",
    # context
    "goal_dist": "Distance from the ball to the centre of the goal the nearest player's team attacks (m).",
    "goal_angle_deg": "Opening angle of that goal (between the posts) seen from the ball (deg).",
    "ball_speed_to_goal_after": (
        "Component of the after-velocity towards that goal; negative = away (m/s; clipped "
        "to +-45)." + _END
    ),
    "ball_heading_to_goal_deg": (
        "Angle between the after-velocity and the direction to that goal (deg; 90 if still)." + _END
    ),
    "ball_alive": "1 if the tracking feed marks the ball in play at the candidate, else 0.",
    "ball_alive_frac_before": "Fraction of the 2 s before the candidate with the ball in play." + _START,
    "ball_goes_dead_within_2s": (
        "1 if the ball is out of play at any frame in the 2 s after the candidate." + _END
    ),
    # outcome window
    "same_player_nearest_1s": "1 if the same player is nearest to the ball 1 s later, else 0." + _END,
    "same_team_nearest_1s": "1 if the nearest player 1 s later is on the same team, else 0." + _END,
    "same_player_nearest_2s": "1 if the same player is nearest to the ball 2 s later, else 0." + _END,
    "same_team_nearest_2s": "1 if the nearest player 2 s later is on the same team, else 0." + _END,
    "nearest_player_dist_1s": "Distance from the ball to the nearest player 1 s later (m)." + _END,
    "nearest_player_dist_2s": "Distance from the ball to the nearest player 2 s later (m)." + _END,
    "ball_displacement_2s": "Straight-line 2D ball displacement from the candidate to +2 s (m)." + _END,
    "goal_dist_2s": "Distance from the ball to the attacked goal centre at +2 s (m)." + _END,
    "goal_dist_min_after": (
        "Minimum distance from the ball to the attacked goal centre within +2 s (m)." + _END
    ),
    "next_other_touch_time_s": (
        "Time until another player first has the ball within 1.5 m (ball below 2.5 m), "
        "searched +0.12..+2 s; 2.5 if none (s)." + _END
    ),
    "next_other_touch_teammate": (
        "1 if that next other player is a teammate of the nearest player, else 0." + _END
    ),
    "next_other_touch_opponent": (
        "1 if that next other player is an opponent of the nearest player, else 0." + _END
    ),
}

FEATURE_NAMES: tuple[str, ...] = tuple(FEATURE_DESCRIPTIONS)


def _c(k: int) -> int:
    """Column of offset ``k`` in a gathered window."""
    return k + BACK


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _fill_nan_rows(a: np.ndarray, fill: float) -> np.ndarray:
    """Fill NaN along axis 1 with the nearest earlier valid value, then the nearest later one."""
    mask = np.isnan(a)
    if not mask.any():
        return a
    n, w = a.shape
    cols = np.arange(w)
    rows = np.arange(n)[:, None]
    fwd = np.maximum.accumulate(np.where(mask, -1, cols[None, :]), axis=1)
    bwd = np.minimum.accumulate(np.where(mask, w, cols[None, :])[:, ::-1], axis=1)[:, ::-1]
    out = a.copy()
    use_f = mask & (fwd >= 0)
    out[use_f] = a[np.broadcast_to(rows, (n, w))[use_f], fwd[use_f]]
    use_b = mask & ~use_f & (bwd < w)
    out[use_b] = a[np.broadcast_to(rows, (n, w))[use_b], bwd[use_b]]
    out[np.isnan(out)] = fill
    return out


def _angle_deg(ux: np.ndarray, uy: np.ndarray, vx: np.ndarray, vy: np.ndarray) -> np.ndarray:
    """Unsigned angle between two 2D vectors (deg, 0..180; exactly 0 if either is zero).

    The zero-length guard is explicit: without it ``arctan2(0, -0.0)`` gives 180 when
    the dot product of a zero vector with the other one is a negative zero, so the
    result would depend on the quadrant of the non-zero vector.
    """
    cross = ux * vy - uy * vx
    dot = ux * vx + uy * vy
    nonzero = ((ux != 0) | (uy != 0)) & ((vx != 0) | (vy != 0))
    return np.where(nonzero, np.degrees(np.arctan2(np.abs(cross), dot)), 0.0)


def _period_bounds(period_id: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per frame row: first and last row of its period (contiguous run of period_id)."""
    n = len(period_id)
    if n == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    starts = np.r_[0, np.flatnonzero(np.diff(period_id)) + 1]
    ends = np.r_[starts[1:] - 1, n - 1]
    run = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, n]))
    return starts[run], ends[run]


def _candidate_rows(match: MatchData, candidates: pd.DataFrame) -> np.ndarray:
    """Frame row of every candidate, with consistency checks against the frames table."""
    for col in ("frame_idx", "period_id"):
        if col not in candidates.columns:
            raise ValueError(f"candidates lack column {col!r}")
    if "match_id" in candidates.columns and len(candidates):
        ids = set(candidates["match_id"].astype(str).unique())
        if ids != {str(match.match_id)}:
            raise ValueError(f"candidates of {sorted(ids)} passed for match {match.match_id}")
    frame_idx = match.frames["frame_idx"].to_numpy(dtype=np.int64)
    cand = candidates["frame_idx"].to_numpy(dtype=np.int64)
    if len(cand) == 0:
        return cand
    rows = cand - (frame_idx[0] if len(frame_idx) else 0)
    if (rows < 0).any() or (rows >= len(frame_idx)).any():
        raise ValueError("candidate frame_idx outside the match")
    if not np.array_equal(frame_idx[rows], cand):
        raise ValueError("frames.frame_idx is not contiguous")
    period = match.frames["period_id"].to_numpy()
    if not np.array_equal(period[rows], candidates["period_id"].to_numpy()):
        raise ValueError("candidate period_id disagrees with the frames table")
    return rows


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def _features_block(
    idx: np.ndarray,
    ball_x: np.ndarray,
    ball_y: np.ndarray,
    ball_z: np.ndarray,
    alive: np.ndarray,
    player_xy: np.ndarray,
    is_home_player: np.ndarray,
    half_length: float,
) -> dict[str, np.ndarray]:
    """Features for one block of candidates; ``idx`` is the (n, 101) clamped window index."""
    n = idx.shape[0]
    r = np.arange(n)
    c0 = _c(0)
    dt = 1.0 / FPS

    # --- gather: the ONLY reads of tracking -------------------------------------------------
    bx = _fill_nan_rows(ball_x[idx], 0.0)
    by = _fill_nan_rows(ball_y[idx], 0.0)
    bz = _fill_nan_rows(ball_z[idx], 0.0)
    al = alive[idx]
    pxy = player_xy[idx].astype(np.float64)  # (n, W, P, 2)
    px, py = pxy[..., 0], pxy[..., 1]

    # --- nearest player per window frame ----------------------------------------------------
    dist = np.hypot(px - bx[:, :, None], py - by[:, :, None])  # (n, W, P)
    dist = np.where(np.isnan(dist), np.inf, dist)
    n_players = dist.shape[2]

    def nearest_at(k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        d = dist[:, _c(k), :]
        if n_players == 0:
            return np.full(n, -1), np.full(n, np.inf), np.zeros(n, dtype=bool)
        j = np.argmin(d, axis=1)
        dmin = d[r, j]
        has = np.isfinite(dmin)
        return np.where(has, j, -1), dmin, has

    def team_of(j: np.ndarray) -> np.ndarray:
        if n_players == 0:
            return np.ones(n, dtype=bool)
        return np.where(j >= 0, is_home_player[np.maximum(j, 0)], True)

    def finite_dist(d: np.ndarray) -> np.ndarray:
        return np.where(np.isfinite(d), d, NO_PLAYER_DIST_M)

    j0, d0, has0 = nearest_at(0)
    home0 = team_of(j0)
    sign = np.where(home0, 1.0, -1.0)

    # attacking frame of the nearest player's team: rotate by 180 deg for away
    ax = bx * sign[:, None]
    ay = by * sign[:, None]

    # --- ball kinematics --------------------------------------------------------------------
    vbx = (ax[:, _c(-VEL_NEAR)] - ax[:, _c(-VEL_FAR)]) / ((VEL_FAR - VEL_NEAR) * dt)
    vby = (ay[:, _c(-VEL_NEAR)] - ay[:, _c(-VEL_FAR)]) / ((VEL_FAR - VEL_NEAR) * dt)
    vax = (ax[:, _c(VEL_FAR)] - ax[:, _c(VEL_NEAR)]) / ((VEL_FAR - VEL_NEAR) * dt)
    vay = (ay[:, _c(VEL_FAR)] - ay[:, _c(VEL_NEAR)]) / ((VEL_FAR - VEL_NEAR) * dt)
    speed_before = np.hypot(vbx, vby)
    speed_after = np.hypot(vax, vay)

    centres = np.arange(-ACC_SPAN, ACC_SPAN + 1) + BACK
    s = ACC_STEP
    acc_x = bx[:, centres + s] - 2.0 * bx[:, centres] + bx[:, centres - s]
    acc_y = by[:, centres + s] - 2.0 * by[:, centres] + by[:, centres - s]
    accel_peak = np.hypot(acc_x, acc_y).max(axis=1) / (s * dt) ** 2

    starts = np.arange(0, ONE_S - s + 1) + BACK  # chords inside [0, +1 s]
    chord = np.hypot(bx[:, starts + s] - bx[:, starts], by[:, starts + s] - by[:, starts])
    speed_peak_after = chord.max(axis=1) / (s * dt)

    # --- players around the ball at the candidate -------------------------------------------
    dist0 = dist[:, c0, :]
    opp = is_home_player[None, :] != home0[:, None]  # (n, P)
    d_opp = np.where(opp, dist0, np.inf)
    nearest_opp = d_opp.min(axis=1) if n_players else np.full(n, np.inf)
    n_close = (dist0 <= CLOSE_PLAYERS_M).sum(axis=1)
    n_press = (d_opp <= PRESSURE_M).sum(axis=1)

    jj = np.maximum(j0, 0)
    if n_players:
        p_a = pxy[r, _c(-PLAYER_VEL_HALF), jj, :]
        p_b = pxy[r, _c(PLAYER_VEL_HALF), jj, :]
        pspeed = np.hypot(*(p_b - p_a).T) / (2 * PLAYER_VEL_HALF * dt)
        pspeed = np.where(has0 & np.isfinite(pspeed), pspeed, 0.0)
    else:
        pspeed = np.zeros(n)

    # --- goal geometry (attacked goal at (+L/2, 0) in the attacking frame) ------------------
    gdx = half_length - ax
    gdy = -ay
    goal_dist_all = np.hypot(gdx, gdy)  # (n, W)
    goal_dist = goal_dist_all[:, c0]
    goal_angle = _angle_deg(
        gdx[:, c0], GOAL_HALF_WIDTH_M - ay[:, c0], gdx[:, c0], -GOAL_HALF_WIDTH_M - ay[:, c0]
    )
    gd = np.maximum(goal_dist, 1e-9)
    ux, uy = gdx[:, c0] / gd, gdy[:, c0] / gd
    ux = np.where(goal_dist > 1e-9, ux, 1.0)
    uy = np.where(goal_dist > 1e-9, uy, 0.0)
    speed_to_goal = vax * ux + vay * uy
    heading = np.where(speed_after > 1e-9, _angle_deg(vax, vay, ux, uy), 90.0)

    # --- outcome window ---------------------------------------------------------------------
    j1, d1, has1 = nearest_at(ONE_S)
    j2, d2, has2 = nearest_at(FWD)
    same_p1 = has0 & has1 & (j1 == j0)
    same_t1 = has0 & has1 & (team_of(j1) == home0)
    same_p2 = has0 & has2 & (j2 == j0)
    same_t2 = has0 & has2 & (team_of(j2) == home0)

    cols = np.arange(NEXT_TOUCH_FIRST, FWD + 1) + BACK
    dwin = dist[:, cols, :]
    if n_players:
        other = np.arange(n_players)[None, :] != j0[:, None]  # (n, P)
        close = (dwin <= NEXT_TOUCH_DIST_M) & other[:, None, :] & (bz[:, cols] <= NEXT_TOUCH_MAX_Z_M)[
            :, :, None
        ]
        any_close = close.any(axis=2)  # (n, K)
        touched = any_close.any(axis=1)
        first = np.argmax(any_close, axis=1)
        d_first = np.where(close[r, first, :], dwin[r, first, :], np.inf)
        jt = np.argmin(d_first, axis=1)
        mate = touched & (is_home_player[jt] == home0)
        foe = touched & (is_home_player[jt] != home0)
        t_touch = np.where(touched, (cols[first] - BACK) * dt, NEXT_TOUCH_NONE_S)
    else:
        mate = foe = np.zeros(n, dtype=bool)
        t_touch = np.full(n, NEXT_TOUCH_NONE_S)

    disp2 = np.hypot(bx[:, _c(FWD)] - bx[:, c0], by[:, _c(FWD)] - by[:, c0])

    # Caps apply to these reported values only; directions and angles above use the
    # unclipped vectors.
    vcap = BALL_SPEED_CAP_MPS
    return {
        "ball_speed_before": np.minimum(speed_before, vcap),
        "ball_speed_after": np.minimum(speed_after, vcap),
        "ball_direction_change_deg": _angle_deg(vbx, vby, vax, vay),
        "ball_accel_peak": np.minimum(accel_peak, BALL_ACCEL_CAP_MPS2),
        "ball_speed_peak_after_1s": np.minimum(speed_peak_after, vcap),
        "ball_z": bz[:, c0],
        "ball_z_max_after_2s": bz[:, c0:].max(axis=1),
        "ball_x_attacking": ax[:, c0],
        "nearest_player_dist": finite_dist(d0),
        "nearest_player_speed": np.minimum(pspeed, PLAYER_SPEED_CAP_MPS),
        "nearest_player_is_home": home0,
        "nearest_opponent_dist": finite_dist(nearest_opp),
        "n_players_within_3m": n_close,
        "n_opponents_within_5m": n_press,
        "goal_dist": goal_dist,
        "goal_angle_deg": goal_angle,
        "ball_speed_to_goal_after": np.clip(speed_to_goal, -vcap, vcap),
        "ball_heading_to_goal_deg": heading,
        "ball_alive": al[:, c0],
        "ball_alive_frac_before": al[:, :c0].mean(axis=1),
        "ball_goes_dead_within_2s": ~al[:, c0 + 1 :].all(axis=1),
        "same_player_nearest_1s": same_p1,
        "same_team_nearest_1s": same_t1,
        "same_player_nearest_2s": same_p2,
        "same_team_nearest_2s": same_t2,
        "nearest_player_dist_1s": finite_dist(d1),
        "nearest_player_dist_2s": finite_dist(d2),
        "ball_displacement_2s": disp2,
        "goal_dist_2s": goal_dist_all[:, _c(FWD)],
        "goal_dist_min_after": goal_dist_all[:, c0:].min(axis=1),
        "next_other_touch_time_s": t_touch,
        "next_other_touch_teammate": mate,
        "next_other_touch_opponent": foe,
    }


def build_features(match: MatchData, candidates: pd.DataFrame) -> pd.DataFrame:
    """Feature table for the given candidates of one match.

    candidates needs only schema.KEY_COLUMNS (match_id, period_id, frame_idx, t).
    Returns a DataFrame with the same index and row order as candidates and
    exactly the columns FEATURE_NAMES, all numeric (float / int / bool as float).

    Only ``frame_idx`` (to locate the frame) and ``period_id`` / ``match_id`` (checked
    for consistency) are read from ``candidates``. Each row depends only on the
    tracking in its own clamped window, so the result does not depend on the other
    rows or their order.
    """
    rows = _candidate_rows(match, candidates)
    out = np.empty((len(rows), len(FEATURE_NAMES)), dtype=np.float64)
    if len(rows):
        frames = match.frames
        ball_x = frames["ball_x"].to_numpy(dtype=np.float64)
        ball_y = frames["ball_y"].to_numpy(dtype=np.float64)
        ball_z = frames["ball_z"].to_numpy(dtype=np.float64)
        alive = frames["ball_alive"].fillna(False).to_numpy(dtype=bool)
        lo, hi = _period_bounds(frames["period_id"].to_numpy())
        is_home_player = np.asarray(match.player_team) == TEAM_HOME
        half_length = match.pitch_length / 2.0
        for a in range(0, len(rows), CHUNK):
            rr = rows[a : a + CHUNK]
            idx = np.clip(rr[:, None] + OFFSETS[None, :], lo[rr][:, None], hi[rr][:, None])
            feats = _features_block(
                idx, ball_x, ball_y, ball_z, alive, match.player_xy, is_home_player, half_length
            )
            for k, name in enumerate(FEATURE_NAMES):
                out[a : a + CHUNK, k] = feats[name]
    if not np.isfinite(out).all():
        bad = [FEATURE_NAMES[k] for k in np.flatnonzero(~np.isfinite(out).all(axis=0))]
        raise RuntimeError(f"non-finite feature values in {bad}")
    return pd.DataFrame(out, index=candidates.index, columns=list(FEATURE_NAMES))
