"""P3 candidate generation: physics rules on the ball trajectory, no labels.

Interface fixed in P0. Implemented by package P3. Must not read ``match.events`` (and does
not read ``frames.ball_owning_team`` either, which is operator-annotated).

Method (per period, nothing crosses a period boundary)
-----------------------------------------------------
1. Smooth ball x, y, z with a centred moving average of ``smooth_window_s`` (each period is
   padded by constant-velocity extrapolation, so period edges create no fake impulse).
2. Mean ball velocity over the ``accel_window_s`` before and after each frame:
   ``v_before = (p[f] - p[f-k]) / k``, ``v_after = (p[f+k] - p[f]) / k`` (x-y only, so
   gravity in flight does not count). Their difference is the impulse of a touch:
   ``accel = |v_after - v_before| / k`` (m/s^2) and ``dir_change`` = angle between them.
3. A frame qualifies when ``accel >= accel_threshold``, or when the direction changes by
   at least ``direction_change_deg`` while the ball moves at ``min_speed`` or more on both
   sides; and a player is within ``max_player_dist_m`` of the ball at some frame within
   ``player_window_s``. Ball height counts: the distance is
   ``sqrt(d_xy^2 + max(0, z - reach_height_m)^2)``, so a kink 5 m up in the air is not a
   touch, but a header at 2 m is. The frame must also be a local maximum of ``accel``
   within ``peak_radius_s`` (the flank of a touch's impulse is not a touch).
4. Dead-ball phases: a frame qualifies only if the ball is in play (``ball_alive``) at
   some frame within ``alive_margin_s``. Set pieces are kicked at the moment the ball
   comes back into play, so they are kept, while carrying the ball around during a
   stoppage is not. (In this feed the ball position is frozen while the ball is dead, so
   the filter rarely bites; restart kicks sit on the last dead frame or the first live one.)
5. Non-maximum suppression with a bounded number of rounds: in each round a qualifying
   frame is accepted if it has the highest ``accel`` among the still active frames within
   ``merge_within_s``; accepted frames and their neighbours are then deactivated. Fixed
   rounds (instead of an unbounded greedy pass) keep every decision local. Worst case
   with the defaults: 3 rounds of radius round(0.3 * 25) = 8 frames make a decision depend
   on the qualifying status of frames within +-40 frames, and whether a frame qualifies
   reads tracking within +-10 frames (the alive margin; kinematics +-6, player window +-5,
   peak radius +-2 on top of the kinematics), so a candidate depends on tracking within
   +-50 frames = 2.0 s of it: inside the +-2 s history / outcome windows.

All operations are vectorised numpy / scipy.ndimage per period, deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter1d, minimum_filter1d

from tracking_events.schema import FPS, MatchData

CANDIDATE_COLUMNS: tuple[str, ...] = (
    "match_id",
    "period_id",
    "frame_idx",
    "t",
    "cand_accel",  # m/s^2, |v_after - v_before| / accel_window
    "cand_dv",  # m/s, |v_after - v_before|
    "cand_dir_change_deg",  # angle between v_before and v_after (NaN if the ball is still)
    "cand_speed_before",  # m/s, mean x-y ball speed over accel_window before the frame
    "cand_speed_after",  # m/s, mean x-y ball speed over accel_window after the frame
    "cand_player_dist",  # m, min ball-player distance (height-aware) within player_window
    "cand_ball_z",  # m, smoothed ball height at the frame
    "cand_alive",  # 1.0 if the ball is in play at the frame, else 0.0
    "cand_rule",  # 1 = acceleration rule, 2 = direction rule only
)


@dataclass(frozen=True)
class CandidateConfig:
    """Thresholds for candidate ball-touch moments (tuned in P3 for recall first)."""

    smooth_window_s: float = 0.12
    accel_window_s: float = 0.2
    accel_threshold: float = 10.0  # m/s^2 over accel_window_s (= 2 m/s impulse at 0.2 s)
    direction_change_deg: float = 30.0
    min_speed: float = 2.0  # m/s, both sides, for the direction rule
    max_player_dist_m: float = 2.0
    player_window_s: float = 0.2
    reach_height_m: float = 2.0
    alive_margin_s: float = 0.4
    peak_radius_s: float = 0.08
    merge_within_s: float = 0.3
    nms_rounds: int = 3


def _frames(seconds: float) -> int:
    return max(round(seconds * FPS), 0)


def _moving_average(a: np.ndarray, w: int) -> np.ndarray:
    """Centred moving average over w rows (edges: nearest value), computed from each window's
    own values only, so the result is exactly local (no running-sum rounding)."""
    if w <= 1:
        return a
    left, right = (w - 1) // 2, w // 2
    padded = np.concatenate([np.repeat(a[:1], left, axis=0), a, np.repeat(a[-1:], right, axis=0)])
    return np.lib.stride_tricks.sliding_window_view(padded, w, axis=0).mean(axis=-1)


def _extrapolate(a: np.ndarray, pad: int) -> np.ndarray:
    """Pad rows at both ends by constant-velocity extrapolation of the x-y columns.

    The velocity is the mean step over (up to) the first / last 3 frames; other columns
    (height) are padded with the edge value.
    """
    n = a.shape[0]
    m = min(3, n - 1)
    v0 = (a[m] - a[0]) / m if m > 0 else np.zeros(a.shape[1])
    v1 = (a[-1] - a[-1 - m]) / m if m > 0 else np.zeros(a.shape[1])
    v0[2:] = 0.0
    v1[2:] = 0.0
    steps = np.arange(1, pad + 1, dtype=np.float64)[:, None]
    head = a[0] - steps[::-1] * v0
    tail = a[-1] + steps * v1
    return np.concatenate([head, a, tail], axis=0)


def _min_player_dist(ball_xy: np.ndarray, player_xy: np.ndarray, chunk: int = 20000) -> np.ndarray:
    """Per frame: min x-y distance between the ball and any player on the pitch (inf if none)."""
    out = np.full(ball_xy.shape[0], np.inf)
    for s in range(0, ball_xy.shape[0], chunk):
        pxy = player_xy[s : s + chunk].astype(np.float64)
        d = np.hypot(
            pxy[..., 0] - ball_xy[s : s + chunk, None, 0],
            pxy[..., 1] - ball_xy[s : s + chunk, None, 1],
        )
        d = np.where(np.isfinite(d), d, np.inf)
        out[s : s + chunk] = d.min(axis=1) if d.shape[1] else np.inf
    return out


def _period_kinematics(ball: np.ndarray, cfg: CandidateConfig) -> dict[str, np.ndarray]:
    """Smoothed ball position and touch kinematics for the frames of ONE period.

    Keys: xy (smoothed x-y), z (smoothed height, 0 where unknown), v_before, v_after
    (mean x-y velocity over accel_window before / after), speed_before, speed_after, dv,
    accel, dir_change_deg (NaN when the ball is (almost) still), ok (False for frames whose
    kinematics read a missing ball position).
    """
    n = ball.shape[0]
    valid = np.isfinite(ball[:, :2]).all(axis=1)
    if not valid.any():
        nan = np.full(n, np.nan)
        return {
            "xy": np.full((n, 2), np.nan),
            "z": np.zeros(n),
            "v_before": np.full((n, 2), np.nan),
            "v_after": np.full((n, 2), np.nan),
            "speed_before": nan,
            "speed_after": nan,
            "dv": nan,
            "accel": nan,
            "dir_change_deg": nan,
            "ok": np.zeros(n, dtype=bool),
        }
    # 1. smoothing (centred moving average). Missing ball positions are filled from the
    # nearest valid frame and flagged via "ok". The period is padded at both ends by
    # constant-velocity extrapolation so that the period edges create no fake impulse.
    filled = _ffill_bfill(ball)
    w = max(_frames(cfg.smooth_window_s), 1)
    k = max(_frames(cfg.accel_window_s), 1)
    pad = w // 2 + k + 1
    ext = _extrapolate(filled, pad)
    sm_ext = _moving_average(ext, w)
    sm = sm_ext[pad : pad + n]

    # 2. impulse over k frames before / after
    xy = sm[:, :2]
    xy_ext = sm_ext[:, :2]
    dt = k / FPS
    v_b = (xy - xy_ext[pad - k : pad - k + n]) / dt
    v_a = (xy_ext[pad + k : pad + k + n] - xy) / dt
    dv_vec = v_a - v_b
    dv = np.hypot(dv_vec[:, 0], dv_vec[:, 1])
    s_b = np.hypot(v_b[:, 0], v_b[:, 1])
    s_a = np.hypot(v_a[:, 0], v_a[:, 1])
    with np.errstate(invalid="ignore", divide="ignore"):
        cosang = (v_b * v_a).sum(axis=1) / (s_b * s_a)
    ang = np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))
    ang = np.where((s_b > 0.05) & (s_a > 0.05), ang, np.nan)
    reach = (w // 2) + k
    ok = minimum_filter1d(valid.astype(np.int8), size=2 * reach + 1, mode="nearest") > 0
    z = sm[:, 2] if sm.shape[1] > 2 else np.zeros(n)
    return {
        "xy": xy,
        "z": np.where(np.isfinite(z), z, 0.0),
        "v_before": v_b,
        "v_after": v_a,
        "speed_before": s_b,
        "speed_after": s_a,
        "dv": dv,
        "accel": dv / dt,
        "dir_change_deg": ang,
        "ok": ok,
    }


def ball_kinematics(match: MatchData, config: CandidateConfig | None = None) -> pd.DataFrame:
    """Per-frame smoothed ball kinematics of the whole match, computed period by period.

    Columns: frame_idx, period_id, t, x, y, z (smoothed), speed_before, speed_after, dv,
    accel, dir_change_deg, ok. Tracking only. Diagnostic helper (``labels`` does not use it).
    """
    cfg = config or CandidateConfig()
    fr = match.frames
    ball = fr[["ball_x", "ball_y", "ball_z"]].to_numpy(dtype=np.float64)
    cols: dict[str, list[np.ndarray]] = {}
    for s, e in _period_slices(fr["period_id"].to_numpy()):
        kin = _period_kinematics(ball[s:e], cfg)
        kin["x"], kin["y"] = kin["xy"][:, 0], kin["xy"][:, 1]
        for key in (
            "x",
            "y",
            "z",
            "speed_before",
            "speed_after",
            "dv",
            "accel",
            "dir_change_deg",
            "ok",
        ):
            cols.setdefault(key, []).append(kin[key])
    out = pd.DataFrame({k: np.concatenate(v) for k, v in cols.items()}) if cols else pd.DataFrame()
    out.insert(0, "t", fr["t"].to_numpy())
    out.insert(0, "period_id", fr["period_id"].to_numpy())
    out.insert(0, "frame_idx", fr["frame_idx"].to_numpy())
    return out


def _period_slices(period: np.ndarray) -> list[tuple[int, int]]:
    """(start, stop) row slices of the periods; frames must be contiguous per period."""
    out = []
    for p in pd.unique(period):
        rows = np.flatnonzero(period == p)
        s, e = int(rows[0]), int(rows[-1]) + 1
        if e - s != rows.size:
            raise ValueError(f"frames of period {p} are not contiguous")
        out.append((s, e))
    return out


def _period_candidates(
    ball: np.ndarray,
    alive: np.ndarray,
    player_xy: np.ndarray,
    cfg: CandidateConfig,
) -> dict[str, np.ndarray]:
    """Candidate positions (relative to the period start) and diagnostics for one period."""
    kin = _period_kinematics(ball, cfg)
    accel, ang = kin["accel"], kin["dir_change_deg"]
    s_b, s_a, z = kin["speed_before"], kin["speed_after"], kin["z"]

    # 3. player within reach (height-aware), within +- player_window
    d_xy = _min_player_dist(kin["xy"], player_xy)
    d_eff = np.sqrt(d_xy**2 + np.maximum(z - cfg.reach_height_m, 0.0) ** 2)
    pw = _frames(cfg.player_window_s)
    d_near = minimum_filter1d(d_eff, size=2 * pw + 1, mode="nearest") if pw else d_eff

    # 4. ball in play within +- alive_margin
    am = _frames(cfg.alive_margin_s)
    alive_i = alive.astype(np.int8)
    alive_near = (maximum_filter1d(alive_i, size=2 * am + 1, mode="nearest") if am else alive_i) > 0

    with np.errstate(invalid="ignore"):
        rule_acc = accel >= cfg.accel_threshold
        rule_dir = (np.nan_to_num(ang, nan=0.0) >= cfg.direction_change_deg) & (
            np.minimum(s_b, s_a) >= cfg.min_speed
        )
    # a candidate must be a local maximum of the impulse (not the smeared flank of a touch)
    pr = _frames(cfg.peak_radius_s)
    acc0 = np.nan_to_num(accel, nan=0.0)
    peak = acc0 >= maximum_filter1d(acc0, size=2 * pr + 1, mode="nearest") if pr else True
    qualifies = (
        (rule_acc | rule_dir)
        & peak
        & (d_near <= cfg.max_player_dist_m)
        & alive_near
        & kin["ok"]
    )

    # 5. bounded non-maximum suppression
    pos = _bounded_nms(accel, qualifies, _frames(cfg.merge_within_s), cfg.nms_rounds)
    return {
        "pos": pos,
        "cand_accel": accel[pos],
        "cand_dv": kin["dv"][pos],
        "cand_dir_change_deg": ang[pos],
        "cand_speed_before": s_b[pos],
        "cand_speed_after": s_a[pos],
        "cand_player_dist": d_near[pos],
        "cand_ball_z": z[pos],
        "cand_alive": alive[pos].astype(np.float64),
        "cand_rule": np.where(rule_acc[pos], 1, 2).astype(np.int64),
    }


def _ffill_bfill(a: np.ndarray) -> np.ndarray:
    """Fill NaN rows (any NaN in x-y) with the nearest earlier valid row, then later."""
    a = a.astype(np.float64, copy=True)
    bad = ~np.isfinite(a[:, :2]).all(axis=1)
    if not bad.any():
        if a.shape[1] > 2:
            a[:, 2] = np.where(np.isfinite(a[:, 2]), a[:, 2], 0.0)
        return a
    idx = np.where(~bad, np.arange(a.shape[0]), -1)
    idx = np.maximum.accumulate(idx)
    first = int(np.flatnonzero(~bad)[0])
    idx[idx < 0] = first
    a = a[idx]
    if a.shape[1] > 2:
        a[:, 2] = np.where(np.isfinite(a[:, 2]), a[:, 2], 0.0)
    return a


def _bounded_nms(score: np.ndarray, mask: np.ndarray, radius: int, rounds: int) -> np.ndarray:
    """Positions kept by ``rounds`` rounds of local non-maximum suppression.

    A frame is accepted in a round if it is active and holds the strictly highest key among
    active frames within ``radius`` (key = score with ties broken towards the earlier
    frame). Accepted frames and every frame within ``radius`` of them become inactive.
    Kept frames are therefore more than ``radius`` frames apart.
    """
    n = score.size
    if n == 0 or not mask.any():
        return np.zeros(0, dtype=np.int64)
    # rank keys: higher score first, earlier frame first on ties -> unique integer ranks
    order = np.lexsort((np.arange(n), -np.nan_to_num(score, nan=-np.inf)))
    rank = np.empty(n, dtype=np.float64)
    rank[order] = np.arange(n, 0, -1, dtype=np.float64)  # higher = better
    active = mask.copy()
    kept = np.zeros(n, dtype=bool)
    size = 2 * radius + 1
    for _ in range(max(rounds, 1)):
        if not active.any():
            break
        key = np.where(active, rank, -1.0)
        local_max = maximum_filter1d(key, size=size, mode="constant", cval=-1.0)
        accept = active & (key == local_max)
        if not accept.any():
            break
        kept |= accept
        blocked = maximum_filter1d(accept.astype(np.int8), size=size, mode="constant") > 0
        active &= ~blocked
    return np.flatnonzero(kept).astype(np.int64)


def find_candidates(match: MatchData, config: CandidateConfig | None = None) -> pd.DataFrame:
    """Candidate ball-touch frames for one match.

    Returns a DataFrame with at least the KEY_COLUMNS (match_id, period_id,
    frame_idx, t), sorted by frame_idx, unique frame_idx, RangeIndex. Extra
    diagnostic columns are prefixed "cand_" (see ``CANDIDATE_COLUMNS``).
    Uses tracking only: ball x/y/z, ball_alive and player positions.
    """
    cfg = config or CandidateConfig()
    fr = match.frames
    period = fr["period_id"].to_numpy()
    fidx = fr["frame_idx"].to_numpy(dtype=np.int64)
    t = fr["t"].to_numpy(dtype=np.float64)
    ball = fr[["ball_x", "ball_y", "ball_z"]].to_numpy(dtype=np.float64)
    alive = fr["ball_alive"].to_numpy().astype(bool)

    parts: list[pd.DataFrame] = []
    for s, e in _period_slices(period):
        res = _period_candidates(ball[s:e], alive[s:e], match.player_xy[s:e], cfg)
        pos = res.pop("pos")
        parts.append(
            pd.DataFrame(
                {
                    "match_id": match.match_id,
                    "period_id": period[s + pos],
                    "frame_idx": fidx[s + pos],
                    "t": t[s + pos],
                    **res,
                }
            )
        )
    if parts:
        out = pd.concat(parts, ignore_index=True)
    else:
        out = pd.DataFrame({c: pd.Series(dtype=float) for c in CANDIDATE_COLUMNS})
        out["match_id"] = out["match_id"].astype(object)
        out["period_id"] = out["period_id"].astype(np.int64)
        out["frame_idx"] = out["frame_idx"].astype(np.int64)
    out = out.sort_values("frame_idx", kind="mergesort").reset_index(drop=True)
    return out[list(CANDIDATE_COLUMNS)]
