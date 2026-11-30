"""P3 labels: map events to classes, align the event clock and match candidates to events.

Interface fixed in P0. Implemented by package P3.

Overview
--------
``event_classes``
    Explicit mapping from the event type names that occur in the 7 matches to the
    classes ``pass`` / ``shot`` / ``other`` or ``None`` (not an on-ball event, dropped
    from scoring). Unknown types map to ``None`` with a logged warning.
``estimate_time_offsets``
    The event clock is only loosely synchronised with the tracking. Per period, a
    constant offset is chosen that maximises the number of pass events with a candidate
    within the tolerance (player-aware when ``match`` is passed: the passer must be at
    the ball at that candidate). This uses labels only to fix the label clock; it never
    becomes a model input. ``estimate_local_offsets`` (slowly varying, piecewise linear)
    and ``offset_profile`` (per 10-15 min block) are stability diagnostics.
``synchronise_events``
    Per-event synchronisation for the "synced" label variant: each pass and shot is moved
    onto the kick of its own player found in the tracking (never onto a candidate; this
    module does not import the candidate detector). Used for the primary dataset; the
    "rawclock" variant keeps the aligned clock.
``labelled_events``
    Scoring events on the tracking clock (offsets applied), one row per physical touch:
    on-ball events of the same period that lie within one frame of each other
    (for example a ``recovery`` logged at the same instant as the ``pass`` that
    follows it, or a ``TacklingGame`` duel and the ``OtherBallAction`` that is its ball
    contact) are merged into one event, keeping the highest-priority class
    (shot > pass > other); passes / shots of different players are never merged.
``label_candidates``
    One-to-one matching, per period: maximise the number of matched pairs, then minimise
    the total ``|dt|``; class priority shot > pass > other breaks exact ties.
``candidate_recall`` / ``matching_rate``
    Share of events with any candidate within the tolerance (not one-to-one), and
    share of events that receive their own candidate in the one-to-one matching.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from tracking_events.schema import (
    CLASS_NAMES,
    CLASS_TO_INT,
    EVENT_CLASSES,
    FPS,
    TOLERANCE_S,
    MatchData,
)

log = logging.getLogger(__name__)

# Every event type that occurs in the 7 cached matches (results/data_summary.md), mapped
# to a class. None = not an on-ball action of a player: dropped from scoring.
EVENT_TYPE_TO_CLASS: dict[str, str | None] = {
    # passes, crosses, set-piece passes (kick-off, throw-in, free kick, corner, goal kick)
    "pass": "pass",
    # shots at goal (incl. blocked and off target)
    "shot": "shot",
    # a player plays or contests the ball
    "TacklingGame": "other",  # duel (ground or aerial) for the ball
    "OtherBallAction": "other",  # clearance, block, keeper action, other ball contact
    "recovery": "other",  # ball won / picked up (often logged at the same time as a pass)
    "BallDeflection": "other",  # deflection of the ball by a player
    "Nutmeg": "other",  # ball played through an opponent's legs
    # not an on-ball action of a player
    "Delete": None,  # deleted feed entry
    "ball_out": None,  # synthetic, created by kloppy, no coordinates
    "foul_committed": None,
    "substitution": None,
    "card": None,
    "PenaltyNotAwarded": None,
    "Offside": None,
    "RefereeBall": None,  # drop ball by the referee
    "SpectacularPlay": None,  # highlight annotation of another action
    "ChanceWithoutShot": None,  # annotation, no shot taken
    "VideoAssistantAction": None,
    "PossessionLossBeforeGoal": None,  # annotation
    "Run": None,  # off-ball run
    "FairPlay": None,
    "PlayerNotSentOff": None,
    "CautionTeamofficial": None,
    "OtherPlayerAction": None,  # logged with substitutions
    "SitterPrevented": None,  # annotation of a prevented big chance
    "FaultExecution": None,  # incorrectly taken restart
    "GoalDisallowed": None,
}

# Higher-priority classes win ties in matching and when co-timed events are merged.
CLASS_PRIORITY: dict[str, int] = {"shot": 0, "pass": 1, "other": 2}

OFFSET_GRID_S: np.ndarray = np.round(np.arange(-2.0, 2.0 + 1e-9, 0.04), 2)

_EPS_T = 1e-6  # float slack when comparing time differences with the tolerance
_LABELLED_COLUMNS = (
    "match_id",
    "event_id",
    "period_id",
    "t",
    "t_raw",
    "t_aligned",
    "sync_shift_s",
    "synced",
    "frame_idx",
    "event_type",
    "label_name",
    "team",
    "player_id",
    "set_piece_type",
    "merged_event_ids",
)


def event_classes(events: pd.DataFrame) -> pd.Series:
    """Map each row of an events table (schema.EVENT_COLUMNS) to a class name.

    Returns a Series aligned to events.index with values in schema.EVENT_CLASSES
    ("pass", "shot", "other") or None for events that are not on-ball events
    (substitutions, cards, deleted events, ...), which are dropped from scoring.
    Event types not in ``EVENT_TYPE_TO_CLASS`` map to None and are logged as a warning.
    """
    types = events["event_type"]
    unknown = sorted({str(t) for t in types.unique() if t not in EVENT_TYPE_TO_CLASS})
    if unknown:
        log.warning("unknown event types mapped to None (dropped from scoring): %s", unknown)
    values = [EVENT_TYPE_TO_CLASS.get(t) for t in types]
    return pd.Series(values, index=events.index, dtype=object, name="label_name")


# ---------------------------------------------------------------------------
# Time differences between events and candidates
# ---------------------------------------------------------------------------


def _nearest_abs_dt(
    cand_period: np.ndarray, cand_t: np.ndarray, ev_period: np.ndarray, ev_t: np.ndarray
) -> np.ndarray:
    """|t_event - t_nearest_candidate| in the same period (inf if the period has none)."""
    out = np.full(ev_t.shape, np.inf)
    for p in np.unique(ev_period):
        ct = np.sort(cand_t[cand_period == p])
        em = ev_period == p
        if ct.size == 0:
            continue
        et = ev_t[em]
        pos = np.searchsorted(ct, et)
        lo = ct[np.clip(pos - 1, 0, ct.size - 1)]
        hi = ct[np.clip(pos, 0, ct.size - 1)]
        out[em] = np.minimum(np.abs(et - lo), np.abs(hi - et))
    return out


def _best_offset(counts: np.ndarray, grid: np.ndarray, prefer: float = 0.0) -> float:
    """Offset with the most hits; ties go to the offset closest to ``prefer``, then the lower."""
    best = counts.max()
    tied = grid[counts == best]
    order = np.lexsort((tied, np.abs(tied - prefer)))
    return float(tied[order[0]])


def _offset_hits(
    candidates: pd.DataFrame,
    ev: pd.DataFrame,
    grid: np.ndarray,
    tolerance_s: float,
    match: MatchData | None,
    player_dist_m: float,
) -> np.ndarray:
    """Bool matrix (n_events, n_grid) for the events of ONE period: is there a candidate
    within tolerance_s of the event's raw time + offset (player-aware if match is given)."""
    t_col = "t_raw" if "t_raw" in ev.columns else "t"
    et = ev[t_col].to_numpy(dtype=np.float64)
    order = np.argsort(candidates["t"].to_numpy(dtype=np.float64), kind="mergesort")
    ct = candidates["t"].to_numpy(dtype=np.float64)[order]
    hits = np.zeros((et.size, grid.size), dtype=bool)
    if ct.size == 0 or et.size == 0:
        return hits
    if match is None:
        shifted = et[:, None] + grid[None, :]
        lo = np.searchsorted(ct, shifted - tolerance_s - _EPS_T, side="left")
        hi = np.searchsorted(ct, shifted + tolerance_s + _EPS_T, side="right")
        return hi > lo
    cf = candidates["frame_idx"].to_numpy(dtype=np.int64)[order]
    ball = match.frames[["ball_x", "ball_y"]].to_numpy(dtype=np.float64)
    col = {pid: i for i, pid in enumerate(match.player_ids)}
    players = ev["player_id"].to_numpy() if "player_id" in ev.columns else [None] * len(ev)
    lo = np.searchsorted(ct, et + grid.min() - tolerance_s - _EPS_T, side="left")
    hi = np.searchsorted(ct, et + grid.max() + tolerance_s + _EPS_T, side="right")
    for i in range(et.size):
        if hi[i] <= lo[i]:
            continue
        times = ct[lo[i] : hi[i]]
        pc = col.get(players[i]) if isinstance(players[i], str) else None
        if pc is not None:
            f = cf[lo[i] : hi[i]]
            pxy = match.player_xy[f, pc].astype(np.float64)
            d = np.hypot(pxy[:, 0] - ball[f, 0], pxy[:, 1] - ball[f, 1])
            times = times[np.nan_to_num(d, nan=np.inf) <= player_dist_m]
            if times.size == 0:
                continue
        shifted = et[i] + grid
        hits[i] = (np.abs(times[None, :] - shifted[:, None]) <= tolerance_s + _EPS_T).any(axis=1)
    return hits


def estimate_time_offsets(
    candidates: pd.DataFrame,
    events: pd.DataFrame,
    tolerance_s: float = TOLERANCE_S,
    grid: np.ndarray | None = None,
    per_period: bool = True,
    event_class: str = "pass",
    match: MatchData | None = None,
    player_dist_m: float = 2.0,
) -> dict[int, float]:
    """Constant offset (seconds) per period to ADD to event t so events line up with tracking.

    events is a raw events table (schema.EVENT_COLUMNS) or the output of ``labelled_events``
    (then the column ``t_raw`` is used, so the estimate is always relative to the raw clock).
    For each period, every offset of ``grid`` (default -2 .. +2 s in 0.04 s steps) is scored
    by the number of ``event_class`` events with a candidate within ``tolerance_s``; the best
    offset wins, ties go towards 0. With ``per_period=False`` one offset is fitted to the
    whole match and returned for every period. Periods without such events get 0.0.

    With ``match`` given (recommended), a candidate only counts for an event if the event's
    own player is within ``player_dist_m`` of the ball at the candidate frame (events whose
    player is not tracked count any candidate). Without it, a pass event shifted onto the
    reception of the same pass also counts, which biases the offset towards positive values.
    """
    grid = OFFSET_GRID_S if grid is None else np.asarray(grid, dtype=np.float64)
    ev = _class_events(events, event_class)
    periods = sorted(
        {int(p) for p in candidates["period_id"].unique()} | {int(p) for p in ev["period_id"]}
    )
    total = np.zeros(grid.size, dtype=np.int64)
    out: dict[int, float] = {}
    for p in periods:
        cp = candidates[candidates["period_id"] == p]
        ep = ev[ev["period_id"] == p]
        counts = _offset_hits(cp, ep, grid, tolerance_s, match, player_dist_m).sum(axis=0)
        total += counts
        out[p] = _best_offset(counts, grid) if len(ep) and counts.max() > 0 else 0.0
    if not per_period:
        o = _best_offset(total, grid) if total.max() > 0 else 0.0
        out = {p: o for p in periods}
    return out


# A slowly varying offset: per period, (knot times on the raw event clock, offsets at the
# knots); the offset at time t is the linear interpolation, constant beyond the end knots.
LocalOffsets = dict[int, tuple[np.ndarray, np.ndarray]]
OffsetSpec = Mapping[int, "float | tuple[np.ndarray, np.ndarray]"]


def estimate_local_offsets(
    candidates: pd.DataFrame,
    events: pd.DataFrame,
    tolerance_s: float = TOLERANCE_S,
    half_window_s: float = 300.0,
    step_s: float = 60.0,
    grid: np.ndarray | None = None,
    event_class: str = "pass",
    match: MatchData | None = None,
    player_dist_m: float = 2.0,
    median_knots: int = 3,
) -> LocalOffsets:
    """Slowly varying label-clock offset per period (piecewise linear in time).

    Knots every ``step_s`` seconds of the raw event clock. At each knot the offset is chosen
    as in ``estimate_time_offsets`` but only from the ``event_class`` events within
    ``half_window_s`` of the knot (ties go to the constant per-period offset); the knot
    values are then smoothed with a running median over ``median_knots`` knots. The result
    is a smooth correction of the label clock, never a per-event move.
    """
    grid = OFFSET_GRID_S if grid is None else np.asarray(grid, dtype=np.float64)
    ev = _class_events(events, event_class)
    t_col = "t_raw" if "t_raw" in ev.columns else "t"
    out: LocalOffsets = {}
    periods = sorted(
        {int(p) for p in candidates["period_id"].unique()} | {int(p) for p in ev["period_id"]}
    )
    for p in periods:
        cp = candidates[candidates["period_id"] == p]
        ep = ev[ev["period_id"] == p]
        if len(ep) == 0:
            out[p] = (np.array([0.0]), np.array([0.0]))
            continue
        hits = _offset_hits(cp, ep, grid, tolerance_s, match, player_dist_m)
        counts = hits.sum(axis=0)
        const = _best_offset(counts, grid) if counts.max() > 0 else 0.0
        et = ep[t_col].to_numpy(dtype=np.float64)
        knots = np.arange(0.0, max(float(et.max()), 0.0) + step_s, step_s)
        vals = np.full(knots.size, const)
        for k, kt in enumerate(knots):
            sel = np.abs(et - kt) <= half_window_s
            c = hits[sel].sum(axis=0)
            if sel.any() and c.max() > 0:
                vals[k] = _best_offset(c, grid, prefer=const)
        if median_knots > 1 and vals.size >= median_knots:
            from scipy.ndimage import median_filter

            vals = median_filter(vals, size=median_knots, mode="nearest")
        out[p] = (knots, vals.astype(np.float64))
    return out


def offset_at(offsets: OffsetSpec | None, period_id: np.ndarray, t_raw: np.ndarray) -> np.ndarray:
    """Offset (seconds) for each (period, raw time): constant or piecewise linear per period."""
    period_id = np.asarray(period_id)
    t_raw = np.asarray(t_raw, dtype=np.float64)
    out = np.zeros(t_raw.shape, dtype=np.float64)
    if not offsets:
        return out
    for p, spec in offsets.items():
        sel = period_id == p
        if not sel.any():
            continue
        if isinstance(spec, tuple):
            knots, vals = (np.asarray(x, dtype=np.float64) for x in spec)
            out[sel] = np.interp(t_raw[sel], knots, vals)
        else:
            out[sel] = float(spec)
    return out


def offset_profile(
    candidates: pd.DataFrame,
    events: pd.DataFrame,
    tolerance_s: float = TOLERANCE_S,
    chunk_s: float = 900.0,
    grid: np.ndarray | None = None,
    event_class: str = "pass",
    match: MatchData | None = None,
    player_dist_m: float = 2.0,
) -> pd.DataFrame:
    """Best offset per period and per ``chunk_s`` block of the period (stability check).

    Same scoring as ``estimate_time_offsets``. Returns columns period_id, chunk (0, 1, ...),
    t_start, n_events, best_offset_s, n_hits (at the best offset).
    """
    grid = OFFSET_GRID_S if grid is None else np.asarray(grid, dtype=np.float64)
    ev = _class_events(events, event_class)
    t_col = "t_raw" if "t_raw" in ev.columns else "t"
    rows = []
    for p in sorted(int(x) for x in ev["period_id"].unique()):
        cp = candidates[candidates["period_id"] == p]
        ep = ev[ev["period_id"] == p]
        hits = _offset_hits(cp, ep, grid, tolerance_s, match, player_dist_m)
        chunk = np.floor(np.maximum(ep[t_col].to_numpy(dtype=np.float64), 0.0) / chunk_s)
        for c in np.unique(chunk):
            counts = hits[chunk == c].sum(axis=0)
            rows.append(
                {
                    "period_id": p,
                    "chunk": int(c),
                    "t_start": float(c * chunk_s),
                    "n_events": int((chunk == c).sum()),
                    "best_offset_s": _best_offset(counts, grid),
                    "n_hits": int(counts.max()),
                }
            )
    return pd.DataFrame(rows)


def _class_events(events: pd.DataFrame, event_class: str) -> pd.DataFrame:
    if "label_name" in events.columns:
        return events[events["label_name"] == event_class]
    return events[event_classes(events) == event_class]


# ---------------------------------------------------------------------------
# Scoring events
# ---------------------------------------------------------------------------


def labelled_events(
    events: pd.DataFrame,
    match_id: str,
    offsets: OffsetSpec | None = None,
    frames: pd.DataFrame | None = None,
    merge_within_s: float = 1.0 / FPS,
) -> pd.DataFrame:
    """Events that count for scoring, on the tracking clock.

    Keeps events whose class (``event_classes``) is not None. ``offsets`` is added to ``t``:
    per period either a constant (``estimate_time_offsets``) or (knots, values) of a slowly
    varying offset (``estimate_local_offsets``), evaluated at the raw time; the raw time is
    kept in ``t_raw``. When ``frames`` is given, events whose raw time lies outside their
    period's frame range (more than half a frame) are dropped, and ``frame_idx`` is
    recomputed as the nearest frame of the same period for the shifted time (clamped to the
    period's frame range); without ``frames`` it is shifted by ``round(offset * FPS)``.

    On-ball events of the same period whose raw times differ by at most
    ``merge_within_s`` (default one frame) describe one touch and are merged into a single
    row, keeping the event with the highest-priority class (shot > pass > other; earlier
    event on equal class), except that passes / shots of different players are never
    merged (each stays a scoring event); the ids of the absorbed events go to
    ``merged_event_ids`` (comma-separated, "" if none). Pass ``merge_within_s=-1`` to
    disable merging.

    Columns: match_id, event_id, period_id, t, t_raw, t_aligned (= t here), sync_shift_s
    (0.0), synced (False), frame_idx, event_type, label_name, team, player_id,
    set_piece_type, merged_event_ids. Sorted by (period_id, t). ``synchronise_events``
    can then move passes and shots onto their kicks; merging happens here, before that,
    on the raw clock, and never after it.
    """
    cls = event_classes(events)
    ev = events.loc[cls.notna()].copy()
    ev["label_name"] = cls[cls.notna()]
    ev = ev.sort_values(["period_id", "t", "event_id"], kind="mergesort").reset_index(drop=True)
    ev["t_raw"] = ev["t"].astype(np.float64)
    if frames is not None:
        ev = ev.loc[_inside_frames(ev, frames)].reset_index(drop=True)
    ev["merged_event_ids"] = ""
    ev = _merge_cotimed(ev, merge_within_s)

    off = offset_at(offsets, ev["period_id"].to_numpy(), ev["t_raw"].to_numpy())
    ev["t"] = ev["t_raw"].to_numpy() + off
    if frames is not None:
        from tracking_events.data import nearest_frame_idx

        ev["frame_idx"] = nearest_frame_idx(
            frames["period_id"].to_numpy(),
            frames["t"].to_numpy(),
            ev["period_id"].to_numpy(),
            ev["t"].to_numpy(),
        )
    else:
        shift = np.round(off * FPS).astype(np.int64)
        ev["frame_idx"] = np.maximum(ev["frame_idx"].to_numpy(dtype=np.int64) + shift, 0)
    ev["match_id"] = match_id
    ev["t_aligned"] = ev["t"].to_numpy(dtype=np.float64)
    ev["sync_shift_s"] = 0.0
    ev["synced"] = False
    for col in ("team", "player_id", "set_piece_type"):
        if col not in ev.columns:
            ev[col] = None
    ev = ev.sort_values(["period_id", "t", "event_id"], kind="mergesort").reset_index(drop=True)
    return ev[list(_LABELLED_COLUMNS)]


def _inside_frames(ev: pd.DataFrame, frames: pd.DataFrame) -> np.ndarray:
    """Mask: raw event time within its period's frame range (half a frame of slack)."""
    rng = frames.groupby("period_id")["t"].agg(["min", "max"])
    half = 0.5 / FPS
    t_min = ev["period_id"].map(rng["min"]).to_numpy(dtype=np.float64)
    t_max = ev["period_id"].map(rng["max"]).to_numpy(dtype=np.float64)
    t = ev["t_raw"].to_numpy(dtype=np.float64)
    with np.errstate(invalid="ignore"):
        return (t >= t_min - half) & (t <= t_max + half)


def _merge_cotimed(ev: pd.DataFrame, merge_within_s: float) -> pd.DataFrame:
    """Merge chains of co-timed events of one period (one row per physical touch).

    Within a chain of events whose consecutive raw times differ by at most merge_within_s:
    passes / shots of the same player merge into one (highest priority, then earliest);
    passes / shots of different players are distinct touches and are all kept; "other"
    events are absorbed into the highest-priority kept event (or, in a chain without passes
    and shots, into its highest-priority, earliest event).
    """
    if merge_within_s < 0 or len(ev) < 2:
        return ev
    t = ev["t_raw"].to_numpy()
    p = ev["period_id"].to_numpy()
    new_group = np.ones(len(ev), dtype=bool)
    new_group[1:] = (p[1:] != p[:-1]) | (np.diff(t) > merge_within_s + _EPS_T)
    group = np.cumsum(new_group)
    if group[-1] == len(ev):
        return ev
    prio = ev["label_name"].map(CLASS_PRIORITY).to_numpy()
    names = ev["label_name"].to_numpy()
    players = ev["player_id"].to_numpy() if "player_id" in ev.columns else [None] * len(ev)
    keep = np.zeros(len(ev), dtype=bool)
    merged = ev["merged_event_ids"].to_numpy().copy()
    ids = ev["event_id"].astype(str).to_numpy()

    def best_of(members: list[int]) -> int:
        m = np.asarray(members)
        return int(m[np.lexsort((m, prio[m]))[0]])

    for g in np.unique(group):
        idx = [int(i) for i in np.flatnonzero(group == g)]
        if len(idx) == 1:
            keep[idx[0]] = True
            continue
        kicks = [i for i in idx if names[i] in ("pass", "shot")]
        absorbed: dict[int, list[int]] = {}
        if kicks:
            by_player: dict[str, list[int]] = {}
            for i in kicks:
                key = players[i] if isinstance(players[i], str) else ""
                by_player.setdefault(key, []).append(i)
            keepers = []
            for members in by_player.values():
                b = best_of(members)
                keepers.append(b)
                absorbed[b] = [i for i in members if i != b]
            head = best_of(keepers)
            absorbed[head] += [i for i in idx if i not in kicks]
        else:
            head = best_of(idx)
            absorbed[head] = [i for i in idx if i != head]
        for k, members in absorbed.items():
            keep[k] = True
            merged[k] = ",".join(ids[i] for i in sorted(members))
    ev = ev.copy()
    ev["merged_event_ids"] = merged
    return ev.loc[keep].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Optional per-event refinement of the label clock
# ---------------------------------------------------------------------------


# Kick rule of the per-event synchronisation. Deliberately independent of the candidate
# detector (candidates.CandidateConfig): its own smoothing, impulse and thresholds, and it
# needs the event's own player at the ball.
SYNC_WINDOW_S = 3.0  # search kicks within +- this of the aligned event time (same period)
SYNC_SMOOTH_S = 0.12  # centred moving average of ball x-y
SYNC_IMPULSE_WINDOW_S = 0.2  # mean ball velocity before / after a frame over this window
SYNC_CONTACT_DIST_M = 1.8  # the event's player is within this x-y distance of the ball
SYNC_KICK_MIN_SPEED = 5.0  # m/s, mean ball speed over the impulse window after the kick
SYNC_LEAVE_AFTER_S = 0.6  # ... and this long after the kick the ball is ...
SYNC_LEAVE_DIST_M = 2.5  # ... at least this much further from the player than at the kick
SYNC_KICK_SEPARATION_S = 0.2  # one kick per player within +- this (strongest impulse)
SYNC_COLLISION_S = 0.08  # two events of different players on one kick if within this

_SYNC_CLASSES = ("pass", "shot")


def _local_mean(a: np.ndarray, w: int) -> np.ndarray:
    """Centred moving average over w rows, nearest-value edges, exactly local."""
    if w <= 1:
        return a
    left, right = (w - 1) // 2, w // 2
    padded = np.concatenate([np.repeat(a[:1], left, axis=0), a, np.repeat(a[-1:], right, axis=0)])
    return np.lib.stride_tricks.sliding_window_view(padded, w, axis=0).mean(axis=-1)


def _sync_ball_kinematics(match: MatchData) -> dict[str, np.ndarray]:
    """Per frame, period by period: smoothed ball x-y, speed after, impulse (m/s)."""
    fr = match.frames
    ball = fr[["ball_x", "ball_y"]].to_numpy(dtype=np.float64)
    period = fr["period_id"].to_numpy()
    n = len(fr)
    xy = np.full((n, 2), np.nan)
    speed_after = np.zeros(n)
    impulse = np.zeros(n)
    w = max(round(SYNC_SMOOTH_S * FPS), 1)
    k = max(round(SYNC_IMPULSE_WINDOW_S * FPS), 1)
    for p in pd.unique(period):
        rows = np.flatnonzero(period == p)
        s, e = int(rows[0]), int(rows[-1]) + 1
        b = ball[s:e]
        ok = np.isfinite(b).all(axis=1)
        if not ok.any():
            continue
        idx = np.where(ok, np.arange(b.shape[0]), -1)
        idx = np.maximum.accumulate(idx)
        idx[idx < 0] = int(np.flatnonzero(ok)[0])
        sm = _local_mean(b[idx], w)
        before = np.vstack([np.repeat(sm[:1], k, axis=0), sm[:-k]]) if sm.shape[0] > k else sm
        after = np.vstack([sm[k:], np.repeat(sm[-1:], k, axis=0)]) if sm.shape[0] > k else sm
        v_b = (sm - before) * FPS / k
        v_a = (after - sm) * FPS / k
        xy[s:e] = np.where(ok[:, None], sm, np.nan)
        speed_after[s:e] = np.hypot(v_a[:, 0], v_a[:, 1])
        impulse[s:e] = np.hypot(*(v_a - v_b).T)
    return {"xy": xy, "speed_after": speed_after, "impulse": impulse, "period": period}


def _player_kicks(match: MatchData, kin: dict[str, np.ndarray], pc: int) -> np.ndarray:
    """Frames at which player column pc kicks the ball (see the SYNC_* constants)."""
    from scipy.ndimage import maximum_filter1d

    xy, period = kin["xy"], kin["period"]
    pxy = match.player_xy[:, pc].astype(np.float64)
    d = np.hypot(pxy[:, 0] - xy[:, 0], pxy[:, 1] - xy[:, 1])
    lag = max(round(SYNC_LEAVE_AFTER_S * FPS), 1)
    n = d.size
    later = np.minimum(np.arange(n) + lag, n - 1)
    same_period = period[later] == period
    with np.errstate(invalid="ignore"):
        qual = (
            (d <= SYNC_CONTACT_DIST_M)
            & (kin["speed_after"] >= SYNC_KICK_MIN_SPEED)
            & same_period
            & (d[later] >= d + SYNC_LEAVE_DIST_M)
        )
    qual &= np.isfinite(d) & np.isfinite(d[later])
    if not qual.any():
        return np.zeros(0, dtype=np.int64)
    # one kick per separation window: the qualifying frame with the strongest impulse
    # (ties -> earliest), computed per period so that nothing crosses a boundary
    r = max(round(SYNC_KICK_SEPARATION_S * FPS), 1)
    score = np.where(qual, kin["impulse"], -1.0)
    out = []
    for p in pd.unique(period):
        rows = np.flatnonzero(period == p)
        s, e = int(rows[0]), int(rows[-1]) + 1
        sc = score[s:e]
        # strictly unique keys: impulse rank with the earlier frame first on ties
        order = np.lexsort((np.arange(sc.size), -sc))
        key = np.empty(sc.size)
        key[order] = np.arange(sc.size, 0, -1, dtype=np.float64)
        key[sc < 0] = -1.0
        mx = maximum_filter1d(key, size=2 * r + 1, mode="constant", cval=-1.0)
        out.append(s + np.flatnonzero((key >= 0) & (key == mx)))
    return np.concatenate(out).astype(np.int64)


def _align_in_order(ev_t: np.ndarray, kick_t: np.ndarray, window: float) -> list[int]:
    """Order-preserving one-to-one assignment of events to kicks (both sorted by time).

    Maximises the number of assigned events with |kick - event| <= window, then minimises
    the total |shift| (0.1 ms grid). Returns, per event, the kick position or -1.
    """
    n, m = ev_t.size, kick_t.size
    if n == 0 or m == 0:
        return [-1] * n
    cost = np.round(np.abs(ev_t[:, None] - kick_t[None, :]) * 1e4).astype(np.int64)
    ok = np.abs(ev_t[:, None] - kick_t[None, :]) <= window + _EPS_T
    # score = (count, -cost) packed into one integer: count dominates
    big = int(cost.max()) * n + 1
    f = np.zeros((n + 1, m + 1), dtype=np.int64)
    move = np.zeros((n + 1, m + 1), dtype=np.int8)  # 0 skip event, 1 skip kick, 2 pair
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            best, mv = f[i - 1, j], 0
            if f[i, j - 1] > best:
                best, mv = f[i, j - 1], 1
            if ok[i - 1, j - 1]:
                cand = f[i - 1, j - 1] + big - cost[i - 1, j - 1]
                if cand > best:
                    best, mv = cand, 2
            f[i, j], move[i, j] = best, mv
    out = [-1] * n
    i, j = n, m
    while i > 0 and j > 0:
        mv = move[i, j]
        if mv == 2:
            out[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif mv == 1:
            j -= 1
        else:
            i -= 1
    return out


def synchronise_events(
    events: pd.DataFrame, match: MatchData, window_s: float = SYNC_WINDOW_S
) -> pd.DataFrame:
    """Move each pass and shot onto the kick of its own player (per-event synchronisation).

    ``events`` is the output of ``labelled_events`` (aligned clock). Reads only the events'
    own fields (event_id, period_id, t, label_name, player_id) and the tracking in ``match``
    (ball x-y and player positions); it never sees candidates and does not use the
    candidate detector or its configuration.

    Kick of player P (constants ``SYNC_*``): P within ``SYNC_CONTACT_DIST_M`` of the
    smoothed ball, ball speed over the next ``SYNC_IMPULSE_WINDOW_S`` at least
    ``SYNC_KICK_MIN_SPEED``, and ``SYNC_LEAVE_AFTER_S`` later (same period) the ball is at
    least ``SYNC_LEAVE_DIST_M`` further from P; per ``SYNC_KICK_SEPARATION_S`` only the
    frame with the strongest impulse counts. Per player and period, the passes and shots
    of that player are assigned to distinct kicks within ``window_s`` of their aligned
    time, preserving time order, maximising the number assigned, then minimising the total
    |shift|. If two events of different players land within ``SYNC_COLLISION_S`` of each
    other, only the one with the smaller |shift| is moved. Events of class "other",
    events whose player is not tracked and events without a kick keep their aligned time.

    Returns a copy with t / frame_idx moved, t_aligned (time before this step),
    sync_shift_s (t - t_aligned, 0 if not moved) and synced (bool); sorted by
    (period_id, t, event_id).
    """
    out = events.copy().reset_index(drop=True)
    t_al = (
        out["t_aligned"].to_numpy(dtype=np.float64)
        if "t_aligned" in out.columns
        else out["t"].to_numpy(dtype=np.float64)
    )
    new_f = out["frame_idx"].to_numpy(dtype=np.int64).copy()
    new_t = t_al.copy()
    moved = np.zeros(len(out), dtype=bool)
    kin = _sync_ball_kinematics(match)
    f_t = match.frames["t"].to_numpy(dtype=np.float64)
    col = {pid: i for i, pid in enumerate(match.player_ids)}
    sel = out["label_name"].isin(_SYNC_CLASSES).to_numpy() & out["player_id"].map(
        lambda x: isinstance(x, str) and x in col
    ).to_numpy(dtype=bool)
    periods = out["period_id"].to_numpy()
    players = out["player_id"].to_numpy()
    for pid in sorted({players[i] for i in np.flatnonzero(sel)}):
        kicks = _player_kicks(match, kin, col[pid])
        if kicks.size == 0:
            continue
        k_period = kin["period"][kicks]
        for p in np.unique(periods[sel & (players == pid)]):
            ei = np.flatnonzero(sel & (players == pid) & (periods == p))
            ei = ei[np.argsort(t_al[ei], kind="mergesort")]
            kp = kicks[k_period == p]
            # only kicks that some event can reach (does not change the optimum)
            near = np.abs(f_t[kp][:, None] - t_al[ei][None, :]) <= window_s + _EPS_T
            kp = kp[near.any(axis=1)]
            assign = _align_in_order(t_al[ei], f_t[kp], window_s)
            for e, kpos in zip(ei, assign, strict=True):
                if kpos >= 0:
                    new_t[e], new_f[e], moved[e] = f_t[kp[kpos]], kp[kpos], True
    # different players' events on one kick: keep the smaller |shift|, revert the other
    order = np.lexsort((out["event_id"].astype(str).to_numpy(), np.abs(new_t - t_al)))
    taken: dict[int, list[float]] = {}
    for e in order:
        if not moved[e]:
            continue
        p = int(periods[e])
        if any(abs(new_t[e] - t) <= SYNC_COLLISION_S + _EPS_T for t in taken.get(p, [])):
            new_t[e], new_f[e], moved[e] = t_al[e], out["frame_idx"].iat[e], False
        else:
            taken.setdefault(p, []).append(new_t[e])
    out["t_aligned"] = t_al
    out["t"] = new_t
    out["frame_idx"] = new_f
    out["synced"] = moved
    out["sync_shift_s"] = np.where(moved, new_t - t_al, 0.0)
    return out.sort_values(["period_id", "t", "event_id"], kind="mergesort").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------


def _components(ct: np.ndarray, et: np.ndarray, tol: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """Connected components of the bipartite 'within tolerance' graph on sorted times.

    Returns (candidate positions, event positions) per component that has at least one edge.
    """
    ci = np.argsort(ct, kind="mergesort")
    ei = np.argsort(et, kind="mergesort")
    cts, ets = ct[ci], et[ei]
    # each event's reachable candidate range [lo, hi)
    lo = np.searchsorted(cts, ets - tol - _EPS_T, side="left")
    hi = np.searchsorted(cts, ets + tol + _EPS_T, side="right")
    comps: list[tuple[np.ndarray, np.ndarray]] = []
    cur_e: list[int] = []
    cur_lo, cur_hi = -1, -1
    for k in range(ets.size):
        if hi[k] <= lo[k]:
            continue
        if cur_e and lo[k] < cur_hi:  # overlaps the running candidate range
            cur_e.append(k)
            cur_hi = max(cur_hi, int(hi[k]))
        else:
            if cur_e:
                comps.append((ci[cur_lo:cur_hi], ei[np.array(cur_e)]))
            cur_e, cur_lo, cur_hi = [k], int(lo[k]), int(hi[k])
    if cur_e:
        comps.append((ci[cur_lo:cur_hi], ei[np.array(cur_e)]))
    return comps


def match_pairs(
    cand_t: np.ndarray,
    ev_t: np.ndarray,
    ev_priority: np.ndarray,
    tolerance_s: float,
) -> list[tuple[int, int]]:
    """One-to-one matching of candidates and events of ONE period.

    Maximises the number of pairs with |dt| <= tolerance_s, then minimises the total |dt|
    (rounded to 0.1 ms); among equal-cost solutions, pairs with higher-priority events
    (lower ``ev_priority``) are preferred. Deterministic. Returns (candidate pos, event pos).
    """
    cand_t = np.asarray(cand_t, dtype=np.float64)
    ev_t = np.asarray(ev_t, dtype=np.float64)
    ev_priority = np.asarray(ev_priority, dtype=np.float64)
    pairs: list[tuple[int, int]] = []
    for cpos, epos in _components(cand_t, ev_t, tolerance_s):
        dt = np.abs(cand_t[cpos][:, None] - ev_t[epos][None, :])
        valid = dt <= tolerance_s + _EPS_T
        n_max = min(cpos.size, epos.size)
        # Integer costs (exact in float64): |dt| on a 0.1 ms grid, weighted so that the
        # priority term can only break ties of total |dt|, minus a per-pair bonus larger than
        # any total, so that the number of pairs is maximised first.
        dt_int = np.round(dt * 1e4)
        prio = np.round(ev_priority[epos])[None, :]
        w = 2.0 * n_max + 1.0
        pair_cost = w * dt_int + prio
        bonus = n_max * float(pair_cost[valid].max()) + 1.0
        cost = np.where(valid, pair_cost - bonus, 0.0)
        rows, cols = linear_sum_assignment(cost)
        for r, c in zip(rows, cols, strict=True):
            if valid[r, c]:
                pairs.append((int(cpos[r]), int(epos[c])))
    return sorted(pairs)


def label_candidates(
    candidates: pd.DataFrame,
    events: pd.DataFrame,
    tolerance_s: float = TOLERANCE_S,
) -> pd.DataFrame:
    """Attach labels to candidates by one-to-one nearest matching within tolerance_s.

    events is the output of labelled_events for the same match. Returns a copy of
    candidates with added columns: label (int index into schema.CLASS_NAMES, 0 =
    no_event), label_name, event_id (matched event or None), event_dt (t_candidate
    - t_event, NaN if unmatched). Each event is matched to at most one candidate
    and each candidate to at most one event, within the same period.

    Matching (per period): maximise the number of matched pairs, then minimise the total
    |dt|; when events of different classes compete for one candidate at equal cost the
    class priority shot > pass > other decides.
    """
    out = candidates.copy()
    n = len(out)
    label = np.zeros(n, dtype=np.int64)
    label_name = np.array([CLASS_NAMES[0]] * n, dtype=object)
    event_id = np.array([None] * n, dtype=object)
    event_dt = np.full(n, np.nan)

    c_period = out["period_id"].to_numpy()
    c_t = out["t"].to_numpy(dtype=np.float64)
    e_period = events["period_id"].to_numpy()
    e_t = events["t"].to_numpy(dtype=np.float64)
    e_name = events["label_name"].to_numpy()
    e_id = events["event_id"].to_numpy()
    e_prio = np.array([CLASS_PRIORITY[x] for x in e_name], dtype=np.float64)

    for p in np.unique(c_period):
        cidx = np.flatnonzero(c_period == p)
        eidx = np.flatnonzero(e_period == p)
        if eidx.size == 0:
            continue
        for cp, ep in match_pairs(c_t[cidx], e_t[eidx], e_prio[eidx], tolerance_s):
            ci, ei = cidx[cp], eidx[ep]
            label_name[ci] = e_name[ei]
            label[ci] = CLASS_TO_INT[e_name[ei]]
            event_id[ci] = e_id[ei]
            event_dt[ci] = c_t[ci] - e_t[ei]

    out["label"] = label
    out["label_name"] = label_name
    out["event_id"] = pd.Series(event_id, index=out.index, dtype=object)
    out["event_dt"] = event_dt
    return out


# ---------------------------------------------------------------------------
# Recall
# ---------------------------------------------------------------------------


def _per_class_table(names: np.ndarray, hit: np.ndarray, classes: Iterable[str]) -> pd.DataFrame:
    rows = []
    for c in [*classes, "all"]:
        sel = np.ones(names.size, dtype=bool) if c == "all" else names == c
        n_ev = int(sel.sum())
        n_hit = int(hit[sel].sum())
        rows.append(
            {
                "label_name": c,
                "n_events": n_ev,
                "n_matched": n_hit,
                "recall": n_hit / n_ev if n_ev else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def candidate_recall(
    candidates: pd.DataFrame,
    events: pd.DataFrame,
    tolerance_s: float = TOLERANCE_S,
) -> pd.DataFrame:
    """Share of labelled events with a candidate within tolerance_s, per class.

    Not one-to-one: several events may share a candidate. Returns one row per class in
    schema.EVENT_CLASSES plus "all" with columns label_name, n_events, n_matched, recall.
    """
    names = events["label_name"].to_numpy()
    d = _nearest_abs_dt(
        candidates["period_id"].to_numpy(),
        candidates["t"].to_numpy(dtype=np.float64),
        events["period_id"].to_numpy(),
        events["t"].to_numpy(dtype=np.float64),
    )
    return _per_class_table(names, d <= tolerance_s + _EPS_T, EVENT_CLASSES)


def matching_rate(labelled_candidates: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """One-to-one label matching rate: share of events that received their own candidate.

    labelled_candidates is the output of ``label_candidates`` for ``events``. Same columns
    as ``candidate_recall``.
    """
    matched = set(labelled_candidates["event_id"].dropna())
    hit = np.array([e in matched for e in events["event_id"]], dtype=bool)
    return _per_class_table(events["label_name"].to_numpy(), hit, EVENT_CLASSES)
