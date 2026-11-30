"""P1 data layer: download, cache to parquet, common coordinate system and time base.

Interface fixed in P0 (see schema.py for conventions). Implemented by package P1.

Cache layout (one directory per match, written atomically, git-ignored)::

    data/<match_id>/frames.parquet     schema.FRAME_COLUMNS, one row per frame
    data/<match_id>/player_xy.parquet  wide float32 table: columns "<player_id>/x", "<player_id>/y"
    data/<match_id>/players.parquet    player_id, team, name, jersey_no, position (column order)
    data/<match_id>/events.parquet     schema.EVENT_COLUMNS, one row per kloppy event
    data/<match_id>/meta.json          pitch size, fps, team names, period ranges, checks

Conversion (all verified on the data, see ``_period_signs`` and ``orientation_checks``):

* kloppy's default coordinates are normalised 0..1 with the origin top-left and y pointing
  down. Metres with the origin at the centre and y pointing up (Sportec's native tracking
  frame) are ``x_m = (x - 0.5) * L`` and ``y_m = (0.5 - y) * W``.
* Each period is then rotated by 180 degrees (x and y both negated) where needed so the home
  team attacks towards +x. The sign per period is read from the tracking itself: at the first
  frames of a period (kick-off) the home team stands in the half it defends. The same sign is
  applied to the events of that period.
* ``t`` is kloppy's ``timestamp`` (seconds since the period start) for both frames and events.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import time
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tracking_events.schema import (
    EVENT_COLUMNS,
    FPS,
    FRAME_COLUMNS,
    MATCH_IDS,
    TEAM_AWAY,
    TEAM_HOME,
    MatchData,
)

DATA_DIR = Path("data")
RESULTS_DIR = Path("results")

_FRAMES_FILE = "frames.parquet"
_PLAYER_XY_FILE = "player_xy.parquet"
_PLAYERS_FILE = "players.parquet"
_EVENTS_FILE = "events.parquet"
_META_FILE = "meta.json"
_COMPRESSION = "zstd"

KICKOFF_WINDOW_FRAMES = 25  # frames at the start of a period used to read the playing direction
SYNC_OFFSETS_S = np.round(np.arange(-2.0, 2.0 + 1e-9, 1.0 / FPS), 4)


def _log(msg: str) -> None:
    print(f"[data] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Raw (provider-convention) containers. Pure numpy / pandas, so they are easy to
# build synthetically in tests.
# ---------------------------------------------------------------------------


@dataclass
class RawTracking:
    """Tracking as delivered by kloppy, still in kloppy's normalised coordinates."""

    frame_id: np.ndarray  # int64 (n,), provider frame number
    period_id: np.ndarray  # int64 (n,)
    t: np.ndarray  # float64 (n,), seconds since period start
    ball_xyz: np.ndarray  # float64 (n, 3); x, y normalised 0..1 (y down), z metres
    ball_alive: np.ndarray  # bool (n,)
    ball_owning_team: np.ndarray  # object (n,), "home" / "away" / None
    player_xy: np.ndarray  # float32 (n, n_players, 2), normalised, NaN when absent
    player_ids: list[str]
    player_team: list[str]  # "home" / "away"
    player_info: pd.DataFrame = field(default_factory=pd.DataFrame)  # optional names etc.


RAW_EVENT_COLUMNS: tuple[str, ...] = (
    "event_id",
    "period_id",
    "t",
    "event_type",
    "team",
    "player_id",
    "x_norm",  # kloppy normalised 0..1, NaN if absent
    "y_norm",
    "result",
    "set_piece_type",
)


# ---------------------------------------------------------------------------
# Pure conversion helpers
# ---------------------------------------------------------------------------


def normalized_to_metres(
    x: np.ndarray, y: np.ndarray, pitch_length: float, pitch_width: float
) -> tuple[np.ndarray, np.ndarray]:
    """kloppy normalised (origin top-left, y down) -> metres (origin centre, y up)."""
    xm = (np.asarray(x, dtype=np.float64) - 0.5) * pitch_length
    ym = (0.5 - np.asarray(y, dtype=np.float64)) * pitch_width
    return xm, ym


def _period_signs(
    period_id: np.ndarray, home_mean_x: np.ndarray, window: int = KICKOFF_WINDOW_FRAMES
) -> dict[int, int]:
    """Sign per period so that the home team attacks towards +x after multiplying.

    ``home_mean_x`` is the per-frame mean x (metres, unflipped) of the home players. At the
    start of a period (kick-off) every player stands in the half his team defends, so a
    negative home mean means the home team already defends -x and attacks +x (sign +1).
    """
    signs: dict[int, int] = {}
    for p in np.unique(period_id):
        idx = np.flatnonzero(period_id == p)[:window]
        vals = home_mean_x[idx]
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            raise ValueError(f"no home player positions at the start of period {p}")
        signs[int(p)] = 1 if float(np.mean(vals)) < 0 else -1
    return signs


def nearest_frame_idx(
    frame_period: np.ndarray,
    frame_t: np.ndarray,
    event_period: np.ndarray,
    event_t: np.ndarray,
) -> np.ndarray:
    """Index of the nearest frame in the same period for each event (-1 if the period has none).

    Frames must be sorted by (period, t). Events outside a period's frame range snap to its
    first or last frame. Ties go to the earlier frame.
    """
    frame_period = np.asarray(frame_period)
    frame_t = np.asarray(frame_t, dtype=np.float64)
    event_period = np.asarray(event_period)
    event_t = np.asarray(event_t, dtype=np.float64)
    out = np.full(event_t.shape, -1, dtype=np.int64)
    for p in np.unique(event_period):
        f_idx = np.flatnonzero(frame_period == p)
        e_mask = event_period == p
        if f_idx.size == 0:
            continue
        ts = frame_t[f_idx]
        et = event_t[e_mask]
        pos = np.searchsorted(ts, et, side="left")
        lo = np.clip(pos - 1, 0, ts.size - 1)
        hi = np.clip(pos, 0, ts.size - 1)
        choose_hi = np.abs(ts[hi] - et) < np.abs(et - ts[lo])
        local = np.where(choose_hi, hi, lo)
        out[e_mask] = f_idx[local]
    return out


def reassign_periods(
    period_id: np.ndarray,
    t: np.ndarray,
    period_start: dict[int, float],
    period_end: dict[int, float],
    margin_s: float = 60.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Move events to the period that contains them on the wall clock.

    ``period_start`` / ``period_end`` are period boundaries in seconds on one common clock;
    ``t`` is relative to the start of ``period_id``. An event stays in its period when it lies
    within ``[start - margin, end + margin]`` of it (or that period has no known end and t >=
    -margin); otherwise it moves to the period that contains its absolute time, with ``t``
    re-expressed relative to that period's start. Events that fit no period are left as they are.
    """
    period_id = np.asarray(period_id, dtype=np.int64).copy()
    t = np.asarray(t, dtype=np.float64).copy()
    for i in range(t.size):
        p = int(period_id[i])
        if p not in period_start:
            continue
        absolute = period_start[p] + t[i]

        def inside(q: int, a: float = absolute) -> bool:
            end = period_end.get(q, np.inf)
            return period_start[q] - margin_s <= a <= end + margin_s

        if inside(p):
            continue
        for q in sorted(period_start):
            if inside(q):
                period_id[i] = q
                t[i] = absolute - period_start[q]
                break
    return period_id, t


def count_frame_gaps(frame_id: np.ndarray, period_id: np.ndarray) -> tuple[int, int]:
    """(number of gaps, number of missing frames) in the provider frame ids within periods."""
    n_gaps = 0
    n_missing = 0
    for p in np.unique(period_id):
        d = np.diff(frame_id[period_id == p])
        n_gaps += int(np.sum(d != 1))
        n_missing += int(np.sum(np.where(d > 1, d - 1, 0)))
    return n_gaps, n_missing


def _goalkeeper_check(
    player_xy: np.ndarray, player_team: np.ndarray, period_id: np.ndarray
) -> dict[str, Any]:
    """Independent orientation check after flipping.

    Per period and team, the player with the most extreme mean x (among players present in at
    least half the period's frames) is the goalkeeper; home's must be at x < 0, away's at x > 0.
    """
    out: dict[str, Any] = {}
    ok = True
    for p in np.unique(period_id):
        sel = period_id == p
        xs = player_xy[sel, :, 0]
        present = np.isfinite(xs).mean(axis=0) >= 0.5
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)  # all-NaN columns
            mean_x = np.nanmean(xs, axis=0)
        res: dict[str, float] = {}
        for team in (TEAM_HOME, TEAM_AWAY):
            cand = np.flatnonzero(present & (player_team == team))
            if cand.size == 0:
                continue
            gk = cand[np.argmax(np.abs(mean_x[cand]))]
            res[f"{team}_gk_mean_x"] = round(float(mean_x[gk]), 2)
        if res.get("home_gk_mean_x", -1.0) >= 0 or res.get("away_gk_mean_x", 1.0) <= 0:
            ok = False
        out[str(int(p))] = res
    out["ok"] = ok
    return out


def build_match_data(
    match_id: str,
    raw: RawTracking,
    raw_events: pd.DataFrame,
    pitch_length: float,
    pitch_width: float,
    fps: int = FPS,
    extra_meta: dict[str, Any] | None = None,
) -> MatchData:
    """Convert provider-convention tracking and events to the schema conventions."""
    order = np.lexsort((raw.frame_id, raw.period_id))
    frame_id = np.asarray(raw.frame_id, dtype=np.int64)[order]
    period_id = np.asarray(raw.period_id, dtype=np.int64)[order]
    t = np.asarray(raw.t, dtype=np.float64)[order]
    ball = np.asarray(raw.ball_xyz, dtype=np.float64)[order]
    alive = np.asarray(raw.ball_alive, dtype=bool)[order]
    owning = np.asarray(raw.ball_owning_team, dtype=object)[order]
    pxy_norm = np.asarray(raw.player_xy, dtype=np.float32)[order]
    player_team = np.asarray(raw.player_team, dtype=str)
    n = frame_id.size

    # metres, unflipped
    bx, by = normalized_to_metres(ball[:, 0], ball[:, 1], pitch_length, pitch_width)
    px, py = normalized_to_metres(pxy_norm[..., 0], pxy_norm[..., 1], pitch_length, pitch_width)

    home_cols = player_team == TEAM_HOME
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)  # frames without home players
        home_mean_x = np.nanmean(px[:, home_cols], axis=1) if home_cols.any() else np.full(n, np.nan)
    signs = _period_signs(period_id, home_mean_x)
    s = np.array([signs[int(p)] for p in period_id], dtype=np.float64)

    bx, by = bx * s, by * s
    px, py = px * s[:, None], py * s[:, None]
    player_xy = np.stack([px, py], axis=-1).astype(np.float32)

    frames = pd.DataFrame(
        {
            "frame_idx": np.arange(n, dtype=np.int64),
            "period_id": period_id,
            "t": t,
            "ball_x": bx,
            "ball_y": by,
            "ball_z": ball[:, 2],
            "ball_alive": alive,
            "ball_owning_team": pd.Series(owning, dtype=object),
        },
        columns=list(FRAME_COLUMNS),
    )

    # events
    ev = raw_events.reset_index(drop=True).copy()
    ev_period = ev["period_id"].to_numpy(dtype=np.int64)
    ev_t = ev["t"].to_numpy(dtype=np.float64)
    ex, ey = normalized_to_metres(
        ev["x_norm"].to_numpy(dtype=np.float64),
        ev["y_norm"].to_numpy(dtype=np.float64),
        pitch_length,
        pitch_width,
    )
    es = np.array([signs.get(int(p), 1) for p in ev_period], dtype=np.float64)
    events = pd.DataFrame(
        {
            "event_id": ev["event_id"].astype(object).to_numpy(),
            "period_id": ev_period,
            "t": ev_t,
            "frame_idx": nearest_frame_idx(period_id, t, ev_period, ev_t),
            "event_type": ev["event_type"].astype(object).to_numpy(),
            "team": _none_for_missing(ev["team"]),
            "player_id": _none_for_missing(ev["player_id"]),
            "x": ex * es,
            "y": ey * es,
            "result": _none_for_missing(ev["result"]),
            "set_piece_type": _none_for_missing(ev["set_piece_type"]),
        },
        columns=list(EVENT_COLUMNS),
    )
    for c in ("event_id", "event_type", "team", "player_id", "result", "set_piece_type"):
        events[c] = pd.Series(events[c].to_numpy(dtype=object), dtype=object)
        events[c] = events[c].where(events[c].notna(), None)
    events = events.sort_values(["period_id", "t"], kind="stable").reset_index(drop=True)

    # period bookkeeping and checks
    periods: dict[str, dict[str, Any]] = {}
    n_events_outside = 0
    for p in np.unique(period_id):
        idx = np.flatnonzero(period_id == p)
        t0, t1 = float(t[idx[0]]), float(t[idx[-1]])
        dt = np.diff(t[idx])
        pe = events[events["period_id"] == p]
        outside = int(((pe["t"] < t0 - 0.5 / fps) | (pe["t"] > t1 + 0.5 / fps)).sum())
        n_events_outside += outside
        periods[str(int(p))] = {
            "first_frame_idx": int(idx[0]),
            "last_frame_idx": int(idx[-1]),
            "n_frames": int(idx.size),
            "first_frame_id": int(frame_id[idx[0]]),
            "t_start": round(t0, 4),
            "t_end": round(t1, 4),
            "dt_min": round(float(dt.min()), 6) if dt.size else None,
            "dt_max": round(float(dt.max()), 6) if dt.size else None,
            "home_attack_sign": signs[int(p)],
            "n_events": len(pe),
            "n_events_outside_frames": outside,
        }
    n_events_no_period = int((~events["period_id"].isin(np.unique(period_id))).sum())
    n_gaps, n_missing = count_frame_gaps(frame_id, period_id)

    meta: dict[str, Any] = {
        "match_id": match_id,
        "pitch_length": float(pitch_length),
        "pitch_width": float(pitch_width),
        "fps": int(fps),
        "periods": periods,
        "n_frame_gaps": n_gaps,
        "n_missing_frames": n_missing,
        "n_events_outside_frames": n_events_outside,
        "n_events_without_tracking_period": n_events_no_period,
        "orientation_checks": {
            "home_attack_sign_per_period": {str(k): v for k, v in signs.items()},
            "goalkeepers": _goalkeeper_check(player_xy, player_team, period_id),
        },
    }
    if extra_meta:
        for k, v in extra_meta.items():
            if k == "orientation_checks":
                meta["orientation_checks"].update(v)
            else:
                meta[k] = v

    return MatchData(
        match_id=match_id,
        frames=frames,
        player_xy=player_xy,
        player_ids=tuple(raw.player_ids),
        player_team=player_team,
        events=events,
        meta=meta,
    )


def _none_for_missing(s: pd.Series) -> np.ndarray:
    vals = s.astype(object).to_numpy()
    return np.array([None if _is_missing(v) else str(v) for v in vals], dtype=object)


def _is_missing(v: object) -> bool:
    if v is None:
        return True
    try:
        return bool(pd.isna(v))  # type: ignore[call-overload]
    except (TypeError, ValueError):
        return False


# ---------------------------------------------------------------------------
# Cache I/O
# ---------------------------------------------------------------------------


def _match_dir(match_id: str, data_dir: Path) -> Path:
    return Path(data_dir) / match_id


def is_cached(match_id: str, data_dir: Path = DATA_DIR) -> bool:
    return (_match_dir(match_id, data_dir) / _META_FILE).exists()


def write_cache(match: MatchData, data_dir: Path, player_info: pd.DataFrame | None = None) -> Path:
    """Write ``match`` under ``data_dir/<match_id>`` atomically (tmp dir, then rename)."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    final = _match_dir(match.match_id, data_dir)
    tmp = data_dir / f".{match.match_id}.tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()

    match.frames.to_parquet(tmp / _FRAMES_FILE, index=False, compression=_COMPRESSION)

    n, n_players, _ = match.player_xy.shape
    flat = match.player_xy.reshape(n, n_players * 2)
    cols = [f"{pid}/{ax}" for pid in match.player_ids for ax in ("x", "y")]
    pd.DataFrame(flat, columns=cols).to_parquet(
        tmp / _PLAYER_XY_FILE, index=False, compression=_COMPRESSION
    )

    players = pd.DataFrame(
        {"player_id": list(match.player_ids), "team": [str(x) for x in match.player_team]}
    )
    if player_info is not None and len(player_info):
        players = players.merge(player_info, on="player_id", how="left")
    players.to_parquet(tmp / _PLAYERS_FILE, index=False, compression=_COMPRESSION)

    match.events.to_parquet(tmp / _EVENTS_FILE, index=False, compression=_COMPRESSION)

    with open(tmp / _META_FILE, "w") as fh:
        json.dump(_jsonable(match.meta), fh, indent=2, ensure_ascii=False)

    if final.exists():
        shutil.rmtree(final)
    os.replace(tmp, final)
    return final


def _object_none(s: pd.Series) -> pd.Series:
    """String column -> object dtype with None for missing (pandas 3 reads str with NaN)."""
    o = s.astype(object)
    return o.where(o.notna(), None)


def read_cache(match_id: str, data_dir: Path = DATA_DIR) -> MatchData:
    d = _match_dir(match_id, data_dir)
    if not (d / _META_FILE).exists():
        raise FileNotFoundError(
            f"match {match_id} is not cached under {d}; run `make data` "
            f"(python -m tracking_events.data)"
        )
    with open(d / _META_FILE) as fh:
        meta = json.load(fh)

    frames = pd.read_parquet(d / _FRAMES_FILE)
    frames["ball_owning_team"] = _object_none(frames["ball_owning_team"])
    frames["ball_alive"] = frames["ball_alive"].astype(bool)
    frames = frames[list(FRAME_COLUMNS)]

    players = pd.read_parquet(d / _PLAYERS_FILE)
    player_ids = tuple(str(x) for x in players["player_id"])
    player_team = np.asarray([str(x) for x in players["team"]], dtype=str)

    wide = pd.read_parquet(d / _PLAYER_XY_FILE)
    expected = [f"{pid}/{ax}" for pid in player_ids for ax in ("x", "y")]
    if list(wide.columns) != expected:
        raise ValueError(f"{d / _PLAYER_XY_FILE}: columns do not match players.parquet")
    player_xy = wide.to_numpy(dtype=np.float32).reshape(len(wide), len(player_ids), 2)

    events = pd.read_parquet(d / _EVENTS_FILE)
    for col in ("event_id", "event_type", "team", "player_id", "result", "set_piece_type"):
        events[col] = _object_none(events[col])
    events = events[list(EVENT_COLUMNS)]

    return MatchData(
        match_id=match_id,
        frames=frames,
        player_xy=player_xy,
        player_ids=player_ids,
        player_team=player_team,
        events=events,
        meta=meta,
    )


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        f = float(obj)
        return None if not np.isfinite(f) else f
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return [_jsonable(v) for v in obj.tolist()]
    return obj


# ---------------------------------------------------------------------------
# kloppy extraction (needs network on first call)
# ---------------------------------------------------------------------------


def _enum_value(v: object) -> str | None:
    if v is None:
        return None
    val = getattr(v, "value", v)
    if isinstance(val, tuple):  # e.g. kloppy PositionType: ("Goalkeeper", "GK", None)
        val = val[0]
    return str(val)


def _extract_tracking(dataset: Any) -> tuple[RawTracking, dict[str, Any]]:
    """kloppy TrackingDataset -> RawTracking (normalised coordinates, one pass over frames)."""
    md = dataset.metadata
    home, away = md.teams[0], md.teams[1]
    if _enum_value(home.ground) != "home":
        home, away = away, home
    team_of = {home.team_id: TEAM_HOME, away.team_id: TEAM_AWAY}

    roster = [(pl, TEAM_HOME) for pl in home.players] + [(pl, TEAM_AWAY) for pl in away.players]
    col = {pl.player_id: i for i, (pl, _) in enumerate(roster)}

    records = dataset.records
    n = len(records)
    frame_id = np.empty(n, dtype=np.int64)
    period_id = np.empty(n, dtype=np.int64)
    t = np.empty(n, dtype=np.float64)
    ball = np.full((n, 3), np.nan, dtype=np.float64)
    alive = np.zeros(n, dtype=bool)
    owning = np.empty(n, dtype=object)
    pxy = np.full((n, len(roster), 2), np.nan, dtype=np.float32)
    first_seen = np.full(len(roster), np.iinfo(np.int64).max, dtype=np.int64)
    alive_name = "alive"

    for i, fr in enumerate(records):
        frame_id[i] = int(fr.frame_id)
        period_id[i] = int(fr.period.id)
        t[i] = fr.timestamp.total_seconds()
        bc = fr.ball_coordinates
        if bc is not None:
            ball[i, 0] = bc.x
            ball[i, 1] = bc.y
            ball[i, 2] = bc.z if getattr(bc, "z", None) is not None else np.nan
        alive[i] = fr.ball_state is not None and _enum_value(fr.ball_state) == alive_name
        bot = fr.ball_owning_team
        owning[i] = None if bot is None else team_of.get(bot.team_id)
        for pl, pdata in fr.players_data.items():
            c = pdata.coordinates
            if c is None:
                continue
            j = col.get(pl.player_id)
            if j is None:  # player not in the roster: append a column
                j = len(roster)
                roster.append((pl, team_of.get(pl.team.team_id, TEAM_AWAY)))
                col[pl.player_id] = j
                pxy = np.concatenate([pxy, np.full((n, 1, 2), np.nan, dtype=np.float32)], axis=1)
                first_seen = np.append(first_seen, np.iinfo(np.int64).max)
            pxy[i, j, 0] = c.x
            pxy[i, j, 1] = c.y
            first_seen[j] = min(first_seen[j], i)

    seen = np.flatnonzero(first_seen < np.iinfo(np.int64).max)
    teams_arr = np.array([tm for _, tm in roster])
    # home first, then away; within a team by first appearance, then id
    keyed = sorted(
        seen.tolist(),
        key=lambda j: (teams_arr[j] != TEAM_HOME, int(first_seen[j]), roster[j][0].player_id),
    )
    keep = np.array(keyed, dtype=np.int64)
    player_info = pd.DataFrame(
        {
            "player_id": [roster[j][0].player_id for j in keep],
            "name": [roster[j][0].name for j in keep],
            "jersey_no": [
                int(roster[j][0].jersey_no) if roster[j][0].jersey_no is not None else -1
                for j in keep
            ],
            "position": [_enum_value(getattr(roster[j][0], "starting_position", None)) for j in keep],
            "starting": [bool(getattr(roster[j][0], "starting", False)) for j in keep],
        }
    )
    raw = RawTracking(
        frame_id=frame_id,
        period_id=period_id,
        t=t,
        ball_xyz=ball,
        ball_alive=alive,
        ball_owning_team=owning,
        player_xy=pxy[:, keep, :],
        player_ids=[roster[j][0].player_id for j in keep],
        player_team=[str(teams_arr[j]) for j in keep],
        player_info=player_info,
    )
    pdims = md.pitch_dimensions
    info = {
        "pitch_length": float(pdims.pitch_length),
        "pitch_width": float(pdims.pitch_width),
        "fps": round(float(md.frame_rate)),
        "home_team": home.name,
        "away_team": away.name,
        "home_team_id": home.team_id,
        "away_team_id": away.team_id,
        "kloppy_tracking_orientation": _enum_value(md.orientation),
        "score": None if md.score is None else f"{md.score.home}:{md.score.away}",
        "date": None if md.date is None else str(md.date),
        "n_roster_players": int(len(home.players) + len(away.players)),
    }
    return raw, info


def _extract_events(dataset: Any, home_team_id: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    from kloppy.domain import SetPieceQualifier

    rows = []
    for e in dataset.records:
        team = None
        if e.team is not None:
            team = TEAM_HOME if e.team.team_id == home_team_id else TEAM_AWAY
        sp = None
        try:
            sp = _enum_value(e.get_qualifier_value(SetPieceQualifier))
        except (AttributeError, TypeError):
            sp = None
        c = e.coordinates
        rows.append(
            {
                "event_id": str(e.event_id),
                "period_id": int(e.period.id),
                "t": e.timestamp.total_seconds(),
                "event_type": str(e.event_name),
                "team": team,
                "player_id": None if e.player is None else str(e.player.player_id),
                "x_norm": np.nan if c is None else float(c.x),
                "y_norm": np.nan if c is None else float(c.y),
                "result": _enum_value(e.result),
                "set_piece_type": sp,
                "ball_state": _enum_value(e.ball_state),
            }
        )
    df = pd.DataFrame(rows)

    # kloppy assigns an event to the period of the last KickOff before it in the XML. Events
    # entered late in the feed (e.g. period-1 recoveries listed after the second kick-off) then
    # get a large negative t. Re-derive the period from the wall clock.
    starts: dict[int, float] = {}
    ends: dict[int, float] = {}
    ref = dataset.metadata.periods[0].start_timestamp
    for per in dataset.metadata.periods:
        starts[int(per.id)] = (per.start_timestamp - ref).total_seconds()
        if per.end_timestamp is not None:
            ends[int(per.id)] = (per.end_timestamp - ref).total_seconds()
    new_period, new_t = reassign_periods(
        df["period_id"].to_numpy(dtype=np.int64), df["t"].to_numpy(dtype=np.float64), starts, ends
    )
    moved = new_period != df["period_id"].to_numpy()
    df["period_id"] = new_period
    df["t"] = new_t
    info_moved = {
        "n_events_period_reassigned": int(moved.sum()),
        "events_period_reassigned": df.loc[moved, "event_id"].tolist(),
    }
    info = {
        **info_moved,
        "kloppy_event_orientation": _enum_value(dataset.metadata.orientation),
        "event_ball_state_counts": {
            str(k): int(v) for k, v in df["ball_state"].value_counts(dropna=False).items()
        },
        "event_pitch_length": float(dataset.metadata.pitch_dimensions.pitch_length),
        "event_pitch_width": float(dataset.metadata.pitch_dimensions.pitch_width),
    }
    return df[list(RAW_EVENT_COLUMNS)], info


def _kloppy_expected_signs(orientation: str | None) -> dict[str, int] | None:
    """What kloppy's orientation implies for the home team's attacking sign per period."""
    if orientation == "home-away":  # home plays left->right in period 1
        return {"1": 1, "2": -1}
    if orientation == "away-home":
        return {"1": -1, "2": 1}
    return None


def download_match(match_id: str, data_dir: Path = DATA_DIR, force: bool = False) -> None:
    """Download one match through kloppy, convert to the common conventions and cache it.

    Writes parquet (and nothing else that is tracked by git) under ``data_dir``.
    A second call is a no-op unless ``force`` is set.
    """
    if is_cached(match_id, data_dir) and not force:
        _log(f"{match_id}: cached, skipping")
        return
    from kloppy import sportec

    t0 = time.time()
    _log(f"{match_id}: loading tracking via kloppy")
    tracking = sportec.load_open_tracking_data(match_id=match_id)
    _log(f"{match_id}: {len(tracking.records)} frames parsed in {time.time() - t0:.0f}s")
    raw, info = _extract_tracking(tracking)
    del tracking
    gc.collect()
    _log(f"{match_id}: tracking extracted ({time.time() - t0:.0f}s)")

    events_ds = sportec.load_open_event_data(match_id=match_id)
    raw_events, ev_info = _extract_events(events_ds, info["home_team_id"])
    del events_ds
    gc.collect()

    match = build_match_data(
        match_id,
        raw,
        raw_events,
        pitch_length=info["pitch_length"],
        pitch_width=info["pitch_width"],
        fps=info["fps"],
        extra_meta={**info, **ev_info},
    )
    signs = match.meta["orientation_checks"]["home_attack_sign_per_period"]
    expected = _kloppy_expected_signs(info["kloppy_tracking_orientation"])
    match.meta["orientation_checks"]["kloppy_orientation_agrees"] = (
        None if expected is None else all(signs.get(k) == v for k, v in expected.items() if k in signs)
    )
    match.meta["orientation_checks"]["event_vs_tracking"] = event_location_check(match)
    match.meta["time_sync"] = time_sync_diagnostic(match)
    write_cache(match, data_dir, player_info=raw.player_info)
    _log(f"{match_id}: cached under {_match_dir(match_id, data_dir)} in {time.time() - t0:.0f}s")


def load_match(match_id: str, data_dir: Path = DATA_DIR) -> MatchData:
    """Load one cached match. Raises FileNotFoundError if it has not been downloaded."""
    return read_cache(match_id, data_dir)


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------


def _event_player_cols(match: MatchData, events: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(row mask of events whose player is tracked, player column index for those rows)."""
    col = {pid: i for i, pid in enumerate(match.player_ids)}
    pc = np.array([col.get(p, -1) if p is not None else -1 for p in events["player_id"]])
    mask = (pc >= 0) & (events["frame_idx"].to_numpy() >= 0)
    return mask, pc[mask]


def event_location_check(match: MatchData) -> dict[str, Any]:
    """Distance between an event's (x, y) and its player's tracked position at the event frame.

    Also computed with the event coordinates rotated by 180 degrees: if the conversion is right
    the unrotated distance is small and the rotated one large.
    """
    ev = match.events
    ev = ev[np.isfinite(ev["x"].to_numpy(dtype=float))]
    mask, pc = _event_player_cols(match, ev)
    ev = ev[mask]
    if len(ev) == 0:
        return {"n": 0}
    f = ev["frame_idx"].to_numpy()
    pxy = match.player_xy[f, pc].astype(np.float64)
    exy = ev[["x", "y"]].to_numpy(dtype=float)
    ok = np.isfinite(pxy).all(axis=1)
    d = np.linalg.norm(exy[ok] - pxy[ok], axis=1)
    d_rot = np.linalg.norm(-exy[ok] - pxy[ok], axis=1)
    return {
        "n": int(ok.sum()),
        "median_m": round(float(np.median(d)), 2),
        "p90_m": round(float(np.percentile(d, 90)), 2),
        "median_m_if_rotated": round(float(np.median(d_rot)), 2),
        "ok": bool(np.median(d) < np.median(d_rot)),
    }


def time_sync_diagnostic(
    match: MatchData, offsets: np.ndarray = SYNC_OFFSETS_S, event_type: str = "pass"
) -> dict[str, Any]:
    """Player-to-ball distance at ``pass`` events, and the constant time shift that minimises it.

    Report only; nothing is applied. A shift ``o`` reads the tracking at ``event.t + o``.
    """
    ev = match.events[match.events["event_type"] == event_type]
    mask, pc = _event_player_cols(match, ev)
    ev = ev[mask]
    if len(ev) == 0:
        return {"n": 0}
    fr = match.frames
    f_period = fr["period_id"].to_numpy()
    f_t = fr["t"].to_numpy()
    ball = fr[["ball_x", "ball_y"]].to_numpy(dtype=np.float64)
    e_period = ev["period_id"].to_numpy()
    e_t = ev["t"].to_numpy(dtype=np.float64)

    medians = []
    dist_at_zero = None
    for o in offsets:
        f = nearest_frame_idx(f_period, f_t, e_period, e_t + o)
        d = np.linalg.norm(match.player_xy[f, pc].astype(np.float64) - ball[f], axis=1)
        d = d[np.isfinite(d)]
        medians.append(float(np.median(d)) if d.size else np.nan)
        if abs(o) < 1e-9:
            dist_at_zero = d
    medians_arr = np.asarray(medians)
    best = int(np.nanargmin(medians_arr))
    assert dist_at_zero is not None
    return {
        "event_type": event_type,
        "n": int(dist_at_zero.size),
        "median_m": round(float(np.median(dist_at_zero)), 3),
        "p90_m": round(float(np.percentile(dist_at_zero, 90)), 3),
        "share_within_2m": round(float(np.mean(dist_at_zero <= 2.0)), 4),
        "best_offset_s": float(offsets[best]),
        "median_m_at_best_offset": round(float(medians_arr[best]), 3),
        "median_by_offset": {
            f"{o:+.2f}": round(float(m), 3)
            for o, m in zip(offsets, medians_arr, strict=True)
            if abs(round(o * 10) - o * 10) < 1e-6  # every 0.1 s, keeps meta.json small
        },
    }


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def _match_summary_row(m: MatchData) -> dict[str, Any]:
    fr = m.frames
    ev = m.events
    row: dict[str, Any] = {
        "match_id": m.match_id,
        "home_team": m.meta.get("home_team"),
        "away_team": m.meta.get("away_team"),
        "pitch_length": m.pitch_length,
        "pitch_width": m.pitch_width,
        "n_frames": len(fr),
    }
    for p, cnt in fr["period_id"].value_counts().sort_index().items():
        row[f"n_frames_p{int(p)}"] = int(cnt)
    n_alive = int(fr["ball_alive"].sum())
    row["n_frames_alive"] = n_alive
    row["share_alive"] = round(n_alive / max(len(fr), 1), 4)
    tracked = np.isfinite(fr[["ball_x", "ball_y"]].to_numpy(dtype=float)).all(axis=1)
    row["share_ball_tracked"] = round(float(tracked.mean()), 4)
    row["n_players"] = len(m.player_ids)
    row["n_frame_gaps"] = int(m.meta.get("n_frame_gaps", 0))
    row["n_missing_frames"] = int(m.meta.get("n_missing_frames", 0))
    row["n_events"] = len(ev)
    row["n_events_outside_frames"] = int(m.meta.get("n_events_outside_frames", 0))
    for et, cnt in ev["event_type"].value_counts().items():
        row[str(et)] = int(cnt)
    return row


def summary_table(match_ids: Sequence[str] = MATCH_IDS, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """One row per match: frame counts, in-play frames, event counts per event_type."""
    rows = []
    for mid in match_ids:
        m = load_match(mid, data_dir)
        rows.append(_match_summary_row(m))
        del m
    df = pd.DataFrame(rows)
    fixed = _ordered_fixed(df.columns)
    event_cols = [c for c in df.columns if c not in fixed]
    event_cols = sorted(event_cols, key=lambda c: (-df[c].fillna(0).sum(), c))
    for c in event_cols:
        df[c] = df[c].fillna(0).astype(int)
    return df[fixed + event_cols].reset_index(drop=True)


_FIXED_ORDER = (
    "match_id",
    "home_team",
    "away_team",
    "pitch_length",
    "pitch_width",
    "n_frames",
)
_FIXED_TAIL = (
    "n_frames_alive",
    "share_alive",
    "share_ball_tracked",
    "n_players",
    "n_frame_gaps",
    "n_missing_frames",
    "n_events",
    "n_events_outside_frames",
)


def _ordered_fixed(columns: Sequence[str]) -> list[str]:
    periods = sorted((c for c in columns if c.startswith("n_frames_p")), key=lambda c: int(c[10:]))
    return [*_FIXED_ORDER, *periods, *_FIXED_TAIL]


def time_sync_table(match_ids: Sequence[str] = MATCH_IDS, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    rows = []
    for mid in match_ids:
        m = load_match(mid, data_dir)
        ts = m.meta.get("time_sync") or time_sync_diagnostic(m)
        loc = m.meta.get("orientation_checks", {}).get("event_vs_tracking", {})
        rows.append(
            {
                "match_id": mid,
                "n_passes": ts.get("n"),
                "median_player_ball_m": ts.get("median_m"),
                "p90_player_ball_m": ts.get("p90_m"),
                "share_within_2m": ts.get("share_within_2m"),
                "best_offset_s": ts.get("best_offset_s"),
                "median_at_best_offset_m": ts.get("median_m_at_best_offset"),
                "event_xy_to_player_median_m": loc.get("median_m"),
            }
        )
    return pd.DataFrame(rows)


def _md_table(df: pd.DataFrame) -> str:
    def fmt(v: Any) -> str:
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            return ""
        if isinstance(v, float | np.floating):
            return f"{v:.4g}" if abs(v) < 1 else f"{v:,.2f}".rstrip("0").rstrip(".")
        if isinstance(v, int | np.integer):
            return f"{int(v):,}"
        return str(v)

    head = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "| " + " | ".join("---" for _ in df.columns) + " |"
    body = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def write_summary(
    summary: pd.DataFrame, sync: pd.DataFrame, results_dir: Path = RESULTS_DIR
) -> str:
    """Write results/data_summary.{json,md}; return the markdown text."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    fixed = _ordered_fixed(summary.columns)
    event_cols = [c for c in summary.columns if c not in fixed]
    totals = {
        "n_matches": len(summary),
        "n_frames": int(summary["n_frames"].sum()),
        "n_frames_alive": int(summary["n_frames_alive"].sum()),
        "n_events": int(summary["n_events"].sum()),
        "events_by_type": {c: int(summary[c].sum()) for c in event_cols},
    }
    payload = {
        "matches": _jsonable(summary.to_dict(orient="records")),
        "time_sync_pass": _jsonable(sync.to_dict(orient="records")),
        "totals": totals,
    }
    with open(results_dir / "data_summary.json", "w") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)

    frames_cols = [c for c in fixed if c not in ("pitch_length", "pitch_width")]
    frames_tbl = summary[["match_id", "pitch_length", "pitch_width", *frames_cols[1:]]]
    ev_tbl = summary.set_index("match_id")[event_cols].T
    ev_tbl["total"] = ev_tbl.sum(axis=1)
    ev_tbl = ev_tbl.reset_index().rename(columns={"index": "event_type"})
    md = "\n\n".join(
        [
            "# Data summary (P1)",
            (
                "Generated by `python -m tracking_events.data`. Coordinates: metres, origin at "
                "the pitch centre, home team attacks +x in every period. `t` is seconds since "
                "period start for frames and events."
            ),
            "## Frames per match",
            _md_table(frames_tbl),
            "## Events per type and match",
            _md_table(ev_tbl),
            "## Time sync diagnostic (pass events, player to ball distance at the event frame)",
            (
                "Report only, no offset is applied. `best_offset_s` is the constant shift "
                "(tracking read at event t + offset, searched over -2..+2 s in 0.04 s steps) "
                "that minimises the median distance. `event_xy_to_player_median_m` is the "
                "distance between an event's own coordinates and its player's tracked position."
            ),
            _md_table(sync),
            (
                f"Totals: {totals['n_frames']:,} frames ({totals['n_frames_alive']:,} alive), "
                f"{totals['n_events']:,} events, "
                f"{totals['events_by_type'].get('shot', 0)} shots, "
                f"{totals['events_by_type'].get('pass', 0):,} passes."
            ),
        ]
    )
    with open(results_dir / "data_summary.md", "w") as fh:
        fh.write(md + "\n")
    return md


def main(argv: Sequence[str] | None = None) -> int:
    """CLI used by ``make data``: cache all matches, write results/data_summary.{json,md}."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    ap.add_argument("--matches", nargs="*", default=list(MATCH_IDS))
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    ap.add_argument("--force", action="store_true", help="re-download cached matches")
    ap.add_argument(
        "--download-one",
        metavar="MATCH_ID",
        help="internal: download a single match in this process and exit",
    )
    args = ap.parse_args(argv)

    if args.download_one:
        download_match(args.download_one, args.data_dir, force=args.force)
        return 0

    # One subprocess per match: kloppy needs ~4 GB to parse a match, and the memory is only
    # reliably returned to the OS when the process exits.
    for mid in args.matches:
        if is_cached(mid, args.data_dir) and not args.force:
            _log(f"{mid}: cached")
            continue
        cmd = [sys.executable, "-m", "tracking_events.data", "--download-one", mid,
               "--data-dir", str(args.data_dir)]
        if args.force:
            cmd.append("--force")
        rc = subprocess.run(cmd, check=False).returncode
        if rc != 0:
            _log(f"{mid}: download failed with exit code {rc}")
            return rc

    summary = summary_table(args.matches, args.data_dir)
    sync = time_sync_table(args.matches, args.data_dir)
    md = write_summary(summary, sync, args.results_dir)
    print(md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
