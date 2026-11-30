"""Shared constants and data contracts. Fixed in P0; change only via the coordinator.

Conventions used by every module
--------------------------------
Coordinates
    Metres, origin at the pitch centre. x runs along the pitch length
    (-52.5 .. +52.5 on a 105 m pitch), y along the width (-34 .. +34 on 68 m).
    The data layer flips periods so that the HOME team attacks towards +x in
    every period (home defends the goal at x = -L/2, away defends x = +L/2).
Time base
    25 fps. ``frame_idx`` is a contiguous 0..N-1 integer index over the cached
    frames of one match (period 1 first, then period 2). ``t`` is seconds since
    the start of the frame's period, on the same clock for tracking and events.
    Nothing may be computed across a period boundary.
Teams
    Always the strings "home" / "away" (``TEAM_HOME`` / ``TEAM_AWAY``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

MATCH_IDS: tuple[str, ...] = (
    "J03WPY",
    "J03WMX",
    "J03WN1",
    "J03WOH",
    "J03WOY",
    "J03WQQ",
    "J03WR9",
)

FPS: int = 25
TOLERANCE_S: float = 0.5  # event <-> candidate matching tolerance
OUTCOME_WINDOW_S: float = 2.0  # features may not read tracking after t + this
HISTORY_WINDOW_S: float = 2.0  # features may not read tracking before t - this

TEAM_HOME = "home"
TEAM_AWAY = "away"

# Class order is the column order of every predict_proba output.
CLASS_NAMES: tuple[str, ...] = ("no_event", "pass", "shot", "other")
CLASS_TO_INT: dict[str, int] = {name: i for i, name in enumerate(CLASS_NAMES)}
EVENT_CLASSES: tuple[str, ...] = ("pass", "shot", "other")  # classes that are real events
NO_EVENT: int = 0

# Columns that identify a candidate row. Never used as model features.
KEY_COLUMNS: tuple[str, ...] = ("match_id", "period_id", "frame_idx", "t")

# frames table (one row per cached frame)
FRAME_COLUMNS: tuple[str, ...] = (
    "frame_idx",  # int, contiguous 0..N-1 within the match
    "period_id",  # int, 1 or 2
    "t",  # float seconds since period start
    "ball_x",  # float metres (NaN if the ball is not tracked)
    "ball_y",
    "ball_z",
    "ball_alive",  # bool, in-play flag carried by the tracking feed
    "ball_owning_team",  # "home" / "away" / None, possession flag carried by the tracking feed
)

# events table (one row per labelled event kept by the data layer)
EVENT_COLUMNS: tuple[str, ...] = (
    "event_id",  # str
    "period_id",  # int
    "t",  # float seconds since period start, same clock as frames.t
    "frame_idx",  # int, nearest cached frame in the same period
    "event_type",  # str, kloppy event name as delivered (e.g. "pass", "shot", "TacklingGame")
    "team",  # "home" / "away" / None
    "player_id",  # str or None
    "x",  # float metres in the common coordinate system (NaN if absent)
    "y",
    "result",  # str or None (e.g. "COMPLETE", "GOAL")
    "set_piece_type",  # str or None (e.g. "KICK_OFF", "THROW_IN")
)


@dataclass(frozen=True)
class MatchData:
    """Everything downstream code needs for one match, in the common conventions."""

    match_id: str
    frames: pd.DataFrame  # FRAME_COLUMNS, sorted by frame_idx, RangeIndex
    player_xy: np.ndarray  # float32, shape (n_frames, n_players, 2); NaN when not on the pitch
    player_ids: tuple[str, ...]  # length n_players, column order of player_xy
    player_team: np.ndarray  # shape (n_players,), values "home" / "away"
    events: pd.DataFrame  # EVENT_COLUMNS, sorted by (period_id, t)
    meta: dict[str, Any] = field(default_factory=dict)
    # meta keys: pitch_length, pitch_width (metres), fps, home_team, away_team (names)

    @property
    def n_frames(self) -> int:
        return len(self.frames)

    @property
    def pitch_length(self) -> float:
        return float(self.meta.get("pitch_length", 105.0))

    @property
    def pitch_width(self) -> float:
        return float(self.meta.get("pitch_width", 68.0))
