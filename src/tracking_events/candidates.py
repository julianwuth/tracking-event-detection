"""P3 candidate generation: physics rules on the ball trajectory, no labels.

Interface fixed in P0. Implemented by package P3. Must not read match.events.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from tracking_events.schema import MatchData


@dataclass(frozen=True)
class CandidateConfig:
    """Thresholds for candidate ball-touch moments. Defaults are tuned in P3."""

    smooth_window_s: float = 0.2
    accel_threshold: float = 0.0  # m/s^2, set in P3
    direction_change_deg: float = 0.0  # set in P3
    max_player_dist_m: float = 2.0
    merge_within_s: float = 0.3


def find_candidates(match: MatchData, config: CandidateConfig | None = None) -> pd.DataFrame:
    """Candidate ball-touch frames for one match.

    Returns a DataFrame with at least the KEY_COLUMNS (match_id, period_id,
    frame_idx, t), sorted by frame_idx, unique frame_idx, RangeIndex. Extra
    diagnostic columns must be prefixed "cand_".
    """
    raise NotImplementedError("P3")
