"""P4 features: about 30 tabular features per candidate, from tracking only.

Interface fixed in P0. Implemented by package P4. Must not read match.events,
and must not read tracking outside [t - HISTORY_WINDOW_S, t + OUTCOME_WINDOW_S]
of each candidate, nor across a period boundary.
"""
from __future__ import annotations

import pandas as pd

from tracking_events.schema import MatchData

# Filled in by P4: ordered names of the numeric feature columns build_features returns.
FEATURE_NAMES: tuple[str, ...] = ()


def build_features(match: MatchData, candidates: pd.DataFrame) -> pd.DataFrame:
    """Feature table for the given candidates of one match.

    candidates needs only schema.KEY_COLUMNS (match_id, period_id, frame_idx, t).
    Returns a DataFrame with the same index and row order as candidates and
    exactly the columns FEATURE_NAMES, all numeric (float / int / bool as float).
    """
    raise NotImplementedError("P4")
