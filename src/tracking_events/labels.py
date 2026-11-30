"""P3 labels: map events to classes and match candidates to labelled events.

Interface fixed in P0. Implemented by package P3.
"""
from __future__ import annotations

import pandas as pd

from tracking_events.schema import TOLERANCE_S


def event_classes(events: pd.DataFrame) -> pd.Series:
    """Map each row of an events table (schema.EVENT_COLUMNS) to a class name.

    Returns a Series aligned to events.index with values in schema.EVENT_CLASSES
    ("pass", "shot", "other") or None for events that are not on-ball events
    (substitutions, cards, deleted events, ...), which are dropped from scoring.
    """
    raise NotImplementedError("P3")


def labelled_events(events: pd.DataFrame, match_id: str) -> pd.DataFrame:
    """Events that count for scoring: columns match_id, event_id, period_id, t, frame_idx, label_name."""
    raise NotImplementedError("P3")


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
    """
    raise NotImplementedError("P3")


def candidate_recall(
    candidates: pd.DataFrame,
    events: pd.DataFrame,
    tolerance_s: float = TOLERANCE_S,
) -> pd.DataFrame:
    """Share of labelled events with a candidate within tolerance_s, per class.

    Returns one row per class in schema.EVENT_CLASSES plus "all" with columns
    label_name, n_events, n_matched, recall.
    """
    raise NotImplementedError("P3")
