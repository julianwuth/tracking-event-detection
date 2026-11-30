"""P1 data layer: download, cache to parquet, common coordinate system and time base.

Interface fixed in P0 (see schema.py for conventions). Implemented by package P1.
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from tracking_events.schema import MATCH_IDS, MatchData

DATA_DIR = Path("data")


def download_match(match_id: str, data_dir: Path = DATA_DIR, force: bool = False) -> None:
    """Download one match through kloppy, convert to the common conventions and cache it.

    Writes parquet (and nothing else that is tracked by git) under ``data_dir``.
    A second call is a no-op unless ``force`` is set.
    """
    raise NotImplementedError("P1")


def load_match(match_id: str, data_dir: Path = DATA_DIR) -> MatchData:
    """Load one cached match. Raises FileNotFoundError if it has not been downloaded."""
    raise NotImplementedError("P1")


def summary_table(match_ids: Sequence[str] = MATCH_IDS, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """One row per match: frame counts, in-play frames, event counts per event_type."""
    raise NotImplementedError("P1")


def main(argv: Sequence[str] | None = None) -> int:
    """CLI used by ``make data``: cache all matches, write results/data_summary.{json,md}."""
    raise NotImplementedError("P1")


if __name__ == "__main__":
    raise SystemExit(main())
