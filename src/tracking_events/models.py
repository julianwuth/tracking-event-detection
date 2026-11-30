"""P5 models: rule-based baseline, XGBoost and TabPFN behind one interface.

Interface fixed in P0. Implemented by package P5.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np
import pandas as pd


class EventModel(Protocol):
    """All models classify candidate rows into schema.CLASS_NAMES."""

    name: str

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> EventModel:
        """X: feature table (features.FEATURE_NAMES columns); y: int labels."""
        ...

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Array (n_rows, len(CLASS_NAMES)) in schema.CLASS_NAMES column order."""
        ...


def make_model(name: str, seed: int = 0) -> EventModel:
    """Factory: name in {"rules", "xgboost", "tabpfn"}."""
    raise NotImplementedError("P5")
