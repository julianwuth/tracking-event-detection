"""P2 evaluation harness: leave-one-match-out splits, metrics, bootstrap, learning-curve runner.

Interface fixed in P0. Implemented by package P2. This module must not import
data.py, candidates.py, labels.py, features.py or models.py: it works on plain
arrays / DataFrames so it can be unit-tested on synthetic data.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tracking_events.schema import CLASS_NAMES, EVENT_CLASSES, TOLERANCE_S

# fit_predict(X_train, y_train, X_test) -> proba array (n_test, len(CLASS_NAMES))
FitPredict = Callable[[pd.DataFrame, np.ndarray, pd.DataFrame], np.ndarray]


def lomo_splits(match_ids: Sequence[str]) -> list[tuple[list[str], str]]:
    """Leave-one-match-out: [(train_match_ids, test_match_id), ...], one per match."""
    raise NotImplementedError("P2")


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Sequence[str] = CLASS_NAMES,
) -> dict[str, Any]:
    """Candidate-level metrics.

    Returns {"per_class": {name: {"precision", "recall", "f1", "support"}},
             "macro_f1": mean F1 over all classes in class_names,
             "accuracy": float, "n": int}.
    y_true / y_pred are integer class indices into class_names.
    """
    raise NotImplementedError("P2")


def match_events_to_predictions(
    events: pd.DataFrame,
    predictions: pd.DataFrame,
    tolerance_s: float = TOLERANCE_S,
) -> pd.DataFrame:
    """One-to-one matching used by the end-to-end score.

    events:      columns match_id, period_id, t, label_name (one of EVENT_CLASSES)
    predictions: columns match_id, period_id, t, pred_name (one of CLASS_NAMES);
                 rows predicted "no_event" are ignored.
    An event is detected (TP) if an unused prediction of the same class lies within
    tolerance_s in the same match and period; each prediction matches at most one event.
    Returns one row per event and per unmatched prediction with columns
    match_id, period_id, class_name, outcome in {"tp", "fn", "fp"}.
    """
    raise NotImplementedError("P2")


def end_to_end_metrics(
    events: pd.DataFrame,
    predictions: pd.DataFrame,
    tolerance_s: float = TOLERANCE_S,
    class_names: Sequence[str] = EVENT_CLASSES,
) -> dict[str, Any]:
    """End-to-end per-class precision / recall / F1 and macro F1 over class_names.

    Labelled events with no candidate at all count as misses (fn).
    Same return structure as classification_metrics (without "accuracy").
    """
    raise NotImplementedError("P2")


def bootstrap_ci(
    units: pd.DataFrame,
    metric_fn: Callable[[pd.DataFrame], float],
    group_cols: Sequence[str] = ("match_id", "period_id"),
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, float]:
    """Cluster bootstrap resampling whole match halves (group_cols) with replacement.

    Returns {"point": metric_fn(units), "lo": ..., "hi": ..., "n_groups": ..., "n_boot": ...}.
    """
    raise NotImplementedError("P2")


def lomo_predict(
    table: pd.DataFrame,
    feature_cols: Sequence[str],
    fit_predict: FitPredict,
    label_col: str = "label",
    cache_dir: Path | None = None,
    model_name: str = "model",
) -> pd.DataFrame:
    """Leave-one-match-out predictions for every row of table.

    table has schema.KEY_COLUMNS, label_col and feature_cols; one row per candidate.
    For each fold, trains on the other matches and predicts the held-out match.
    Returns the KEY_COLUMNS, label_col, "fold" (= test match id), one "proba_<class>"
    column per class, "pred" (argmax int) and "pred_name". If cache_dir is given,
    each fold's predictions are written to cache_dir/<model_name>__<test_match>.parquet
    and re-used on restart instead of refitting.
    """
    raise NotImplementedError("P2")


def learning_curve_by_matches(
    table: pd.DataFrame,
    feature_cols: Sequence[str],
    fit_predict: FitPredict,
    n_train_matches: Sequence[int] = (1, 2, 3, 4, 5, 6),
    n_repeats: int = 10,
    seed: int = 0,
    label_col: str = "label",
    cache_path: Path | None = None,
    model_name: str = "model",
) -> pd.DataFrame:
    """Macro F1 against number of training matches.

    For each repeat: draw one test match and a random order of the remaining
    matches; train on the first k of that order for each k (nested subsets), test
    on the held-out match. The draws depend only on (seed, repeat) so every model
    sees identical splits. Returns one row per (repeat, k) with columns
    model, repeat, n_train_matches, n_train_rows, test_match, macro_f1, plus
    per-class f1 columns. If cache_path is given, finished rows are appended
    there and skipped on restart.
    """
    raise NotImplementedError("P2")


def learning_curve_by_rows(
    table: pd.DataFrame,
    feature_cols: Sequence[str],
    fit_predict: FitPredict,
    n_train_rows: Sequence[int | None] = (100, 300, 1000, 3000, None),
    n_repeats: int = 10,
    seed: int = 0,
    label_col: str = "label",
    cache_path: Path | None = None,
    model_name: str = "model",
) -> pd.DataFrame:
    """Macro F1 against number of training rows (None = all rows of the 6 training matches).

    For each repeat: draw one test match; sample n rows (nested, without
    replacement) from the pooled rows of the other matches. Same output columns
    and caching behaviour as learning_curve_by_matches (n_train_matches = 6).
    """
    raise NotImplementedError("P2")
