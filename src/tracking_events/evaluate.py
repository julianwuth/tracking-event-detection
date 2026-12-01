"""P2 evaluation harness: leave-one-match-out splits, metrics, bootstrap, learning-curve runner.

Interface fixed in P0. Implemented by package P2. This module must not import
data.py, candidates.py, labels.py, features.py or models.py: it works on plain
arrays / DataFrames so it can be unit-tested on synthetic data.

Conventions
-----------
Zero division
    Precision, recall and F1 are 0 when their denominator is 0 (the
    ``zero_division=0`` convention of scikit-learn). A class that has neither
    true rows nor predicted rows therefore contributes F1 = 0 to the macro
    average: macro F1 is always the unweighted mean over *every* class in
    ``class_names``, never over the classes that happen to be present.
End-to-end matching
    Per (match, period, class) the events and the (non ``no_event``)
    predictions are matched one-to-one within ``tolerance_s`` (inclusive, plus
    ``MATCH_EPS_S`` for float error). The matching is optimal: it maximises the
    number of matched pairs and, among those, minimises the total |dt|
    (Hungarian algorithm on each cluster of mutually reachable points).
Determinism
    Every random draw uses ``np.random.default_rng`` seeded from integers only
    (``seed``, ``repeat`` or the cycle ``repeat // n_matches`` of the balanced
    held-out-match draw), so results are identical across runs and models.
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from tracking_events.schema import CLASS_NAMES, EVENT_CLASSES, KEY_COLUMNS, TOLERANCE_S

# fit_predict(X_train, y_train, X_test) -> proba array (n_test, len(CLASS_NAMES))
FitPredict = Callable[[pd.DataFrame, np.ndarray, pd.DataFrame], np.ndarray]

MATCH_EPS_S: float = 1e-6  # float slack added to the matching tolerance

LEARNING_CURVE_COLUMNS: tuple[str, ...] = (
    "model",
    "curve",
    "seed",
    "repeat",
    "n_train_matches",
    "n_train_rows",
    "n_train_rows_requested",
    "test_match",
    "n_test_rows",
    "macro_f1",
    *(f"f1_{c}" for c in CLASS_NAMES),
    "accuracy",
    "fit_seconds",
)


# ---------------------------------------------------------------------------
# splits
# ---------------------------------------------------------------------------


def lomo_splits(match_ids: Sequence[str]) -> list[tuple[list[str], str]]:
    """Leave-one-match-out: [(train_match_ids, test_match_id), ...], one per match.

    Folds follow the order of first appearance in ``match_ids`` (duplicates are
    dropped); each training list keeps that order and never holds the test match.
    """
    ids = list(dict.fromkeys(match_ids))
    if len(ids) < 2:
        raise ValueError("leave-one-match-out needs at least two distinct matches")
    return [([m for m in ids if m != test], test) for test in ids]


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------


def _safe_div(num: float, den: float) -> float:
    return float(num) / float(den) if den > 0 else 0.0


def _prf(tp: float, fp: float, fn: float) -> tuple[float, float, float]:
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2.0 * precision * recall, precision + recall)
    return precision, recall, f1


def _class_indices(values: Any, name: str, k: int) -> np.ndarray:
    """``values`` as int64 class indices in 0..k-1, or ValueError.

    Integer dtypes and floats holding whole numbers are accepted; NaN,
    non-integral floats, booleans, strings and out-of-range values are not.
    """
    arr = np.asarray(values).ravel()
    if arr.dtype.kind == "O":
        if any(isinstance(v, (str, bytes, bool, np.bool_)) for v in arr):
            raise ValueError(f"{name} must hold integer class indices, got non-numeric values")
        try:
            arr = arr.astype(float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must hold integer class indices: {exc}") from exc
    if arr.dtype.kind == "f":
        if not np.isfinite(arr).all():
            raise ValueError(f"{name} holds NaN or infinite class indices")
        if not (arr == np.round(arr)).all():
            raise ValueError(f"{name} holds non-integral class indices")
    elif arr.dtype.kind not in "iu":
        raise ValueError(f"{name} must hold integer class indices, got dtype {arr.dtype}")
    if arr.size and (arr.min() < 0 or arr.max() >= k):
        raise ValueError(f"{name} holds class indices outside 0..{k - 1}")
    return arr.astype(np.int64)


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Sequence[str] = CLASS_NAMES,
) -> dict[str, Any]:
    """Candidate-level metrics.

    Returns {"per_class": {name: {"precision", "recall", "f1", "support"}},
             "macro_f1": mean F1 over all classes in class_names,
             "accuracy": float, "n": int, "confusion": [[...]]}.
    y_true / y_pred are integer class indices into class_names: integer dtypes
    or floats holding whole numbers. NaN, non-integral values (e.g. 1.7, never
    silently truncated), non-numeric values and indices outside
    range(len(class_names)) raise ValueError.
    ``confusion[i][j]`` counts rows of true class i predicted as class j.
    Zero denominators give 0 (a class absent from truth and predictions has F1 = 0).
    An empty input gives accuracy 0 and every F1 0.
    """
    k = len(class_names)
    yt = _class_indices(y_true, "y_true", k)
    yp = _class_indices(y_pred, "y_pred", k)
    if yt.shape != yp.shape:
        raise ValueError(f"y_true and y_pred differ in length: {yt.shape} vs {yp.shape}")
    confusion = np.bincount(yt * k + yp, minlength=k * k).reshape(k, k)
    per_class: dict[str, dict[str, float]] = {}
    for i, name in enumerate(class_names):
        tp = int(confusion[i, i])
        fp = int(confusion[:, i].sum()) - tp
        fn = int(confusion[i, :].sum()) - tp
        precision, recall, f1 = _prf(tp, fp, fn)
        per_class[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": int(confusion[i, :].sum()),
        }
    n = int(yt.size)
    return {
        "per_class": per_class,
        "macro_f1": float(np.mean([per_class[c]["f1"] for c in class_names])),
        "accuracy": _safe_div(int(np.trace(confusion)), n),
        "n": n,
        "confusion": confusion.tolist(),
    }


# ---------------------------------------------------------------------------
# end-to-end matching
# ---------------------------------------------------------------------------


def _match_times(
    ev_t: np.ndarray, pr_t: np.ndarray, tol: float
) -> list[tuple[int, int]]:
    """Optimal one-to-one matching of two sorted time arrays within ``tol``.

    Maximises the number of pairs, then minimises the total |dt|. Works per
    cluster of points chained by gaps <= tol so each assignment problem is tiny.
    """
    if ev_t.size == 0 or pr_t.size == 0:
        return []
    times = np.concatenate([ev_t, pr_t])
    is_event = np.concatenate([np.ones(ev_t.size, bool), np.zeros(pr_t.size, bool)])
    local = np.concatenate([np.arange(ev_t.size), np.arange(pr_t.size)])
    order = np.argsort(times, kind="stable")
    times, is_event, local = times[order], is_event[order], local[order]
    breaks = np.flatnonzero(np.diff(times) > tol) + 1
    pairs: list[tuple[int, int]] = []
    for idx in np.split(np.arange(times.size), breaks):
        e_idx = local[idx][is_event[idx]]
        p_idx = local[idx][~is_event[idx]]
        if e_idx.size == 0 or p_idx.size == 0:
            continue
        dt = np.abs(ev_t[e_idx][:, None] - pr_t[p_idx][None, :])
        valid = dt <= tol
        if not valid.any():
            continue
        # Any invalid pair costs more than every valid assignment together, so the
        # optimum first maximises the number of valid pairs, then minimises sum |dt|.
        big = tol * (min(e_idx.size, p_idx.size) + 1) + 1.0
        cost = np.where(valid, dt, big)
        rows, cols = linear_sum_assignment(cost)
        for r, c in zip(rows, cols):
            if valid[r, c]:
                pairs.append((int(e_idx[r]), int(p_idx[c])))
    return pairs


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
    match_id, period_id, class_name, outcome in {"tp", "fn", "fp"}, plus t_event and
    t_pred (NaN where there is no event / prediction).

    |dt| <= tolerance_s + MATCH_EPS_S counts as a hit. Among all one-to-one
    matchings the one with the most pairs and then the smallest total |dt| is
    used (see module docstring). Output rows are sorted by match, period, class,
    time.
    """
    out_cols = ["match_id", "period_id", "class_name", "outcome", "t_event", "t_pred"]
    need_ev = ["match_id", "period_id", "t", "label_name"]
    missing = [c for c in need_ev if c not in events.columns]
    if missing:
        raise ValueError(f"events lacks columns {missing}")
    if "no_event" in set(events["label_name"]):
        raise ValueError("events may not carry label_name 'no_event'")
    if len(predictions) == 0:
        preds = pd.DataFrame({"match_id": [], "period_id": [], "t": [], "pred_name": []})
    else:
        need_pr = ["match_id", "period_id", "t", "pred_name"]
        missing = [c for c in need_pr if c not in predictions.columns]
        if missing:
            raise ValueError(f"predictions lacks columns {missing}")
        preds = predictions.loc[predictions["pred_name"] != "no_event", need_pr]

    ev = pd.DataFrame(
        {
            "match_id": events["match_id"].to_numpy(dtype=object),
            "period_id": events["period_id"].to_numpy(),
            "class_name": events["label_name"].to_numpy(dtype=object),
            "t": events["t"].to_numpy(dtype=float),
        }
    )
    pr = pd.DataFrame(
        {
            "match_id": preds["match_id"].to_numpy(dtype=object),
            "period_id": preds["period_id"].to_numpy(),
            "class_name": preds["pred_name"].to_numpy(dtype=object),
            "t": preds["t"].to_numpy(dtype=float),
        }
    )
    tol = float(tolerance_s) + MATCH_EPS_S
    keys = ["match_id", "period_id", "class_name"]
    pr_groups = {k: g for k, g in pr.groupby(keys, sort=False)} if len(pr) else {}
    ev_groups = {k: g for k, g in ev.groupby(keys, sort=False)} if len(ev) else {}
    records: list[tuple[Any, Any, str, str, float, float]] = []
    for key in set(ev_groups) | set(pr_groups):
        m, p, c = key
        e_t = np.sort(ev_groups[key]["t"].to_numpy()) if key in ev_groups else np.empty(0)
        p_t = np.sort(pr_groups[key]["t"].to_numpy()) if key in pr_groups else np.empty(0)
        pairs = _match_times(e_t, p_t, tol)
        e_used = dict(pairs)
        p_used = {j for _, j in pairs}
        for i, t in enumerate(e_t):
            if i in e_used:
                records.append((m, p, c, "tp", float(t), float(p_t[e_used[i]])))
            else:
                records.append((m, p, c, "fn", float(t), np.nan))
        for j, t in enumerate(p_t):
            if j not in p_used:
                records.append((m, p, c, "fp", np.nan, float(t)))
    out = pd.DataFrame.from_records(records, columns=out_cols)
    if len(out) == 0:
        return out
    out["_t"] = out["t_event"].fillna(out["t_pred"])
    out["_mid"] = out["match_id"].astype(str)
    out = out.sort_values(["_mid", "period_id", "class_name", "_t", "outcome"], kind="stable")
    return out.drop(columns=["_t", "_mid"]).reset_index(drop=True)


def metrics_from_outcomes(
    outcomes: pd.DataFrame,
    class_names: Sequence[str] = EVENT_CLASSES,
) -> dict[str, Any]:
    """Per-class precision / recall / F1 / support and macro F1 from tp/fn/fp rows.

    ``outcomes`` is (a resample of) the output of match_events_to_predictions.
    support = tp + fn (number of events). per_class also carries tp, fp, fn counts.
    Returns {"per_class": ..., "macro_f1": ..., "n": number of events of class_names}.
    """
    per_class: dict[str, dict[str, float]] = {}
    if len(outcomes):
        counts = outcomes.groupby(["class_name", "outcome"]).size()
    else:
        counts = pd.Series(dtype=int)
    for name in class_names:
        tp = int(counts.get((name, "tp"), 0))
        fp = int(counts.get((name, "fp"), 0))
        fn = int(counts.get((name, "fn"), 0))
        precision, recall, f1 = _prf(tp, fp, fn)
        per_class[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": tp + fn,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }
    return {
        "per_class": per_class,
        "macro_f1": float(np.mean([per_class[c]["f1"] for c in class_names])),
        "n": int(sum(per_class[c]["support"] for c in class_names)),
    }


def end_to_end_metrics(
    events: pd.DataFrame,
    predictions: pd.DataFrame,
    tolerance_s: float = TOLERANCE_S,
    class_names: Sequence[str] = EVENT_CLASSES,
) -> dict[str, Any]:
    """End-to-end per-class precision / recall / F1 and macro F1 over class_names.

    Labelled events with no candidate at all count as misses (fn).
    Same return structure as classification_metrics (without "accuracy");
    "n" is the number of events, per_class additionally carries tp / fp / fn.
    """
    outcomes = match_events_to_predictions(events, predictions, tolerance_s)
    return metrics_from_outcomes(outcomes, class_names)


# ---------------------------------------------------------------------------
# bootstrap
# ---------------------------------------------------------------------------


def bootstrap_ci(
    units: pd.DataFrame,
    metric_fn: Callable[[pd.DataFrame], float],
    group_cols: Sequence[str] = ("match_id", "period_id"),
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, float]:
    """Cluster bootstrap resampling whole match halves (group_cols) with replacement.

    Each replicate draws n_groups groups with replacement and concatenates their
    rows (a group drawn twice appears twice), then applies metric_fn. The interval
    is the percentile interval [alpha/2, 1 - alpha/2] of the replicate values.
    Replicates where metric_fn returns NaN are dropped and counted in n_failed.
    Returns {"point": metric_fn(units), "lo", "hi", "n_groups", "n_boot", "n_failed"}.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    cols = list(group_cols)
    if len(units) == 0:
        raise ValueError("bootstrap_ci needs at least one row")
    point = float(metric_fn(units))
    codes = units.groupby(cols, sort=True).ngroup().to_numpy()
    n_groups = int(codes.max()) + 1
    order = np.argsort(codes, kind="stable")
    bounds = np.searchsorted(codes[order], np.arange(n_groups + 1))
    group_pos = [order[bounds[g] : bounds[g + 1]] for g in range(n_groups)]
    rng = np.random.default_rng(seed)
    values: list[float] = []
    n_failed = 0
    for _ in range(int(n_boot)):
        draw = rng.integers(0, n_groups, size=n_groups)
        pos = np.concatenate([group_pos[g] for g in draw])
        value = float(metric_fn(units.iloc[pos].reset_index(drop=True)))
        if np.isnan(value):
            n_failed += 1
        else:
            values.append(value)
    if values:
        lo, hi = np.quantile(np.asarray(values), [alpha / 2.0, 1.0 - alpha / 2.0])
    else:
        lo = hi = np.nan
    return {
        "point": point,
        "lo": float(lo),
        "hi": float(hi),
        "n_groups": n_groups,
        "n_boot": int(n_boot),
        "n_failed": n_failed,
    }


# ---------------------------------------------------------------------------
# leave-one-match-out predictions
# ---------------------------------------------------------------------------


def _check_proba(proba: np.ndarray, n_rows: int) -> np.ndarray:
    arr = np.asarray(proba, dtype=float)
    if arr.shape != (n_rows, len(CLASS_NAMES)):
        raise ValueError(
            f"fit_predict returned shape {arr.shape}, expected ({n_rows}, {len(CLASS_NAMES)})"
        )
    return arr


def _fit_predict_timed(
    fit_predict: FitPredict,
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: Sequence[str],
    label_col: str,
) -> tuple[np.ndarray, float]:
    cols = list(feature_cols)
    x_train = train[cols].reset_index(drop=True)
    y_train = train[label_col].to_numpy().astype(np.int64)
    x_test = test[cols].reset_index(drop=True)
    start = time.perf_counter()
    proba = fit_predict(x_train, y_train, x_test)
    seconds = time.perf_counter() - start
    return _check_proba(proba, len(test)), seconds


def _fingerprint(table: pd.DataFrame, cols: Sequence[str]) -> str:
    """Content hash of the columns that determine a fold's predictions."""
    hashed = pd.util.hash_pandas_object(table[list(cols)], index=False).to_numpy()
    mix = np.uint64(0)
    with np.errstate(over="ignore"):
        weights = np.arange(1, hashed.size + 1, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)
        mix = np.bitwise_xor.reduce(hashed * weights) if hashed.size else mix
    return f"{len(table)}:{','.join(cols)}:{int(mix):016x}"


def _cached_fold_ok(
    cached: pd.DataFrame, test: pd.DataFrame, label_col: str, fingerprint: str
) -> bool:
    if len(cached) != len(test):
        return False
    need = [*KEY_COLUMNS, label_col, "_fingerprint"]
    if any(c not in cached.columns for c in need):
        return False
    if cached["_fingerprint"].nunique() != 1 or cached["_fingerprint"].iloc[0] != fingerprint:
        return False
    for col in [*KEY_COLUMNS, label_col]:
        a = cached[col].to_numpy()
        b = test[col].to_numpy()
        if col == "t":
            if not np.allclose(a.astype(float), b.astype(float), rtol=0.0, atol=1e-9):
                return False
        elif not np.array_equal(a.astype(str), b.astype(str)):
            return False
    return True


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
    column per class, "pred" (argmax int), "pred_name" and "fit_seconds" (wall time
    of the fold's fit + predict, repeated on every row of the fold). Rows come back
    in the order of ``table`` with a fresh RangeIndex.

    If cache_dir is given, each fold's predictions are written to
    cache_dir/<model_name>__<test_match>.parquet and re-used on restart instead of
    refitting. A cached fold is only re-used if it has the same rows, keys and labels
    as the current test match and the same content fingerprint of the whole table's
    keys, labels and feature columns (so changed features or training data force a
    refit); otherwise the fold is refit and the file overwritten.
    """
    cols = list(feature_cols)
    clash = set(cols) & {*KEY_COLUMNS, label_col}
    if clash:
        raise ValueError(f"feature_cols may not contain key or label columns: {sorted(clash)}")
    tab = table.reset_index(drop=True)
    fingerprint = _fingerprint(tab, [*KEY_COLUMNS, label_col, *cols]) if cache_dir else ""
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
    proba_cols = [f"proba_{c}" for c in CLASS_NAMES]
    out_cols = [*KEY_COLUMNS, label_col, "fold", *proba_cols, "pred", "pred_name", "fit_seconds"]
    names = np.asarray(CLASS_NAMES, dtype=object)
    match_col = tab["match_id"]
    parts: list[pd.DataFrame] = []
    for train_ids, test_id in lomo_splits(list(match_col.unique())):
        test_mask = (match_col == test_id).to_numpy()
        test = tab.loc[test_mask]
        cache_file = cache_dir / f"{model_name}__{test_id}.parquet" if cache_dir else None
        fold: pd.DataFrame | None = None
        if cache_file is not None and cache_file.exists():
            try:
                cached = pd.read_parquet(cache_file)
            except (OSError, ValueError):  # unreadable / truncated file: refit
                cached = None
            if cached is not None and _cached_fold_ok(cached, test, label_col, fingerprint):
                fold = cached[out_cols].copy()
        if fold is None:
            train = tab.loc[match_col.isin(train_ids).to_numpy()]
            assert test_id not in set(train["match_id"]), "test match leaked into training"
            assert len(train) + len(test) <= len(tab)
            proba, seconds = _fit_predict_timed(fit_predict, train, test, cols, label_col)
            fold = test[[*KEY_COLUMNS, label_col]].reset_index(drop=True)
            fold["fold"] = test_id
            for j, pc in enumerate(proba_cols):
                fold[pc] = proba[:, j]
            pred = proba.argmax(axis=1).astype(np.int64)
            fold["pred"] = pred
            fold["pred_name"] = names[pred]
            fold["fit_seconds"] = float(seconds)
            if cache_file is not None:
                to_write = fold.copy()
                to_write["_fingerprint"] = fingerprint
                tmp = cache_file.with_suffix(".parquet.tmp")
                to_write.to_parquet(tmp, index=False)
                tmp.replace(cache_file)
        fold.index = np.flatnonzero(test_mask)
        parts.append(fold)
    result = pd.concat(parts).sort_index()
    result["pred"] = result["pred"].astype(np.int64)
    result["pred_name"] = result["pred_name"].astype(object)
    return result[out_cols].reset_index(drop=True)


# ---------------------------------------------------------------------------
# learning curves
# ---------------------------------------------------------------------------


_TEST_DRAW_STREAM = 2  # seed-sequence tag of the held-out-match permutations
_ROW_DRAW_STREAM = 1  # seed-sequence tag of the by-rows pool permutation


def _draw_test_and_order(sorted_ids: list[str], seed: int, repeat: int) -> tuple[str, list[str]]:
    """Test match and a random order of the remaining matches for one repeat.

    Held-out matches are balanced: with n matches, cycle ``c = repeat // n`` is
    one seeded permutation of ``sorted_ids`` (``default_rng([seed, c, 2])``) and
    repeat r holds out entry ``r % n`` of its cycle's permutation. So repeats
    0..n-1 hold out every match exactly once, and each further full cycle does
    the same in a fresh order. The order of the remaining matches comes from
    ``default_rng([seed, repeat])``. Both depend only on (seed, repeat) and the
    sorted match list, never on n_repeats, so both curves and every model see the
    same split in a given repeat.
    """
    n = len(sorted_ids)
    cycle, pos = divmod(int(repeat), n)
    cycle_perm = np.random.default_rng([int(seed), cycle, _TEST_DRAW_STREAM]).permutation(n)
    test = sorted_ids[int(cycle_perm[pos])]
    rest = [m for m in sorted_ids if m != test]
    order_rng = np.random.default_rng([int(seed), int(repeat)])
    order = [rest[i] for i in order_rng.permutation(len(rest))]
    return test, order


def _canonical(table: pd.DataFrame) -> pd.DataFrame:
    """Table sorted by its keys so draws do not depend on the incoming row order."""
    tab = table.reset_index(drop=True)
    tab = tab.assign(_mid=tab["match_id"].astype(str))
    tab = tab.sort_values(["_mid", "period_id", "frame_idx", "t"], kind="stable")
    return tab.drop(columns="_mid").reset_index(drop=True)


def _size_key(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, float) and np.isnan(value):
        return None
    if value is pd.NA:
        return None
    return int(value)


class _CurveCache:
    """Append-only JSON-lines cache of finished learning-curve rows.

    Rows are keyed by (model, curve, seed, repeat, size, fingerprint), where
    ``fingerprint`` is the content hash of the key, label and feature columns of
    the (key-sorted) table the row was computed on. A lookup with the current
    table's fingerprint never returns a row computed on other data; rows from
    other tables (or legacy rows without a fingerprint, keyed with None) stay in
    the file under their own key, so no key ever maps to two different tables.
    """

    def __init__(self, path: Path | None) -> None:
        self.path = Path(path) if path is not None else None
        self.rows: dict[tuple[Any, ...], dict[str, Any]] = {}
        if self.path is None or not self.path.exists():
            return
        text = self.path.read_text()
        valid: list[str] = []
        for line in text.splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:  # half-written last line after a crash
                continue
            self.rows[self.key_of(row)] = row
            valid.append(line)
        clean = "".join(f"{line}\n" for line in valid)
        if clean != text:  # drop broken lines so later appends start on a fresh line
            tmp = self.path.with_name(self.path.name + ".tmp")
            tmp.write_text(clean)
            tmp.replace(self.path)

    @staticmethod
    def key_of(row: dict[str, Any]) -> tuple[Any, ...]:
        size = row["n_train_matches"] if row["curve"] == "matches" else row[
            "n_train_rows_requested"
        ]
        return (
            row["model"],
            row["curve"],
            int(row["seed"]),
            int(row["repeat"]),
            _size_key(size),
            row.get("fingerprint"),
        )

    def get(self, key: tuple[Any, ...]) -> dict[str, Any] | None:
        return self.rows.get(key)

    def add(self, row: dict[str, Any]) -> None:
        self.rows[self.key_of(row)] = row
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
            fh.flush()


def _score_row(
    *,
    model_name: str,
    curve: str,
    seed: int,
    repeat: int,
    train: pd.DataFrame,
    test: pd.DataFrame,
    test_match: str,
    n_train_matches: int,
    n_requested: int | None,
    feature_cols: Sequence[str],
    fit_predict: FitPredict,
    label_col: str,
) -> dict[str, Any]:
    # compare on the string form, as the draws do, so integer match ids work too
    assert test_match not in set(train["match_id"].astype(str)), "test match leaked into training"
    assert (test["match_id"].astype(str) == test_match).all()
    proba, seconds = _fit_predict_timed(fit_predict, train, test, feature_cols, label_col)
    metrics = classification_metrics(test[label_col].to_numpy(), proba.argmax(axis=1))
    row: dict[str, Any] = {
        "model": model_name,
        "curve": curve,
        "seed": int(seed),
        "repeat": int(repeat),
        "n_train_matches": int(n_train_matches),
        "n_train_rows": len(train),
        "n_train_rows_requested": n_requested,
        "test_match": str(test_match),
        "n_test_rows": len(test),
        "macro_f1": metrics["macro_f1"],
    }
    for c in CLASS_NAMES:
        row[f"f1_{c}"] = metrics["per_class"][c]["f1"]
    row["accuracy"] = metrics["accuracy"]
    row["fit_seconds"] = float(seconds)
    return row


def _rows_to_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=list(LEARNING_CURVE_COLUMNS))
    for col in ("seed", "repeat", "n_train_matches", "n_train_rows", "n_test_rows"):
        df[col] = df[col].astype(np.int64)
    df["n_train_rows_requested"] = pd.array(
        [_size_key(v) for v in df["n_train_rows_requested"]], dtype="Int64"
    )
    return df


def _curve_fingerprint(
    tab: pd.DataFrame, feature_cols: Sequence[str], label_col: str, cache_path: Path | None
) -> str:
    """Fingerprint of the canonical table for the learning-curve cache ("" without a cache).

    Covers the key, label and feature columns (names and values, in canonical row
    order), so changed labels, feature values, feature subset or rows all change it.
    """
    if cache_path is None:
        return ""
    return _fingerprint(tab, [*KEY_COLUMNS, label_col, *feature_cols])


def _check_cached(row: dict[str, Any], test_match: str) -> dict[str, Any]:
    if row["test_match"] != test_match:
        raise ValueError(
            f"learning-curve cache row {row['model']}/{row['curve']}/repeat {row['repeat']} "
            f"has test match {row['test_match']}, but this run draws {test_match}: "
            "the match set changed; delete the cache file"
        )
    return row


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

    For each repeat: pick the held-out test match and a random order of the
    remaining matches; train on the first k of that order for each k (nested
    subsets), test on the held-out match. Held-out matches are balanced: a
    permutation of the sorted match ids seeded from ``seed`` (a fresh one per full
    cycle of n_matches repeats) assigns them, so with 7 matches repeats 0-6 hold
    out each match exactly once and repeats 7-9 three distinct matches. The order
    of the training matches is seeded from (seed, repeat). Neither depends on
    n_repeats, the requested sizes or the input row order, so every model sees
    identical splits (and the same test match as learning_curve_by_rows in that
    repeat). Match ids are compared as strings. Returns one row per (repeat, k)
    with the columns of LEARNING_CURVE_COLUMNS (curve = "matches",
    n_train_rows_requested = NA).
    If cache_path (a .jsonl file) is given, each finished row is appended there at
    once, tagged with a content fingerprint of the table's key, label and feature
    columns; rows already present for (model, curve, seed, repeat, k) *and the
    current fingerprint* are skipped. Rows computed on a different table (changed
    labels, feature values, feature subset or rows) are never returned: they are
    cache misses and get recomputed.
    """
    tab = _canonical(table)
    sorted_ids = sorted(tab["match_id"].astype(str).unique())
    ks = list(dict.fromkeys(int(k) for k in n_train_matches))
    if any(k < 1 or k > len(sorted_ids) - 1 for k in ks):
        raise ValueError(f"n_train_matches must lie in 1..{len(sorted_ids) - 1}, got {ks}")
    match_str = tab["match_id"].astype(str)
    fingerprint = _curve_fingerprint(tab, feature_cols, label_col, cache_path)
    cache = _CurveCache(cache_path)
    rows: list[dict[str, Any]] = []
    for repeat in range(int(n_repeats)):
        test_match, order = _draw_test_and_order(sorted_ids, seed, repeat)
        test = tab.loc[(match_str == test_match).to_numpy()]
        for k in ks:
            key = (model_name, "matches", int(seed), repeat, k, fingerprint)
            cached = cache.get(key)
            if cached is not None:
                rows.append(_check_cached(cached, test_match))
                continue
            train_ids = order[:k]
            assert test_match not in train_ids
            train = tab.loc[match_str.isin(train_ids).to_numpy()]
            row = _score_row(
                model_name=model_name,
                curve="matches",
                seed=seed,
                repeat=repeat,
                train=train,
                test=test,
                test_match=test_match,
                n_train_matches=k,
                n_requested=None,
                feature_cols=feature_cols,
                fit_predict=fit_predict,
                label_col=label_col,
            )
            row["fingerprint"] = fingerprint
            cache.add(row)
            rows.append(row)
    return _rows_to_frame(rows)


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

    For each repeat: hold out the same test match as learning_curve_by_matches in
    that repeat (balanced over matches, see there); sample n rows uniformly at
    random without replacement and without stratification from the pooled rows of
    the other matches. Samples are nested (the first n rows of one permutation of
    the key-sorted pool, seeded from (seed, repeat)), so the 100-row sample is a
    subset of the 300-row sample, and identical across models, independent of
    n_repeats, the requested sizes and the input row order.
    Sizes above the pool are clipped to the pool (n_train_rows holds the actual
    count, n_train_rows_requested the request; NA for None). Same output columns
    and caching behaviour (including the content fingerprint) as
    learning_curve_by_matches (curve = "rows", n_train_matches = number of pooled
    training matches).
    """
    tab = _canonical(table)
    sorted_ids = sorted(tab["match_id"].astype(str).unique())
    sizes = list(dict.fromkeys(_size_key(n) for n in n_train_rows))
    if any(n is not None and n < 1 for n in sizes):
        raise ValueError(f"n_train_rows must be positive or None, got {sizes}")
    match_str = tab["match_id"].astype(str)
    fingerprint = _curve_fingerprint(tab, feature_cols, label_col, cache_path)
    cache = _CurveCache(cache_path)
    rows: list[dict[str, Any]] = []
    for repeat in range(int(n_repeats)):
        test_match, order = _draw_test_and_order(sorted_ids, seed, repeat)
        test_mask = (match_str == test_match).to_numpy()
        test = tab.loc[test_mask]
        pool_pos = np.flatnonzero(~test_mask)  # key-sorted, so independent of input order
        perm = np.random.default_rng([int(seed), int(repeat), _ROW_DRAW_STREAM]).permutation(
            pool_pos.size
        )
        for n in sizes:
            key = (model_name, "rows", int(seed), repeat, n, fingerprint)
            cached = cache.get(key)
            if cached is not None:
                rows.append(_check_cached(cached, test_match))
                continue
            take = pool_pos.size if n is None else min(n, pool_pos.size)
            train = tab.iloc[np.sort(pool_pos[perm[:take]])]
            row = _score_row(
                model_name=model_name,
                curve="rows",
                seed=seed,
                repeat=repeat,
                train=train,
                test=test,
                test_match=test_match,
                n_train_matches=len(order),
                n_requested=n,
                feature_cols=feature_cols,
                fit_predict=fit_predict,
                label_col=label_col,
            )
            row["fingerprint"] = fingerprint
            cache.add(row)
            rows.append(row)
    return _rows_to_frame(rows)


def summarise_learning_curve(df: pd.DataFrame) -> pd.DataFrame:
    """Mean, std (ddof = 1; NaN for a single repeat) and count of macro_f1 per point.

    The size of a point is n_train_matches for curve "matches" and
    n_train_rows_requested for curve "rows" (NA = all pooled rows). Returns columns
    model, curve, size (Int64), n_train_rows_mean, macro_f1_mean, macro_f1_std, n,
    sorted by model, curve, size (NA last).
    """
    out_cols = [
        "model", "curve", "size", "n_train_rows_mean", "macro_f1_mean", "macro_f1_std", "n"
    ]
    if len(df) == 0:
        return pd.DataFrame(columns=out_cols)
    work = df.reset_index(drop=True)
    requested = pd.Series(
        [_size_key(v) for v in work["n_train_rows_requested"]], dtype="Int64"
    )
    matches = work["n_train_matches"].astype("Int64")
    work["size"] = requested.mask(work["curve"] == "matches", matches)
    grouped = work.groupby(["model", "curve", "size"], dropna=False, sort=False)
    out = grouped.agg(
        n_train_rows_mean=("n_train_rows", "mean"),
        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_std=("macro_f1", "std"),
        n=("macro_f1", "count"),
    ).reset_index()
    out["size"] = out["size"].astype("Int64")
    out = out.sort_values(["model", "curve", "size"], na_position="last", kind="stable")
    return out[out_cols].reset_index(drop=True)
