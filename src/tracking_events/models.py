"""P5 models: rule-based baseline, XGBoost and TabPFN behind one interface.

Every model reads exactly the columns ``features.FEATURE_NAMES`` of the frame it
is given (in that order; extra columns are ignored, a missing one raises) and
returns probabilities of shape ``(n_rows, 4)`` in ``schema.CLASS_NAMES`` order,
also when a class is absent from the training data (its column is then 0).

Models (``make_model(name, seed)``)
-----------------------------------
``rules``
    The PLAN's baseline: "possession change means pass, ball heading to goal
    above a speed threshold means shot", plus one rule for "other" (an opponent
    reaches the ball almost at once: duel / tackle). An ordered rule list, first
    match wins (see ``RulesModel``). Five thresholds are chosen on the training
    rows from the small grid ``RULE_GRID`` by maximising training macro F1 (ties:
    first grid point in ``itertools.product`` order). Deterministic one-hot
    probabilities.
``xgboost``
    Standard tabular baseline. Fixed grid ``XGB_GRID`` of four configurations
    (depth {3, 6} x {0.1 / 300 trees, 0.05 / 600 trees}), selected by 3-fold
    stratified CV on the training rows (pooled out-of-fold macro F1 over the
    classes present, ties broken by grid order), then refit on all training rows.
    The harness passes no match ids to ``fit``, so the inner folds are stratified
    by class, not grouped by match. Multi-class log-loss objective (binary
    log-loss when only two classes are present), ``n_jobs=4``, fixed seed. When
    stratified CV is impossible (a present class has fewer than 3 rows, or fewer
    than ``XGB_MIN_CV_ROWS`` rows in total) the default configuration
    ``XGB_GRID[0]`` is used without CV. Labels are remapped to consecutive
    integers internally; a single-class training set predicts that class with
    probability 1.
``tabpfn``
    Model under test, no tuning: ``TabPFNClassifier(device="cpu",
    random_state=seed, ignore_pretraining_limits=True)``, every other argument at
    the library default. ``ignore_pretraining_limits=True`` only disables the
    library's size guards (the CPU guard at 5,000 rows and the sample / feature
    limits), it does not change predictions. Training sets larger than
    ``TABPFN_MAX_CONTEXT`` (3,000) rows are subsampled, stratified by class (see
    ``stratified_subsample``), before the fit: PLAN.md's CPU constraint and
    NOTES.md decision 8.
``tabpfn_full``
    The same without the context cap (used on the 7 LOMO folds only).

Every model has a ``cache_name`` that encodes everything that changes its
predictions (model, grid / thresholds grid, context cap, seed, library and
weights version), because the evaluation harness caches by model name only.
After ``fit`` each model's ``info`` dict records what it chose (thresholds,
XGBoost configuration and CV scores, TabPFN context rows).
"""
from __future__ import annotations

import hashlib
import itertools
import json
import warnings
from collections.abc import Sequence
from functools import lru_cache
from typing import Any, Protocol

import numpy as np
import pandas as pd

from tracking_events.evaluate import FitPredict, classification_metrics
from tracking_events.features import FEATURE_NAMES
from tracking_events.schema import CLASS_NAMES, CLASS_TO_INT

N_CLASSES: int = len(CLASS_NAMES)
MODEL_NAMES: tuple[str, ...] = ("rules", "xgboost", "tabpfn", "tabpfn_full")

TABPFN_MAX_CONTEXT: int = 3000
XGB_N_JOBS: int = 4
XGB_CV_FOLDS: int = 3
XGB_MIN_CV_ROWS: int = 30
XGB_GRID: tuple[dict[str, float | int], ...] = (
    {"max_depth": 3, "learning_rate": 0.1, "n_estimators": 300},
    {"max_depth": 6, "learning_rate": 0.1, "n_estimators": 300},
    {"max_depth": 3, "learning_rate": 0.05, "n_estimators": 600},
    {"max_depth": 6, "learning_rate": 0.05, "n_estimators": 600},
)
XGB_FIXED_PARAMS: dict[str, Any] = {"tree_method": "hist", "n_jobs": XGB_N_JOBS}

# Rule thresholds: grid searched on the training rows (training macro F1).
RULE_GRID: dict[str, tuple[float, ...]] = {
    "shot_max_goal_dist": (20.0, 30.0, 40.0),  # m
    "shot_max_heading_deg": (15.0, 30.0, 45.0),  # deg between ball path and goal
    "shot_min_speed_to_goal": (5.0, 10.0, 15.0),  # m/s towards goal
    "other_max_opponent_time": (0.0, 0.25, 0.5, 1.0),  # s; 0 disables the rule
    "pass_min_speed": (2.0, 5.0, 8.0, 12.0),  # m/s ball speed after the touch
}
RULE_DEFAULTS: dict[str, float] = {
    "shot_max_goal_dist": 30.0,
    "shot_max_heading_deg": 30.0,
    "shot_min_speed_to_goal": 10.0,
    "other_max_opponent_time": 0.5,
    "pass_min_speed": 5.0,
}
# The only features the rule list reads.
RULE_FEATURES: tuple[str, ...] = (
    "goal_dist",
    "ball_heading_to_goal_deg",
    "ball_speed_to_goal_after",
    "next_other_touch_opponent",
    "next_other_touch_time_s",
    "same_player_nearest_1s",
    "ball_speed_after",
)
RULES_TEXT: tuple[str, ...] = (
    (
        "1. shot if goal_dist <= shot_max_goal_dist and ball_heading_to_goal_deg <= "
        "shot_max_heading_deg and ball_speed_to_goal_after >= shot_min_speed_to_goal"
    ),
    (
        "2. other if next_other_touch_opponent == 1 and next_other_touch_time_s <= "
        "other_max_opponent_time (an opponent reaches the ball almost at once)"
    ),
    (
        "3. pass if same_player_nearest_1s == 0 and ball_speed_after >= pass_min_speed "
        "(possession moves away from the player)"
    ),
    "4. otherwise no_event",
)
RULES_VERSION: str = "r1"


class EventModel(Protocol):
    """All models classify candidate rows into schema.CLASS_NAMES."""

    name: str
    cache_name: str
    info: dict[str, Any]

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> EventModel:
        """X: feature table (features.FEATURE_NAMES columns); y: int labels."""
        ...

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Array (n_rows, len(CLASS_NAMES)) in schema.CLASS_NAMES column order."""
        ...


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def feature_matrix(X: pd.DataFrame) -> pd.DataFrame:
    """The FEATURE_NAMES columns of X as float64, in FEATURE_NAMES order."""
    cols = list(FEATURE_NAMES)
    missing = [c for c in cols if c not in X.columns]
    if missing:
        raise ValueError(f"feature table lacks columns {missing}")
    return X[cols].astype(np.float64).reset_index(drop=True)


def _labels(y: Any) -> np.ndarray:
    arr = np.asarray(y).ravel()
    if arr.size and (arr.min() < 0 or arr.max() >= N_CLASSES):
        raise ValueError(f"labels must lie in 0..{N_CLASSES - 1}")
    return arr.astype(np.int64)


def _one_hot(pred: np.ndarray) -> np.ndarray:
    out = np.zeros((pred.size, N_CLASSES), dtype=np.float64)
    out[np.arange(pred.size), pred] = 1.0
    return out


def _expand(proba: np.ndarray, classes: Sequence[int], n_rows: int) -> np.ndarray:
    """Columns of ``proba`` (one per entry of ``classes``) placed into 4 columns."""
    out = np.zeros((n_rows, N_CLASSES), dtype=np.float64)
    out[:, list(classes)] = np.asarray(proba, dtype=np.float64).reshape(n_rows, len(classes))
    total = out.sum(axis=1, keepdims=True)
    return out / np.where(total > 0, total, 1.0)


def _short_hash(obj: Any) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:8]


def stratified_subsample(y: np.ndarray, cap: int, seed: int) -> np.ndarray:
    """Sorted row positions of a class-stratified subsample of exactly ``cap`` rows.

    Returns all positions if ``len(y) <= cap``. Otherwise each class present gets
    ``floor(cap * n_c / n)`` rows but at least 1; the rounding remainder goes to
    the classes with the largest fractional parts (ties: lower class index), and
    any excess from the minimum of 1 is taken from the largest quotas. Rows are
    drawn without replacement with ``np.random.default_rng(seed)``, class by class
    in class order, so the draw is deterministic for a given (y, cap, seed).
    """
    y = np.asarray(y).ravel()
    n = y.size
    if cap < 1:
        raise ValueError("cap must be positive")
    if n <= cap:
        return np.arange(n)
    classes, counts = np.unique(y, return_counts=True)
    if classes.size > cap:
        raise ValueError(f"cap {cap} is smaller than the number of classes {classes.size}")
    exact = cap * counts / n
    quota = np.maximum(np.floor(exact).astype(np.int64), 1)
    quota = np.minimum(quota, counts)
    while quota.sum() < cap:
        room = quota < counts
        frac = np.where(room, exact - quota, -np.inf)
        quota[int(np.argmax(frac))] += 1
    while quota.sum() > cap:
        shrink = np.where(quota > 1, quota, -1)
        quota[int(np.argmax(shrink))] -= 1
    rng = np.random.default_rng(int(seed))
    picked = [
        rng.choice(np.flatnonzero(y == c), size=int(q), replace=False)
        for c, q in zip(classes, quota)
    ]
    return np.sort(np.concatenate(picked))


# ---------------------------------------------------------------------------
# rules
# ---------------------------------------------------------------------------


class RulesModel:
    """Ordered rule list (first match wins), thresholds fit on training macro F1.

    Rules, in order (``RULES_TEXT``):

    1. **shot** if ``goal_dist <= shot_max_goal_dist`` and
       ``ball_heading_to_goal_deg <= shot_max_heading_deg`` and
       ``ball_speed_to_goal_after >= shot_min_speed_to_goal``;
    2. **other** if ``next_other_touch_opponent == 1`` and
       ``next_other_touch_time_s <= other_max_opponent_time`` (0 disables it);
    3. **pass** if ``same_player_nearest_1s == 0`` and
       ``ball_speed_after >= pass_min_speed``;
    4. otherwise **no_event**.

    Reads only ``RULE_FEATURES``. ``fit`` searches the 432 points of
    ``RULE_GRID`` for the highest training macro F1 (all 4 classes); with an
    empty training set it keeps ``RULE_DEFAULTS``.
    """

    name = "rules"

    def __init__(self, seed: int = 0, grid: dict[str, tuple[float, ...]] | None = None) -> None:
        self.seed = int(seed)  # unused: the rules are deterministic
        self.grid = dict(RULE_GRID if grid is None else grid)
        self.thresholds: dict[str, float] = dict(RULE_DEFAULTS)
        self.info: dict[str, Any] = {}
        self.cache_name = f"rules-{RULES_VERSION}-g{_short_hash(self.grid)}-s{self.seed}"

    @staticmethod
    def _columns(X: pd.DataFrame) -> dict[str, np.ndarray]:
        F = feature_matrix(X)
        return {c: F[c].to_numpy() for c in RULE_FEATURES}

    @staticmethod
    def _apply(cols: dict[str, np.ndarray], th: dict[str, float]) -> np.ndarray:
        shot = (
            (cols["goal_dist"] <= th["shot_max_goal_dist"])
            & (cols["ball_heading_to_goal_deg"] <= th["shot_max_heading_deg"])
            & (cols["ball_speed_to_goal_after"] >= th["shot_min_speed_to_goal"])
        )
        other = (cols["next_other_touch_opponent"] >= 0.5) & (
            cols["next_other_touch_time_s"] <= th["other_max_opponent_time"]
        )
        passed = (cols["same_player_nearest_1s"] < 0.5) & (
            cols["ball_speed_after"] >= th["pass_min_speed"]
        )
        pred = np.full(shot.size, CLASS_TO_INT["no_event"], dtype=np.int64)
        pred[passed] = CLASS_TO_INT["pass"]
        pred[other] = CLASS_TO_INT["other"]
        pred[shot] = CLASS_TO_INT["shot"]
        return pred

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> RulesModel:
        yy = _labels(y)
        cols = self._columns(X)
        if yy.size == 0:
            self.thresholds = dict(RULE_DEFAULTS)
            self.info = {"thresholds": dict(self.thresholds), "train_macro_f1": None}
            return self
        keys = list(self.grid)
        best: tuple[float, dict[str, float]] | None = None
        for values in itertools.product(*(self.grid[k] for k in keys)):
            th = dict(zip(keys, (float(v) for v in values)))
            score = classification_metrics(yy, self._apply(cols, th))["macro_f1"]
            if best is None or score > best[0]:
                best = (score, th)
        assert best is not None
        self.thresholds = best[1]
        self.info = {"thresholds": dict(self.thresholds), "train_macro_f1": float(best[0])}
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._apply(self._columns(X), self.thresholds)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return _one_hot(self.predict(X))


# ---------------------------------------------------------------------------
# XGBoost
# ---------------------------------------------------------------------------


class XGBoostModel:
    """XGBoost with a 4-point grid chosen by 3-fold stratified CV (see module docstring).

    The inner CV folds are stratified by class but *not* grouped by match: the
    harness's ``fit_predict(X, y, X_test)`` interface passes no match ids.
    """

    name = "xgboost"

    def __init__(
        self, seed: int = 0, grid: Sequence[dict[str, float | int]] = XGB_GRID
    ) -> None:
        import xgboost

        self.seed = int(seed)
        self.grid = tuple(dict(g) for g in grid)
        self.info: dict[str, Any] = {}
        self._classes: np.ndarray = np.arange(0)
        self._booster: Any = None
        spec = {"grid": list(self.grid), "fixed": XGB_FIXED_PARAMS, "cv": XGB_CV_FOLDS,
                "min_cv_rows": XGB_MIN_CV_ROWS, "select": "oof_macro_f1"}
        self.cache_name = f"xgboost-{xgboost.__version__}-g{_short_hash(spec)}-s{self.seed}"

    def _new(self, config: dict[str, float | int]) -> Any:
        from xgboost import XGBClassifier

        return XGBClassifier(**config, **XGB_FIXED_PARAMS, random_state=self.seed)

    def _cv_score(self, F: pd.DataFrame, yy: np.ndarray, config: dict[str, Any]) -> float:
        from sklearn.model_selection import StratifiedKFold

        skf = StratifiedKFold(n_splits=XGB_CV_FOLDS, shuffle=True, random_state=self.seed)
        oof = np.zeros(yy.size, dtype=np.int64)
        for tr, va in skf.split(F, yy):
            clf = self._new(config).fit(F.iloc[tr], yy[tr])
            oof[va] = np.asarray(clf.predict_proba(F.iloc[va])).argmax(axis=1)
        m = int(yy.max()) + 1
        return float(classification_metrics(yy, oof, class_names=[str(i) for i in range(m)])[
            "macro_f1"
        ])

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> XGBoostModel:
        F = feature_matrix(X)
        yy = _labels(y)
        if yy.size == 0:
            raise ValueError("cannot fit on an empty training set")
        self._classes, encoded = np.unique(yy, return_inverse=True)
        encoded = encoded.astype(np.int64)
        self._booster = None
        if self._classes.size == 1:
            self.info = {"config": None, "cv": "single class", "cv_scores": None}
            return self
        counts = np.bincount(encoded)
        can_cv = counts.min() >= XGB_CV_FOLDS and yy.size >= XGB_MIN_CV_ROWS
        if can_cv and len(self.grid) > 1:
            scores = [self._cv_score(F, encoded, cfg) for cfg in self.grid]
            best = int(np.argmax(scores))  # first maximum = grid order on ties
            self.info = {"config": dict(self.grid[best]), "config_index": best,
                         "cv": "stratified", "cv_scores": [float(s) for s in scores]}
        else:
            best = 0
            reason = "one config" if can_cv else "too few rows per class for stratified CV"
            self.info = {"config": dict(self.grid[0]), "config_index": 0,
                         "cv": reason, "cv_scores": None}
        self._booster = self._new(self.grid[best]).fit(F, encoded)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        F = feature_matrix(X)
        if self._classes.size == 0:
            raise RuntimeError("fit first")
        if self._booster is None:
            return _expand(np.ones((len(F), 1)), self._classes, len(F))
        proba = np.asarray(self._booster.predict_proba(F), dtype=np.float64)
        return _expand(proba, self._classes, len(F))


# ---------------------------------------------------------------------------
# TabPFN
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def tabpfn_version_info() -> dict[str, str]:
    """Installed tabpfn package version and the default weights file name (no network)."""
    import importlib.metadata

    out = {"package": importlib.metadata.version("tabpfn"), "weights": "unknown",
           "model_version": "unknown"}
    try:
        from tabpfn.model_loading import resolve_model_path
        from tabpfn.settings import settings

        version = settings.tabpfn.model_version
        out["model_version"] = str(getattr(version, "value", version))
        names = resolve_model_path(None, "classifier", version=out["model_version"])[2]
        out["weights"] = str(names[0]).removesuffix(".safetensors")
    except (ImportError, AttributeError, ValueError, KeyError) as exc:  # pragma: no cover
        out["weights"] = f"unknown ({type(exc).__name__})"
    return out


class TabPFNModel:
    """TabPFN with library defaults on CPU, training context capped at ``max_context`` rows.

    ``max_context=None`` disables the cap (``tabpfn_full``). The subsample is
    ``stratified_subsample(y, max_context, seed)`` of the training rows.
    """

    def __init__(self, seed: int = 0, max_context: int | None = TABPFN_MAX_CONTEXT) -> None:
        self.seed = int(seed)
        self.max_context = None if max_context is None else int(max_context)
        self.name = "tabpfn" if self.max_context is not None else "tabpfn_full"
        self.info: dict[str, Any] = {}
        self._classes: np.ndarray = np.arange(0)
        self._clf: Any = None
        self._prior: np.ndarray = np.zeros(N_CLASSES)
        v = tabpfn_version_info()
        cap = "none" if self.max_context is None else str(self.max_context)
        self.cache_name = f"tabpfn-{v['package']}-{v['weights']}-cap{cap}-s{self.seed}"

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> TabPFNModel:
        F = feature_matrix(X)
        yy = _labels(y)
        if yy.size == 0:
            raise ValueError("cannot fit on an empty training set")
        if self.max_context is not None:
            pos = stratified_subsample(yy, self.max_context, self.seed)
            F, yy = F.iloc[pos].reset_index(drop=True), yy[pos]
        self._classes = np.unique(yy)
        self._clf = None
        self._prior = np.bincount(yy, minlength=N_CLASSES) / yy.size
        self.info = {"n_train_rows": len(y), "n_context_rows": int(yy.size),
                     "classes": [int(c) for c in self._classes]}
        if self._classes.size == 1:
            return self
        # Constant columns are passed on (TabPFN's preprocessing handles them), but
        # a table whose every column is constant has nothing to learn from.
        if not (F.nunique(dropna=False).to_numpy() > 1).any():
            self.info["fallback"] = "all features constant: class priors"
            return self
        from tabpfn import TabPFNClassifier

        self._clf = TabPFNClassifier(
            device="cpu", random_state=self.seed, ignore_pretraining_limits=True
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._clf.fit(F.to_numpy(), yy)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        F = feature_matrix(X)
        if self._classes.size == 0:
            raise RuntimeError("fit first")
        if self._classes.size == 1:
            return _expand(np.ones((len(F), 1)), self._classes, len(F))
        if self._clf is None:  # every feature constant
            return np.tile(self._prior, (len(F), 1))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            proba = np.asarray(self._clf.predict_proba(F.to_numpy()), dtype=np.float64)
        classes = np.asarray(self._clf.classes_).astype(np.int64)
        return _expand(proba, classes, len(F))


# ---------------------------------------------------------------------------
# factory
# ---------------------------------------------------------------------------


def make_model(
    name: str, seed: int = 0, *, tabpfn_max_context: int | None = TABPFN_MAX_CONTEXT
) -> EventModel:
    """Factory: name in {"rules", "xgboost", "tabpfn", "tabpfn_full"}.

    ``tabpfn_max_context`` sets the context cap of ``tabpfn`` (the smoke run uses
    200); ``tabpfn_full`` is never capped.
    """
    if name == "rules":
        return RulesModel(seed)
    if name == "xgboost":
        return XGBoostModel(seed)
    if name == "tabpfn":
        return TabPFNModel(seed, max_context=tabpfn_max_context)
    if name == "tabpfn_full":
        return TabPFNModel(seed, max_context=None)
    raise ValueError(f"unknown model {name!r}; expected one of {MODEL_NAMES}")


def as_fit_predict(
    name: str, seed: int = 0, *, tabpfn_max_context: int | None = TABPFN_MAX_CONTEXT
) -> FitPredict:
    """``evaluate.FitPredict`` that builds a fresh model per call, fits it and predicts."""

    def fit_predict(X_train: pd.DataFrame, y_train: np.ndarray, X_test: pd.DataFrame) -> np.ndarray:
        model = make_model(name, seed, tabpfn_max_context=tabpfn_max_context)
        return model.fit(X_train, y_train).predict_proba(X_test)

    return fit_predict
