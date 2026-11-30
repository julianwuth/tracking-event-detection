"""P5 experiment runner: LOMO, learning curves, robustness runs and the result files.

Usage (``make experiments`` runs ``--stage all``)::

    python -m tracking_events.run_experiments [--stage STAGE] [--models rules,xgboost,tabpfn]
        [--repeats 10] [--variant synced] [--smoke] [--results-dir results]
        [--cache-dir results/cache] [--log logs/experiments.log]

Stages (``--stage all`` runs them in this order; each one is restartable because
every finished fold / learning-curve point is cached by the evaluation harness,
and each one ends by running ``report``):

1. ``lomo``           leave-one-match-out, ``rules`` / ``xgboost`` / ``tabpfn``, variant ``synced``
2. ``curve_rows``     ``evaluate.learning_curve_by_rows``, sizes (100, 300, 1000, 3000, all)
3. ``curve_matches``  ``evaluate.learning_curve_by_matches``, 1..6 training matches
4. ``rawclock``       LOMO of the three models on the ``rawclock`` label variant
                      (skipped with a warning while its files do not exist)
5. ``tabpfn_full``    LOMO of TabPFN without the 3,000-row context cap, variant ``synced``
6. ``report``         aggregates whatever is cached into ``results/*.json``; never fits

Learning-curve stages run repeat by repeat: all sizes of repeat 0 for every model
(cheapest model first), then repeat 1, and so on, so an interrupted run still has
complete repeats for every model. Model inputs are exactly
``features.FEATURE_NAMES``; a guard around every fit asserts that no key, label
or ``cand_*`` column ever reaches a model.

Where the outputs are
---------------------
``<cache-dir>/lomo_<variant>/<cache_name>__<match_id>.parquet``
    LOMO predictions of one held-out match, written by ``evaluate.lomo_predict``
    (columns ``KEY_COLUMNS``, ``label``, ``fold``, ``proba_<class>``, ``pred``,
    ``pred_name``, ``fit_seconds``, ``_fingerprint``). ``cache_name`` is the
    model's ``models.make_model(name).cache_name``. Read them validated against
    the current dataset with ``load_lomo_predictions(model, variant)``.
``<cache-dir>/lomo_<variant>/<cache_name>__<match_id>.info.json``
    What the model chose on that fold (rule thresholds, XGBoost configuration).
``<cache-dir>/curve_<rows|matches>_<variant>.jsonl``
    Learning-curve rows (``evaluate`` cache format).
``<cache-dir>/stage_times.json``
    Wall time per stage.
``<results-dir>/{lomo_metrics,learning_curve,error_analysis,run_config}.json``
    The result files (``report``), the only source of numbers for the README.

``--smoke`` runs every stage on 3 matches x 300 rows (stratified), 2 repeats,
curve sizes (50, 150) and 1..2 matches, TabPFN cap 200, into ``results/smoke/``
and ``results/cache_smoke/``.

Never run this with ``python -O``: the harness's leakage guards are asserts.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import logging
import math
import os
import platform
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tracking_events import evaluate
from tracking_events import models as mdl
from tracking_events.features import FEATURE_NAMES
from tracking_events.schema import CLASS_NAMES, EVENT_CLASSES, KEY_COLUMNS

LOG = logging.getLogger("tracking_events.run_experiments")

LABEL_COL = "label"
VARIANTS: tuple[str, ...] = ("synced", "rawclock")
# variant -> (candidate table, labelled events), file names inside --data-dir
DATASET_FILES: dict[str, tuple[str, str]] = {
    "synced": ("dataset.parquet", "events_labelled.parquet"),
    "rawclock": ("dataset_rawclock.parquet", "events_labelled_rawclock.parquet"),
}
TOLERANCES: dict[str, float] = {"synced": 0.5, "rawclock": 1.0}
CORE_MODELS: tuple[str, ...] = ("rules", "xgboost", "tabpfn")
COST_RANK: dict[str, int] = {"rules": 0, "xgboost": 1, "tabpfn": 2, "tabpfn_full": 3}
STAGES: tuple[str, ...] = (
    "lomo", "curve_rows", "curve_matches", "rawclock", "tabpfn_full", "report"
)
# Models the full plan scores in each LOMO variant (used to list what is missing).
PLANNED_LOMO: dict[str, tuple[str, ...]] = {
    "synced": (*CORE_MODELS, "tabpfn_full"),
    "rawclock": CORE_MODELS,
}
# Paired LOMO differences in lomo_metrics.json ('<a>_minus_<b>'), reported when both have folds.
PAIRED_LOMO: tuple[tuple[str, str], ...] = (
    ("tabpfn", "xgboost"),
    ("tabpfn_full", "tabpfn"),
    ("tabpfn_full", "xgboost"),
)
ROW_SIZES: tuple[int | None, ...] = (100, 300, 1000, 3000, None)
MATCH_SIZES: tuple[int, ...] = (1, 2, 3, 4, 5, 6)
N_BOOT = 1000
ALPHA = 0.05
BOOT_SEED = 0
N_EXAMPLES = 10
TOP_FEATURES = 8

SMOKE_MATCHES = 3
SMOKE_ROWS_PER_MATCH = 300
SMOKE_REPEATS = 2
SMOKE_ROW_SIZES: tuple[int | None, ...] = (50, 150)
SMOKE_TABPFN_CAP = 200

_FLOAT_DIGITS = 4


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Config:
    """Everything a run depends on. ``smoke_config`` derives the smoke version."""

    data_dir: Path = Path("data")
    results_dir: Path = Path("results")
    cache_dir: Path = Path("results/cache")
    log_path: Path = Path("logs/experiments.log")
    models: tuple[str, ...] = CORE_MODELS
    variant: str = "synced"
    repeats: int = 10
    seed: int = 0
    row_sizes: tuple[int | None, ...] = ROW_SIZES
    match_sizes: tuple[int, ...] = MATCH_SIZES
    tabpfn_cap: int = mdl.TABPFN_MAX_CONTEXT
    n_boot: int = N_BOOT
    smoke: bool = False
    smoke_matches: int = SMOKE_MATCHES
    smoke_rows_per_match: int = SMOKE_ROWS_PER_MATCH


def smoke_config(cfg: Config) -> Config:
    """The tiny plumbing-test configuration (``--smoke``)."""
    return replace(
        cfg,
        smoke=True,
        repeats=min(cfg.repeats, SMOKE_REPEATS),
        row_sizes=SMOKE_ROW_SIZES,
        match_sizes=tuple(range(1, SMOKE_MATCHES)),
        tabpfn_cap=SMOKE_TABPFN_CAP,
    )


def cache_name(cfg: Config, name: str) -> str:
    return mdl.make_model(name, cfg.seed, tabpfn_max_context=cfg.tabpfn_cap).cache_name


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------


@dataclass
class VariantData:
    variant: str
    table: pd.DataFrame  # KEY_COLUMNS + label + FEATURE_NAMES, RangeIndex
    events: pd.DataFrame  # match_id, period_id, t, label_name (events of the table's matches)
    files: tuple[str, str]
    tolerance_s: float


def model_columns() -> list[str]:
    return [*KEY_COLUMNS, LABEL_COL, *FEATURE_NAMES]


def _smoke_rows(table: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Keys of the smoke subset: first ``smoke_matches`` matches, stratified rows each."""
    ids = sorted(table["match_id"].astype(str).unique())[: cfg.smoke_matches]
    parts = []
    for m in ids:
        sub = table.loc[table["match_id"].astype(str) == m]
        pos = mdl.stratified_subsample(
            sub[LABEL_COL].to_numpy(), cfg.smoke_rows_per_match, cfg.seed
        )
        parts.append(sub.iloc[pos][list(KEY_COLUMNS)])
    return pd.concat(parts, ignore_index=True)


def load_variant(cfg: Config, variant: str) -> VariantData | None:
    """Candidate table and labelled events of one label variant; None if a file is missing.

    In smoke mode the rows are the smoke subset chosen on the ``synced`` table
    (same keys for both variants).
    """
    table_file, events_file = (cfg.data_dir / f for f in DATASET_FILES[variant])
    if not table_file.exists() or not events_file.exists():
        return None
    raw = pd.read_parquet(table_file)
    missing = [c for c in model_columns() if c not in raw.columns]
    if missing:
        raise ValueError(f"{table_file} lacks columns {missing}")
    table = raw[model_columns()].reset_index(drop=True)
    table[LABEL_COL] = table[LABEL_COL].astype(np.int64)
    if cfg.smoke:
        if variant == "synced":
            base = table
        else:
            synced = load_variant(cfg, "synced")
            if synced is None:
                raise FileNotFoundError("smoke mode needs the synced dataset")
            base = synced.table
        keys = _smoke_rows(base, cfg)
        table = table.merge(keys, on=list(KEY_COLUMNS), how="inner").reset_index(drop=True)
    ev = pd.read_parquet(events_file)
    ev = ev.loc[ev["label_name"].isin(EVENT_CLASSES)]
    ev = ev.loc[ev["match_id"].isin(set(table["match_id"]))]
    events = ev[["match_id", "period_id", "t", "label_name"]].reset_index(drop=True)
    return VariantData(
        variant, table, events, (str(table_file), str(events_file)), TOLERANCES[variant]
    )


# ---------------------------------------------------------------------------
# guarded fit-predict with logging
# ---------------------------------------------------------------------------


def _frame_digest(X: pd.DataFrame) -> str:
    hashed = pd.util.hash_pandas_object(X.reset_index(drop=True), index=False).to_numpy()
    return hashlib.sha1(hashed.tobytes()).hexdigest()


class GuardedFitPredict:
    """``evaluate.FitPredict`` around ``models.make_model`` with checks, logs and fold info.

    * asserts that the model input is exactly ``FEATURE_NAMES`` (no key, label or
      ``cand_*`` column);
    * logs every fit, and after each TabPFN fit an ETA for the stage's remaining
      TabPFN fits (mean fit time so far x fits left);
    * for LOMO, identifies the held-out match from the test rows and writes the
      model's ``info`` next to the harness's cached fold.
    """

    def __init__(
        self,
        cfg: Config,
        name: str,
        stage: str,
        pending: int,
        fold_lookup: dict[str, str] | None = None,
        info_dir: Path | None = None,
        fingerprint: str = "",
    ) -> None:
        self.cfg = cfg
        self.name = name
        self.stage = stage
        self.pending = int(pending)
        self.fold_lookup = fold_lookup
        self.info_dir = info_dir
        self.fingerprint = fingerprint
        self.n_fits = 0
        self.seconds: list[float] = []

    def __call__(
        self, X_train: pd.DataFrame, y_train: np.ndarray, X_test: pd.DataFrame
    ) -> np.ndarray:
        for X in (X_train, X_test):
            cols = list(X.columns)
            assert cols == list(FEATURE_NAMES), f"model input is not FEATURE_NAMES: {cols}"
            bad = [c for c in cols if c.startswith("cand_") or c in (*KEY_COLUMNS, LABEL_COL)]
            assert not bad, f"forbidden columns reached the model: {bad}"
        model = mdl.make_model(self.name, self.cfg.seed, tabpfn_max_context=self.cfg.tabpfn_cap)
        start = time.perf_counter()
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)
        seconds = time.perf_counter() - start
        self.n_fits += 1
        self.seconds.append(seconds)
        fold = None
        if self.fold_lookup is not None:
            fold = self.fold_lookup.get(_frame_digest(X_test))
        msg = (
            f"[{self.stage}] {self.name} fit {self.n_fits}/{max(self.pending, self.n_fits)}"
            f"{f' fold {fold}' if fold else ''}: n_train={len(X_train)} n_test={len(X_test)}"
            f" {seconds:.1f}s"
        )
        if self.name.startswith("tabpfn"):
            left = max(self.pending - self.n_fits, 0)
            eta = float(np.mean(self.seconds)) * left
            msg += f"; ETA for {left} remaining {self.name} fits in this stage: {eta / 60:.1f} min"
        LOG.info(msg)
        if fold is not None and self.info_dir is not None:
            info = {
                "model": self.name,
                "cache_name": model.cache_name,
                "fold": fold,
                "fingerprint": self.fingerprint,
                "n_train": len(X_train),
                "n_test": len(X_test),
                "fit_seconds": seconds,
                "info": model.info,
            }
            path = self.info_dir / f"{model.cache_name}__{fold}.info.json"
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(json.dumps(_jsonable(info), indent=1))
            tmp.replace(path)
        return proba


# ---------------------------------------------------------------------------
# LOMO
# ---------------------------------------------------------------------------


def _lomo_cache_dir(cfg: Config, variant: str) -> Path:
    return cfg.cache_dir / f"lomo_{variant}"


def _lomo_fingerprint(table: pd.DataFrame) -> str:
    """The harness's fingerprint of a LOMO table (``evaluate.lomo_predict``)."""
    cols = [*KEY_COLUMNS, LABEL_COL, *FEATURE_NAMES]
    return evaluate._fingerprint(table.reset_index(drop=True), cols)


def _valid_cached_folds(
    cfg: Config, data: VariantData, name: str
) -> dict[str, pd.DataFrame]:
    """Cached LOMO folds of ``name`` that the harness would re-use (no fitting)."""
    tab = data.table
    cname = cache_name(cfg, name)
    fp = _lomo_fingerprint(tab)
    out: dict[str, pd.DataFrame] = {}
    for test_id in dict.fromkeys(tab["match_id"]):
        path = _lomo_cache_dir(cfg, data.variant) / f"{cname}__{test_id}.parquet"
        if not path.exists():
            continue
        try:
            cached = pd.read_parquet(path)
        except (OSError, ValueError):
            continue
        test = tab.loc[tab["match_id"] == test_id]
        if evaluate._cached_fold_ok(cached, test, LABEL_COL, fp):
            out[str(test_id)] = cached
    return out


def load_lomo_predictions(
    model: str,
    variant: str = "synced",
    *,
    cfg: Config | None = None,
    data: VariantData | None = None,
) -> pd.DataFrame:
    """Validated cached LOMO predictions of ``model`` (only folds valid for the current data).

    Rows come in the order of the dataset table; columns are those written by
    ``evaluate.lomo_predict`` (without ``_fingerprint``). Empty frame if no fold
    is cached. ``cfg`` defaults to the full-run configuration (``Config()``).
    """
    cfg = cfg or Config()
    data = data or load_variant(cfg, variant)
    if data is None:
        return pd.DataFrame()
    folds = _valid_cached_folds(cfg, data, model)
    if not folds:
        return pd.DataFrame()
    tab = data.table
    parts = []
    for test_id, cached in folds.items():
        part = cached.drop(columns="_fingerprint").copy()
        part.index = np.flatnonzero((tab["match_id"] == test_id).to_numpy())
        parts.append(part)
    out = pd.concat(parts).sort_index()
    out["pred"] = out["pred"].astype(np.int64)
    out[LABEL_COL] = out[LABEL_COL].astype(np.int64)
    return out.reset_index(drop=True)


def run_lomo(cfg: Config, data: VariantData, names: Sequence[str], stage: str) -> None:
    tab = data.table
    cache = _lomo_cache_dir(cfg, data.variant)
    cache.mkdir(parents=True, exist_ok=True)
    lookup = {
        _frame_digest(tab.loc[tab["match_id"] == m, list(FEATURE_NAMES)]): str(m)
        for m in tab["match_id"].unique()
    }
    fp = _lomo_fingerprint(tab)
    n_folds = tab["match_id"].nunique()
    for name in sorted(names, key=lambda n: COST_RANK.get(n, 99)):
        done = _valid_cached_folds(cfg, data, name)
        pending = n_folds - len(done)
        LOG.info(
            f"[{stage}] LOMO {data.variant}/{name} ({cache_name(cfg, name)}): "
            f"{len(done)} of {n_folds} folds cached, {pending} to fit"
        )
        guard = GuardedFitPredict(cfg, name, stage, pending, lookup, cache, fp)
        evaluate.lomo_predict(
            tab, FEATURE_NAMES, guard, label_col=LABEL_COL, cache_dir=cache,
            model_name=cache_name(cfg, name),
        )


# ---------------------------------------------------------------------------
# learning curves
# ---------------------------------------------------------------------------


def _curve_path(cfg: Config, curve: str, variant: str) -> Path:
    return cfg.cache_dir / f"curve_{curve}_{variant}.jsonl"


def _curve_fingerprint(table: pd.DataFrame, path: Path) -> str:
    """The harness's learning-curve fingerprint of ``table``."""
    return evaluate._curve_fingerprint(evaluate._canonical(table), FEATURE_NAMES, LABEL_COL, path)


def _curve_sizes(cfg: Config, curve: str) -> list[int | None]:
    return list(cfg.row_sizes) if curve == "rows" else [int(k) for k in cfg.match_sizes]


def _cached_curve_rows(
    cfg: Config, data: VariantData, curve: str, name: str
) -> list[dict[str, Any]]:
    """Cached learning-curve rows of model ``name`` for the current table and seed."""
    path = _curve_path(cfg, curve, data.variant)
    if not path.exists():
        return []
    fp = _curve_fingerprint(data.table, path)
    cname = cache_name(cfg, name)
    rows = [
        r for r in _read_curve_cache(path).values()
        if r["model"] == cname and r["curve"] == curve and int(r["seed"]) == cfg.seed
        and r.get("fingerprint") == fp
    ]
    return sorted(rows, key=lambda r: (int(r["repeat"]), _size_sort(r, curve)))


def _read_curve_cache(path: Path) -> dict[tuple[Any, ...], dict[str, Any]]:
    """Rows of a learning-curve cache file, keyed like the harness keys them.

    Read-only (unlike ``evaluate._CurveCache``, which rewrites a file with a
    broken last line), so a report can run while another process appends.
    """
    rows: dict[tuple[Any, ...], dict[str, Any]] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            rows[evaluate._CurveCache.key_of(row)] = row
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            continue  # a half-written last line
    return rows


def _size_of(row: dict[str, Any], curve: str) -> int | None:
    value = row["n_train_matches"] if curve == "matches" else row["n_train_rows_requested"]
    return evaluate._size_key(value)


def _size_sort(row: dict[str, Any], curve: str) -> float:
    s = _size_of(row, curve)
    return math.inf if s is None else float(s)


def run_curve(cfg: Config, data: VariantData, curve: str, names: Sequence[str], stage: str) -> None:
    path = _curve_path(cfg, curve, data.variant)
    sizes = _curve_sizes(cfg, curve)
    ordered = sorted(names, key=lambda n: COST_RANK.get(n, 99))
    guards: dict[str, GuardedFitPredict] = {}
    for name in ordered:
        cached = _cached_curve_rows(cfg, data, curve, name)
        have = {(int(r["repeat"]), _size_of(r, curve)) for r in cached}
        pending = sum(
            (r, s) not in have for r in range(cfg.repeats) for s in sizes
        )
        LOG.info(
            f"[{stage}] curve {curve}/{data.variant}/{name}: "
            f"{cfg.repeats * len(sizes) - pending} points cached, {pending} to fit"
        )
        guards[name] = GuardedFitPredict(cfg, name, stage, pending)
    runner = (
        evaluate.learning_curve_by_rows if curve == "rows" else evaluate.learning_curve_by_matches
    )
    size_kw = "n_train_rows" if curve == "rows" else "n_train_matches"
    for repeat in range(cfg.repeats):
        for name in ordered:
            runner(
                data.table, FEATURE_NAMES, guards[name], **{size_kw: sizes},
                n_repeats=repeat + 1, seed=cfg.seed, label_col=LABEL_COL, cache_path=path,
                model_name=cache_name(cfg, name),
            )
        LOG.info(f"[{stage}] curve {curve}: repeat {repeat} complete for {', '.join(ordered)}")


# ---------------------------------------------------------------------------
# metrics helpers for the report
# ---------------------------------------------------------------------------


def _jsonable(obj: Any) -> Any:
    """Plain JSON types, floats rounded to 4 decimals, NaN / inf -> None."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_jsonable(v) for v in obj.tolist()]
    if obj is None or obj is pd.NA:
        return None
    if isinstance(obj, bool | np.bool_):
        return bool(obj)
    if isinstance(obj, int | np.integer):
        return int(obj)
    if isinstance(obj, float | np.floating):
        v = float(obj)
        return round(v, _FLOAT_DIGITS) if math.isfinite(v) else None
    if isinstance(obj, Path):
        return str(obj)
    return obj if isinstance(obj, str) else str(obj)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(_jsonable(payload), indent=1, allow_nan=False) + "\n")
    tmp.replace(path)


K = len(CLASS_NAMES)
HALF = ["match_id", "period_id"]


def _confusion_units(preds: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """One row per match half with the half's confusion counts (columns prefix + 'c<i*K+j>')."""
    code = (
        preds[LABEL_COL].to_numpy().astype(np.int64) * K
        + preds["pred"].to_numpy().astype(np.int64)
    )
    df = preds[HALF].assign(_code=code)
    counts = df.groupby([*HALF, "_code"]).size().unstack("_code", fill_value=0)
    counts = counts.reindex(columns=range(K * K), fill_value=0)
    counts.columns = [f"{prefix}c{c}" for c in range(K * K)]
    return counts.reset_index()


def _outcome_units(outcomes: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """One row per match half with tp / fp / fn counts per event class."""
    cols = [f"{prefix}{c}|{o}" for c in EVENT_CLASSES for o in ("tp", "fp", "fn")]
    if len(outcomes) == 0:
        return pd.DataFrame(columns=[*HALF, *cols])
    counts = outcomes.groupby([*HALF, "class_name", "outcome"]).size().unstack(
        ["class_name", "outcome"], fill_value=0
    )
    counts.columns = [f"{prefix}{c}|{o}" for c, o in counts.columns]
    return counts.reindex(columns=cols, fill_value=0).reset_index()


class _Counts:
    """Per-half count table in the compact form the bootstrap resamples.

    ``frame`` has one row per match half and a single column ``_g`` (the half's
    row in ``mat``), so ``evaluate.bootstrap_ci(frame, fn, group_cols=("_g",))``
    resamples whole match halves exactly as grouping by (match_id, period_id)
    would, while the metric functions only sum rows of an integer matrix.
    """

    def __init__(self, units: pd.DataFrame) -> None:
        self.cols = [c for c in units.columns if c not in HALF]
        self.mat = units[self.cols].to_numpy(dtype=np.int64)
        self.idx = {c: i for i, c in enumerate(self.cols)}
        self.frame = pd.DataFrame({"_g": np.arange(len(units), dtype=np.int64)})
        self._last: tuple[pd.DataFrame, np.ndarray] | None = None

    def __len__(self) -> int:
        return len(self.frame)

    def total(self, frame: pd.DataFrame) -> np.ndarray:
        """Column sums over the halves in ``frame`` (memoised for the last frame seen)."""
        if self._last is not None and self._last[0] is frame:
            return self._last[1]
        tot = self.mat[frame["_g"].to_numpy()].sum(axis=0)
        self._last = (frame, tot)  # holding the frame keeps its identity unique
        return tot


Metric = Callable[[pd.DataFrame], float]


def _cand_metric(counts: _Counts, prefix: str, cls: str | None) -> Metric:
    pos = [counts.idx[f"{prefix}c{c}"] for c in range(K * K)]

    def fn(frame: pd.DataFrame) -> float:
        conf = counts.total(frame)[pos].reshape(K, K)
        f1s = []
        for i in range(K):
            tp = conf[i, i]
            f1s.append(evaluate._prf(tp, conf[:, i].sum() - tp, conf[i, :].sum() - tp)[2])
        return float(np.mean(f1s)) if cls is None else f1s[CLASS_NAMES.index(cls)]

    return fn


def _e2e_metric(counts: _Counts, prefix: str, cls: str | None) -> Metric:
    classes = list(EVENT_CLASSES) if cls is None else [cls]
    pos = [[counts.idx[f"{prefix}{c}|{o}"] for o in ("tp", "fp", "fn")] for c in classes]

    def fn(frame: pd.DataFrame) -> float:
        tot = counts.total(frame)
        return float(np.mean([evaluate._prf(*(tot[j] for j in p))[2] for p in pos]))

    return fn


def _diff(a: Metric, b: Metric) -> Metric:
    return lambda frame: a(frame) - b(frame)


def _multi_ci(counts: _Counts, fns: dict[str, Metric], cfg: Config) -> dict[str, dict[str, Any]]:
    """Bootstrap intervals of several metrics from one ``evaluate.bootstrap_ci`` pass.

    ``bootstrap_ci`` runs on the first metric; every metric is evaluated on the
    same resamples (the harness calls the function once for the point estimate,
    then once per replicate) and its percentile interval is taken from those
    values with the harness's quantile rule. The first metric's interval is
    checked against the one the harness returns.
    """
    names = list(fns)
    record: list[list[float]] = []

    def primary(frame: pd.DataFrame) -> float:
        values = [fns[n](frame) for n in names]
        record.append(values)
        return values[0]

    res = evaluate.bootstrap_ci(
        counts.frame, primary, group_cols=("_g",), n_boot=cfg.n_boot, alpha=ALPHA,
        seed=BOOT_SEED,
    )
    arr = np.asarray(record, dtype=float)
    point, reps = arr[0], arr[1:]
    out: dict[str, dict[str, Any]] = {}
    for j, name in enumerate(names):
        vals = reps[:, j][~np.isnan(reps[:, j])]
        lo, hi = (
            np.quantile(vals, [ALPHA / 2.0, 1.0 - ALPHA / 2.0]) if vals.size else (np.nan, np.nan)
        )
        out[name] = {"point": float(point[j]), "ci95": [float(lo), float(hi)],
                     "n_halves": res["n_groups"], "n_failed": int(reps.shape[0] - vals.size)}
    first = out[names[0]]["ci95"]
    assert np.allclose(first, [res["lo"], res["hi"]], equal_nan=True), "bootstrap mismatch"
    assert np.isclose(out[names[0]]["point"], res["point"])
    return out


def _merge_units(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    out = a.merge(b, on=HALF, how="outer")
    value_cols = [c for c in out.columns if c not in HALF]
    out[value_cols] = out[value_cols].fillna(0).astype(np.int64)
    return out


@dataclass
class ModelResult:
    name: str
    cache_name: str
    preds: pd.DataFrame
    outcomes: pd.DataFrame
    folds_done: list[str]
    folds_missing: list[str]
    infos: dict[str, Any]


def _model_result(cfg: Config, data: VariantData, name: str) -> ModelResult | None:
    folds = _valid_cached_folds(cfg, data, name)
    if not folds:
        return None
    preds = load_lomo_predictions(name, data.variant, cfg=cfg, data=data)
    all_ids = [str(m) for m in dict.fromkeys(data.table["match_id"])]
    done = [m for m in all_ids if m in folds]
    events = data.events.loc[data.events["match_id"].astype(str).isin(done)]
    outcomes = evaluate.match_events_to_predictions(
        events, preds[["match_id", "period_id", "t", "pred_name"]], data.tolerance_s
    )
    cname = cache_name(cfg, name)
    fp = _lomo_fingerprint(data.table)
    infos: dict[str, Any] = {}
    for m in done:
        path = _lomo_cache_dir(cfg, data.variant) / f"{cname}__{m}.info.json"
        if path.exists():
            try:
                rec = json.loads(path.read_text())
            except json.JSONDecodeError:
                continue
            if rec.get("fingerprint") == fp:
                infos[m] = rec.get("info")
    not_done = [m for m in all_ids if m not in done]
    return ModelResult(name, cname, preds, outcomes, done, not_done, infos)


def _model_block(cfg: Config, data: VariantData, res: ModelResult) -> dict[str, Any]:
    preds, outcomes = res.preds, res.outcomes
    cand = evaluate.classification_metrics(preds[LABEL_COL].to_numpy(), preds["pred"].to_numpy())
    e2e = evaluate.metrics_from_outcomes(outcomes)
    cu = _Counts(_confusion_units(preds, ""))
    eu = _Counts(_outcome_units(outcomes, ""))
    cand_ci = _multi_ci(
        cu, {"macro": _cand_metric(cu, "", None),
             **{c: _cand_metric(cu, "", c) for c in CLASS_NAMES}}, cfg,
    )
    assert abs(cand_ci["macro"]["point"] - cand["macro_f1"]) < 1e-9
    cand_per_class = {}
    for c in CLASS_NAMES:
        block = dict(cand["per_class"][c])
        assert abs(cand_ci[c]["point"] - block["f1"]) < 1e-9
        block["f1_ci95"] = cand_ci[c]["ci95"]
        cand_per_class[c] = block
    e2e_block: dict[str, Any] = {
        "tolerance_s": data.tolerance_s,
        "macro_f1": e2e["macro_f1"],
        "macro_f1_ci95": None,
        "n_events": e2e["n"],
        "per_class": {},
    }
    e2e_ci: dict[str, dict[str, Any]] = {}
    if len(eu):
        e2e_ci = _multi_ci(
            eu, {"macro": _e2e_metric(eu, "", None),
                 **{c: _e2e_metric(eu, "", c) for c in EVENT_CLASSES}}, cfg,
        )
        assert abs(e2e_ci["macro"]["point"] - e2e["macro_f1"]) < 1e-9
        e2e_block["macro_f1_ci95"] = e2e_ci["macro"]["ci95"]
    for c in EVENT_CLASSES:
        block = dict(e2e["per_class"][c])
        block["f1_ci95"] = e2e_ci[c]["ci95"] if e2e_ci else None
        e2e_block["per_class"][c] = block
    per_fold: dict[str, Any] = {}
    for m in res.folds_done:
        fp_rows = preds.loc[preds["match_id"].astype(str) == m]
        fo = outcomes.loc[outcomes["match_id"].astype(str) == m]
        per_fold[m] = {
            "candidate_macro_f1": evaluate.classification_metrics(
                fp_rows[LABEL_COL].to_numpy(), fp_rows["pred"].to_numpy()
            )["macro_f1"],
            "end_to_end_macro_f1": evaluate.metrics_from_outcomes(fo)["macro_f1"],
            "n_rows": len(fp_rows),
            "n_events": int((fo["outcome"] != "fp").sum()),
            "fit_seconds": float(fp_rows["fit_seconds"].iloc[0]),
        }
    return {
        "cache_name": res.cache_name,
        "complete": not res.folds_missing,
        "n_folds_done": len(res.folds_done),
        "folds_done": res.folds_done,
        "folds_missing": res.folds_missing,
        "candidate": {
            "macro_f1": cand["macro_f1"],
            "macro_f1_ci95": cand_ci["macro"]["ci95"],
            "accuracy": cand["accuracy"],
            "n": cand["n"],
            "per_class": cand_per_class,
            "confusion": cand["confusion"],
            "confusion_note": "confusion[i][j] = rows of true class i predicted as class j",
        },
        "end_to_end": e2e_block,
        "per_fold": per_fold,
        "fit_seconds_total": float(sum(f["fit_seconds"] for f in per_fold.values())),
    }


def _paired_block(cfg: Config, a: ModelResult, b: ModelResult) -> dict[str, Any]:
    """a minus b on the folds both have, same bootstrap draws of match halves for both."""
    common = [m for m in a.folds_done if m in b.folds_done]
    pa = a.preds.loc[a.preds["match_id"].astype(str).isin(common)]
    pb = b.preds.loc[b.preds["match_id"].astype(str).isin(common)]
    oa = a.outcomes.loc[a.outcomes["match_id"].astype(str).isin(common)]
    ob = b.outcomes.loc[b.outcomes["match_id"].astype(str).isin(common)]
    cu = _Counts(_merge_units(_confusion_units(pa, "a|"), _confusion_units(pb, "b|")))
    eu = _Counts(_merge_units(_outcome_units(oa, "a|"), _outcome_units(ob, "b|")))
    out: dict[str, Any] = {"comparison": f"{a.name} minus {b.name}", "folds": common}
    for level, metric, units in (
        ("candidate", _cand_metric, cu), ("end_to_end", _e2e_metric, eu)
    ):
        labels = {f"{level}_macro_f1": None, f"{level}_pass_f1": "pass"}
        if len(units) == 0:
            out.update(dict.fromkeys(labels))
            continue
        fa = {lab: metric(units, "a|", cls) for lab, cls in labels.items()}
        fb = {lab: metric(units, "b|", cls) for lab, cls in labels.items()}
        cis = _multi_ci(units, {lab: _diff(fa[lab], fb[lab]) for lab in labels}, cfg)
        for lab in labels:
            out[lab] = {
                a.name: fa[lab](units.frame),
                b.name: fb[lab](units.frame),
                "difference": cis[lab]["point"],
                "ci95": cis[lab]["ci95"],
                "n_halves": cis[lab]["n_halves"],
            }
    return out


def _dataset_block(data: VariantData) -> dict[str, Any]:
    tab = data.table
    counts = np.bincount(tab[LABEL_COL].to_numpy(), minlength=K)
    ev_counts = data.events["label_name"].value_counts()
    return {
        "files": list(data.files),
        "n_rows": len(tab),
        "n_matches": int(tab["match_id"].nunique()),
        "matches": [str(m) for m in dict.fromkeys(tab["match_id"])],
        "rows_per_match": {str(k): int(v) for k, v in tab.groupby("match_id").size().items()},
        "class_counts": {c: int(counts[i]) for i, c in enumerate(CLASS_NAMES)},
        "n_events": len(data.events),
        "events_per_class": {c: int(ev_counts.get(c, 0)) for c in EVENT_CLASSES},
        "tolerance_s": data.tolerance_s,
    }


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------


def _lomo_report(
    cfg: Config, datas: dict[str, VariantData | None], missing: list[str]
) -> tuple[dict[str, Any], dict[str, dict[str, ModelResult]]]:
    pairs = ", ".join(f"{a}_minus_{b}" for a, b in PAIRED_LOMO)
    out: dict[str, Any] = {
        "description": (
            "Leave-one-match-out results. 'candidate': per-class precision / recall / F1 / "
            "support over all candidate rows pooled over the folds, macro F1 over the 4 classes "
            f"{list(CLASS_NAMES)}. 'end_to_end': labelled events matched one-to-one to "
            "predicted candidates of the same class within tolerance_s (events without any "
            f"candidate are misses), macro F1 over {list(EVENT_CLASSES)}. ci95: percentile "
            "bootstrap resampling match halves (match_id, period_id). 'paired' holds the pairs "
            f"{pairs} (a pair is absent while either model has no cached fold): model a minus "
            "model b on the folds both have ('folds'), for candidate and end-to-end macro F1 "
            "and pass F1, with both models' values, 'difference' and its ci95, both models "
            "scored on the same resampled match halves."
        ),
        "class_names": list(CLASS_NAMES),
        "event_classes": list(EVENT_CLASSES),
        "bootstrap": {"unit": "match half (match_id, period_id)", "n_boot": cfg.n_boot,
                      "seed": BOOT_SEED, "interval": "percentile 2.5-97.5"},
        "smoke": cfg.smoke,
        "variants": {},
    }
    results: dict[str, dict[str, ModelResult]] = {}
    for variant in VARIANTS:
        data = datas.get(variant)
        if data is None:
            missing.append(f"lomo/{variant}: dataset files missing")
            continue
        vblock: dict[str, Any] = {"dataset": _dataset_block(data), "models": {}, "paired": {}}
        results[variant] = {}
        for name in PLANNED_LOMO[variant]:
            res = _model_result(cfg, data, name)
            if res is None:
                missing.append(f"lomo/{variant}/{name}: no fold cached")
                continue
            if res.folds_missing:
                missing.append(f"lomo/{variant}/{name}: folds missing {res.folds_missing}")
            results[variant][name] = res
            vblock["models"][name] = _model_block(cfg, data, res)
        for a, b in PAIRED_LOMO:
            if a in results[variant] and b in results[variant]:
                vblock["paired"][f"{a}_minus_{b}"] = _paired_block(
                    cfg, results[variant][a], results[variant][b]
                )
        out["variants"][variant] = vblock
    return out, results


def _curve_report(
    cfg: Config, datas: dict[str, VariantData | None], missing: list[str]
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "description": (
            "Learning curves (evaluate.learning_curve_by_rows / _by_matches): macro F1 "
            "(4 classes, candidate level) on one held-out match per repeat, against the "
            "number of training rows (size null = all rows of the 6 training matches) or "
            "training matches. 'rows' holds every (model, curve, repeat, size) point with "
            "repeat < repeats_planned and size in 'sizes'; 'summary' the mean / std (ddof 1) / "
            "n over the repeats each model has finished (models can differ in n during a "
            "partial run); 'summary_common_repeats' the same statistics restricted, per curve "
            "and size, to the repeats that every model present in that curve has finished for "
            "that size ('repeats' lists them; a point without such a repeat is left out), so "
            "models are compared on the same draws; 'paired_tabpfn_minus_xgboost' "
            "the per-repeat difference on identical splits. 'repeats_cached_beyond_planned': "
            "number of cached points (all variants) left out because their repeat is >= "
            "repeats_planned or their size is not in 'sizes'."
        ),
        "seed": cfg.seed,
        "repeats_planned": cfg.repeats,
        "repeats_cached_beyond_planned": 0,
        "sizes": {"rows": list(cfg.row_sizes), "matches": list(cfg.match_sizes)},
        "tabpfn_context_cap": cfg.tabpfn_cap,
        "smoke": cfg.smoke,
        "variants": {},
    }
    beyond = 0
    for variant in VARIANTS:
        data = datas.get(variant)
        if data is None:
            continue
        rows: list[dict[str, Any]] = []
        model_names: dict[str, str] = {}
        for curve in ("rows", "matches"):
            planned = cfg.repeats * len(_curve_sizes(cfg, curve))
            for name in CORE_MODELS:
                cached = _cached_curve_rows(cfg, data, curve, name)
                got = _planned_curve_rows(cfg, cached, curve)
                beyond += len(cached) - len(got)
                if variant == "synced" and len(got) < planned:
                    missing.append(
                        f"curve_{curve}/{variant}/{name}: "
                        f"{planned - len(got)} of {planned} points missing"
                    )
                for r in got:
                    rec = {k: r.get(k) for k in evaluate.LEARNING_CURVE_COLUMNS}
                    rec["model_cache_name"] = rec["model"]
                    rec["model"] = name
                    rec["size"] = _size_of(r, curve)
                    rows.append(rec)
                if got:
                    model_names[name] = cache_name(cfg, name)
        if not rows:
            continue
        df = pd.DataFrame(rows)
        summary = evaluate.summarise_learning_curve(df[list(evaluate.LEARNING_CURVE_COLUMNS)])
        paired = []
        if {"tabpfn", "xgboost"} <= set(df["model"]):
            key = ["curve", "repeat", "size"]
            sz = df.assign(size=df["size"].astype("Int64"))
            t = sz.loc[sz["model"] == "tabpfn", [*key, "macro_f1"]]
            x = sz.loc[sz["model"] == "xgboost", [*key, "macro_f1"]]
            both = t.merge(x, on=key, suffixes=("_tabpfn", "_xgboost"))
            both["diff"] = both["macro_f1_tabpfn"] - both["macro_f1_xgboost"]
            for (curve, size), g in both.groupby(["curve", "size"], dropna=False, sort=True):
                paired.append({
                    "curve": curve,
                    "size": None if pd.isna(size) else int(size),
                    "n_repeats": len(g),
                    "diff_mean": float(g["diff"].mean()),
                    "diff_std": float(g["diff"].std(ddof=1)) if len(g) > 1 else None,
                    "n_tabpfn_wins": int((g["diff"] > 0).sum()),
                    "n_ties": int((g["diff"] == 0).sum()),
                })
        out["variants"][variant] = {
            "models": model_names,
            "rows": rows,
            "summary": [
                {**rec, "size": None if pd.isna(rec["size"]) else int(rec["size"])}
                for rec in summary.astype(object).to_dict("records")
            ],
            "summary_common_repeats": _common_repeat_summary(df),
            "paired_tabpfn_minus_xgboost": paired,
        }
    out["repeats_cached_beyond_planned"] = beyond
    return out


def _planned_curve_rows(
    cfg: Config, rows: list[dict[str, Any]], curve: str
) -> list[dict[str, Any]]:
    """The cached rows a report covers: repeat < ``cfg.repeats`` and a configured size."""
    sizes = {evaluate._size_key(s) for s in _curve_sizes(cfg, curve)}
    return [r for r in rows if int(r["repeat"]) < cfg.repeats and _size_of(r, curve) in sizes]


def _common_repeat_summary(df: pd.DataFrame) -> list[dict[str, Any]]:
    """``summary`` restricted, per curve and size, to the repeats every model of the curve has.

    ``df`` holds the report's curve rows (``model`` = model name, ``size`` as in
    ``_size_of``). A model counts as present in a curve if it has any row in it;
    a (curve, size) point keeps the repeats that all those models finished for
    that size and is left out when there is none. Each record adds ``repeats``.
    """
    work = df.assign(_size=df["size"].astype("Int64"), _repeat=df["repeat"].astype(int))
    keep = np.zeros(len(work), dtype=bool)
    used: dict[tuple[str, int | None], list[int]] = {}
    for curve, cdf in work.groupby("curve", sort=False):
        models = sorted(set(cdf["model"]))
        for size, g in cdf.groupby("_size", dropna=False, sort=False):
            common = set.intersection(
                *(set(g.loc[g["model"] == m, "_repeat"]) for m in models)
            )
            used[(str(curve), None if pd.isna(size) else int(size))] = sorted(common)
            keep[work.index.get_indexer(g.index[g["_repeat"].isin(common)])] = True
    summary = evaluate.summarise_learning_curve(
        work.loc[keep, list(evaluate.LEARNING_CURVE_COLUMNS)]
    )
    out = []
    for rec in summary.astype(object).to_dict("records"):
        size = None if pd.isna(rec["size"]) else int(rec["size"])
        out.append({**rec, "size": size, "repeats": used[(str(rec["curve"]), size)]})
    return out


def _error_report(
    cfg: Config, datas: dict[str, VariantData | None], results: dict[str, dict[str, ModelResult]],
    missing: list[str],
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "description": (
            "Where XGBoost and TabPFN disagree, on the synced LOMO predictions (rows of the "
            "folds both models have). Groups: both_right, only_xgboost_right, "
            "only_tabpfn_right, both_wrong. feature_shift: (group mean - overall mean) / "
            "overall std per feature, top features by absolute value."
        ),
        "variant": "synced",
    }
    data = datas.get("synced")
    res = results.get("synced", {})
    if data is None or "xgboost" not in res or "tabpfn" not in res:
        missing.append("error_analysis: needs synced LOMO predictions of xgboost and tabpfn")
        out["available"] = False
        return out
    common = [m for m in res["xgboost"].folds_done if m in res["tabpfn"].folds_done]
    keys = list(KEY_COLUMNS)
    px = res["xgboost"].preds
    pt = res["tabpfn"].preds
    proba_cols = [f"proba_{c}" for c in CLASS_NAMES]
    merged = px[[*keys, LABEL_COL, "pred", *proba_cols]].merge(
        pt[[*keys, "pred", *proba_cols]], on=keys, suffixes=("_xgb", "_tabpfn")
    )
    merged = merged.loc[merged["match_id"].astype(str).isin(common)].reset_index(drop=True)
    feats = merged[keys].merge(data.table[[*keys, *FEATURE_NAMES]], on=keys, how="left")
    y = merged[LABEL_COL].to_numpy()
    rx = merged["pred_xgb"].to_numpy() == y
    rt = merged["pred_tabpfn"].to_numpy() == y
    groups = {
        "both_right": rx & rt,
        "only_xgboost_right": rx & ~rt,
        "only_tabpfn_right": ~rx & rt,
        "both_wrong": ~rx & ~rt,
    }

    def table2x2(mask: np.ndarray) -> dict[str, int]:
        return {g: int((m & mask).sum()) for g, m in groups.items()}

    names = np.asarray(CLASS_NAMES, dtype=object)
    disagree = merged["pred_xgb"].to_numpy() != merged["pred_tabpfn"].to_numpy()
    trip = pd.DataFrame({
        "true": names[y[disagree]],
        "xgboost": names[merged["pred_xgb"].to_numpy()[disagree]],
        "tabpfn": names[merged["pred_tabpfn"].to_numpy()[disagree]],
    })
    triples = (
        trip.value_counts().reset_index(name="count").head(15).to_dict("records")
        if len(trip) else []
    )
    F = feats[list(FEATURE_NAMES)].astype(float)
    mu, sd = F.mean(), F.std(ddof=0)
    shifts: dict[str, Any] = {}
    for g in ("only_xgboost_right", "only_tabpfn_right"):
        mask = groups[g]
        if not mask.any():
            shifts[g] = []
            continue
        gm = F.loc[mask].mean()
        std_diff = (gm - mu) / sd.replace(0, np.nan)
        order = std_diff.abs().sort_values(ascending=False, na_position="last").index[:TOP_FEATURES]
        shifts[g] = [
            {"feature": f, "group_mean": gm[f], "overall_mean": mu[f], "overall_std": sd[f],
             "std_diff": std_diff[f]}
            for f in order
        ]
    rng = np.random.default_rng(cfg.seed)
    examples: dict[str, Any] = {}
    for g, mask in groups.items():
        pos = np.flatnonzero(mask)
        pick = (
            np.sort(rng.choice(pos, size=min(N_EXAMPLES, pos.size), replace=False))
            if pos.size else []
        )
        examples[g] = [
            {
                **{k: merged.at[i, k] for k in keys},
                "true": CLASS_NAMES[int(y[i])],
                "xgboost_pred": CLASS_NAMES[int(merged.at[i, "pred_xgb"])],
                "tabpfn_pred": CLASS_NAMES[int(merged.at[i, "pred_tabpfn"])],
                "xgboost_proba": [merged.at[i, f"{c}_xgb"] for c in proba_cols],
                "tabpfn_proba": [merged.at[i, f"{c}_tabpfn"] for c in proba_cols],
            }
            for i in pick
        ]
    out.update({
        "available": True,
        "folds": common,
        "n_rows": len(merged),
        "agreement_rate": float(1.0 - disagree.mean()) if len(merged) else None,
        "accuracy": {"xgboost": float(rx.mean()), "tabpfn": float(rt.mean())},
        "table_2x2": table2x2(np.ones(len(merged), dtype=bool)),
        "table_2x2_by_true_class": {c: table2x2(y == i) for i, c in enumerate(CLASS_NAMES)},
        "top_disagreement_triples": triples,
        "feature_shift": shifts,
        "examples": examples,
        "proba_columns": list(CLASS_NAMES),
    })
    return out


def _versions() -> dict[str, str]:
    out = {"python": platform.python_version()}
    for pkg in ("numpy", "pandas", "scikit-learn", "xgboost", "tabpfn", "torch", "scipy"):
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            out[pkg] = "not installed"
    return out


def _stage_times_path(cfg: Config) -> Path:
    return cfg.cache_dir / "stage_times.json"


def _read_stage_times(cfg: Config) -> dict[str, Any]:
    path = _stage_times_path(cfg)
    if not path.exists():
        return {}
    try:
        return dict(json.loads(path.read_text()))
    except json.JSONDecodeError:
        return {}


def _record_stage_time(cfg: Config, stage: str, seconds: float) -> None:
    times = _read_stage_times(cfg)
    rec = times.get(stage, {"runs": 0, "total_seconds": 0.0})
    rec["runs"] = int(rec.get("runs", 0)) + 1
    rec["total_seconds"] = float(rec.get("total_seconds", 0.0)) + seconds
    rec["last_run_seconds"] = seconds
    rec["last_finished"] = datetime.now(UTC).isoformat(timespec="seconds")
    times[stage] = rec
    path = _stage_times_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(times, indent=1))


def _run_config(cfg: Config, results: dict[str, dict[str, ModelResult]]) -> dict[str, Any]:
    chosen: dict[str, Any] = {}
    for variant, by_model in results.items():
        for name, res in by_model.items():
            if name in ("rules", "xgboost", "tabpfn", "tabpfn_full") and res.infos:
                chosen.setdefault(variant, {})[name] = res.infos
    tab_info = mdl.tabpfn_version_info()
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "smoke": cfg.smoke,
        "versions": _versions(),
        "platform": {"system": platform.system(), "machine": platform.machine()},
        "models": {name: cache_name(cfg, name) for name in mdl.MODEL_NAMES},
        "feature_names": list(FEATURE_NAMES),
        "tabpfn": {
            "package": tab_info["package"],
            "model_version": tab_info["model_version"],
            "weights": tab_info["weights"],
            "device": "cpu",
            "constructor": "TabPFNClassifier(device='cpu', random_state=seed, "
                           "ignore_pretraining_limits=True); everything else library defaults",
            "context_cap": cfg.tabpfn_cap,
            "context_cap_rule": "class-stratified subsample of the training rows "
                                "(models.stratified_subsample, seeded), >= 1 row per class",
            "tabpfn_full_context_cap": None,
        },
        "xgboost": {
            "grid": list(mdl.XGB_GRID),
            "fixed_params": mdl.XGB_FIXED_PARAMS,
            "selection": f"{mdl.XGB_CV_FOLDS}-fold stratified CV on the training rows "
                         "(not grouped by match), pooled out-of-fold macro F1; default "
                         f"grid[0] without CV when a class has < {mdl.XGB_CV_FOLDS} rows "
                         f"or the training set < {mdl.XGB_MIN_CV_ROWS} rows",
        },
        "rules": {
            "rules": list(mdl.RULES_TEXT),
            "grid": mdl.RULE_GRID,
            "defaults": mdl.RULE_DEFAULTS,
            "selection": "exhaustive grid search maximising training macro F1 (4 classes)",
        },
        "chosen_per_fold": chosen,
        "seeds": {"model_seed": cfg.seed, "curve_seed": cfg.seed, "bootstrap_seed": BOOT_SEED,
                  "error_examples_seed": cfg.seed},
        "learning_curve": {"repeats": cfg.repeats, "row_sizes": list(cfg.row_sizes),
                           "match_sizes": list(cfg.match_sizes)},
        "tolerances_s": TOLERANCES,
        "dataset_files": {v: list(f) for v, f in DATASET_FILES.items()},
        "bootstrap": {"n_boot": cfg.n_boot, "unit": "match half"},
        "stage_wall_seconds": _read_stage_times(cfg),
    }


def report(cfg: Config) -> dict[str, Any]:
    """Aggregate the caches into the result files. Never fits a model."""
    start = time.perf_counter()
    datas = {v: load_variant(cfg, v) for v in VARIANTS}
    missing: list[str] = []
    lomo, results = _lomo_report(cfg, datas, missing)
    curve = _curve_report(cfg, datas, missing)
    errors = _error_report(cfg, datas, results, missing)
    run_cfg = _run_config(cfg, results)
    for payload in (lomo, curve, errors, run_cfg):
        payload["missing"] = list(missing)
    out_dir = cfg.results_dir
    _write_json(out_dir / "lomo_metrics.json", lomo)
    _write_json(out_dir / "learning_curve.json", curve)
    _write_json(out_dir / "error_analysis.json", errors)
    _write_json(out_dir / "run_config.json", run_cfg)
    LOG.info(
        f"[report] wrote {out_dir}/{{lomo_metrics,learning_curve,error_analysis,run_config}}.json "
        f"in {time.perf_counter() - start:.1f}s; missing: {len(missing)} item(s)"
    )
    for item in missing:
        LOG.info(f"[report] missing: {item}")
    return {"missing": missing}


# ---------------------------------------------------------------------------
# stages and CLI
# ---------------------------------------------------------------------------


def _need(cfg: Config, variant: str, stage: str) -> VariantData | None:
    data = load_variant(cfg, variant)
    if data is None:
        files = [str(cfg.data_dir / f) for f in DATASET_FILES[variant]]
        LOG.warning(f"[{stage}] {variant} dataset files missing ({files}): skipping stage {stage}")
    return data


def run_stage(cfg: Config, stage: str) -> None:
    start = time.perf_counter()
    LOG.info(f"[{stage}] start (smoke={cfg.smoke})")
    core = [m for m in cfg.models if m in CORE_MODELS]
    ran = True
    if stage == "lomo":
        data = _need(cfg, cfg.variant, stage)
        ran = data is not None
        if data is not None:
            run_lomo(cfg, data, core, stage)
    elif stage in ("curve_rows", "curve_matches"):
        data = _need(cfg, cfg.variant, stage)
        ran = data is not None
        if data is not None:
            run_curve(cfg, data, stage.removeprefix("curve_"), core, stage)
    elif stage == "rawclock":
        data = _need(cfg, "rawclock", stage)
        ran = data is not None
        if data is not None:
            run_lomo(cfg, data, core, stage)
    elif stage == "tabpfn_full":
        data = _need(cfg, cfg.variant, stage)
        ran = data is not None
        if data is not None:
            run_lomo(cfg, data, ["tabpfn_full"], stage)
    elif stage == "report":
        report(cfg)
        return
    else:
        raise ValueError(f"unknown stage {stage!r}; expected one of {STAGES} or 'all'")
    seconds = time.perf_counter() - start
    if ran:
        _record_stage_time(cfg, stage, seconds)
    LOG.info(f"[{stage}] done in {seconds / 60:.1f} min")
    report(cfg)


def run(cfg: Config, stage: str = "all") -> None:
    stages = [s for s in STAGES if s != "report"] if stage == "all" else [stage]
    if stage == "all":
        LOG.info(f"run: stages {stages} (each ends with report)")
    for s in stages:
        run_stage(cfg, s)


def setup_logging(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    for h in list(LOG.handlers):
        LOG.removeHandler(h)
        h.close()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(path, mode="a")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stderr)
    sh.setFormatter(fmt)
    LOG.addHandler(fh)
    LOG.addHandler(sh)
    LOG.setLevel(logging.INFO)


def parse_args(argv: Sequence[str] | None = None) -> tuple[Config, str]:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--stage", default="all", choices=[*STAGES, "all"])
    p.add_argument("--models", default=",".join(CORE_MODELS),
                   help="comma-separated subset of rules,xgboost,tabpfn")
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--variant", default="synced", choices=list(VARIANTS),
                   help="label variant for the lomo / curve / tabpfn_full stages")
    p.add_argument("--smoke", action="store_true", help="tiny plumbing test of every stage")
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--results-dir", type=Path, default=None)
    p.add_argument("--cache-dir", type=Path, default=None)
    p.add_argument("--log", type=Path, default=None)
    a = p.parse_args(argv)
    names = tuple(m.strip() for m in a.models.split(",") if m.strip())
    bad = [m for m in names if m not in CORE_MODELS]
    if bad:
        p.error(f"unknown models {bad}; choose from {CORE_MODELS}")
    if a.repeats < 1:
        p.error("--repeats must be >= 1")
    cfg = Config(
        data_dir=a.data_dir,
        results_dir=a.results_dir or Path("results/smoke" if a.smoke else "results"),
        cache_dir=a.cache_dir or Path("results/cache_smoke" if a.smoke else "results/cache"),
        log_path=a.log or Path("logs/experiments_smoke.log" if a.smoke else "logs/experiments.log"),
        models=names,
        variant=a.variant,
        repeats=a.repeats,
    )
    if a.smoke:
        cfg = smoke_config(cfg)
    return cfg, a.stage


def main(argv: Sequence[str] | None = None) -> int:
    cfg, stage = parse_args(argv)
    setup_logging(cfg.log_path)
    LOG.info(
        f"run_experiments: stage={stage} models={list(cfg.models)} variant={cfg.variant} "
        f"repeats={cfg.repeats} smoke={cfg.smoke} results={cfg.results_dir} cache={cfg.cache_dir}"
    )
    start = time.perf_counter()
    run(cfg, stage)
    LOG.info(f"run_experiments: finished in {(time.perf_counter() - start) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
