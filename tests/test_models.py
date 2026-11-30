"""P5 model tests on synthetic data shaped like the feature table.

Real TabPFN fits use <= 150 rows and are few (about 20 s in total on 4 CPUs);
the rest of the TabPFN behaviour is tested with a fake ``TabPFNClassifier``.
"""
from __future__ import annotations

from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

from tracking_events import models
from tracking_events.evaluate import classification_metrics
from tracking_events.features import FEATURE_NAMES
from tracking_events.models import (
    RULE_FEATURES,
    TABPFN_MAX_CONTEXT,
    as_fit_predict,
    feature_matrix,
    make_model,
    stratified_subsample,
)
from tracking_events.schema import CLASS_NAMES, CLASS_TO_INT

K = len(CLASS_NAMES)


def make_features(labels: np.ndarray, seed: int = 0) -> pd.DataFrame:
    """Feature table whose values carry a clear signal about the label."""
    rng = np.random.default_rng(seed)
    n = labels.size
    X = pd.DataFrame(rng.normal(size=(n, len(FEATURE_NAMES))), columns=list(FEATURE_NAMES))
    # binary features stay binary, as in the real table
    for c in ("same_player_nearest_1s", "next_other_touch_opponent", "ball_alive"):
        X[c] = rng.integers(0, 2, size=n).astype(float)
    X["label_signal"] = 0.0  # placeholder so the next line reads clearly; dropped below
    X["ball_speed_after"] = 4.0 * labels + rng.normal(scale=0.3, size=n)
    X["goal_dist"] = 60.0 - 12.0 * labels + rng.normal(scale=1.0, size=n)
    return X.drop(columns="label_signal")


def labels_with(counts: dict[int, int], seed: int = 0) -> np.ndarray:
    y = np.concatenate([np.full(n, c, dtype=np.int64) for c, n in counts.items()])
    return np.random.default_rng(seed).permutation(y)


def check_proba(p: np.ndarray, n: int) -> None:
    assert p.shape == (n, K)
    assert np.all(p >= -1e-12)
    np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-6)


# ---------------------------------------------------------------------------
# fake TabPFN: records what it is given, returns columns for classes_ = sorted labels
# ---------------------------------------------------------------------------


class FakeTabPFN:
    calls: ClassVar[list[dict]] = []

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        FakeTabPFN.calls.append({"kwargs": kwargs})

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        FakeTabPFN.calls[-1].update({"X": np.asarray(X).copy(), "y": np.asarray(y).copy()})
        return self

    def predict_proba(self, X):
        X = np.asarray(X)
        m = self.classes_.size
        raw = np.abs(X[:, :m]) + np.arange(1, m + 1)  # distinct per column
        return raw / raw.sum(axis=1, keepdims=True)


@pytest.fixture
def fake_tabpfn(monkeypatch):
    import tabpfn

    FakeTabPFN.calls = []
    monkeypatch.setattr(tabpfn, "TabPFNClassifier", FakeTabPFN)
    return FakeTabPFN


# ---------------------------------------------------------------------------
# shape / class handling for every model
# ---------------------------------------------------------------------------

CASES = {
    "all_classes": {0: 40, 1: 30, 2: 10, 3: 20},
    "no_shot": {0: 50, 1: 30, 3: 20},
    "one_shot": {0: 50, 1: 30, 2: 1, 3: 19},
    "two_shots": {0: 50, 1: 30, 2: 2, 3: 18},
    "single_class": {1: 60},
    "binary_0_3": {0: 40, 3: 30},
}


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("name", ["rules", "xgboost"])
def test_cheap_models_shape_and_classes(name: str, case: str) -> None:
    y = labels_with(CASES[case])
    X = make_features(y)
    Xt = make_features(labels_with({0: 5, 1: 5, 2: 5, 3: 5}, seed=1), seed=1)
    p = make_model(name, 0).fit(X, y).predict_proba(Xt)
    check_proba(p, len(Xt))
    if name == "xgboost":
        absent = [c for c in range(K) if c not in CASES[case]]
        assert np.all(p[:, absent] == 0.0)
        if case == "single_class":
            assert np.all(p[:, 1] == 1.0)


@pytest.mark.parametrize("case", list(CASES))
def test_tabpfn_shape_and_classes_with_fake(case: str, fake_tabpfn) -> None:
    y = labels_with(CASES[case])
    X = make_features(y)
    X["ball_alive"] = 1.0  # a constant column
    Xt = make_features(labels_with({0: 5, 1: 5, 2: 5, 3: 5}, seed=1), seed=1)
    p = make_model("tabpfn", 0).fit(X, y).predict_proba(Xt)
    check_proba(p, len(Xt))
    present = sorted(CASES[case])
    absent = [c for c in range(K) if c not in present]
    assert np.all(p[:, absent] == 0.0)
    if case == "single_class":
        assert not fake_tabpfn.calls, "a single-class training set must not reach TabPFN"
        assert np.all(p[:, 1] == 1.0)
    else:
        # columns come back in CLASS_NAMES order: the fake's j-th column is classes_[j]
        raw = FakeTabPFN().fit(X.to_numpy(), y).predict_proba(feature_matrix(Xt).to_numpy())
        np.testing.assert_allclose(p[:, present], raw)


def test_tabpfn_constructor_and_input_columns(fake_tabpfn) -> None:
    y = labels_with({0: 30, 1: 20, 3: 10})
    X = make_features(y)
    extra = X.copy()
    extra.insert(0, "cand_accel", 1e9)
    extra["label"] = y
    extra["match_id"] = "J03WPY"
    make_model("tabpfn", 7).fit(extra, y)
    call = fake_tabpfn.calls[-1]
    assert call["kwargs"] == {"device": "cpu", "random_state": 7, "ignore_pretraining_limits": True}
    assert call["X"].shape == (len(y), len(FEATURE_NAMES))
    np.testing.assert_array_equal(call["X"], X[list(FEATURE_NAMES)].to_numpy())


def test_tabpfn_all_constant_features_falls_back_to_prior(fake_tabpfn) -> None:
    y = labels_with({0: 30, 1: 10})
    X = pd.DataFrame(1.0, index=range(y.size), columns=list(FEATURE_NAMES))
    p = make_model("tabpfn", 0).fit(X, y).predict_proba(X.iloc[:5])
    check_proba(p, 5)
    np.testing.assert_allclose(p[0], [0.75, 0.25, 0.0, 0.0])
    assert not fake_tabpfn.calls


def test_tabpfn_cap_subsamples_before_fit(fake_tabpfn) -> None:
    y = labels_with({0: 300, 1: 150, 2: 3, 3: 47})
    X = make_features(y)
    m = make_model("tabpfn", 0, tabpfn_max_context=100).fit(X, y)
    got = fake_tabpfn.calls[-1]["y"]
    assert got.size == 100
    assert set(np.unique(got)) == {0, 1, 2, 3}
    assert m.info["n_context_rows"] == 100 and m.info["n_train_rows"] == 500
    full = make_model("tabpfn_full", 0).fit(X, y)
    assert fake_tabpfn.calls[-1]["y"].size == 500
    assert full.info["n_context_rows"] == 500


# ---------------------------------------------------------------------------
# real TabPFN (small)
# ---------------------------------------------------------------------------


def test_tabpfn_real_edge_cases_and_determinism() -> None:
    # class 2 absent, class 3 with 2 rows, a constant column, 120 rows
    y = labels_with({0: 70, 1: 48, 3: 2})
    X = make_features(y)
    X["ball_alive"] = 1.0
    yt = labels_with({0: 10, 1: 10, 2: 5, 3: 5}, seed=3)
    Xt = make_features(yt, seed=3)
    p1 = make_model("tabpfn", 0).fit(X, y).predict_proba(Xt)
    p2 = make_model("tabpfn", 0).fit(X, y).predict_proba(Xt)
    check_proba(p1, len(Xt))
    assert np.all(p1[:, 2] == 0.0)
    np.testing.assert_allclose(p1, p2, atol=1e-6)
    seen = np.isin(yt, [0, 1])
    assert (p1.argmax(axis=1)[seen] == yt[seen]).mean() > 0.8  # learned something


def test_tabpfn_real_cap() -> None:
    y = labels_with({0: 80, 1: 50, 2: 4, 3: 16})
    X = make_features(y)
    m = make_model("tabpfn", 0, tabpfn_max_context=60).fit(X, y)
    assert m.info["n_context_rows"] == 60
    assert m.info["classes"] == [0, 1, 2, 3]
    check_proba(m.predict_proba(X.iloc[:7]), 7)


# ---------------------------------------------------------------------------
# stratified subsample (the TabPFN context cap)
# ---------------------------------------------------------------------------


def test_stratified_subsample_exact_stratified_deterministic() -> None:
    y = labels_with({0: 9000, 1: 3500, 2: 80, 3: 1400})
    pos = stratified_subsample(y, TABPFN_MAX_CONTEXT, seed=0)
    assert pos.size == TABPFN_MAX_CONTEXT
    assert np.unique(pos).size == pos.size and np.all(np.diff(pos) > 0)
    got = np.bincount(y[pos], minlength=K)
    expected = TABPFN_MAX_CONTEXT * np.bincount(y, minlength=K) / y.size
    assert np.all(np.abs(got - expected) <= 1.0)
    np.testing.assert_array_equal(pos, stratified_subsample(y, TABPFN_MAX_CONTEXT, seed=0))
    assert not np.array_equal(pos, stratified_subsample(y, TABPFN_MAX_CONTEXT, seed=1))


def test_stratified_subsample_keeps_rare_classes_and_small_sets() -> None:
    y = labels_with({0: 5000, 1: 1000, 2: 1, 3: 2})
    pos = stratified_subsample(y, 100, seed=0)
    assert pos.size == 100
    assert set(np.unique(y[pos])) == {0, 1, 2, 3}
    small = labels_with({0: 10, 1: 5})
    np.testing.assert_array_equal(stratified_subsample(small, 100, seed=0), np.arange(15))
    with pytest.raises(ValueError):
        stratified_subsample(y, 3, seed=0)


# ---------------------------------------------------------------------------
# determinism, rules, xgboost quality
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["rules", "xgboost"])
def test_determinism(name: str) -> None:
    y = labels_with({0: 60, 1: 40, 2: 6, 3: 30})
    X = make_features(y)
    a = make_model(name, 3).fit(X, y).predict_proba(X)
    b = make_model(name, 3).fit(X, y).predict_proba(X)
    np.testing.assert_array_equal(a, b)


def test_rules_read_only_documented_features() -> None:
    y = labels_with({0: 60, 1: 40, 2: 6, 3: 30})
    X = make_features(y)
    m = make_model("rules", 0).fit(X, y)
    p = m.predict_proba(X)
    assert set(np.unique(p)) <= {0.0, 1.0}
    scrambled = X.copy()
    rng = np.random.default_rng(9)
    for c in FEATURE_NAMES:
        if c not in RULE_FEATURES:
            scrambled[c] = rng.normal(size=len(X)) * 1e3
    np.testing.assert_array_equal(m.predict_proba(scrambled), p)
    # and the documented features do matter
    moved = X.copy()
    moved["ball_speed_after"] = 0.0
    moved["goal_dist"] = 100.0
    assert not np.array_equal(m.predict_proba(moved), p)


def test_rules_follow_the_rule_list() -> None:
    m = make_model("rules", 0)  # unfitted: RULE_DEFAULTS
    base = dict.fromkeys(FEATURE_NAMES, 0.0)
    rows = [
        # shot: close, heading at goal, fast towards goal
        {**base, "goal_dist": 15.0, "ball_heading_to_goal_deg": 5.0,
         "ball_speed_to_goal_after": 20.0, "ball_speed_after": 20.0},
        # other: an opponent touches after 0.2 s
        {**base, "goal_dist": 60.0, "next_other_touch_opponent": 1.0,
         "next_other_touch_time_s": 0.2, "ball_speed_after": 10.0},
        # pass: a different player is nearest 1 s later and the ball moves fast
        {**base, "goal_dist": 60.0, "next_other_touch_time_s": 2.5, "ball_speed_after": 10.0},
        # no event: same player keeps the ball
        {**base, "goal_dist": 60.0, "same_player_nearest_1s": 1.0, "ball_speed_after": 10.0},
    ]
    pred = m.predict(pd.DataFrame(rows))
    assert [CLASS_NAMES[i] for i in pred] == ["shot", "other", "pass", "no_event"]


def test_rules_fit_improves_on_training_data() -> None:
    y = labels_with({0: 60, 1: 40, 2: 6, 3: 30})
    X = make_features(y)
    fitted = make_model("rules", 0).fit(X, y)
    default = classification_metrics(y, make_model("rules", 0).predict(X))["macro_f1"]
    assert fitted.info["train_macro_f1"] >= default
    assert set(fitted.info["thresholds"]) == set(models.RULE_GRID)


def test_xgboost_beats_chance_and_uses_cv() -> None:
    y = labels_with({0: 200, 1: 120, 2: 30, 3: 90})
    X = make_features(y)
    yt = labels_with({0: 50, 1: 30, 2: 10, 3: 20}, seed=5)
    Xt = make_features(yt, seed=5)
    m = make_model("xgboost", 0).fit(X, y)
    f1 = classification_metrics(yt, m.predict_proba(Xt).argmax(axis=1))["macro_f1"]
    assert f1 > 0.8
    assert m.info["cv"] == "stratified" and len(m.info["cv_scores"]) == len(models.XGB_GRID)
    assert m.info["config"] in [dict(g) for g in models.XGB_GRID]


def test_xgboost_falls_back_without_cv_on_rare_classes() -> None:
    y = labels_with({0: 60, 1: 30, 2: 2, 3: 8})
    m = make_model("xgboost", 0).fit(make_features(y), y)
    assert m.info["cv_scores"] is None and m.info["config"] == dict(models.XGB_GRID[0])


# ---------------------------------------------------------------------------
# names, factory, input columns
# ---------------------------------------------------------------------------


def test_cache_names_encode_seed_cap_and_model() -> None:
    names = {
        make_model("tabpfn", 0).cache_name,
        make_model("tabpfn", 1).cache_name,
        make_model("tabpfn", 0, tabpfn_max_context=200).cache_name,
        make_model("tabpfn_full", 0).cache_name,
        make_model("xgboost", 0).cache_name,
        make_model("xgboost", 1).cache_name,
        make_model("rules", 0).cache_name,
        make_model("rules", 1).cache_name,
    }
    assert len(names) == 8
    assert make_model("tabpfn", 0).cache_name == make_model("tabpfn", 0).cache_name
    assert "cap3000" in make_model("tabpfn", 0).cache_name
    assert "capnone" in make_model("tabpfn_full", 0).cache_name
    assert make_model("tabpfn_full", 0, tabpfn_max_context=200).cache_name.endswith("capnone-s0")
    with pytest.raises(ValueError):
        make_model("lightgbm", 0)


@pytest.mark.parametrize("name", ["rules", "xgboost"])
def test_models_ignore_columns_outside_feature_names(name: str) -> None:
    y = labels_with({0: 60, 1: 40, 2: 6, 3: 30})
    X = make_features(y)
    noisy = X.copy()
    noisy.insert(0, "cand_accel", np.random.default_rng(1).normal(size=len(X)) * 1e6)
    noisy["label"] = y
    noisy["event_dt"] = np.nan
    noisy["match_id"] = "J03WPY"
    noisy = noisy[list(noisy.columns[::-1])]  # different column order, too
    a = make_model(name, 0).fit(X, y).predict_proba(X)
    b = make_model(name, 0).fit(noisy, y).predict_proba(noisy)
    np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError):
        make_model(name, 0).fit(X.drop(columns=FEATURE_NAMES[0]), y)


def test_as_fit_predict_builds_a_fresh_model() -> None:
    y = labels_with({0: 60, 1: 40, 2: 6, 3: 30})
    X = make_features(y)
    fp = as_fit_predict("rules", 0)
    p = fp(X, y, X)
    check_proba(p, len(X))
    np.testing.assert_array_equal(p, make_model("rules", 0).fit(X, y).predict_proba(X))
    assert CLASS_TO_INT["shot"] == 2
