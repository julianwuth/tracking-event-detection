"""P2 acceptance tests: the evaluation harness on synthetic data with known scores."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tracking_events import evaluate as ev
from tracking_events.schema import CLASS_NAMES, EVENT_CLASSES, KEY_COLUMNS, MATCH_IDS

K = len(CLASS_NAMES)
FEATURES = ["match_code", "oracle", "row_id", "noise"]


# ---------------------------------------------------------------------------
# synthetic data and fake models
# ---------------------------------------------------------------------------


def make_table(n_per_match: int = 40, matches: tuple[str, ...] = MATCH_IDS) -> pd.DataFrame:
    """7 matches x n rows, two periods each, every class present in every match."""
    rng = np.random.default_rng(123)
    parts = []
    row_id = 0
    for code, m in enumerate(matches):
        n = n_per_match
        frame_idx = np.arange(n) * 10
        period = np.where(np.arange(n) < n // 2, 1, 2)
        t = (frame_idx - np.where(period == 1, 0, frame_idx[n // 2])) / 25.0
        label = np.array([0, 0, 1, 1, 0, 2, 3, 1, 0, 3])[np.arange(n) % 10]
        parts.append(
            pd.DataFrame(
                {
                    "match_id": m,
                    "period_id": period,
                    "frame_idx": frame_idx,
                    "t": t,
                    "label": label,
                    "match_code": code,
                    "oracle": label,
                    "row_id": np.arange(row_id, row_id + n),
                    "noise": rng.normal(size=n),
                }
            )
        )
        row_id += n
    return pd.concat(parts, ignore_index=True)


def one_hot(idx: np.ndarray) -> np.ndarray:
    out = np.zeros((len(idx), K))
    out[np.arange(len(idx)), np.asarray(idx, dtype=int)] = 1.0
    return out


class Recorder:
    """fit_predict wrapper that records every call's training rows and test rows."""

    def __init__(
        self, kind: str = "perfect", constant: int = 1, features: list[str] | None = None
    ) -> None:
        self.kind = kind
        self.constant = constant
        self.features = FEATURES if features is None else features
        self.calls = 0
        self.train_codes: list[set[int]] = []
        self.test_codes: list[set[int]] = []
        self.train_row_ids: list[frozenset[int]] = []
        self.y_train: list[np.ndarray] = []

    def __call__(self, x_train: pd.DataFrame, y_train: np.ndarray, x_test: pd.DataFrame):
        self.calls += 1
        train_codes = set(x_train["match_code"].tolist())
        test_codes = set(x_test["match_code"].tolist())
        assert not train_codes & test_codes, "test match rows seen in training"
        assert list(x_train.columns) == self.features
        self.train_codes.append(train_codes)
        self.test_codes.append(test_codes)
        self.train_row_ids.append(frozenset(x_train["row_id"].tolist()))
        self.y_train.append(np.asarray(y_train).copy())
        if self.kind == "perfect":
            return one_hot(x_test["oracle"].to_numpy())
        if self.kind == "constant":
            return one_hot(np.full(len(x_test), self.constant))
        if self.kind == "prior":  # class frequencies; copes with missing classes
            counts = np.bincount(np.asarray(y_train, dtype=int), minlength=K) + 1e-9
            return np.tile(counts / counts.sum(), (len(x_test), 1))
        raise AssertionError(self.kind)


# ---------------------------------------------------------------------------
# lomo_splits
# ---------------------------------------------------------------------------


def test_lomo_splits_seven_folds() -> None:
    splits = ev.lomo_splits(list(MATCH_IDS))
    assert len(splits) == 7
    assert [test for _, test in splits] == list(MATCH_IDS)
    for train, test in splits:
        assert test not in train
        assert sorted(train + [test]) == sorted(MATCH_IDS)
    assert ev.lomo_splits(list(MATCH_IDS)) == splits  # deterministic


def test_lomo_splits_dedupes_and_needs_two() -> None:
    assert ev.lomo_splits(["a", "b", "a"]) == [(["b"], "a"), (["a"], "b")]
    with pytest.raises(ValueError):
        ev.lomo_splits(["a", "a"])


# ---------------------------------------------------------------------------
# classification_metrics
# ---------------------------------------------------------------------------


def test_classification_metrics_hand_computed() -> None:
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2, 3])
    y_pred = np.array([0, 0, 1, 3, 1, 1, 0, 2, 1, 3])
    m = ev.classification_metrics(y_true, y_pred)
    pc = m["per_class"]
    assert pc["no_event"]["precision"] == pytest.approx(2 / 3)
    assert pc["no_event"]["recall"] == pytest.approx(0.5)
    assert pc["no_event"]["f1"] == pytest.approx(4 / 7)
    assert pc["pass"]["precision"] == pytest.approx(0.5)
    assert pc["pass"]["recall"] == pytest.approx(2 / 3)
    assert pc["pass"]["f1"] == pytest.approx(4 / 7)
    assert pc["shot"] == pytest.approx({"precision": 1.0, "recall": 0.5, "f1": 2 / 3, "support": 2})
    assert pc["other"] == pytest.approx({"precision": 0.5, "recall": 1.0, "f1": 2 / 3, "support": 1})
    assert [pc[c]["support"] for c in CLASS_NAMES] == [4, 3, 2, 1]
    assert m["macro_f1"] == pytest.approx(13 / 21)
    assert m["accuracy"] == pytest.approx(0.6)
    assert m["n"] == 10
    assert m["confusion"][0] == [2, 1, 0, 1]


def test_classification_metrics_matches_sklearn() -> None:
    from sklearn.metrics import f1_score

    rng = np.random.default_rng(0)
    y_true = rng.integers(0, K, 200)
    y_pred = rng.integers(0, K, 200)
    m = ev.classification_metrics(y_true, y_pred)
    ref = f1_score(y_true, y_pred, labels=list(range(K)), average="macro", zero_division=0)
    assert m["macro_f1"] == pytest.approx(ref)


def test_classification_metrics_perfect() -> None:
    y = np.array([0, 1, 2, 3, 1, 0])
    m = ev.classification_metrics(y, y)
    assert m["macro_f1"] == 1.0 and m["accuracy"] == 1.0
    assert all(m["per_class"][c]["f1"] == 1.0 for c in CLASS_NAMES)


def test_classification_metrics_absent_class_counts_zero() -> None:
    # shot and other absent from truth and predictions: F1 = 0 each, macro = (1+1+0+0)/4
    y = np.array([0, 1, 1])
    m = ev.classification_metrics(y, y)
    assert m["per_class"]["shot"] == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0}
    assert m["macro_f1"] == pytest.approx(0.5)


def test_classification_metrics_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        ev.classification_metrics(np.array([0, 4]), np.array([0, 1]))
    with pytest.raises(ValueError):
        ev.classification_metrics(np.array([0, 1]), np.array([0]))


@pytest.mark.parametrize(
    "bad",
    [
        [1.0, 1.7],  # would be truncated to class 1
        [0.0, np.nan],
        [0.0, np.inf],
        [0.0, -0.5],
        [-1, 1],
        [0, 4],
        [0.0, 4.0],
        [True, False],
        ["0", "1"],
        np.array([0, "1"], dtype=object),
    ],
)
def test_classification_metrics_rejects_non_integer_labels(bad: list) -> None:
    good = np.array([0, 1])
    with pytest.raises(ValueError):
        ev.classification_metrics(good, np.asarray(bad))
    with pytest.raises(ValueError):
        ev.classification_metrics(np.asarray(bad), good)


def test_classification_metrics_accepts_integer_dtypes_and_integral_floats() -> None:
    y_true = np.array([0, 0, 1, 2, 3, 1])
    y_pred = np.array([0, 1, 1, 2, 0, 1])
    ref = ev.classification_metrics(y_true, y_pred)
    variants = [
        (y_true.astype(np.int32), y_pred.astype(np.uint8)),
        (y_true.astype(float), y_pred.astype(np.float32)),
        (pd.Series(y_true, dtype="Int64"), pd.Series(y_pred)),
        (y_true.astype(object), list(y_pred)),
    ]
    for yt, yp in variants:
        assert ev.classification_metrics(yt, yp) == ref
    empty = ev.classification_metrics(np.array([]), np.array([]))
    assert empty["n"] == 0 and empty["macro_f1"] == 0.0


# ---------------------------------------------------------------------------
# end-to-end matching
# ---------------------------------------------------------------------------


def events_df(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["match_id", "period_id", "t", "label_name"])


def preds_df(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["match_id", "period_id", "t", "pred_name"])


def outcome_counts(out: pd.DataFrame) -> dict[tuple[str, str], int]:
    return {k: int(v) for k, v in out.groupby(["class_name", "outcome"]).size().items()}


def test_e2e_exact_hit() -> None:
    out = ev.match_events_to_predictions(
        events_df([("A", 1, 10.0, "pass")]), preds_df([("A", 1, 10.0, "pass")])
    )
    assert out["outcome"].tolist() == ["tp"]
    assert list(out.columns[:4]) == ["match_id", "period_id", "class_name", "outcome"]


def test_e2e_tolerance_boundary() -> None:
    e = events_df([("A", 1, 10.0, "pass"), ("A", 1, 20.0, "shot")])
    p = preds_df([("A", 1, 10.5, "pass"), ("A", 1, 20.51, "shot")])
    out = ev.match_events_to_predictions(e, p, tolerance_s=0.5)
    assert outcome_counts(out) == {("pass", "tp"): 1, ("shot", "fn"): 1, ("shot", "fp"): 1}
    # float error at the boundary still counts as a hit
    out = ev.match_events_to_predictions(
        events_df([("A", 1, 0.1 + 0.2, "pass")]), preds_df([("A", 1, 0.8, "pass")])
    )
    assert out["outcome"].tolist() == ["tp"]


def test_e2e_wrong_class_is_fn_and_fp() -> None:
    out = ev.match_events_to_predictions(
        events_df([("A", 1, 10.0, "pass")]), preds_df([("A", 1, 10.0, "shot")])
    )
    assert outcome_counts(out) == {("pass", "fn"): 1, ("shot", "fp"): 1}


def test_e2e_two_predictions_one_event() -> None:
    out = ev.match_events_to_predictions(
        events_df([("A", 1, 10.0, "pass")]),
        preds_df([("A", 1, 10.3, "pass"), ("A", 1, 9.9, "pass")]),
    )
    assert outcome_counts(out) == {("pass", "tp"): 1, ("pass", "fp"): 1}
    tp = out[out["outcome"] == "tp"].iloc[0]
    assert tp["t_pred"] == pytest.approx(9.9)  # the nearer prediction is used


def test_e2e_two_events_one_prediction() -> None:
    out = ev.match_events_to_predictions(
        events_df([("A", 1, 10.0, "pass"), ("A", 1, 10.4, "pass")]),
        preds_df([("A", 1, 10.3, "pass")]),
    )
    assert outcome_counts(out) == {("pass", "tp"): 1, ("pass", "fn"): 1}
    assert out.loc[out["outcome"] == "tp", "t_event"].item() == pytest.approx(10.4)


def test_e2e_matching_is_maximal_not_greedy() -> None:
    # greedy-by-|dt| would pair 0.0-0.3 and leave both 0.6 and -0.4 unmatched
    out = ev.match_events_to_predictions(
        events_df([("A", 1, 0.0, "pass"), ("A", 1, 0.6, "pass")]),
        preds_df([("A", 1, 0.3, "pass"), ("A", 1, -0.4, "pass")]),
    )
    assert outcome_counts(out) == {("pass", "tp"): 2}


def test_e2e_different_period_or_match_never_match() -> None:
    e = events_df([("A", 1, 10.0, "pass")])
    p = preds_df([("A", 2, 10.0, "pass"), ("B", 1, 10.0, "pass")])
    out = ev.match_events_to_predictions(e, p)
    assert outcome_counts(out) == {("pass", "fn"): 1, ("pass", "fp"): 2}


def test_e2e_no_event_predictions_ignored() -> None:
    out = ev.match_events_to_predictions(
        events_df([("A", 1, 10.0, "pass")]),
        preds_df([("A", 1, 10.0, "no_event"), ("A", 1, 30.0, "no_event")]),
    )
    assert out["outcome"].tolist() == ["fn"]


def test_e2e_events_without_predictions_and_empty_frames() -> None:
    e = events_df([("A", 1, 1.0, "pass"), ("A", 2, 5.0, "shot"), ("B", 1, 3.0, "other")])
    for empty in (pd.DataFrame(), preds_df([])):
        out = ev.match_events_to_predictions(e, empty)
        assert (out["outcome"] == "fn").all() and len(out) == 3
        m = ev.end_to_end_metrics(e, empty)
        assert m["macro_f1"] == 0.0
        assert [m["per_class"][c]["support"] for c in EVENT_CLASSES] == [1, 1, 1]
        assert m["n"] == 3
    out = ev.match_events_to_predictions(events_df([]), preds_df([("A", 1, 1.0, "pass")]))
    assert out["outcome"].tolist() == ["fp"]


def test_end_to_end_metrics_known_scores() -> None:
    e = events_df(
        [
            ("A", 1, 1.0, "pass"),
            ("A", 1, 5.0, "pass"),
            ("A", 1, 9.0, "pass"),
            ("A", 2, 2.0, "shot"),
            ("B", 1, 4.0, "other"),
        ]
    )
    p = preds_df(
        [
            ("A", 1, 1.2, "pass"),  # tp
            ("A", 1, 5.4, "pass"),  # tp
            ("A", 1, 7.0, "pass"),  # fp
            ("A", 2, 2.0, "shot"),  # tp
            ("A", 2, 3.0, "shot"),  # fp
            ("B", 1, 4.0, "no_event"),  # ignored, other is fn
        ]
    )
    m = ev.end_to_end_metrics(e, p)
    pc = m["per_class"]
    assert pc["pass"]["precision"] == pytest.approx(2 / 3)
    assert pc["pass"]["recall"] == pytest.approx(2 / 3)
    assert pc["pass"]["f1"] == pytest.approx(2 / 3)
    assert pc["shot"]["f1"] == pytest.approx(2 / 3)  # P = 0.5, R = 1
    assert pc["other"]["f1"] == 0.0 and pc["other"]["support"] == 1
    assert m["macro_f1"] == pytest.approx((2 / 3 + 2 / 3 + 0) / 3)
    outcomes = ev.match_events_to_predictions(e, p)
    assert ev.metrics_from_outcomes(outcomes) == m


def test_e2e_rejects_no_event_labels() -> None:
    with pytest.raises(ValueError):
        ev.match_events_to_predictions(events_df([("A", 1, 1.0, "no_event")]), preds_df([]))


# ---------------------------------------------------------------------------
# bootstrap
# ---------------------------------------------------------------------------


def halves_table(values: list[float], sizes: list[int] | None = None) -> pd.DataFrame:
    """One group per (match, half); group g holds sizes[g] rows with value values[g]."""
    sizes = sizes or [3] * len(values)
    rows = []
    for g, (v, s) in enumerate(zip(values, sizes)):
        for _ in range(s):
            rows.append({"match_id": MATCH_IDS[g // 2], "period_id": g % 2 + 1, "v": v, "g": g})
    return pd.DataFrame(rows)


def mean_v(df: pd.DataFrame) -> float:
    return float(df["v"].mean())


def test_bootstrap_deterministic_and_contains_point() -> None:
    units = halves_table([float(i) for i in range(14)])
    a = ev.bootstrap_ci(units, mean_v, n_boot=300, seed=7)
    b = ev.bootstrap_ci(units, mean_v, n_boot=300, seed=7)
    c = ev.bootstrap_ci(units, mean_v, n_boot=300, seed=8)
    assert a == b
    assert a != c
    assert a["n_groups"] == 14 and a["n_boot"] == 300 and a["n_failed"] == 0
    assert a["point"] == pytest.approx(6.5)
    assert a["lo"] < a["point"] < a["hi"]
    assert ev.bootstrap_ci(units, mean_v, n_boot=300, alpha=0.5)["hi"] < a["hi"]


def test_bootstrap_constant_groups_collapse() -> None:
    units = halves_table([0.7] * 14)
    r = ev.bootstrap_ci(units, mean_v, n_boot=100)
    assert r["point"] == pytest.approx(0.7)
    assert r["lo"] == pytest.approx(0.7) and r["hi"] == pytest.approx(0.7)


def test_bootstrap_resamples_whole_groups() -> None:
    sizes = list(range(1, 15))  # group g has g + 1 rows: a split group would show up
    units = halves_table([float(i) for i in range(14)], sizes)
    seen: list[pd.DataFrame] = []

    def record(df: pd.DataFrame) -> float:
        seen.append(df)
        return mean_v(df)

    ev.bootstrap_ci(units, record, n_boot=50, seed=1)
    assert len(seen) == 51  # point + replicates
    for df in seen[1:]:
        counts = df.groupby(["match_id", "period_id"]).size()
        draws = df.groupby("g").size()
        total_groups = 0
        for g, n_rows in draws.items():
            assert n_rows % sizes[g] == 0  # whole copies of the group only
            total_groups += n_rows // sizes[g]
        assert total_groups == 14
        # a group-constant column stays constant within each (match, period)
        assert (df.groupby(["match_id", "period_id"])["g"].nunique() == 1).all()
        assert len(counts) <= 14


def test_bootstrap_nan_replicates_dropped() -> None:
    units = halves_table([float(i) for i in range(14)])

    def needs_group0(df: pd.DataFrame) -> float:
        return mean_v(df) if (df["g"] == 0).any() else float("nan")

    r = ev.bootstrap_ci(units, needs_group0, n_boot=200, seed=3)
    assert 0 < r["n_failed"] < 200
    assert r["lo"] <= r["hi"]
    r = ev.bootstrap_ci(units, lambda df: float("nan"), n_boot=10)
    assert r["n_failed"] == 10 and math.isnan(r["lo"]) and math.isnan(r["hi"])


def test_bootstrap_on_e2e_outcomes() -> None:
    e = events_df([(m, p, 1.0, "pass") for m in MATCH_IDS for p in (1, 2)])
    pr = preds_df([(m, p, 1.0, "pass") for m in MATCH_IDS for p in (1, 2)])
    outcomes = ev.match_events_to_predictions(e, pr)
    r = ev.bootstrap_ci(
        outcomes, lambda df: ev.metrics_from_outcomes(df, ["pass"])["macro_f1"], n_boot=50
    )
    assert r["point"] == r["lo"] == r["hi"] == 1.0 and r["n_groups"] == 14


# ---------------------------------------------------------------------------
# lomo_predict
# ---------------------------------------------------------------------------


def test_lomo_predict_no_leakage_and_columns() -> None:
    table = make_table()
    model = Recorder("perfect")
    out = ev.lomo_predict(table, FEATURES, model)
    assert model.calls == 7
    for train_codes, test_codes in zip(model.train_codes, model.test_codes):
        assert len(test_codes) == 1 and not train_codes & test_codes
        assert len(train_codes) == 6
    expected = [*KEY_COLUMNS, "label", "fold"]
    expected += [f"proba_{c}" for c in CLASS_NAMES] + ["pred", "pred_name", "fit_seconds"]
    assert list(out.columns) == expected
    assert len(out) == len(table)
    pd.testing.assert_frame_equal(out[list(KEY_COLUMNS)], table[list(KEY_COLUMNS)])
    assert (out["fold"] == out["match_id"]).all()
    assert (out["pred"] == out["label"]).all()
    assert (out["pred_name"] == np.asarray(CLASS_NAMES)[out["label"]]).all()
    assert (out["fit_seconds"] >= 0).all()
    assert ev.classification_metrics(out["label"], out["pred"])["macro_f1"] == 1.0


def test_lomo_predict_keeps_input_order() -> None:
    table = make_table().sample(frac=1.0, random_state=0).reset_index(drop=True)
    out = ev.lomo_predict(table, FEATURES, Recorder("perfect"))
    pd.testing.assert_frame_equal(out[list(KEY_COLUMNS)], table[list(KEY_COLUMNS)])


def test_lomo_predict_cache(tmp_path: Path) -> None:
    table = make_table()
    first = Recorder("perfect")
    out1 = ev.lomo_predict(table, FEATURES, first, cache_dir=tmp_path, model_name="m")
    assert first.calls == 7
    files = sorted(p.name for p in tmp_path.glob("*.parquet"))
    assert files == sorted(f"m__{m}.parquet" for m in MATCH_IDS)

    second = Recorder("perfect")
    out2 = ev.lomo_predict(table, FEATURES, second, cache_dir=tmp_path, model_name="m")
    assert second.calls == 0
    pd.testing.assert_frame_equal(out1, out2, check_dtype=False)

    # a cached fold whose rows no longer match the table is refit; the others are reused
    stale = pd.read_parquet(tmp_path / f"m__{MATCH_IDS[0]}.parquet").iloc[:-1]
    stale.to_parquet(tmp_path / f"m__{MATCH_IDS[0]}.parquet", index=False)
    third = Recorder("perfect")
    ev.lomo_predict(table, FEATURES, third, cache_dir=tmp_path, model_name="m")
    assert third.calls == 1 and third.test_codes == [{0}]

    # changed features invalidate every fold
    changed = table.assign(noise=table["noise"] + 1.0)
    fourth = Recorder("perfect")
    ev.lomo_predict(changed, FEATURES, fourth, cache_dir=tmp_path, model_name="m")
    assert fourth.calls == 7

    # another model name does not reuse these files
    other = Recorder("constant")
    ev.lomo_predict(changed, FEATURES, other, cache_dir=tmp_path, model_name="other")
    assert other.calls == 7


def test_lomo_predict_rejects_bad_proba_and_feature_cols() -> None:
    table = make_table(10)
    with pytest.raises(ValueError):
        ev.lomo_predict(table, FEATURES, lambda xt, yt, xs: np.zeros((len(xs), 3)))
    with pytest.raises(ValueError):
        ev.lomo_predict(table, [*FEATURES, "label"], Recorder())


# ---------------------------------------------------------------------------
# learning curves
# ---------------------------------------------------------------------------


def test_learning_curve_by_matches_columns_and_scores() -> None:
    table = make_table()
    perfect = Recorder("perfect")
    df = ev.learning_curve_by_matches(table, FEATURES, perfect, n_repeats=3, model_name="p")
    assert list(df.columns) == list(ev.LEARNING_CURVE_COLUMNS)
    assert len(df) == 3 * 6 and perfect.calls == 18
    assert (df["curve"] == "matches").all() and (df["model"] == "p").all()
    assert (df["macro_f1"] == 1.0).all() and (df["accuracy"] == 1.0).all()
    assert df["n_train_rows_requested"].isna().all()
    assert (df["n_train_rows"] == df["n_train_matches"] * 40).all()
    assert (df["n_test_rows"] == 40).all()
    for _, row in df.iterrows():
        assert row["test_match"] in MATCH_IDS
    # test match never among training matches, and training sets nested per repeat
    code = {m: i for i, m in enumerate(MATCH_IDS)}
    for i, (_, row) in enumerate(df.iterrows()):
        assert code[row["test_match"]] not in perfect.train_codes[i]
        assert perfect.test_codes[i] == {code[row["test_match"]]}
        assert len(perfect.train_codes[i]) == row["n_train_matches"]
        if row["n_train_matches"] > 1:
            assert perfect.train_codes[i - 1] < perfect.train_codes[i]


def test_constant_model_known_score() -> None:
    # every match: 10-row label cycle has 4 no_event, 3 pass, 1 shot, 2 other
    table = make_table()
    df = ev.learning_curve_by_matches(
        table, FEATURES, Recorder("constant", constant=1), n_train_matches=(2,), n_repeats=2
    )
    f1_pass = 2 * 0.3 * 1.0 / (0.3 + 1.0)
    assert np.allclose(df["f1_pass"], f1_pass)
    assert np.allclose(df["macro_f1"], f1_pass / 4)
    assert np.allclose(df["accuracy"], 0.3)
    assert (df["f1_no_event"] == 0).all()


def test_learning_curves_identical_draws_across_models() -> None:
    table = make_table()
    a, b = Recorder("perfect"), Recorder("constant")
    da = ev.learning_curve_by_matches(table, FEATURES, a, n_repeats=4, model_name="a")
    db = ev.learning_curve_by_matches(table, FEATURES, b, n_repeats=4, model_name="b")
    assert a.train_row_ids == b.train_row_ids and a.test_codes == b.test_codes
    assert da["test_match"].tolist() == db["test_match"].tolist()

    sizes = (10, 30, 100, None)
    c, d = Recorder("perfect"), Recorder("prior")
    dc = ev.learning_curve_by_rows(table, FEATURES, c, sizes, n_repeats=4, model_name="c")
    shuffled = table.sample(frac=1.0, random_state=1)
    dd = ev.learning_curve_by_rows(shuffled, FEATURES, d, sizes, n_repeats=4, model_name="d")
    assert c.train_row_ids == d.train_row_ids
    assert dc["test_match"].tolist() == dd["test_match"].tolist()
    # both curves hold out the same match in a given repeat
    by_repeat = da.groupby("repeat")["test_match"].first()
    assert (dc.groupby("repeat")["test_match"].first() == by_repeat).all()
    # draws change with the seed
    e = Recorder("perfect")
    ev.learning_curve_by_rows(table, FEATURES, e, sizes, n_repeats=4, seed=1)
    assert e.train_row_ids != c.train_row_ids


def test_learning_curve_by_rows_nested_and_clipped() -> None:
    table = make_table()  # 7 x 40 rows; pool = 240
    model = Recorder("perfect")
    sizes = (10, 30, 100, 1000, None)
    df = ev.learning_curve_by_rows(table, FEATURES, model, sizes, n_repeats=3)
    assert len(df) == 15 and (df["curve"] == "rows").all()
    assert df["n_train_rows"].tolist() == [10, 30, 100, 240, 240] * 3
    req = df["n_train_rows_requested"]
    assert req.iloc[:4].tolist() == [10, 30, 100, 1000] and pd.isna(req.iloc[4])
    assert (df["n_train_matches"] == 6).all()
    assert (df["macro_f1"] == 1.0).all()
    code = {m: i for i, m in enumerate(MATCH_IDS)}
    for r in range(3):
        ids = model.train_row_ids[r * 5 : (r + 1) * 5]
        assert all(ids[i] <= ids[i + 1] for i in range(4))  # nested
        assert len(ids[0]) == 10
        test = df.loc[df["repeat"] == r, "test_match"].iloc[0]
        assert all(code[test] not in s for s in model.train_codes[r * 5 : (r + 1) * 5])
        test_row_ids = set(table.loc[table["match_id"] == test, "row_id"])
        assert not test_row_ids & ids[-1]
        assert len(ids[-1]) == 240


def test_small_training_sets_missing_classes_do_not_crash() -> None:
    table = make_table()
    model = Recorder("prior")
    df = ev.learning_curve_by_rows(table, FEATURES, model, (2, 5), n_repeats=5)
    assert len(df) == 10
    assert any(len(np.unique(y)) < K for y in model.y_train)  # some subset lacks a class
    assert df["macro_f1"].between(0, 1).all()


def test_learning_curve_resume_from_cache(tmp_path: Path) -> None:
    table = make_table()
    cache = tmp_path / "lc.jsonl"
    full = Recorder("perfect")
    ref = ev.learning_curve_by_matches(
        table, FEATURES, full, (1, 3), n_repeats=3, cache_path=cache, model_name="m"
    )
    assert full.calls == 6
    lines = cache.read_text().splitlines()
    assert len(lines) == 6

    # a rerun recomputes nothing
    again = Recorder("perfect")
    out = ev.learning_curve_by_matches(
        table, FEATURES, again, (1, 3), n_repeats=3, cache_path=cache, model_name="m"
    )
    assert again.calls == 0
    pd.testing.assert_frame_equal(out, ref)

    # crash after 4 rows, mid-way through writing the 5th: only the last 2 are refit
    cache.write_text("\n".join(lines[:4]) + "\n" + lines[4][:20])
    resumed = Recorder("perfect")
    out = ev.learning_curve_by_matches(
        table, FEATURES, resumed, (1, 3), n_repeats=3, cache_path=cache, model_name="m"
    )
    assert resumed.calls == 2
    pd.testing.assert_frame_equal(
        out.drop(columns="fit_seconds"), ref.drop(columns="fit_seconds")
    )

    # more repeats only adds the new ones; rows curve and other models share the file
    more = Recorder("perfect")
    ev.learning_curve_by_matches(
        table, FEATURES, more, (1, 3), n_repeats=4, cache_path=cache, model_name="m"
    )
    assert more.calls == 2
    rows = Recorder("perfect")
    sizes = (10, None)
    ev.learning_curve_by_rows(table, FEATURES, rows, sizes, n_repeats=2, cache_path=cache)
    assert rows.calls == 4
    rows_again = Recorder("perfect")
    ev.learning_curve_by_rows(table, FEATURES, rows_again, sizes, n_repeats=2, cache_path=cache)
    assert rows_again.calls == 0
    # the half-written line was dropped, so every line of the file parses
    parsed = [json.loads(line) for line in cache.read_text().splitlines()]
    assert len(parsed) == 8 + 4
    assert {(p["model"], p["curve"]) for p in parsed} == {("m", "matches"), ("model", "rows")}


def run_curve(
    curve: str,
    table: pd.DataFrame,
    model: Recorder,
    cache: Path | None,
    features: list[str] = FEATURES,
    n_repeats: int = 3,
) -> pd.DataFrame:
    if curve == "matches":
        return ev.learning_curve_by_matches(
            table, features, model, (1, 3), n_repeats=n_repeats, cache_path=cache, model_name="m"
        )
    return ev.learning_curve_by_rows(
        table, features, model, (10, None), n_repeats=n_repeats, cache_path=cache, model_name="m"
    )


def without_time(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns="fit_seconds")


SUBSET = ["match_code", "oracle", "row_id"]  # FEATURES without noise


def changed_tables(table: pd.DataFrame) -> dict[str, tuple[pd.DataFrame, str, list[str]]]:
    """name -> (changed table, model kind, feature cols) for the stale-cache tests."""
    return {
        "labels": (table.assign(label=0, oracle=0), "constant", FEATURES),
        "feature_values": (table.assign(noise=table["noise"] + 1.0), "perfect", FEATURES),
        "feature_subset": (table, "perfect", SUBSET),
        "fewer_rows": (table.groupby("match_id").head(20).reset_index(drop=True), "perfect", FEATURES),
    }


@pytest.mark.parametrize("change", ["labels", "feature_values", "feature_subset", "fewer_rows"])
@pytest.mark.parametrize("curve", ["matches", "rows"])
def test_learning_curve_cache_misses_on_changed_table(
    tmp_path: Path, curve: str, change: str
) -> None:
    table = make_table()
    cache = tmp_path / "lc.jsonl"
    first = Recorder("perfect")
    ref = run_curve(curve, table, first, cache)
    assert first.calls == 6 and (ref["macro_f1"] == 1.0).all()

    changed, kind, features = changed_tables(table)[change]
    expected = run_curve(curve, changed, Recorder(kind, features=features), None, features)
    fresh = Recorder(kind, features=features)
    out = run_curve(curve, changed, fresh, cache, features)
    assert fresh.calls == 6  # every stale row is recomputed
    pd.testing.assert_frame_equal(without_time(out), without_time(expected))
    if change == "labels":
        assert (out["macro_f1"] == 0.0).all()
    if change == "fewer_rows":
        assert (out["n_test_rows"] == 20).all()
        assert set(out["n_train_rows"]) <= {10, 20, 60, 120}

    # both tables now hit the cache, each with its own rows
    again = Recorder(kind, features=features)
    pd.testing.assert_frame_equal(out, run_curve(curve, changed, again, cache, features))
    back = Recorder("perfect")
    pd.testing.assert_frame_equal(ref, run_curve(curve, table, back, cache))
    assert again.calls == 0 and back.calls == 0

    # the file is unambiguous: each row carries its fingerprint and no key repeats
    parsed = [json.loads(line) for line in cache.read_text().splitlines()]
    assert len(parsed) == 12
    keys = [ev._CurveCache.key_of(p) for p in parsed]
    assert len(set(keys)) == 12
    assert len({p["fingerprint"] for p in parsed}) == 2


def test_learning_curve_cache_hits_on_shuffled_rows_and_ignores_legacy_rows(
    tmp_path: Path,
) -> None:
    table = make_table()
    cache = tmp_path / "lc.jsonl"
    ref = run_curve("rows", table, Recorder("perfect"), cache)
    # the fingerprint is taken on the key-sorted table: input row order does not matter
    shuffled = Recorder("perfect")
    out = run_curve("rows", table.sample(frac=1.0, random_state=4), shuffled, cache)
    assert shuffled.calls == 0
    pd.testing.assert_frame_equal(out, ref)
    # rows written before fingerprints existed (no "fingerprint" field) are misses
    legacy = []
    for line in cache.read_text().splitlines():
        row = json.loads(line)
        del row["fingerprint"]
        row["macro_f1"] = -1.0
        legacy.append(json.dumps(row))
    cache.write_text("\n".join(legacy) + "\n")
    redo = Recorder("perfect")
    out = run_curve("rows", table, redo, cache)
    assert redo.calls == 6 and (out["macro_f1"] == 1.0).all()


@pytest.mark.parametrize("curve", ["matches", "rows"])
def test_learning_curves_integer_match_id(tmp_path: Path, curve: str) -> None:
    table = make_table()
    table["match_id"] = table["match_code"] + 1  # int64 ids 1..7
    model = Recorder("perfect")
    df = run_curve(curve, table, model, tmp_path / "lc.jsonl")
    assert model.calls == 6 and (df["macro_f1"] == 1.0).all()
    assert set(df["test_match"]) <= {str(i) for i in range(1, 8)}
    for i, (_, row) in enumerate(df.iterrows()):
        assert model.test_codes[i] == {int(row["test_match"]) - 1}
        assert int(row["test_match"]) - 1 not in model.train_codes[i]
    # consistent with lomo_predict on the same table
    assert len(ev.lomo_predict(table, FEATURES, Recorder("perfect"))) == len(table)


def test_held_out_matches_balanced() -> None:
    ids = sorted(MATCH_IDS)
    for seed in range(5):
        tests = [ev._draw_test_and_order(ids, seed, r)[0] for r in range(21)]
        for c in range(3):  # every full cycle of 7 repeats holds out each match once
            assert sorted(tests[7 * c : 7 * (c + 1)]) == ids
        # the training order is a permutation of the other six matches
        for r in range(21):
            test, order = ev._draw_test_and_order(ids, seed, r)
            assert sorted(order) == [m for m in ids if m != test]

    table = make_table()
    a, b = Recorder("perfect"), Recorder("constant")
    dm = ev.learning_curve_by_matches(table, FEATURES, a, (1,), n_repeats=10, model_name="a")
    dr = ev.learning_curve_by_rows(table, FEATURES, b, (None,), n_repeats=10, model_name="b")
    counts = dm["test_match"].value_counts()
    assert set(counts.index) == set(MATCH_IDS)  # every match held out at least once
    assert counts.max() <= 2
    assert sorted(dm["test_match"].iloc[:7]) == ids
    assert dm["test_match"].iloc[7:].nunique() == 3
    # both curves and both models hold out the same match in each repeat
    assert dm["test_match"].tolist() == dr["test_match"].tolist()
    assert a.test_codes == b.test_codes


def test_learning_curve_draws_independent_of_n_repeats_and_sizes() -> None:
    table = make_table()
    short, long = Recorder("perfect"), Recorder("perfect")
    ds = ev.learning_curve_by_matches(table, FEATURES, short, (1, 3), n_repeats=3)
    dl = ev.learning_curve_by_matches(table, FEATURES, long, (1, 3), n_repeats=10)
    assert ds["test_match"].tolist() == dl["test_match"].iloc[:6].tolist()
    assert short.train_row_ids == long.train_row_ids[:6]
    only3 = Recorder("perfect")
    ev.learning_curve_by_matches(table, FEATURES, only3, (3,), n_repeats=3)
    assert only3.train_row_ids == short.train_row_ids[1::2]

    short, long = Recorder("prior"), Recorder("perfect")
    ds = ev.learning_curve_by_rows(table, FEATURES, short, (10, None), n_repeats=3)
    dl = ev.learning_curve_by_rows(table, FEATURES, long, (10, None), n_repeats=10)
    assert ds["test_match"].tolist() == dl["test_match"].iloc[:6].tolist()
    assert short.train_row_ids == long.train_row_ids[:6]
    only10 = Recorder("perfect")
    ev.learning_curve_by_rows(table, FEATURES, only10, (10,), n_repeats=3)
    assert only10.train_row_ids == short.train_row_ids[0::2]


def test_learning_curve_rejects_bad_sizes() -> None:
    table = make_table(10)
    with pytest.raises(ValueError):
        ev.learning_curve_by_matches(table, FEATURES, Recorder(), (7,), n_repeats=1)
    with pytest.raises(ValueError):
        ev.learning_curve_by_rows(table, FEATURES, Recorder(), (0,), n_repeats=1)


def test_summarise_learning_curve() -> None:
    table = make_table()
    m = ev.learning_curve_by_matches(
        table, FEATURES, Recorder("constant"), (1, 2), n_repeats=3, model_name="c"
    )
    r = ev.learning_curve_by_rows(
        table, FEATURES, Recorder("perfect"), (10, None), n_repeats=3, model_name="p"
    )
    s = ev.summarise_learning_curve(pd.concat([m, r], ignore_index=True))
    assert list(s.columns) == [
        "model", "curve", "size", "n_train_rows_mean", "macro_f1_mean", "macro_f1_std", "n"
    ]
    assert s[["model", "curve"]].values.tolist() == [["c", "matches"]] * 2 + [["p", "rows"]] * 2
    assert s["size"].iloc[:3].tolist() == [1, 2, 10] and pd.isna(s["size"].iloc[3])
    assert (s["n"] == 3).all()
    assert np.allclose(s["macro_f1_mean"].iloc[2:], 1.0)
    assert np.allclose(s["macro_f1_std"].iloc[2:], 0.0)
    assert s["n_train_rows_mean"].tolist() == [40.0, 80.0, 10.0, 240.0]
