"""P0 pre-flight: one match loads through kloppy; TabPFN fits 200 random rows."""
from __future__ import annotations

import sys
import time

import numpy as np


def check_data(match_id: str = "J03WPY") -> None:
    from kloppy import sportec

    t0 = time.time()
    tracking = sportec.load_open_tracking_data(match_id=match_id, limit=2000)
    events = sportec.load_open_event_data(match_id=match_id)
    print(
        f"[preflight] kloppy OK: match {match_id}: {len(tracking.records)} tracking frames "
        f"(limit=2000) at {tracking.metadata.frame_rate} fps, {len(events.records)} events, "
        f"{time.time() - t0:.1f}s"
    )


def check_tabpfn(n_rows: int = 200, n_features: int = 30) -> None:
    import tabpfn
    from tabpfn import TabPFNClassifier

    rng = np.random.default_rng(0)
    X = rng.normal(size=(n_rows, n_features))
    y = (X[:, 0] + X[:, 1] > 0).astype(int) + (X[:, 2] > 1).astype(int)
    t0 = time.time()
    clf = TabPFNClassifier(device="cpu")
    clf.fit(X[: n_rows // 2], y[: n_rows // 2])
    proba = clf.predict_proba(X[n_rows // 2 :])
    acc = float((proba.argmax(1) == y[n_rows // 2 :]).mean())
    print(
        f"[preflight] TabPFN OK: version {tabpfn.__version__}, fit+predict on {n_rows} random rows "
        f"({n_features} features, 3 classes) in {time.time() - t0:.1f}s, acc={acc:.2f}"
    )


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "data"):
        check_data()
    if which in ("all", "tabpfn"):
        check_tabpfn()
