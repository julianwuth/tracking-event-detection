"""P0 risk probe: TabPFN fit+predict wall time on CPU at realistic sizes."""
from __future__ import annotations

import sys
import time

import numpy as np
from tabpfn import TabPFNClassifier


def main(n_train: int, n_test: int, n_features: int = 30) -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n_train + n_test, n_features))
    logits = np.stack([X[:, 0], X[:, 1] + X[:, 2], X[:, 3] * X[:, 4], -X[:, 0]], axis=1)
    y = (logits + rng.gumbel(size=logits.shape)).argmax(1)
    t0 = time.time()
    clf = TabPFNClassifier(device="cpu")
    clf.fit(X[:n_train], y[:n_train])
    t1 = time.time()
    proba = clf.predict_proba(X[n_train:])
    t2 = time.time()
    acc = float((proba.argmax(1) == y[n_train:]).mean())
    path = getattr(clf, "model_path", None)
    print(
        f"[preflight] TabPFN timing: n_train={n_train} n_test={n_test} n_features={n_features} "
        f"fit={t1 - t0:.1f}s predict={t2 - t1:.1f}s total={t2 - t0:.1f}s acc={acc:.3f} "
        f"n_estimators={clf.n_estimators} model_path={path}"
    )


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
