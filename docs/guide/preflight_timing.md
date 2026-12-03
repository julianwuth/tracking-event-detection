# preflight_timing

`scripts/preflight_timing.py` · Time TabPFN on CPU · 1 definition explained · [back to the guide](README.md)

A probe that answers one planning question: how long does TabPFN take on a CPU at the table
sizes of this project? TabPFN does not train in the usual sense. It reads the whole training
table as *context* each time it predicts, so its cost grows with the number of training rows
plus test rows. Before the experiments were designed, this script was run at a few sizes to
decide how many rows TabPFN may be given (the project settled on a cap of 3,000 context rows).

It is run by hand with two numbers, the training rows and the test rows:

```bash
.venv/bin/python scripts/preflight_timing.py 3000 3000
```

Times measured on the project machine (4 CPU cores, 30 features, 4 classes), from `NOTES.md`:

| Training rows | Test rows | Fit and predict |
| --- | --- | --- |
| 1,000 | 1,000 | 32 s |
| 3,000 | 3,000 | 108 s |
| 10,000 | 3,000 | 287 s (another job was running) |

That is roughly 20 ms per row, training and test rows counted together.

## Contents

- [`main`](#main) · function

---

<a id="main"></a>

## `main`

*function* · [`preflight_timing.py:11`](../../scripts/preflight_timing.py#L11)

```python
def main(n_train: int, n_test: int, n_features: int = 30) -> None:
```

Times one TabPFN fit and one prediction on a random table of the requested size and prints the
result in one line: the two times, their sum, the accuracy, the number of ensemble members
TabPFN used (`n_estimators`) and the path of the weights file.

**Inputs:** `n_train` and `n_test` (numbers of rows), `n_features` (default 30).

**How it works**

1. Draw `n_train + n_test` rows of standard normal numbers.
2. Make a 4-class label with learnable structure. Each class gets a score computed from a few
   columns. Random noise is added to the scores, and the class with the highest noisy score is
   the label. The noise keeps the task from being trivially separable.
3. Fit on the first `n_train` rows, predict the rest, and take the times around both calls.

The block copies the lines of step 1 and 2 to show the table. The fit is not run here:

```python
import numpy as np

n_train, n_test, n_features = 100, 100, 30
rng = np.random.default_rng(0)                       # copy of the first lines of main
X = rng.normal(size=(n_train + n_test, n_features))
logits = np.stack([X[:, 0], X[:, 1] + X[:, 2], X[:, 3] * X[:, 4], -X[:, 0]], axis=1)
y = (logits + rng.gumbel(size=logits.shape)).argmax(1)

print("X:", X.shape, " class scores:", logits.shape)
print("scores of row 0:", logits[0].round(2), "-> label", y[0])
print("rows per class :", np.bincount(y, minlength=4))
```

Output:

```text
X: (200, 30)  class scores: (200, 4)
scores of row 0: [ 0.13  0.51 -0.06 -0.13] -> label 3
rows per class : [55 42 44 59]
```

In row 0 the label is the class with the highest score after the noise was added, which need
not be the highest score printed.

Shown, not executed:

```python
import sys
sys.path.insert(0, "scripts")
from preflight_timing import main      # importing it loads tabpfn

main(1000, 1000)
```

It prints one line of this form (illustrative):

```text
[preflight] TabPFN timing: n_train=1000 n_test=1000 n_features=30 fit=0.6s predict=31.4s total=32.0s acc=0.5 n_estimators=8 model_path=auto
```

**Used by:** the script's own `__main__` block. Nothing in the pipeline calls it.
