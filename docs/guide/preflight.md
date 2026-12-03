# preflight

`scripts/preflight.py` · Check data and TabPFN are reachable · 2 definitions explained · [back to the guide](README.md)

A check to run once on a new machine, before anything else (`make preflight`). The project
depends on two things from the internet: the open match data, fetched by kloppy, and the weights
of TabPFN, a pretrained neural network for classifying tables, which also needs a licence check
with its provider. This script tries the smallest possible version of both and prints one line
each. If either line is missing, the later stages will fail for the same reason, and finding
that out here costs seconds, not hours.

The script takes one optional argument: `data` runs [`check_data`](#check-data) only, `tabpfn` runs
[`check_tabpfn`](#check-tabpfn) only, `all` (the default) runs both.

```bash
.venv/bin/python scripts/preflight.py all
```

Neither function is run in this document, because both need the network.

## Contents

- [`check_data`](#check-data) · function
- [`check_tabpfn`](#check-tabpfn) · function

---

<a id="check-data"></a>

## `check_data`

*function* · [`preflight.py:10`](../../scripts/preflight.py#L10)

```python
def check_data(match_id: str = "J03WPY") -> None:
```

Checks that the match data can be reached and parsed. It asks kloppy for the first 2,000
tracking frames of one match (80 s of play, which keeps the parse short) and for the full event
feed of the same match, then prints how many frames and events arrived, the frame rate, and the
time taken. Any failure (no network, blocked host, changed data format) surfaces as an exception.

Not run here because it downloads:

Shown, not executed:

```python
import sys
sys.path.insert(0, "scripts")
from preflight import check_data

check_data()            # match J03WPY by default
check_data("J03WMX")
```

It prints one line of this form (illustrative; the seconds vary):

```text
[preflight] kloppy OK: match J03WPY: 2000 tracking frames (limit=2000) at 25.0 fps, 1572 events, 21.4s
```

**Used by:** the script's own `__main__` block, reached through `make preflight`.

---

<a id="check-tabpfn"></a>

## `check_tabpfn`

*function* · [`preflight.py:23`](../../scripts/preflight.py#L23)

```python
def check_tabpfn(n_rows: int = 200, n_features: int = 30) -> None:
```

Checks that TabPFN can be loaded and used on the CPU. It builds a small random table, fits a
`TabPFNClassifier` on the first half, predicts the second half, and prints the TabPFN version,
the time taken and the accuracy. The first call downloads the model weights and contacts the
licence server, so this is where a missing token or a blocked host shows up.

The table is made so that there is something to learn: 30 columns of random numbers, and a
label that depends on the first three columns. The block below copies those three lines to show
what the classifier is given:

```python
import numpy as np

n_rows, n_features = 200, 30
rng = np.random.default_rng(0)                       # copy of the first lines of check_tabpfn
X = rng.normal(size=(n_rows, n_features))
y = (X[:, 0] + X[:, 1] > 0).astype(int) + (X[:, 2] > 1).astype(int)

print("X:", X.shape, " first row, first four columns:", X[0, :4].round(2))
print("y of the first 12 rows:", y[:12])
print("rows per class 0, 1, 2:", np.bincount(y))
print("training rows:", n_rows // 2, " test rows:", n_rows - n_rows // 2)
```

Output:

```text
X: (200, 30)  first row, first four columns: [ 0.13 -0.13  0.64  0.1 ]
y of the first 12 rows: [0 0 1 1 1 0 0 1 1 1 1 0]
rows per class 0, 1, 2: [87 95 18]
training rows: 100  test rows: 100
```

The label is 0, 1 or 2: one point when column 0 plus column 1 is positive, one more when
column 2 is above 1. The fit itself is not run here because it needs the weights and the
licence server:

Shown, not executed:

```python
import sys
sys.path.insert(0, "scripts")
from preflight import check_tabpfn

check_tabpfn()                      # 200 rows, 30 features
```

It prints one line of this form (illustrative; 16.5 s was measured on the project machine
including the weight download, the accuracy is whatever the fit achieves):

```text
[preflight] TabPFN OK: version 10.3.0, fit+predict on 200 random rows (30 features, 3 classes) in 16.5s, acc=0.9
```

**Used by:** the script's own `__main__` block, reached through `make preflight`.
