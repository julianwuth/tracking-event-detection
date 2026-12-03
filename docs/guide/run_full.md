# run_full

`scripts/run_full.sh` · Run all experiment stages in order · 1 definition explained · [back to the guide](README.md)

The script behind `make experiments`. It runs all model experiments, which take about five hours
on four CPU cores, in an order chosen so that a complete set of result files exists as early as
possible and is then refined. Every stage is one call of
`python -m tracking_events.run_experiments --stage <name>`. Every stage also ends by rewriting
`results/*.json` from whatever is finished so far.

*LOMO* below means leave-one-match-out: each of the seven matches is predicted by models trained
on the other six. A *learning curve* trains on growing subsets and is repeated with different
held-out matches; the number of repetitions is `--repeats`.

| Step | Command | What it produces | Time planned |
| --- | --- | --- | --- |
| 1 | `--stage lomo` | LOMO of rules, XGBoost and TabPFN on the primary labels | about 20 min |
| 2a, 2b | `--stage curve_rows --repeats 3`, `--stage curve_matches --repeats 3` | Learning curves by number of rows and by number of matches, 3 repeats each | about 65 min |
| 3 | `--stage rawclock` | LOMO again on the second label variant (`rawclock`) | about 20 min |
| 4 | `--stage tabpfn_full` | LOMO of TabPFN without its 3,000-row cap | about 50 min |
| 5a, 5b | the curve stages with `--repeats 10` | The curves extended to 10 repeats; the first 3 are reused | about 150 min |
| final | `--stage report --repeats 10` | Result files rebuilt once more; fits nothing | seconds |

Other points:

- `set -euo pipefail` stops the script at the first failing stage.
- The Python interpreter is `.venv/bin/python` unless the environment variable `PY` says
  otherwise (`make experiments` passes it).
- After each step an empty marker file is created, `logs/.done_lomo`, `logs/.done_curves3`,
  `logs/.done_rawclock`, `logs/.done_tabpfn_full`, `logs/.done_curves10`, `logs/.done_all`, so
  the progress of a long run can be seen with `ls -a logs`.
- The script can be started again after an interruption. Finished folds and curve points are
  cached under `results/cache/` by the experiment runner and are skipped.

```bash
scripts/run_full.sh                       # from the repository root
PY=python3 scripts/run_full.sh            # with another interpreter
```

## Contents

- [`stamp`](#stamp) · function

---

<a id="stamp"></a>

## `stamp`

*function* · [`run_full.sh:17`](../../scripts/run_full.sh#L17)

The script's only shell function. It prints a progress line: the tag `[run_full]`, the current
UTC time, and whatever text it was given. It is called before every stage, so the log shows when
each stage started.

```bash
stamp() { echo "[run_full] $(date -u +%H:%M:%S) $*"; }

stamp "stage 1: lomo";   $RUN --stage lomo;   touch logs/.done_lomo
```

`$*` stands for all arguments of the call, and `date -u +%H:%M:%S` prints the time as hours,
minutes and seconds. The block below runs a copy of the function in bash and replaces the time
with a placeholder so that the output is the same on every run:

```python
import re
import subprocess

script = '''
stamp() { echo "[run_full] $(date -u +%H:%M:%S) $*"; }
stamp "stage 1: lomo"
stamp all stages finished
'''
out = subprocess.run(["bash", "-c", script], capture_output=True, text=True).stdout
print(re.sub(r"\d\d:\d\d:\d\d", "HH:MM:SS", out).strip())
```

Output:

```text
[run_full] HH:MM:SS stage 1: lomo
[run_full] HH:MM:SS all stages finished
```

**Used by:** every line of `scripts/run_full.sh` below its definition.
