"""P7 README tables: every result number in README.md is rendered here from results/*.json.

    python -m tracking_events.readme_tables [--readme README.md] [--results-dir results] [--check]

``make readme`` runs it. README.md holds marked regions::

    <!-- BEGIN GENERATED: lomo_table -->
    ...
    <!-- END GENERATED: lomo_table -->

Each region is rewritten in place from the result files; everything outside the
markers is left byte for byte as it is. ``--check`` writes nothing and exits 1 if
any region is out of date (it names them). A block name in ``BLOCKS`` without a
marker in the README, or a marker for an unknown block, is reported and also
exits 1; malformed markers (unclosed, duplicated) exit 2.

Rules the blocks follow
-----------------------
* Numbers are read from the JSON files, never typed in. Rendering is deterministic
  (no clock, no randomness), and no timestamp of the run is shown.
* The ``summary`` block at the top of the README is the short version: the setup in a few
  bullets, one table of end-to-end F1 (point estimates only) and one-line takeaways, each
  worded by an explicit rule (see ``summary_lines``). The ``headline`` block below it
  carries the intervals and the paired comparisons.
* Partial results are visibly partial: a model or stage that has not run renders
  as "not yet run", a model with missing folds as "running: k of 7 folds", and the
  learning-curve block states how many of the planned repeats it is based on.
* Learning curves use only the repeats that are complete (every planned size)
  for every model compared, the same rule as ``visualize.select_complete_repeats``.
  The JSON's own ``summary`` / ``paired_tabpfn_minus_xgboost`` entries are quoted
  only where they cover exactly those repeats (same count); otherwise the means and
  differences are computed here from the per-repeat ``rows``.
* Repeats that coincide (``duplicate_repeats``: identical per-repeat records for every
  model at one size, e.g. two repeats holding out the same match at the full-data size)
  are disclosed in a footnote under the learning-curve table, and repeats won are counted
  on distinct splits there and in the headline (``CurveStats.paired_distinct``). Means and
  stds stay as stored, over every repeat; the footnote says so.
* The ``headline`` sentences are chosen by explicit rules (see ``headline_lines``):
  "no clear difference" and "ahead by" are only ever produced from a paired record
  (paired 95% interval contains 0, or not); a pair without a paired record is
  "not compared as a pair" with the marginal-interval overlap stated. A paired interval
  is printed in the orientation of the model named as ahead (``paired_sentence``).
  The pass bullet names the best model by point estimate, its gap to the second-best
  model (or that they are level), and lists every learned model; when the rule baseline
  is best the learned models are still listed (``pass_headline``). "Other" is
  "essentially undetected by the learned models" when every learned model's end-to-end
  recall for it is below 0.1 (``other_headline``). Learning-curve sizes are classed as
  higher / lower / level by the sign of the mean difference rounded to 3 decimals; a
  clean switch is worded "up to ... / from ... on", any other pattern lists the sizes,
  and the TabPFN context cap is always named (``data_efficiency_line``).
* The variants block states which model scores highest per metric on each label variant
  (point estimates to 3 decimals) and says the ranking reverses on ``rawclock`` only
  when the rule baseline leads on every metric there, "partly reverses" when it leads
  on some (``ranking_sentence``).

Source files (all under ``--results-dir``): ``lomo_metrics.json``,
``learning_curve.json``, ``error_analysis.json``, ``run_config.json``,
``candidate_recall.json``, ``data_summary.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PLAN_REPEATS = 10  # PLAN.md: learning curve repeated over 10 random draws
N_MATCHES = 7
CORE_MODELS: tuple[str, ...] = ("rules", "xgboost", "tabpfn")
LOMO_MODELS: tuple[str, ...] = ("rules", "xgboost", "tabpfn", "tabpfn_full")
SHORT_LABELS: dict[str, str] = {
    "rules": "Rules",
    "xgboost": "XGBoost",
    "tabpfn": "TabPFN",
    "tabpfn_full": "TabPFN (full context)",
}
DEFAULT_CAP = 3000
CURVES: tuple[str, ...] = ("rows", "matches")
REACH_SHARE = 0.95  # "reaches 95% of its own best mean macro F1"

RESULT_FILES: dict[str, str] = {
    "lomo": "lomo_metrics.json",
    "curve": "learning_curve.json",
    "errors": "error_analysis.json",
    "config": "run_config.json",
    "recall": "candidate_recall.json",
    "data": "data_summary.json",
}

BEGIN_RE = re.compile(r"<!-- BEGIN GENERATED: ([A-Za-z0-9_]+) -->")
END_FMT = "<!-- END GENERATED: {name} -->"
BEGIN_FMT = "<!-- BEGIN GENERATED: {name} -->"

Json = dict[str, Any]


# ---------------------------------------------------------------------------
# loading and small helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Results:
    """The parsed result files; a file that does not exist is ``None``."""

    files: Mapping[str, Json | None]

    def get(self, key: str) -> Json | None:
        return self.files.get(key)


def load_results(results_dir: Path) -> Results:
    files: dict[str, Json | None] = {}
    for key, name in RESULT_FILES.items():
        path = results_dir / name
        files[key] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return Results(files)


def _get(d: Any, *keys: Any, default: Any = None) -> Any:
    for k in keys:
        in_map = isinstance(d, Mapping) and k in d
        in_list = isinstance(d, list) and isinstance(k, int) and -len(d) <= k < len(d)
        if in_map or in_list:
            d = d[k]
        else:
            return default
    return d


def _num(x: Any) -> float | None:
    if isinstance(x, bool) or x is None:
        return None
    if isinstance(x, int | float) and math.isfinite(float(x)):
        return float(x)
    return None


def fmt(x: Any, digits: int = 2) -> str:
    v = _num(x)
    return "n/a" if v is None else f"{v:.{digits}f}"


def fmt_signed(x: Any, digits: int = 3) -> str:
    v = _num(x)
    if v is None:
        return "n/a"
    if round(v, digits) == 0:
        return f"{0:.{digits}f}"
    return f"{v:+.{digits}f}"


def fmt_ci(ci: Any, digits: int = 2, signed: bool = False) -> str:
    if not isinstance(ci, Sequence) or len(ci) != 2 or any(_num(c) is None for c in ci):
        return ""
    f = (lambda c: fmt_signed(c, digits)) if signed else (lambda c: fmt(c, digits))
    return f"[{f(ci[0])}, {f(ci[1])}]"


def fmt_val_ci(x: Any, ci: Any, digits: int = 2) -> str:
    s = fmt(x, digits)
    c = fmt_ci(ci, digits)
    return f"{s} {c}" if c else s


def pct(x: Any, digits: int = 1) -> str:
    v = _num(x)
    return "n/a" if v is None else f"{100 * v:.{digits}f}%"


def fmt_int(x: Any) -> str:
    v = _num(x)
    return "n/a" if v is None else f"{round(v):,}"


def fmt_seconds(x: Any) -> str:
    v = _num(x)
    if v is None:
        return "n/a"
    if v < 120:
        return f"{v:.0f} s"
    if v < 2 * 3600:
        return f"{v / 60:.0f} min"
    return f"{v / 3600:.1f} h"


def table(header: Sequence[str], rows: Sequence[Sequence[str]], align: str = "") -> list[str]:
    """Markdown table; ``align`` has one char per column, 'l' or 'r' (default: 'l' then 'r')."""
    if not align:
        align = "l" + "r" * (len(header) - 1)
    sep = ["---:" if a == "r" else "---" for a in align]
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join(sep) + " |"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return out


def _missing_file(name: str) -> str:
    return f"*Not yet available: `results/{name}` does not exist.*"


def _cap(res: Results) -> int:
    cap = _get(res.get("config"), "tabpfn", "context_cap")
    if cap is None:
        cap = _get(res.get("curve"), "tabpfn_context_cap")
    return int(cap) if isinstance(cap, int) and not isinstance(cap, bool) else DEFAULT_CAP


def model_label(name: str, cap: int = DEFAULT_CAP) -> str:
    if name == "tabpfn":
        return f"TabPFN ({cap:,}-row context)"
    return SHORT_LABELS.get(name, name)


def _join(items: Sequence[str]) -> str:
    items = list(items)
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " and " + items[-1]


# ---------------------------------------------------------------------------
# LOMO helpers
# ---------------------------------------------------------------------------


def lomo_variant(res: Results, variant: str) -> Json | None:
    v = _get(res.get("lomo"), "variants", variant)
    return v if isinstance(v, Mapping) else None


def model_state(vblock: Json | None, name: str) -> tuple[str, Json | None]:
    """('absent' | 'partial' | 'complete', model block)."""
    m = _get(vblock, "models", name)
    if not isinstance(m, Mapping):
        return "absent", None
    if m.get("complete") and not m.get("folds_missing"):
        return "complete", m
    return "partial", m


def _state_cell(state: str, m: Json | None) -> str:
    if state == "absent":
        return "not yet run"
    done = _get(m, "n_folds_done", default=0)
    total = done + len(_get(m, "folds_missing", default=[]) or [])
    return f"running: {done} of {total or N_MATCHES} folds"


def _class_f1(m: Json, level: str, cls: str | None) -> tuple[Any, Any]:
    if cls is None:
        return _get(m, level, "macro_f1"), _get(m, level, "macro_f1_ci95")
    return (_get(m, level, "per_class", cls, "f1"), _get(m, level, "per_class", cls, "f1_ci95"))


def _status_note(vblock: Json | None, models: Sequence[str], cap: int) -> str:
    absent, partial = [], []
    for name in models:
        state, m = model_state(vblock, name)
        if state == "absent":
            absent.append(model_label(name, cap))
        elif state == "partial":
            partial.append(f"{model_label(name, cap)} ({_state_cell(state, m)})")
    parts = []
    if absent:
        parts.append(f"not yet run: {_join(absent)}")
    if partial:
        parts.append(f"incomplete: {_join(partial)}")
    if not parts:
        return f"*Complete: every model listed has all {N_MATCHES} folds.*"
    return "*Partial results; " + "; ".join(parts) + ".*"


# ---------------------------------------------------------------------------
# learning-curve statistics (complete, common repeats only)
# ---------------------------------------------------------------------------


@dataclass
class CurveStats:
    curve: str
    sizes: list[int | None]
    planned: int
    models: list[str] = field(default_factory=list)  # models with >= 1 complete repeat
    repeats: list[int] = field(default_factory=list)  # repeats complete for all of them
    notes: list[str] = field(default_factory=list)
    macro: dict[tuple[str, int | None], tuple[float, float | None]] = field(default_factory=dict)
    pass_f1: dict[tuple[str, int | None], tuple[float, float | None]] = field(
        default_factory=dict
    )
    rows_mean: dict[int | None, float] = field(default_factory=dict)
    # size -> (mean difference TabPFN minus XGBoost, TabPFN wins, n repeats, std or None)
    paired: dict[int | None, tuple[float, int, int, float | None]] = field(default_factory=dict)
    # the same for pass F1, always computed from the per-repeat rows
    paired_pass: dict[int | None, tuple[float, int, int, float | None]] = field(
        default_factory=dict
    )
    sources: list[str] = field(default_factory=list)
    # size -> [(repeat, earlier repeat it coincides with)], only sizes with such repeats
    duplicates: dict[int | None, list[tuple[int, int]]] = field(default_factory=dict)
    # size -> (TabPFN wins over XGBoost on the distinct splits, or None when the file does not
    # decide it; number of distinct splits); only sizes in ``duplicates``
    paired_distinct: dict[int | None, tuple[int | None, int]] = field(default_factory=dict)


# Per-repeat fields that describe the run rather than the split or its result. A repeat
# coincides with an earlier one when every *other* field of its record (held-out match
# ``test_match``, ``n_test_rows``, training size ``n_train_rows`` / ``n_train_matches`` /
# ``n_train_rows_requested``, ``seed``, ``model_cache_name`` and every stored score:
# ``macro_f1``, the four per-class F1s, ``accuracy``) is identical, for every model. The
# rows do not list the training matches or row ids, so this is the strongest identity the
# file carries; ``fit_seconds`` is wall time and differs between identical fits.
RUN_ONLY_FIELDS: frozenset[str] = frozenset({"repeat", "fit_seconds"})


def _record_identity(row: Json) -> tuple[tuple[str, str], ...]:
    return tuple(sorted(
        (str(k), json.dumps(v, sort_keys=True)) for k, v in row.items() if k not in RUN_ONLY_FIELDS
    ))


def duplicate_repeats(
    records: Mapping[str, Mapping[int, Json]], repeats: Sequence[int]
) -> list[tuple[int, int]]:
    """(repeat, earlier repeat) pairs whose records are identical for every model.

    ``records[model][repeat]`` is the per-repeat record of one curve and size. Each later
    repeat is paired with the first repeat it coincides with.
    """
    models = sorted(records)
    seen: dict[tuple[tuple[tuple[str, str], ...], ...], int] = {}
    out: list[tuple[int, int]] = []
    for rep in sorted(repeats):
        if not models or any(rep not in records[m] for m in models):
            continue
        key = tuple(_record_identity(records[m][rep]) for m in models)
        if key in seen:
            out.append((rep, seen[key]))
        else:
            seen[key] = rep
    return out


def _mean_std(values: Sequence[float]) -> tuple[float, float | None]:
    mean = statistics.fmean(values)
    std = statistics.stdev(values) if len(values) > 1 else None
    return mean, std


def _row_size(row: Json, curve: str) -> int | None:
    if "size" in row:
        s = row["size"]
    elif curve == "matches":
        s = row.get("n_train_matches")
    else:
        s = row.get("n_train_rows_requested")
    return None if s is None else int(s)


def curve_stats(res: Results, curve: str, variant: str = "synced") -> CurveStats | None:
    """Per-size statistics on the repeats complete for every compared model."""
    lc = res.get("curve")
    if lc is None:
        return None
    sizes_raw = _get(lc, "sizes", curve, default=[]) or []
    sizes: list[int | None] = [None if s is None else int(s) for s in sizes_raw]
    planned = max(int(_get(lc, "repeats_planned", default=0) or 0), PLAN_REPEATS)
    st = CurveStats(curve=curve, sizes=sizes, planned=planned)
    vb = _get(lc, "variants", variant)
    rows = [r for r in (_get(vb, "rows", default=[]) or []) if r.get("curve") == curve]
    want = set(sizes)
    by_model: dict[str, dict[int, dict[int | None, Json]]] = {}
    for r in rows:
        by_model.setdefault(str(r.get("model")), {}).setdefault(int(r["repeat"]), {})[
            _row_size(r, curve)
        ] = r
    complete: dict[str, set[int]] = {}
    for m in CORE_MODELS:
        reps = by_model.get(m, {})
        done = {rep for rep, pts in reps.items() if want and want <= set(pts)}
        if done:
            complete[m] = done
        elif reps:
            st.notes.append(f"{SHORT_LABELS[m]}: no complete repeat yet")
        else:
            st.notes.append(f"{SHORT_LABELS[m]}: not yet run")
    st.models = [m for m in CORE_MODELS if m in complete]
    st.repeats = sorted(set.intersection(*complete.values())) if complete else []
    n = len(st.repeats)
    if not n:
        return st
    summary = {
        (s.get("model"), s.get("curve"), s.get("size")): s
        for s in (_get(vb, "summary", default=[]) or [])
    }
    paired_json = {
        (p.get("curve"), p.get("size")): p
        for p in (_get(vb, "paired_tabpfn_minus_xgboost", default=[]) or [])
    }
    used_summary = used_paired = computed = False
    for size in sizes:
        for m in st.models:
            pts = [by_model[m][rep][size] for rep in st.repeats]
            srec = summary.get((m, curve, size))
            if (
                srec is not None
                and srec.get("n") == n
                and _num(srec.get("macro_f1_mean")) is not None
            ):
                std = _num(srec.get("macro_f1_std"))
                st.macro[(m, size)] = (float(srec["macro_f1_mean"]), std if n > 1 else None)
                used_summary = True
            else:
                st.macro[(m, size)] = _mean_std([float(p["macro_f1"]) for p in pts])
                computed = True
            st.pass_f1[(m, size)] = _mean_std([float(p["f1_pass"]) for p in pts])
        first = st.models[0]
        st.rows_mean[size] = statistics.fmean(
            float(by_model[first][rep][size]["n_train_rows"]) for rep in st.repeats
        )
        dups = duplicate_repeats(
            {m: {rep: by_model[m][rep][size] for rep in st.repeats} for m in st.models},
            st.repeats,
        )
        if dups:
            st.duplicates[size] = dups
        wins_from_json = False
        if {"tabpfn", "xgboost"} <= set(st.models):
            prec = paired_json.get((curve, size))
            if prec is not None and prec.get("n_repeats") == n and _num(prec.get("diff_mean")) is not None:
                st.paired[size] = (
                    float(prec["diff_mean"]),
                    int(prec.get("n_tabpfn_wins", 0)),
                    n,
                    _num(prec.get("diff_std")),
                )
                used_paired = True
                wins_from_json = True
            else:
                diffs = [
                    float(by_model["tabpfn"][rep][size]["macro_f1"])
                    - float(by_model["xgboost"][rep][size]["macro_f1"])
                    for rep in st.repeats
                ]
                mean, std = _mean_std(diffs)
                st.paired[size] = (mean, sum(d > 0 for d in diffs), n, std)
                computed = True
            pdiffs = [
                float(by_model["tabpfn"][rep][size]["f1_pass"])
                - float(by_model["xgboost"][rep][size]["f1_pass"])
                for rep in st.repeats
            ]
            pmean, pstd = _mean_std(pdiffs)
            st.paired_pass[size] = (pmean, sum(d > 0 for d in pdiffs), n, pstd)
            if dups:
                st.paired_distinct[size] = _distinct_wins(
                    by_model, size, st.paired[size][1], n, [d for d, _ in dups], wins_from_json
                )
    if used_summary or used_paired:
        st.sources.append(
            "macro F1 from the file's `summary` / `paired_tabpfn_minus_xgboost` entries, which "
            "cover exactly these repeats"
        )
    if computed:
        st.sources.append("macro F1 computed from the per-repeat `rows`")
    st.sources.append("pass F1 computed from the per-repeat `rows`")
    return st


def _distinct_wins(
    by_model: Mapping[str, Mapping[int, Mapping[int | None, Json]]],
    size: int | None,
    wins: int,
    n: int,
    dropped: Sequence[int],
    wins_from_json: bool,
) -> tuple[int | None, int]:
    """TabPFN wins over XGBoost on the distinct splits of one size, and their number.

    The stored count (``wins`` of ``n``, from ``paired_tabpfn_minus_xgboost`` when
    ``wins_from_json``, else counted here as ``difference > 0`` on the 4-decimal ``rows``)
    minus the wins among the ``dropped`` repeats, which repeat an earlier split. The file
    stores only counts at full precision, so a dropped repeat's outcome is read from the
    4-decimal ``rows``: rounding preserves order, so a strict difference there is the
    full-precision outcome, but a tie there does not decide the stored count, and then
    the wins are None (not derivable).
    """
    dropped_wins = 0
    for rep in dropped:
        tab = float(by_model["tabpfn"][rep][size]["macro_f1"])
        xgb = float(by_model["xgboost"][rep][size]["macro_f1"])
        if tab > xgb:
            dropped_wins += 1
        elif tab == xgb and wins_from_json:
            return None, n - len(dropped)
    return wins - dropped_wins, n - len(dropped)


def split_counts(st: CurveStats, size: int | None) -> tuple[int, int]:
    """TabPFN wins and number of splits at one size, each distinct split counted once
    where the file decides it, else every repeat (see ``paired_distinct``)."""
    distinct = st.paired_distinct.get(size)
    if distinct is not None and distinct[0] is not None:
        return distinct[0], distinct[1]
    return st.paired[size][1], st.paired[size][2]


@dataclass(frozen=True)
class SplitCounts:
    """TabPFN vs XGBoost repeats won at one learning-curve size, as the README table shows it."""

    wins: int  # each distinct split once where the file decides it (``split_counts``)
    n: int  # splits counted in ``wins``
    n_repeats: int  # repeats behind the stored means (all of them, coinciding ones included)
    n_coinciding: int  # repeats that repeat an earlier split (0: none)
    decided: bool  # False: coinciding repeats whose outcome the stored scores do not decide


def curve_split_counts(
    curve_json: Json | None, curve: str, variant: str = "synced"
) -> dict[int | None, SplitCounts]:
    """Per size of one curve of ``learning_curve.json``: the repeats-won counts of the README's
    learning-curve table (same repeats, same duplicate rule), for figures to reuse."""
    st = curve_stats(Results({"curve": curve_json}), curve, variant)
    if st is None:
        return {}
    out: dict[int | None, SplitCounts] = {}
    for size, rec in st.paired.items():
        wins, n = split_counts(st, size)
        distinct = st.paired_distinct.get(size)
        out[size] = SplitCounts(
            wins=wins, n=n, n_repeats=rec[2], n_coinciding=len(st.duplicates.get(size, [])),
            decided=distinct is None or distinct[0] is not None,
        )
    return out


def curve_coinciding_repeats(
    curve_json: Json | None, curve: str, variant: str = "synced"
) -> dict[int | None, list[tuple[int, int]]]:
    """Per size of one curve: (repeat, earlier repeat it coincides with), as in the README's
    learning-curve footnote; sizes without coinciding repeats are left out."""
    st = curve_stats(Results({"curve": curve_json}), curve, variant)
    return {} if st is None else {s: list(d) for s, d in st.duplicates.items()}


def _int_list(values: Sequence[int]) -> str:
    return _join([str(v) for v in values])


def duplicate_note(st: CurveStats, size: int | None, tab: str) -> str:
    """One footnote sentence on the coinciding repeats of one size (see ``duplicate_repeats``)."""
    dups = st.duplicates[size]
    later, earlier = [d for d, _ in dups], [e for _, e in dups]
    many = len(dups) > 1
    subj = f"repeats {_int_list(later)}" if many else f"repeat {later[0]}"
    obj = f"repeats {_int_list(earlier)}" if many else f"repeat {earlier[0]}"
    verb = "coincide" if many else "coincides"
    n = len(st.repeats)
    n_distinct = n - len(dups)
    text = (
        f"At {size_label(st.curve, size)}, {subj} {verb} with {obj}"
        f"{' respectively' if many else ''} (identical held-out match, training size and "
        f"stored scores for every model), so this size has {n_distinct} distinct splits"
    )
    distinct = st.paired_distinct.get(size)
    if distinct is not None:
        if distinct[0] is not None:
            text += f"; {tab} wins {distinct[0]} of the {distinct[1]} distinct splits"
        else:
            text += (f"; whether {tab} wins the repeated "
                     f"split{'s' if many else ''} is not decided by the stored scores (the "
                     f"rounded scores tie), so repeats won count all {n} repeats")
    repeated = f"{len(dups)} repeated splits" if many else "repeated split"
    return (
        text + f". The means ± std in that row are over all {n} repeats and so include the "
        f"{repeated}."
    )


def size_label(curve: str, size: int | None, rows_mean: float | None = None) -> str:
    if curve == "matches":
        return f"{size} match" if size == 1 else f"{size} matches"
    if size is None:
        return "all rows" if rows_mean is None else f"all ({fmt_int(rows_mean)} rows)"
    return f"{size:,} rows"


def reach_size(st: CurveStats, model: str, share: float = REACH_SHARE) -> int | None | str:
    """Smallest size whose mean macro F1 is >= share x the model's best mean ('none' if absent)."""
    means = [(s, st.macro[(model, s)][0]) for s in st.sizes if (model, s) in st.macro]
    if not means:
        return "none"
    best = max(m for _, m in means)
    for s, m in means:
        if m >= share * best:
            return s
    return "none"


def compare_sizes(st: CurveStats, metric: str = "macro") -> dict[str, list[int | None]]:
    """Sizes where TabPFN's mean macro (or pass) F1 is above / below / level with XGBoost's."""
    paired = st.paired if metric == "macro" else st.paired_pass
    out: dict[str, list[int | None]] = {"above": [], "below": [], "level": []}
    for s in st.sizes:
        if s not in paired:
            continue
        d = round(paired[s][0], 3)
        out["above" if d > 0 else "below" if d < 0 else "level"].append(s)
    return out


# ---------------------------------------------------------------------------
# blocks
# ---------------------------------------------------------------------------


def _paired_verdict(rec: Any) -> str | None:
    """'none' if the 95% interval contains 0, 'a' / 'b' for the model ahead; None if absent."""
    if not isinstance(rec, Mapping):
        return None
    ci = rec.get("ci95")
    d = _num(rec.get("difference"))
    if d is None or not isinstance(ci, Sequence) or len(ci) != 2:
        return None
    lo, hi = _num(ci[0]), _num(ci[1])
    if lo is None or hi is None:
        return None
    if lo <= 0 <= hi:
        return "none"
    return "a" if d > 0 else "b"


# paired block key -> (first model, second model): difference = first minus second
PAIRED_MODELS: dict[str, tuple[str, str]] = {
    "tabpfn_minus_xgboost": ("tabpfn", "xgboost"),
    "tabpfn_full_minus_tabpfn": ("tabpfn_full", "tabpfn"),
    "tabpfn_full_minus_xgboost": ("tabpfn_full", "xgboost"),
}
PAIR_SHORT: dict[str, tuple[str, str]] = {
    "tabpfn_minus_xgboost": ("TabPFN", "XGBoost"),
    "tabpfn_full_minus_tabpfn": ("full context", "capped"),
    "tabpfn_full_minus_xgboost": ("full context", "XGBoost"),
}

PAIRED_METRICS: tuple[tuple[str, str], ...] = (
    ("end_to_end_pass_f1", "end-to-end pass F1"),
    ("end_to_end_macro_f1", "end-to-end macro F1"),
    ("candidate_pass_f1", "candidate-level pass F1"),
    ("candidate_macro_f1", "candidate-level macro F1"),
)


def _oriented_ci(ci: Any, flip: bool) -> Any:
    """The interval of ``a - b`` as an interval of ``b - a`` when ``flip`` (else unchanged)."""
    pair = _ci_pair(ci)
    if not flip or pair is None:
        return ci
    return [-pair[1], -pair[0]]


def _metric_group(labels: Sequence[str]) -> str:
    """Object of "no clear difference on ...": 'either macro F1' / 'either pass F1' for the
    two levels of one metric, else the metrics listed ('a', 'a and b', 'a, b and c')."""
    for metric in ("macro F1", "pass F1"):
        if sorted(labels) == sorted(lab for _, lab in PAIRED_METRICS if lab.endswith(metric)):
            return f"either {metric}"
    return _join(labels)


def paired_sentence(
    block: Json,
    a_label: str,
    b_label: str,
    a_short: str,
    b_short: str,
    brief: bool = False,
    show_folds: bool = True,
) -> str:
    """One sentence on a paired comparison, worded by the interval rule.

    Every metric whose paired 95% interval contains 0 is "no clear difference"; the others
    name the model ahead with the difference and its interval, both in the orientation of
    the model named (ahead minus behind, so positive). Metrics are grouped by
    verdict so the sentence stays short. ``brief`` drops the lead-in naming the comparison
    and the folds (for a second sentence about a pair already introduced); ``show_folds=False``
    leaves out how many held-out matches the pair shares.
    """
    verdicts = {k: _paired_verdict(block.get(k)) for k, _ in PAIRED_METRICS}
    present = [(k, lab) for k, lab in PAIRED_METRICS if verdicts[k] is not None]
    if not present:
        return f"{a_label} vs {b_label}: no paired comparison available yet."

    def dci(k: str) -> str:
        rec = block[k]
        return f"{fmt_signed(rec['difference'])} {fmt_ci(rec['ci95'], 3, signed=True)}"

    folds = block.get("folds") or []
    where = f"on the {len(folds)} held-out matches both have" if folds else "on the shared folds"
    lead_where = f" {where}" if show_folds else ""
    if all(verdicts[k] == "none" for k, _ in present):
        shown = present[0], present[-1]
        detail = "; ".join(f"{lab} {dci(k)}" for k, lab in dict(shown).items())
        return (
            f"{a_label} and {b_label} show no clear difference{lead_where}: the paired "
            f"95% interval of {a_short} minus {b_short} contains 0 for every metric ({detail})."
        )
    parts = []
    for side, short in (("a", a_short), ("b", b_short)):
        ahead = [(k, lab) for k, lab in present if verdicts[k] == side]
        if ahead:
            items = [
                f"{lab} by {fmt(abs(_num(block[k]['difference']) or 0.0), 3)} "
                f"{fmt_ci(_oriented_ci(block[k]['ci95'], side == 'b'), 3, signed=True)}"
                for k, lab in ahead
            ]
            parts.append(f"{short} {'is ' if brief else ''}ahead on {_join(items)}")
    level = [lab for k, lab in present if verdicts[k] == "none"]
    if level:
        parts.append(f"no clear difference on {_metric_group(level)}")
    if brief:
        return "; ".join(parts) + "."
    return f"{a_label} minus {b_label}, paired{lead_where}: " + "; ".join(parts) + "."


def _quality_word(f1: float) -> str:
    if f1 >= 0.8:
        return "well"
    if f1 >= 0.6:
        return "moderately well"
    return "poorly"


def _best_model(vblock: Json, level: str, cls: str) -> tuple[str, Json] | None:
    best: tuple[str, Json] | None = None
    best_f1 = -1.0
    for name in LOMO_MODELS:
        state, m = model_state(vblock, name)
        if state != "complete" or m is None:
            continue
        f1 = _num(_class_f1(m, level, cls)[0])
        if f1 is not None and f1 > best_f1:
            best, best_f1 = (name, m), f1
    return best


def _ci_pair(ci: Any) -> tuple[float, float] | None:
    if not isinstance(ci, Sequence) or len(ci) != 2:
        return None
    lo, hi = _num(ci[0]), _num(ci[1])
    return None if lo is None or hi is None else (lo, hi)


def intervals_overlap(a: Any, b: Any) -> bool | None:
    """True if two marginal 95% intervals overlap; None if either is missing."""
    pa, pb = _ci_pair(a), _ci_pair(b)
    if pa is None or pb is None:
        return None
    return pa[0] <= pb[1] and pb[0] <= pa[1]


def _paired_from(vb: Json, first: str, other: str) -> tuple[str, Json] | None:
    """(verdict from ``first``'s side, record) of the end-to-end pass F1 pair, if the JSON has it.

    The verdict is 'none' (interval contains 0), 'ahead' (first is ahead) or 'behind'; the
    record's difference and interval are flipped to read as ``first`` minus ``other``.
    """
    for key, (a, b) in PAIRED_MODELS.items():
        if {a, b} != {first, other}:
            continue
        rec = _get(vb, "paired", key, "end_to_end_pass_f1")
        v = _paired_verdict(rec)
        if v is None:
            return None
        rec = dict(rec)
        if a != first:
            ci = rec["ci95"]
            rec["difference"] = -float(rec["difference"])
            rec["ci95"] = [-float(ci[1]), -float(ci[0])]
            v = {"a": "b", "b": "a"}.get(v, v)
        return {"none": "none", "a": "ahead", "b": "behind"}[v], rec
    return None


def _pass_f1(m: Json) -> float:
    return _num(_class_f1(m, "end_to_end", "pass")[0]) or 0.0


def _pair_clause(vb: Json, best: str, other: str, overlap: bool, cap: int) -> str | None:
    """How ``best`` compares with ``other`` on end-to-end pass F1.

    "No clear difference" and "lead" come only from a paired record; without one the pair is
    "not compared as a pair" and the marginal-interval overlap is stated. Every printed
    interval is oriented as the model named first minus the other, so a lead is positive.
    Returns None for a non-overlapping pair without a paired record (the first sentence of
    the bullet already says it is below).
    """
    lab = model_label(other, cap)
    pr = _paired_from(vb, best, other)
    if pr is None:
        if not overlap:
            return None
        return f"not compared as a pair with {lab} (marginal intervals overlap)"
    v, rec = pr
    d = float(rec["difference"])
    if v == "none":
        dci = f"{fmt_signed(d)} {fmt_ci(rec['ci95'], 3, signed=True)}"
        return f"no clear difference from {lab} (paired difference {dci})"
    if v == "ahead":
        return f"paired lead over {lab} {fmt_signed(d)} {fmt_ci(rec['ci95'], 3, signed=True)}"
    flipped = _oriented_ci(rec["ci95"], True)
    return f"{lab} ahead when paired, by {fmt_signed(-d)} {fmt_ci(flipped, 3, signed=True)}"


def pass_headline(vb: Json, cap: int) -> str:
    """The pass bullet: the best model, its gap to the second-best, and every learned model.

    Rules (end-to-end pass F1, point estimates):
    * If the rule baseline is above every learned model (to 3 decimals) it is named as highest
      and the learned models are still listed with their scores.
    * Otherwise the best learned model leads the bullet. Learned models whose marginal 95%
      interval overlaps the best one's are listed with it; the others are named as below
      (marginal intervals do not overlap).
    * The gap is measured to the second-best model by point estimate; a gap that rounds to
      0.000 is reported as level, never as "highest by 0.000".
    * Each comparison is read from a paired record when the JSON has one ("paired lead",
      "no clear difference", or the other model ahead, see ``_pair_clause``); without one it
      is "not compared as a pair".
    """
    tol = _get(vb, "dataset", "tolerance_s")
    best = _best_model(vb, "end_to_end", "pass")
    if best is None:
        return "- Passes: no model has finished all folds yet."
    learned = [
        (n, mm) for n in LOMO_MODELS if n != "rules"
        for st_, mm in [model_state(vb, n)] if st_ == "complete" and mm is not None
    ]
    learned.sort(key=lambda t: -_pass_f1(t[1]))
    rules_state, rules = model_state(vb, "rules")
    rules_done = rules_state == "complete" and rules is not None
    top_f1 = max([_pass_f1(mm) for _, mm in learned] + ([_pass_f1(rules)] if rules_done and rules
                                                         is not None else []))
    lead = (
        f"- **Passes are detected {_quality_word(top_f1)}.** On labelled passes (`synced` "
        "labels: event-feed passes moved onto the named player's kick in the tracking; "
        f"tolerance {fmt(tol, 1)} s), "
    )

    def score(n: str, mm: Json) -> str:
        return f"{model_label(n, cap)} {fmt_val_ci(*_class_f1(mm, 'end_to_end', 'pass'))}"

    rules_best = rules_done and rules is not None and (
        not learned or round(_pass_f1(rules) - _pass_f1(learned[0][1]), 3) > 0
    )
    if rules_best and rules is not None:
        r_f1, r_ci = _class_f1(rules, "end_to_end", "pass")
        text = lead + f"the rule baseline scores highest, end-to-end F1 {fmt_val_ci(r_f1, r_ci)}"
        if learned:
            text += (f"; the learned model{'s' if len(learned) > 1 else ''} "
                     f"{'reach' if len(learned) > 1 else 'reaches'} "
                     + _join([score(n, mm) for n, mm in learned]))
        return text + "."
    name, m = learned[0]
    f1, ci = _class_f1(m, "end_to_end", "pass")
    others = learned[1:]
    rules_txt = f"; the rules reach {fmt(_class_f1(rules, 'end_to_end', 'pass')[0])}" if (
        rules_done and rules is not None) else ""
    if not others:
        return (
            lead + f"{model_label(name, cap)} reaches end-to-end F1 {fmt_val_ci(f1, ci)}{rules_txt}."
        )
    overlap = [
        (n, mm) for n, mm in others
        if intervals_overlap(_class_f1(mm, "end_to_end", "pass")[1], ci)
    ]
    below = [(n, mm) for n, mm in others if (n, mm) not in overlap]
    group = [(name, m), *overlap]
    vals = [_pass_f1(mm) for _, mm in group]
    lo_s, hi_s = fmt(min(vals)), fmt(max(vals))
    rng = lo_s if lo_s == hi_s else f"{lo_s}–{hi_s}"
    if not below:
        first = f"all learned models reach end-to-end F1 {rng} (" + ", ".join(
            score(n, mm) for n, mm in group) + ")"
    else:
        first = (
            f"{model_label(name, cap)} reaches end-to-end F1 {fmt_val_ci(f1, ci)}"
            + (f", {_join([score(n, mm) for n, mm in overlap])} "
               f"{'overlaps' if len(overlap) == 1 else 'overlap'} with it" if overlap else "")
            + f", and {_join([score(n, mm) for n, mm in below])} "
            + ("is" if len(below) == 1 else "are")
            + " below (the marginal intervals do not overlap)"
        )
    text = lead + first + f"{rules_txt}."
    parts = [
        c for n, _mm in others
        for c in [_pair_clause(vb, name, n, (n, _mm) in overlap, cap)] if c is not None
    ]
    if not parts:
        return text
    best_f1 = _pass_f1(m)
    second_n, second_m = others[0]
    gap = best_f1 - _pass_f1(second_m)
    tied = [n for n, mm in others if round(best_f1 - _pass_f1(mm), 3) == 0]
    if tied:
        labs = [model_label(x, cap) for x in (name, *tied)]
        head = f"{_join(labs)} are level on the point estimate (difference below 0.0005)"
    else:
        head = (f"{model_label(name, cap)} is highest, {fmt(gap, 3)} above the next model, "
                f"{model_label(second_n, cap)}")
    return text + f" {head}: " + "; ".join(parts) + "."


def _size_group(curve: str, sizes: Sequence[int | None], all_sizes: Sequence[int | None]) -> str:
    """'up to 300 rows', 'from 2 matches on', 'at every size by rows', 'at 1 match' or
    'at 1,000 rows and all rows'."""
    labels = [size_label(curve, s) for s in sizes]
    idx = [all_sizes.index(s) for s in sizes]
    if len(idx) == len(all_sizes) and len(idx) >= 2:
        return f"at every size by {curve}"
    run = len(idx) >= 2 and idx == list(range(idx[0], idx[0] + len(idx)))
    if run and idx[-1] == len(all_sizes) - 1:
        return f"from {labels[0]} on"
    if run and idx[0] == 0:
        return f"up to {labels[-1]}"
    return "at " + _join(labels)


def _cap_matches(st: CurveStats | None, cap: int) -> int | None:
    """Smallest number of training matches whose mean row count exceeds the context cap."""
    if st is None:
        return None
    for s in st.sizes:
        if s is not None and st.rows_mean.get(s, 0.0) > cap:
            return s
    return None


def curve_pattern(st: CurveStats, metric: str = "macro") -> tuple[str, list[int | None],
                                                                   list[int | None]]:
    """Shape of TabPFN minus XGBoost over the sizes of one curve.

    ('above' | 'below', all sizes, []) when TabPFN is above (below) at every size;
    ('tabpfn_first' | 'xgboost_first', first group, second group) for a clean switch with no
    level size; ('mixed', [], []) for anything else (a level size, or more than one switch).
    """
    paired = st.paired if metric == "macro" else st.paired_pass
    seq: list[tuple[int | None, str]] = []
    for s in st.sizes:
        if s in paired:
            d = round(paired[s][0], 3)
            seq.append((s, "above" if d > 0 else "below" if d < 0 else "level"))
    cats = [c for _, c in seq]
    sizes = [s for s, _ in seq]
    if not seq:
        return "mixed", [], []
    if set(cats) in ({"above"}, {"below"}):
        return cats[0], sizes, []
    if "level" not in cats:
        i = next(j for j in range(1, len(cats)) if cats[j] != cats[0])
        if all(c == cats[i] for c in cats[i:]):
            kind = "tabpfn_first" if cats[0] == "above" else "xgboost_first"
            return kind, sizes[:i], sizes[i:]
    return "mixed", [], []


def _start_phrase(curve: str, sizes: Sequence[int | None]) -> str:
    return f"up to {size_label(curve, sizes[-1])}" if len(sizes) > 1 else size_label(curve, sizes[0])


def _end_phrase(curve: str, sizes: Sequence[int | None]) -> str:
    if len(sizes) > 1:
        return f"from {size_label(curve, sizes[0])} on"
    return f"with {size_label(curve, sizes[0])}"


def _merge_phrases(phrases: Sequence[str]) -> str:
    """'up to 300 rows' + 'up to 3 matches' -> 'up to 300 rows or 3 matches'; 'from 1,000 rows
    on' + 'from 2 matches on' -> 'from 1,000 rows or 2 matches on'; else joined by 'or'."""
    for pre, suf in (("up to ", ""), ("from ", " on"), ("with ", "")):
        if len(phrases) > 1 and all(p.startswith(pre) and p.endswith(suf) for p in phrases):
            cores = [p[len(pre):len(p) - len(suf)] for p in phrases]
            return pre + " or ".join(cores) + suf
    return " or ".join(phrases)


def _wins(st: CurveStats, sizes: Sequence[int | None]) -> str:
    """Repeats won over ``sizes``; each distinct split counted once (``split_counts``)."""
    counts = [split_counts(st, z) for z in sizes]
    return f"{sum(c[0] for c in counts)} of {sum(c[1] for c in counts)}"


def _distinct_clause(usable: Sequence[CurveStats]) -> str:
    """Says where repeats coincide and how the repeats-won counts treat them ('' if nowhere)."""
    counted = [size_label(s.curve, z) for s in usable for z in s.sizes
               if s.paired_distinct.get(z, (None, 0))[0] is not None]
    undecided = [size_label(s.curve, z) for s in usable for z in s.sizes
                 if z in s.paired_distinct and s.paired_distinct[z][0] is None]
    parts = []
    if counted:
        parts.append(f"At {_join(counted)} some repeats coincide, and repeats won count each "
                     "distinct split once")
    if undecided:
        parts.append(f"{'at' if counted else 'At'} {_join(undecided)} repeats coincide, and "
                     "repeats won count every repeat")
    if not parts:
        return ""
    return " " + "; ".join(parts) + " (see the learning-curve table)."


def _sizes_list(curve: str, sizes: Sequence[int | None], all_sizes: Sequence[int | None]) -> str:
    if list(sizes) == list(all_sizes) and len(sizes) > 1:
        return "every size"
    return _join([size_label(curve, s) for s in sizes])


def _macro_sentence(usable: Sequence[CurveStats], tab: str) -> str:
    """Candidate-level macro F1, TabPFN vs XGBoost, per the rules of ``data_efficiency_line``."""
    pats = [(s, *curve_pattern(s, "macro")) for s in usable]
    kinds = {p[1] for p in pats}
    if len(kinds) == 1:
        kind = kinds.pop()
        if kind == "above":
            w = _join([_wins(s, g) for s, _k, g, _ in pats])
            return f"At every training size {tab} has the higher mean macro F1 ({w} repeats won)."
        if kind == "below":
            w = _join([_wins(s, g) for s, _k, g, _ in pats])
            return f"At every training size XGBoost has the higher mean macro F1 (TabPFN wins {w})."
        if kind in ("tabpfn_first", "xgboost_first"):
            start = _merge_phrases([_start_phrase(s.curve, g1) for s, _k, g1, _ in pats])
            end = _merge_phrases([_end_phrase(s.curve, g2) for s, _k, _, g2 in pats])
            w1 = _join([_wins(s, g1) for s, _k, g1, _ in pats])
            w2 = _join([_wins(s, g2) for s, _k, _, g2 in pats])
            if kind == "tabpfn_first":
                return (f"With {start}, {tab} has the higher mean macro F1 ({w1} repeats won); "
                        f"{end}, XGBoost does (TabPFN wins {w2}).")
            return (f"With {start}, XGBoost has the higher mean macro F1 (TabPFN wins {w1}); "
                    f"{end}, {tab} does ({w2} repeats won).")
    # mixed patterns, or curves with different patterns: list the sizes on each side
    out = []
    for s in usable:
        cmp = compare_sizes(s, "macro")
        bits = []
        if cmp["above"]:
            bits.append(f"{tab} has the higher mean macro F1 at "
                        f"{_sizes_list(s.curve, cmp['above'], s.sizes)} "
                        f"({_wins(s, cmp['above'])} repeats won)")
        if cmp["below"]:
            verb = "XGBoost" if bits else "XGBoost has the higher mean macro F1"
            bits.append(f"{verb} at {_sizes_list(s.curve, cmp['below'], s.sizes)} "
                        f"(TabPFN wins {_wins(s, cmp['below'])})")
        if cmp["level"]:
            bits.append(f"the two are level at {_sizes_list(s.curve, cmp['level'], s.sizes)} "
                        f"(TabPFN wins {_wins(s, cmp['level'])})")
        out.append(f"by {s.curve}, " + _join(bits))
    text = "; ".join(out)
    return text[0].upper() + text[1:] + "."


def _pass_sentence(usable: Sequence[CurveStats]) -> str:
    """Pass F1, TabPFN vs XGBoost, by the sign of the mean difference rounded to 3 decimals."""
    cats = {c: any(compare_sizes(s, "pass")[c] for s in usable) for c in ("above", "below", "level")}
    if not cats["below"] and not cats["above"]:
        return "In pass F1 the two are level at every size."
    if not cats["below"]:
        return f"In pass F1 TabPFN is above{' or level' if cats['level'] else ''} at every size."
    if not cats["above"]:
        return f"In pass F1 TabPFN is below{' or level' if cats['level'] else ''} at every size."
    pats = [(s, *curve_pattern(s, "pass")) for s in usable]
    kinds = {p[1] for p in pats}
    if len(kinds) == 1 and kinds <= {"tabpfn_first", "xgboost_first"}:
        start = _merge_phrases([_start_phrase(s.curve, g1) for s, _k, g1, _ in pats])
        end = _merge_phrases([_end_phrase(s.curve, g2) for s, _k, _, g2 in pats])
        a, b = ("above", "below") if kinds == {"tabpfn_first"} else ("below", "above")
        return f"In pass F1 TabPFN is {a} with {start} and {b} {end}."
    out = []
    for s in usable:
        cmp = compare_sizes(s, "pass")
        bits = [f"{c} at {_sizes_list(s.curve, cmp[c], s.sizes)}"
                for c in ("above", "below", "level") if cmp[c]]
        out.append(f"by {s.curve}, TabPFN is {_join(bits)}")
    return "In pass F1, " + "; ".join(out) + "."


def data_efficiency_line(stats: Sequence[CurveStats], cap: int) -> str:
    """The learning-curve bullet: macro F1, pass F1, then the context cap.

    Rule: per size, TabPFN is above / below / level with XGBoost by the sign of the mean
    difference rounded to 3 decimals (``compare_sizes``). If every curve shows the same clean
    switch (one change of side, no level size), the bullet says "with up to X, A has the
    higher mean macro F1 (...); from Y on, B does (...)"; if TabPFN is above (below) at every
    size it says so; any other pattern lists the sizes on each side per curve. Repeats won by
    TabPFN are given per group. Pass F1 follows the same rule without the repeats. The last
    sentence always names the context cap.
    """
    tab = model_label("tabpfn", cap)
    usable = [s for s in stats if s.repeats and {"tabpfn", "xgboost"} <= set(s.models)]
    if not usable:
        return (
            "- **Data efficiency (learning curves):** not yet available for both TabPFN and "
            "XGBoost."
        )
    reps = {len(s.repeats) for s in usable}
    planned = max(s.planned for s in usable)
    if len(reps) == 1:
        rep_txt = f"{reps.pop()} of {planned} planned repeats"
    else:
        rep_txt = ", ".join(f"{len(s.repeats)} of {planned} planned repeats by {s.curve}"
                            for s in usable)
    by_matches = next((s for s in stats if s.curve == "matches"), None)
    k = _cap_matches(by_matches, cap)
    if k is not None:
        cap_txt = (f"From {size_label('matches', k)} on (more than {cap:,} training rows) TabPFN "
                   f"sees only a {cap:,}-row subsample, while XGBoost sees every row.")
    else:
        cap_txt = (f"Beyond {cap:,} training rows TabPFN sees only a {cap:,}-row subsample, "
                   "while XGBoost sees every row.")
    return (
        f"- **Data efficiency (learning curves, candidate level, {rep_txt}):** "
        f"{_macro_sentence(usable, tab)}{_distinct_clause(usable)} {_pass_sentence(usable)} "
        f"{cap_txt}"
    )


def missing_items(res: Results) -> list[Any]:
    """Items of the planned run the result files list as missing (``run_config.json``'s
    ``missing``, else ``lomo_metrics.json``'s); empty when the run is complete."""
    missing = _get(res.get("config"), "missing")
    if missing is None:
        missing = _get(res.get("lomo"), "missing", default=[])
    return list(missing or [])


def headline_lines(res: Results) -> list[str]:
    """The rule-based bullets that answer the two questions of the repo (each short)."""
    cap = _cap(res)
    lines: list[str] = []
    vb = lomo_variant(res, "synced")
    missing = missing_items(res)
    status = "*" if res.get("config") is not None else "*Result files: no `run_config.json` yet. "
    status += "Brackets: bootstrap 95% intervals over match halves."
    if missing:
        status += f" Still missing: {len(missing)} item(s) of the planned run; see the notes under each table.*"
    else:
        status += " Nothing listed as missing.*"
    lines.append(status)
    lines.append("")
    if vb is None:
        lines.append("- Leave-one-match-out results: not yet run.")
        return lines
    lines.append(pass_headline(vb, cap))
    n_shots = _get(vb, "dataset", "events_per_class", "shot")
    shot_models = [
        (n, mm) for n in LOMO_MODELS if n != "rules"
        for st_, mm in [model_state(vb, n)] if st_ == "complete" and mm is not None
    ]
    shot_models.sort(key=lambda t: -(_num(_class_f1(t[1], "end_to_end", "shot")[0]) or 0.0))
    if shot_models:
        parts = [
            f"{fmt_val_ci(*_class_f1(mm, 'end_to_end', 'shot'))} for {model_label(n, cap)}"
            for n, mm in shot_models
        ]
        cis = [_ci_pair(_class_f1(mm, "end_to_end", "shot")[1]) for _, mm in shot_models]
        ok = all(c is not None for c in cis)
        good = [c for c in cis if c is not None]
        wide = " wide" if ok and good and min(c[1] - c[0] for c in good) >= 0.1 else ""
        overlap = ""
        if ok and len(good) > 1:
            lo, hi = max(c[0] for c in good), min(c[1] for c in good)
            overlap = (
                f"; the{wide} intervals overlap, so the ranking is not settled" if lo <= hi
                else f"; the{wide} intervals do not all overlap"
            )
        lines.append(
            f"- **Shots are uncertain:** only {fmt_int(n_shots)} labelled shots in {N_MATCHES} "
            f"matches; end-to-end shot F1 is {_join(parts)}{overlap}."
        )
    lines.append(other_headline(vb, cap))
    paired = _get(vb, "paired", "tabpfn_minus_xgboost")
    title = "- **Trained on the six other matches (leave-one-match-out):**"
    if isinstance(paired, Mapping):
        sent = paired_sentence(
            paired, model_label("tabpfn", cap), "XGBoost", "TabPFN", "XGBoost", show_folds=False
        )
        full = _get(vb, "paired", "tabpfn_full_minus_tabpfn")
        full_done = model_state(vb, "tabpfn_full")[0] == "complete"
        if isinstance(full, Mapping):
            sent += " Without the cap, against the capped model: " + paired_sentence(
                full, "TabPFN (full context)", model_label("tabpfn", cap),
                "the uncapped model", "the capped model", brief=True,
            )
        elif full_done:
            sent += " TabPFN (full context) and the capped model: not compared as a pair yet."
        else:
            sent += " TabPFN without the context cap: not yet run."
        full_x = _get(vb, "paired", "tabpfn_full_minus_xgboost")
        if isinstance(full_x, Mapping):
            sent += " Without the cap, against XGBoost: " + paired_sentence(
                full_x, "TabPFN (full context)", "XGBoost", "the uncapped model", "XGBoost",
                brief=True,
            )
        elif full_done:
            sent += " TabPFN (full context) and XGBoost: not compared as a pair yet."
        lines.append(f"{title} {sent}")
    else:
        lines.append(f"{title} TabPFN vs XGBoost paired comparison not yet run.")
    stats = [curve_stats(res, c) for c in CURVES]
    if any(s is None for s in stats):
        lines.append("- **Data efficiency (learning curves):** not yet run.")
    elif all(not s.repeats for s in stats if s is not None):
        planned = max(s.planned for s in stats if s is not None)
        lines.append(
            f"- **Data efficiency (learning curves):** not yet run (0 of {planned} planned repeats "
            f"complete for every model)."
        )
    else:
        lines.append(data_efficiency_line([s for s in stats if s is not None], cap))
    return lines


OTHER_DESC = "duels, tackles, clearances, recoveries, deflections and other ball contacts"
UNDETECTED_RECALL = 0.1  # below this end-to-end recall for every learned model: "essentially undetected"


def _range(values: Sequence[float]) -> str:
    lo, hi = fmt(min(values)), fmt(max(values))
    return lo if lo == hi else f"{lo}–{hi}"


def other_headline(vb: Json, cap: int) -> str:
    """The "other" bullet. Rule: if every learned model's end-to-end *recall* for "other" is
    below ``UNDETECTED_RECALL`` the class is "essentially undetected by the learned models"
    (the recall and F1 ranges are stated); otherwise the best model's F1 decides "weak"
    (< 0.4) or "moderate"."""
    best = _best_model(vb, "end_to_end", "other")
    if best is None:
        return "- **\"Other\" on-ball events:** no model has finished all folds yet."
    name, m = best
    f1 = _num(_class_f1(m, "end_to_end", "other")[0]) or 0.0
    learned_models = [
        mm for n in LOMO_MODELS if n != "rules"
        for st_, mm in [model_state(vb, n)] if st_ == "complete" and mm is not None
    ]
    recalls = [_num(_get(mm, "end_to_end", "per_class", "other", "recall")) for mm in learned_models]
    f1s = [_num(_class_f1(mm, "end_to_end", "other")[0]) for mm in learned_models]
    rules_state, rules = model_state(vb, "rules")
    rf1 = _num(_class_f1(rules, "end_to_end", "other")[0]) if rules is not None else None
    rrec = _num(_get(rules, "end_to_end", "per_class", "other", "recall")) if rules else None
    tail = " This class keeps the noisy event clock and pulls every macro F1 down."
    known = learned_models and all(r is not None for r in recalls) and all(
        x is not None for x in f1s)
    if known and max(r for r in recalls if r is not None) < UNDETECTED_RECALL:
        rec_rng = _range([r for r in recalls if r is not None])
        f1_rng = _range([x for x in f1s if x is not None])
        rules_txt = ""
        if rules_state == "complete" and rf1 is not None:
            rules_txt = (f"; the rule baseline reaches recall {fmt(rrec)} (F1 {fmt(rf1)})"
                         if rrec is not None else f"; the rule baseline reaches F1 {fmt(rf1)}")
        return (
            f"- **\"Other\" on-ball events ({OTHER_DESC}) are essentially undetected by the "
            f"learned models:** end-to-end recall {rec_rng} (F1 {f1_rng}){rules_txt}.{tail}"
        )
    word = "weak" if f1 < 0.4 else "moderate"
    who = "the rule baseline" if name == "rules" else model_label(name, cap)
    return (
        f"- **\"Other\" on-ball events ({OTHER_DESC}) are {word}:** the best end-to-end F1 is "
        f"{fmt(f1)}, from {who}.{tail}"
    )


def block_headline(res: Results) -> str:
    return "\n".join(headline_lines(res))


def _summary_takeaways(res: Results, vb: Json, cap: int) -> list[str]:
    """The one-line takeaways under the summary table, each worded by a rule.

    * Passes: "detected well / moderately well / poorly" by the best learned model's
      end-to-end pass F1 (``_quality_word``); the learned models' range and the rules' F1.
    * Shots: the best learned model's F1 with its interval and the number of labelled shots.
    * "Other": "essentially undetected" under the rule of ``other_headline``, else the range.
    * TabPFN vs XGBoost: "no clear difference" only if the paired 95% interval contains 0
      for every metric of the paired record; otherwise it points to the paired table.
    * Data efficiency: the sizes of the curve by rows where TabPFN's mean macro F1 is
      above / below XGBoost's (``compare_sizes``).
    """
    learned = [
        (n, mm) for n in LOMO_MODELS if n != "rules"
        for st_, mm in [model_state(vb, n)] if st_ == "complete" and mm is not None
    ]
    rules = model_state(vb, "rules")[1] if model_state(vb, "rules")[0] == "complete" else None
    out: list[str] = []

    def f1s(cls: str) -> list[float]:
        vals = [_num(_class_f1(mm, "end_to_end", cls)[0]) for _, mm in learned]
        return [v for v in vals if v is not None]

    pass_f1 = f1s("pass")
    if pass_f1:
        rules_txt = ""
        if rules is not None:
            rules_txt = f", the rule baseline {fmt(_class_f1(rules, 'end_to_end', 'pass')[0])}"
        out.append(
            f"- **Passes are detected {_quality_word(max(pass_f1))}:** the learned models reach "
            f"F1 {_range(pass_f1)}{rules_txt}."
        )
    shot = _best_model({"models": dict(learned)}, "end_to_end", "shot")
    if shot is not None:
        n_shots = _get(vb, "dataset", "events_per_class", "shot")
        out.append(
            f"- **Shots are uncertain:** only {fmt_int(n_shots)} labelled shots; the best model, "
            f"{model_label(shot[0], cap)}, reaches F1 "
            f"{fmt_val_ci(*_class_f1(shot[1], 'end_to_end', 'shot'))} (bootstrap 95% interval)."
        )
    recalls = [_num(_get(mm, "end_to_end", "per_class", "other", "recall")) for _, mm in learned]
    other_f1 = f1s("other")
    if other_f1 and all(r is not None for r in recalls):
        if max(r for r in recalls if r is not None) < UNDETECTED_RECALL:
            out.append(
                f"- **\"Other\" events are essentially undetected by the learned models** "
                f"(F1 {_range(other_f1)}): {OTHER_DESC}."
            )
        else:
            out.append(f"- **\"Other\" events** ({OTHER_DESC}): the learned models reach F1 "
                       f"{_range(other_f1)}.")
    paired = _get(vb, "paired", "tabpfn_minus_xgboost")
    verdicts = [_paired_verdict(_get(paired, k)) for k, _ in PAIRED_METRICS]
    verdicts = [v for v in verdicts if v is not None]
    tab = model_label("tabpfn", cap)
    if verdicts:
        if all(v == "none" for v in verdicts):
            out.append(
                f"- **TabPFN and XGBoost are level with all training data:** no clear difference "
                f"between {tab} and XGBoost on any metric (paired 95% intervals contain 0)."
            )
        else:
            out.append(
                f"- **TabPFN and XGBoost differ on some metrics with all training data:** see "
                f"the [paired differences](#paired-differences) of {tab} and XGBoost."
            )
    st = curve_stats(res, "rows")
    if st is not None and st.repeats:
        cmp = compare_sizes(st, "macro")
        bits = []
        if cmp["above"]:
            group = _size_group("rows", cmp["above"], st.sizes)
            bits.append(f"{tab} has the higher mean macro F1 {group}")
        if cmp["below"]:
            verb = "XGBoost" if bits else "XGBoost has the higher mean macro F1"
            group = _size_group("rows", cmp["below"], st.sizes)
            bits.append(f"{verb} {group}".replace("at all rows", "with all training rows"))
        if bits:
            out.append(
                f"- **Data efficiency:** in the learning curve by training rows (candidate "
                f"level), {_join(bits)}."
            )
    return out


def summary_lines(res: Results) -> list[str]:
    """The short version at the top of the README: setup, one table, one-line takeaways.

    Setup bullets take their counts from ``lomo_metrics.json`` (labelled events, candidates)
    and ``run_config.json`` (number of features, context cap). The table shows end-to-end
    F1 on the primary ``synced`` labels as point estimates only; a model that has not
    finished every fold shows its state instead. The takeaways follow the rules of
    ``_summary_takeaways``; the caveat line is fixed text.
    """
    vb = lomo_variant(res, "synced")
    if vb is None:
        return ["*Leave-one-match-out results: not yet run.*"]
    cap = _cap(res)
    ds = _get(vb, "dataset", default={}) or {}
    ev = ds.get("events_per_class", {}) or {}
    n_feat = len(_get(res.get("config"), "feature_names", default=[]) or [])
    feat_txt = f"{n_feat} features" if n_feat else "features"
    tol = fmt(ds.get("tolerance_s"), 1)
    task = ("- **Task:** detect passes, shots and other on-ball events from player and ball "
            "tracking alone, without the event feed.")
    data = (f"- **Data:** {ds.get('n_matches', N_MATCHES)} open Bundesliga and 2. Bundesliga "
            f"matches with 25 fps tracking; {fmt_int(ds.get('n_events'))} labelled events "
            f"({fmt_int(ev.get('pass'))} passes, {fmt_int(ev.get('shot'))} shots, "
            f"{fmt_int(ev.get('other'))} other).")
    pipeline = (f"- **Pipeline:** physics rules propose ball-touch moments "
                f"({fmt_int(ds.get('n_rows'))} candidates); {feat_txt} from the tracking "
                "describe each one; a classifier labels it pass, shot, other or no event.")
    models = (f"- **Models:** a rule baseline, XGBoost, and TabPFN on CPU with a {cap:,}-row "
              "context and with the full context.")
    evaluation = ("- **Evaluation:** leave-one-match-out. End-to-end F1: a labelled event counts "
                  f"as found when a detection of the right class lies within {tol} s of it.")
    lines = [
        "**Setup**", "", task, data, pipeline, models, evaluation, "",
        "**Main results** (end-to-end F1, each match predicted by models trained on the others):",
        "",
    ]
    rows = []
    for name in LOMO_MODELS:
        state, m = model_state(vb, name)
        if state != "complete" or m is None:
            rows.append([model_label(name, cap), *([_state_cell(state, m)] * 3)])
            continue
        rows.append([model_label(name, cap),
                     *[fmt(_class_f1(m, "end_to_end", c)[0]) for c in ("pass", "shot", "other")]])
    lines += table(["Model", "Pass", "Shot", "Other"], rows)
    lines.append("")
    lines += _summary_takeaways(res, vb, cap)
    lines.append(
        "- **Caveat:** these scores use labels moved onto the kick in the tracking; see "
        "[what to take from it, and what not to](#what-to-take-from-it-and-what-not-to)."
    )
    return lines


def block_summary(res: Results) -> str:
    return "\n".join(summary_lines(res))


def block_lomo_table(res: Results) -> str:
    if res.get("lomo") is None:
        return _missing_file("lomo_metrics.json")
    cap = _cap(res)
    vb = lomo_variant(res, "synced")
    if vb is None:
        return "*Not yet run: no `synced` variant in `results/lomo_metrics.json`.*"
    ds = vb.get("dataset", {})
    boot = _get(res.get("lomo"), "bootstrap", default={})
    out = [
        (
            f"Leave-one-match-out over {ds.get('n_matches', 'n/a')} matches, `synced` labels "
            f"(tolerance {fmt(ds.get('tolerance_s'), 1)} s). Each cell: F1 [percentile bootstrap "
            f"95% interval, {fmt_int(boot.get('n_boot'))} resamples of match halves]."
        ),
        "",
    ]
    for level, title in (("end_to_end", "End to end"), ("candidate", "Candidate level")):
        if level == "end_to_end":
            ev = ds.get("events_per_class", {})
            out.append(
                f"**{title}** ({fmt_int(ds.get('n_events'))} labelled events, matched one-to-one; "
                "macro F1 over pass, shot and other):"
            )
            counts = {c: ev.get(c) for c in ("pass", "shot", "other")}
            unit = "events"
        else:
            cc = ds.get("class_counts", {})
            out.append(
                f"**{title}** ({fmt_int(ds.get('n_rows'))} candidate rows; macro F1 over no "
                "event, pass, shot and other):"
            )
            counts = {c: cc.get(c) for c in ("pass", "shot", "other")}
            unit = "rows"
        out.append("")
        header = [
            "Model",
            *[f"{c.capitalize()} F1 ({fmt_int(counts[c])} {unit})" for c in ("pass", "shot", "other")],
            "Macro F1",
        ]
        rows = []
        for name in LOMO_MODELS:
            state, m = model_state(vb, name)
            if state != "complete" or m is None:
                rows.append([model_label(name, cap), *([_state_cell(state, m)] * 4)])
                continue
            cells = [fmt_val_ci(*_class_f1(m, level, c)) for c in ("pass", "shot", "other", None)]
            rows.append([model_label(name, cap), *cells])
        out += table(header, rows)
        out.append("")
    out.append(_status_note(vb, LOMO_MODELS, cap))
    return "\n".join(out)


def block_paired_table(res: Results) -> str:
    if res.get("lomo") is None:
        return _missing_file("lomo_metrics.json")
    cap = _cap(res)
    vb = lomo_variant(res, "synced")
    if vb is None:
        return "*Not yet run: no `synced` variant in `results/lomo_metrics.json`.*"
    pairs = [(key, a, b) for key, (a, b) in PAIRED_MODELS.items()]
    out = [
        (
            "Paired differences on the same held-out matches (`synced` labels); the bootstrap "
            "resamples match halves and uses the same draws for both models. Difference: first "
            "minus second. A 95% interval that contains 0 means no clear difference."
        ),
        "",
    ]
    rows = []
    notes = []
    for key, a, b in pairs:
        blk = _get(vb, "paired", key)
        comp = f"{model_label(a, cap)} minus {model_label(b, cap)}"
        if not isinstance(blk, Mapping):
            both_done = all(model_state(vb, x)[0] == "complete" for x in (a, b))
            state = "not yet computed" if both_done else "not yet run"
            rows.append([comp, "all", state, "", "", "", ""])
            notes.append(f"{comp}: {state} (no `paired.{key}` in `results/lomo_metrics.json`)")
            continue
        nf = len(blk.get("folds") or [])
        if nf < N_MATCHES:
            notes.append(f"{comp}: {nf} of {N_MATCHES} folds")
        for k, lab in PAIRED_METRICS:
            rec = blk.get(k)
            if not isinstance(rec, Mapping):
                rows.append([comp, lab, "n/a", "", "", "", ""])
                continue
            v = _paired_verdict(rec)
            verdict = {
                "none": "no clear difference",
                "a": f"{PAIR_SHORT[key][0]} ahead",
                "b": f"{PAIR_SHORT[key][1]} ahead",
            }.get(v or "", "n/a")
            rows.append([
                comp,
                lab,
                fmt(rec.get(a), 3),
                fmt(rec.get(b), 3),
                fmt_signed(rec.get("difference")),
                fmt_ci(rec.get("ci95"), 3, signed=True),
                verdict,
            ])
    out += table(
        ["Comparison", "Metric", "First", "Second", "Difference", "95% interval", "Reading"],
        rows,
        "llrrrrl",
    )
    out.append("")
    out.append(
        "*Partial: " + "; ".join(notes) + ".*" if notes else
        "*Based on the folds listed in `results/lomo_metrics.json` (`paired.*.folds`).*"
    )
    return "\n".join(out)


def block_learning_curve_table(res: Results) -> str:
    if res.get("curve") is None:
        return _missing_file("learning_curve.json")
    cap = _cap(res)
    out: list[str] = []
    for curve in CURVES:
        st = curve_stats(res, curve)
        assert st is not None
        title = "By training rows" if curve == "rows" else "By training matches"
        if not st.repeats:
            out.append(
                f"**{title}:** not yet run (0 of {st.planned} planned repeats complete for every "
                f"model; " + "; ".join(st.notes or ["no rows"]) + ")."
            )
            out.append("")
            continue
        out.append(
            f"**{title}** ({len(st.repeats)} of {st.planned} planned repeats, the repeats complete "
            f"for every model shown; candidate level, `synced` labels; "
            + ("mean ± std over repeats):" if len(st.repeats) > 1 else "a single repeat, no spread):")
        )
        out.append("")
        ms = st.models
        tab = model_label("tabpfn", cap)
        header = ["Training size", *[f"{model_label(m, cap)} macro F1" for m in ms]]
        both = {"tabpfn", "xgboost"} <= set(ms)
        if both:
            header += [f"{tab} minus XGBoost (macro)", f"Repeats won by {tab}"]
        header += [f"{model_label(m, cap)} pass F1" for m in ms]
        rows = []
        for s in st.sizes:
            lab = size_label(curve, s, st.rows_mean.get(s))
            if curve == "matches":
                lab += f" ({fmt_int(st.rows_mean.get(s))} rows)"
            cells = [lab]
            for m in ms:
                mean, std = st.macro[(m, s)]
                cells.append(fmt(mean, 3) + (f" ± {fmt(std, 3)}" if std is not None else ""))
            if both:
                d, wins, n, dstd = st.paired[s]
                cells.append(fmt_signed(d) + (f" ± {fmt(dstd, 3)}" if dstd is not None else ""))
                distinct = st.paired_distinct.get(s)
                if distinct is None:
                    cells.append(f"{wins} of {n}")
                elif distinct[0] is None:
                    cells.append(f"{wins} of {n}, incl. repeated splits")
                else:
                    cells.append(f"{distinct[0]} of {distinct[1]} distinct")
            for m in ms:
                mean, std = st.pass_f1[(m, s)]
                cells.append(fmt(mean, 3) + (f" ± {fmt(std, 3)}" if std is not None else ""))
            rows.append(cells)
        out += table(header, rows)
        out.append("")
        notes = list(st.notes)
        if len(st.repeats) < st.planned:
            notes.append(f"{len(st.repeats)} of {st.planned} planned repeats")
        src = "; ".join(st.sources)
        out.append(
            f"*Repeats used: {', '.join(str(r) for r in st.repeats)}"
            + (f" ({src})" if src else "")
            + ("; partial: " + "; ".join(notes) if notes else "")
            + ".*"
        )
        out.append("")
        if st.duplicates:
            out.append("*Repeated splits. " + " ".join(
                duplicate_note(st, s, tab) for s in st.sizes if s in st.duplicates
            ) + "*")
            out.append("")
        if curve == "rows":
            out.append(
                f"*Beyond {cap:,} training rows TabPFN is fitted on a class-stratified "
                f"{cap:,}-row subsample, while XGBoost and the rules see every row.*"
            )
        else:
            k = _cap_matches(st, cap)
            where = (f"From {size_label('matches', k)} on (more than {cap:,} training rows)"
                     if k is not None else f"Wherever there are more than {cap:,} training rows")
            out.append(
                f"*{where} TabPFN is fitted on a "
                f"class-stratified {cap:,}-row subsample, while XGBoost and the rules see every "
                "row.*"
            )
        out.append("")
    return "\n".join(out).rstrip()


def _recall_row(rows: Any, label: str, tol: float, match: str = "ALL") -> Any:
    for r in rows or []:
        if (
            r.get("match_id") == match
            and r.get("label_name") == label
            and _num(r.get("tolerance_s")) is not None
            and abs(float(r["tolerance_s"]) - tol) < 1e-9
        ):
            return r.get("recall")
    return None


def _variant_row(rows: Any, measure: str, label: str) -> Any:
    for r in rows or []:
        if r.get("measure") == measure and r.get("label_name") == label and r.get("match_id") == "ALL":
            return r.get("recall")
    return None


VARIANT_METRICS: tuple[tuple[str, str | None, str], ...] = (
    ("end_to_end", "pass", "end-to-end pass F1"),
    ("end_to_end", None, "end-to-end macro F1"),
    ("candidate", "pass", "candidate pass F1"),
    ("candidate", None, "candidate macro F1"),
)


@dataclass
class VariantLeads:
    """Per metric of ``VARIANT_METRICS`` on one label variant (point estimates to 3 decimals):
    'rules' (the rule baseline above every learned model), 'level' (the rule baseline equal to
    the best learned model) or 'learned' (a learned model above the rule baseline), with the
    best learned model(s)."""

    status: list[tuple[str, str, list[str]]]  # (metric label, status, best learned models)
    n_learned: int

    def metrics(self, status: str) -> list[str]:
        return [lab for lab, s, _ in self.status if s == status]


def _variant_leads(res: Results, variant: str) -> VariantLeads | None:
    """None unless the rules and at least one learned core model are complete on ``variant``."""
    vb = lomo_variant(res, variant)
    done = {n: m for n in CORE_MODELS for st_, m in [model_state(vb, n)]
            if st_ == "complete" and m is not None}
    learned = [n for n in done if n != "rules"]
    if "rules" not in done or not learned:
        return None
    status: list[tuple[str, str, list[str]]] = []
    for level, cls, lab in VARIANT_METRICS:
        vals = {n: _num(_class_f1(m, level, cls)[0]) for n, m in done.items()}
        if any(v is None for v in vals.values()):
            return None
        r = {n: round(float(v or 0.0), 3) for n, v in vals.items()}
        top = max(r[n] for n in learned)
        tops = [n for n in learned if r[n] == top]
        s = "rules" if r["rules"] > top else "level" if r["rules"] == top else "learned"
        status.append((lab, s, tops))
    return VariantLeads(status, len(learned))


def ranking_sentence(res: Results) -> str:
    """Which model scores highest on each variant (point estimates to 3 decimals, the four
    table metrics).

    Rule: on each variant, each metric is led by the rule baseline (above every learned
    model), level (rule baseline equal to the best learned model) or a learned model (named;
    two learned models with the same value are named as level). When a learned model leads on
    every metric of ``synced``, the ``rawclock`` sentence says the ranking "reverses" if the
    rule baseline leads on every metric there, "partly reverses" if it leads on some, and "is
    the same" if a learned model leads on every metric there too.
    """
    cap = _cap(res)
    n = len(VARIANT_METRICS)
    got = {v: _variant_leads(res, v) for v in ("synced", "rawclock")}

    def who(g: VariantLeads) -> str:
        by: dict[str, list[str]] = {}
        for lab, s, tops in g.status:
            if s == "learned":
                key = (model_label(tops[0], cap) if len(tops) == 1
                       else _join([model_label(t, cap) for t in tops]) + " (level)")
                by.setdefault(key, []).append(lab)
        return "; ".join(f"{m} on {_join(labs)}" for m, labs in by.items())

    out = []
    for v in ("synced", "rawclock"):
        g = got[v]
        if g is None:
            out.append(f"On the `{v}` labels: ranking not yet available.")
            continue
        others = ("both learned models" if g.n_learned == 2 else "the learned model"
                  if g.n_learned == 1 else "every learned model")
        k_rules, k_level, k_learned = (len(g.metrics(s)) for s in ("rules", "level", "learned"))
        parts = []
        if k_rules:
            labs = f" ({_join(g.metrics('rules'))})" if k_rules < n else ""
            parts.append(f"the rule baseline scores above {others} on {k_rules} of {n} metrics{labs}")
        if k_level:
            parts.append("the rule baseline is level with the best learned model on "
                         f"{_join(g.metrics('level'))}")
        if k_learned:
            scope = f"all {n} metrics" if k_learned == n else f"{k_learned} of {n} metrics"
            parts.append(f"a learned model scores highest on {scope} ({who(g)})")
        body = "; ".join(parts)
        prefix = f"On the `{v}` labels "
        syn = got["synced"]
        if v == "rawclock" and syn is not None and len(syn.metrics("learned")) == n:
            if k_rules == n:
                prefix += "the ranking reverses: "
            elif k_rules:
                prefix += "the ranking partly reverses: "
            elif k_learned == n:
                prefix += "the ranking is the same: "
        out.append(prefix + body + ".")
    return "Ranking by point estimate (to 3 decimals). " + " ".join(out)


def _crossfit_row(rows: Any, predicate: Callable[[str], bool]) -> Json | None:
    for r in rows or []:
        if isinstance(r, Mapping) and predicate(str(r.get("clock", ""))):
            return dict(r)
    return None


def _offset_spread(rec: Json) -> tuple[float, float, float] | None:
    """(min, max) per-half clock offset and the largest gap between the two halves of a match."""
    offs: list[float] = []
    gap = 0.0
    for pm in rec.get("per_match", []) or []:
        vals = [v for v in (_num(x) for x in (pm.get("offsets_s") or {}).values()) if v is not None]
        offs += vals
        if len(vals) >= 2:
            gap = max(gap, max(vals) - min(vals))
    if not offs:
        return None
    return min(offs), max(offs), gap


def block_variants_table(res: Results) -> str:
    cap = _cap(res)
    out: list[str] = []
    if res.get("lomo") is None:
        out.append(_missing_file("lomo_metrics.json"))
    else:
        tol = {v: _get(lomo_variant(res, v), "dataset", "tolerance_s") for v in ("synced", "rawclock")}
        out.append(
            "Leave-one-match-out F1 on both label variants. The variants use different labels "
            "and tolerances, so compare the ranking of the models, not the values across variants."
        )
        out.append("")
        rows = []
        for name in CORE_MODELS:
            for v in ("synced", "rawclock"):
                vb = lomo_variant(res, v)
                state, m = model_state(vb, name)
                lab = f"`{v}` ({fmt(tol[v], 1)} s)"
                if state != "complete" or m is None:
                    rows.append([model_label(name, cap), lab, *([_state_cell(state, m)] * 4)])
                    continue
                rows.append([
                    model_label(name, cap),
                    lab,
                    *[fmt(_class_f1(m, level, cls)[0]) for level, cls, _ in VARIANT_METRICS],
                ])
        out += table(
            ["Model", "Labels (tolerance)", "End-to-end pass F1", "End-to-end macro F1",
             "Candidate pass F1", "Candidate macro F1"],
            rows,
            "llrrrr",
        )
        out.append("")
        out.append(ranking_sentence(res))
        out.append("")
        out.append(_status_note(lomo_variant(res, "rawclock"), CORE_MODELS, cap).replace(
            "*Partial results;", "*Partial results (`rawclock`);"
        ).replace("*Complete:", "*Complete (`rawclock`):"))
        out.append("")
    rec = res.get("recall")
    if rec is None:
        out.append(_missing_file("candidate_recall.json"))
        return "\n".join(out)
    rr = rec.get("recall", {})
    mm = rec.get("matching", {})
    out.append(
        "Why two variants: how many labelled passes and shots have a candidate nearby, "
        "on each label clock (all 7 matches pooled; `results/candidate_recall.json`)."
    )
    out.append("")
    rows = [
        ["Candidate recall, raw event clock (detector-independent)",
         pct(_recall_row(rr.get("raw"), "pass+shot", 0.5)),
         pct(_recall_row(rr.get("raw"), "pass+shot", 1.0))],
        ["Candidate recall, per-half offset (`rawclock` labels; offset fitted to candidates)",
         pct(_recall_row(rr.get("aligned"), "pass+shot", 0.5)),
         pct(_recall_row(rr.get("aligned"), "pass+shot", 1.0))],
        ["Candidate recall, synchronised (`synced` labels; high partly by construction)",
         pct(_recall_row(rr.get("synced"), "pass+shot", 0.5)),
         pct(_recall_row(rr.get("synced"), "pass+shot", 1.0))],
        ["Candidate recall, shots only, synchronised",
         pct(_recall_row(rr.get("synced"), "shot", 0.5)),
         pct(_recall_row(rr.get("synced"), "shot", 1.0))],
        ["One-to-one label matching rate, per-half offset",
         pct(_recall_row(mm.get("aligned"), "pass+shot", 0.5)),
         pct(_recall_row(mm.get("aligned"), "pass+shot", 1.0))],
        ["One-to-one label matching rate, synchronised",
         pct(_recall_row(mm.get("synced"), "pass+shot", 0.5)),
         pct(_recall_row(mm.get("synced"), "pass+shot", 1.0))],
    ]
    out += table(["Passes and shots", "within 0.5 s", "within 1.0 s"], rows, "lrr")
    out.append("")
    line = heldout_offset_line(rec)
    if line is not None:
        out.append(line)
    spread = _offset_spread(rec)
    if spread is not None:
        lo, hi, gap = spread
        out.append(
            f"- Per-half clock offsets range from {fmt_signed(lo, 2)} s to {fmt_signed(hi, 2)} s; "
            f"the two halves of one match differ by up to {fmt(gap, 2)} s."
        )
    sync = _get(rec, "variants", "sync", default={})
    share = sync.get("share_synced", {})
    counts = sync.get("counts", {})
    sweep0 = _get(rec, "sweep", 0, default={})
    other_1to1 = _variant_row(_get(rec, "variants", "synced", "rows"), "matching_rate", "other")
    tol_s = _get(rec, "variant_tolerance_s", "synced")
    out.append(
        f"- Synchronised onto their own player's kick: "
        f"{fmt_int(_get(counts, 'pass', 'n_synced'))} of {fmt_int(_get(counts, 'pass', 'n'))} passes "
        f"({pct(share.get('pass'))}) and {fmt_int(_get(counts, 'shot', 'n_synced'))} of "
        f"{fmt_int(_get(counts, 'shot', 'n'))} shots ({pct(share.get('shot'))}); the rest keep the "
        f"per-half-offset time."
    )
    unsynced = unsynced_matched(rec)
    if unsynced is not None:
        n_un, n_matched = unsynced
        out.append(
            f"- Of the {fmt_int(n_un)} passes and shots that could not be synchronised, "
            f"{fmt_int(n_matched)} are still matched to a candidate by time in the `synced` "
            "variant, probably often on a wrong touch (derived from `matching` and "
            "`variants.agreement`)."
        )
    out.append(
        f"- Kick recall (a candidate within 0.12 s / 0.25 s of a kick the synchronisation found; "
        f"only those kicks are in the denominator): {pct(sweep0.get('kick_recall_0.12'))} / "
        f"{pct(sweep0.get('kick_recall_0.25'))}."
    )
    out.append(
        f"- \"Other\" events stay on the per-half-offset clock: in the `synced` variant only "
        f"{pct(other_1to1)} of them receive their own candidate at {fmt(tol_s, 1)} s."
    )
    return "\n".join(out)


LITTLE_GAIN = 0.03  # in-sample minus held-out recall at most this at both tolerances: "adds little"


def _pass_count(rows: Any, tol: float) -> Any:
    for r in rows or []:
        if (r.get("match_id") == "ALL" and r.get("label_name") == "pass"
                and _num(r.get("tolerance_s")) is not None
                and abs(float(r["tolerance_s"]) - tol) < 1e-9):
            return r.get("n_events")
    return None


def heldout_offset_line(rec: Json) -> str | None:
    """The held-out check of the per-half offset, with its in-sample and no-offset comparators.

    All three numbers are pass-only recall on the same passes: held-out (``clock_crossfit``,
    the chosen per-half clock), in sample (``recall.aligned``, class ``pass``: offset fitted on
    all passes) and no offset (``clock_crossfit`` 'none'). The in-sample value is shown only
    when it covers the same number of passes. Rule: if in-sample minus held-out is at most
    ``LITTLE_GAIN`` at both tolerances, fitting the offset to the candidates "adds little" and
    the per-half-offset recall is "nearly, but not strictly, detector-independent"; otherwise
    the gain is stated and the recall is called not detector-independent.
    """
    cf = rec.get("clock_crossfit")
    chosen = _crossfit_row(cf, lambda c: "chosen" in c)
    none = _crossfit_row(cf, lambda c: c == "none")
    if chosen is None or none is None:
        return None
    n = chosen.get("n_events")
    held = (_num(chosen.get("recall_0.5")), _num(chosen.get("recall_1.0")))
    aligned = _get(rec, "recall", "aligned")
    ins = (_num(_recall_row(aligned, "pass", 0.5)), _num(_recall_row(aligned, "pass", 1.0)))
    same = all(_num(_pass_count(aligned, t)) == _num(n) for t in (0.5, 1.0))
    have_ins = same and None not in ins and None not in held
    text = (
        f"- Held-out check of the per-half offset, passes only so that the three numbers are "
        f"comparable (each of the {fmt_int(n)} passes scored once): with the offset fitted on "
        f"every other pass and scored on the rest, both ways round, {pct(held[0])} / "
        f"{pct(held[1])} of passes have a candidate within 0.5 s / 1.0 s"
    )
    if have_ins:
        text += f"; with the offset fitted on all passes (in sample) {pct(ins[0])} / {pct(ins[1])}"
    text += f"; with no offset {pct(none.get('recall_0.5'))} / {pct(none.get('recall_1.0'))}."
    if not have_ins:
        return text
    gain = max(float(i or 0.0) - float(h or 0.0) for i, h in zip(ins, held, strict=True))
    if gain <= LITTLE_GAIN:
        text += (" Fitting the offset to the candidates adds little, so the per-half-offset "
                 "recall is nearly, but not strictly, detector-independent.")
    else:
        text += (f" Fitting the offset to the candidates adds up to {100 * gain:.1f} percentage "
                 "points, so the per-half-offset recall is not detector-independent.")
    return text


def unsynced_matched(rec: Json) -> tuple[int, int] | None:
    """(passes and shots not synchronised, how many of them still match a candidate at the
    `synced` tolerance). Derived: one-to-one matched passes and shots (``matching.synced``,
    pass+shot) minus the matched synchronised ones (``variants.agreement.n_matched_synced``)."""
    tol = _num(_get(rec, "variant_tolerance_s", "synced"))
    agree = _get(rec, "variants", "agreement", default={}) or {}
    n_sync = _num(agree.get("n_synced_pass_shot"))
    n_sync_matched = _num(agree.get("n_matched_synced"))
    if tol is None or n_sync is None or n_sync_matched is None:
        return None
    total = matched = None
    for r in _get(rec, "matching", "synced", default=[]) or []:
        if (r.get("match_id") == "ALL" and r.get("label_name") == "pass+shot"
                and _num(r.get("tolerance_s")) is not None
                and abs(float(r["tolerance_s"]) - tol) < 1e-9):
            total, matched = _num(r.get("n_events")), _num(r.get("n_matched"))
    if total is None or matched is None:
        return None
    n_un = int(total - n_sync)
    n_m = int(matched - n_sync_matched)
    if n_un < 0 or not 0 <= n_m <= n_un:
        return None
    return n_un, n_m


CLASS_LABELS: dict[str, str] = {
    "no_event": "no event", "pass": "pass", "shot": "shot", "other": "other",
}


def block_per_class_table(res: Results) -> str:
    """Per-class precision / recall / F1 / support, primary labels, both levels, every model."""
    if res.get("lomo") is None:
        return _missing_file("lomo_metrics.json")
    cap = _cap(res)
    vb = lomo_variant(res, "synced")
    if vb is None:
        return "*Not yet run: no `synced` variant in `results/lomo_metrics.json`.*"
    tol = _get(vb, "dataset", "tolerance_s")
    out = [
        (
            f"Per class, primary `synced` labels (tolerance {fmt(tol, 1)} s), pooled over the "
            f"held-out matches. Each cell: precision / recall / F1. Support: labelled events "
            "(end to end) or candidate rows (candidate level)."
        ),
        "",
    ]
    for level, title, classes in (
        ("end_to_end", "End to end", ("pass", "shot", "other")),
        ("candidate", "Candidate level", ("no_event", "pass", "shot", "other")),
    ):
        out.append(f"**{title}:**")
        out.append("")
        header = ["Class (support)", *[model_label(n, cap) for n in LOMO_MODELS]]
        rows = []
        for c in classes:
            support = None
            cells = []
            for n in LOMO_MODELS:
                state, m = model_state(vb, n)
                if state != "complete" or m is None:
                    cells.append(_state_cell(state, m))
                    continue
                rec = _get(m, level, "per_class", c, default={}) or {}
                support = support if support is not None else rec.get("support")
                cells.append(" / ".join(fmt(rec.get(k)) for k in ("precision", "recall", "f1")))
            rows.append([f"{CLASS_LABELS[c]} ({fmt_int(support)})", *cells])
        out += table(header, rows)
        out.append("")
    out.append(_status_note(vb, LOMO_MODELS, cap))
    return "\n".join(out)


def block_data_table(res: Results) -> str:
    data = res.get("data")
    if data is None:
        return _missing_file("data_summary.json")
    rec = res.get("recall") or {}
    per_match = {p.get("match_id"): p for p in rec.get("per_match", []) or []}
    vb = lomo_variant(res, "synced") or {}
    rows_per_match = _get(vb, "dataset", "rows_per_match", default={}) or {}
    rows = []
    for m in data.get("matches", []):
        mid = m.get("match_id")
        pm = per_match.get(mid, {})
        epc = pm.get("events_per_class", {})
        cands = rows_per_match.get(mid, pm.get("n_candidates"))
        rows.append([
            f"`{mid}`",
            str(m.get("home_team", "")),
            str(m.get("away_team", "")),
            fmt_int(m.get("n_frames")),
            fmt_int(m.get("n_events")),
            fmt_int(cands),
            fmt_int(epc.get("pass")),
            fmt_int(epc.get("shot")),
            fmt_int(epc.get("other")),
        ])
    tot = data.get("totals", {})
    epc_all = _get(vb, "dataset", "events_per_class", default={}) or {}
    rows.append([
        "**All**", "", "",
        fmt_int(tot.get("n_frames")),
        fmt_int(tot.get("n_events")),
        fmt_int(_get(vb, "dataset", "n_rows")),
        fmt_int(epc_all.get("pass")),
        fmt_int(epc_all.get("shot")),
        fmt_int(epc_all.get("other")),
    ])
    out = [
        (
            "Per match: tracking frames (25 fps), events of every type in the feed, candidate "
            "ball-touch moments, and the labelled scoring events per class (co-timed events of "
            "one touch merged). Sources: `data_summary.json`, `candidate_recall.json`, "
            "`lomo_metrics.json`."
        ),
        "",
    ]
    out += table(
        ["Match", "Home", "Away", "Frames", "Events (all types)", "Candidates",
         "Passes", "Shots", "Other"],
        rows,
        "lllrrrrrr",
    )
    out.append("")
    for v in ("synced", "rawclock"):
        cc = _get(lomo_variant(res, v), "dataset", "class_counts")
        tol = _get(lomo_variant(res, v), "dataset", "tolerance_s")
        if isinstance(cc, Mapping):
            out.append(
                f"- Candidate labels, `{v}` ({fmt(tol, 1)} s): "
                + ", ".join(f"{c.replace('_', ' ')} {fmt_int(n)}" for c, n in cc.items())
                + "."
            )
    alive = _num(tot.get("n_frames_alive"))
    frames = _num(tot.get("n_frames"))
    if alive is not None and frames:
        out.append(f"- Ball in play in {pct(alive / frames)} of all frames (tracking feed flag).")
    return "\n".join(out)


def block_error_analysis(res: Results) -> str:
    err = res.get("errors")
    if err is None:
        return _missing_file("error_analysis.json")
    if not err.get("available"):
        return "*Not yet available: needs the `synced` LOMO predictions of XGBoost and TabPFN.*"
    cap = _cap(res)
    t = err.get("table_2x2", {})
    n = err.get("n_rows")
    acc = err.get("accuracy", {})
    folds = err.get("folds") or []
    out = [
        (
            f"XGBoost vs {model_label('tabpfn', cap)} on the {fmt_int(n)} candidate rows of the "
            f"{len(folds)} held-out matches both have (`synced` labels). They predict the same "
            f"class for {pct(err.get('agreement_rate'))} of the rows; accuracy "
            f"{pct(acc.get('xgboost'))} (XGBoost) and {pct(acc.get('tabpfn'))} (TabPFN)."
        ),
        "",
    ]
    out += table(
        ["", "TabPFN right", "TabPFN wrong"],
        [
            ["XGBoost right", fmt_int(t.get("both_right")), fmt_int(t.get("only_xgboost_right"))],
            ["XGBoost wrong", fmt_int(t.get("only_tabpfn_right")), fmt_int(t.get("both_wrong"))],
        ],
        "lrr",
    )
    out.append("")
    by = err.get("table_2x2_by_true_class", {})
    if by:
        rows = [
            [c.replace("_", " "), fmt_int(v.get("only_xgboost_right")),
             fmt_int(v.get("only_tabpfn_right")), fmt_int(v.get("both_wrong"))]
            for c, v in by.items()
        ]
        out += table(["True class", "Only XGBoost right", "Only TabPFN right", "Both wrong"], rows)
        out.append("")
    trips = (err.get("top_disagreement_triples") or [])[:5]
    if trips:
        out.append("Most frequent disagreements (true class: XGBoost / TabPFN, rows):")
        out.append("")
        for tr in trips:
            out.append(
                f"- {tr['true'].replace('_', ' ')}: {tr['xgboost'].replace('_', ' ')} / "
                f"{tr['tabpfn'].replace('_', ' ')}, {fmt_int(tr['count'])}"
            )
        out.append("")
    shift = err.get("feature_shift", {})
    if any(shift.get(g) for g in ("only_xgboost_right", "only_tabpfn_right")):
        out.append(
            "Rows only one model gets right, compared with all candidates (group mean minus "
            "overall mean, in overall standard deviations, sd):"
        )
        out.append("")
    for g, lab in (("only_xgboost_right", "Only XGBoost right"), ("only_tabpfn_right", "Only TabPFN right")):
        feats = (shift.get(g) or [])[:4]
        if feats:
            txt = ", ".join(f"`{f['feature']}` ({fmt_signed(f['std_diff'], 2)} sd)" for f in feats)
            out.append(f"- {lab}: {txt}.")
    return "\n".join(out).rstrip()


def block_setup_table(res: Results) -> str:
    cfg = res.get("config")
    if cfg is None:
        return _missing_file("run_config.json")
    v = cfg.get("versions", {})
    tp = cfg.get("tabpfn", {})
    xg = cfg.get("xgboost", {})
    rl = cfg.get("rules", {})
    seeds = cfg.get("seeds", {})
    lc = cfg.get("learning_curve", {})
    boot = cfg.get("bootstrap", {})
    tols = cfg.get("tolerances_s", {})
    grid = xg.get("grid", []) or []
    grid_txt = "; ".join(
        f"depth {g.get('max_depth')}, {g.get('n_estimators')} trees at {g.get('learning_rate')}"
        for g in grid
    )
    rgrid = rl.get("grid", {}) or {}
    n_rule = math.prod(len(x) for x in rgrid.values()) if rgrid else 0
    rows = [
        ["Python and packages", ", ".join(f"{k} {val}" for k, val in v.items())],
        ["TabPFN", (f"package {tp.get('package')}, weights `{tp.get('weights')}` "
                    f"(model {tp.get('model_version')}), device {tp.get('device')}")],
        ["TabPFN constructor", f"`{tp.get('constructor')}`"],
        ["TabPFN context cap", (f"{fmt_int(tp.get('context_cap'))} rows "
                                f"({tp.get('context_cap_rule')}); `tabpfn_full`: no cap")],
        ["XGBoost grid", f"{grid_txt}; fixed {xg.get('fixed_params')}"],
        ["XGBoost selection", str(xg.get("selection"))],
        ["Rule baseline", (f"{len(rl.get('rules', []))} ordered rules, {len(rgrid)} thresholds "
                           f"on a {n_rule}-point grid; {rl.get('selection')}")],
        ["Seeds", ", ".join(f"{k} {val}" for k, val in seeds.items())],
        ["Bootstrap", f"{fmt_int(boot.get('n_boot'))} resamples, unit {boot.get('unit')}"],
        ["Tolerances", ", ".join(f"`{k}` {fmt(val, 1)} s" for k, val in tols.items())],
        ["Learning curve", f"{lc.get('repeats')} repeats configured; rows "
                           + ", ".join("all" if s is None else f"{s:,}" for s in lc.get("row_sizes", []))
                           + "; matches " + ", ".join(str(s) for s in lc.get("match_sizes", []))],
        ["Features", f"{len(cfg.get('feature_names', []))} (`features.FEATURE_NAMES`)"],
        ["Platform", f"{_get(cfg, 'platform', 'system')} {_get(cfg, 'platform', 'machine')}, CPU only"],
    ]
    out = table(["Setting", "Value"], rows, "ll")
    out.append("")
    times = cfg.get("stage_wall_seconds", {}) or {}
    stages = ("lomo", "curve_rows", "curve_matches", "rawclock", "tabpfn_full")
    trows = []
    for s in stages:
        t = times.get(s)
        if isinstance(t, Mapping):
            trows.append([f"`{s}`", fmt_seconds(t.get("total_seconds")), fmt_int(t.get("runs"))])
        else:
            trows.append([f"`{s}`", "not yet run", ""])
    out.append("Measured wall time per stage of `scripts/run_full.sh` on this machine "
               "(summed over runs of the stage; a stage run twice, e.g. learning curves extended "
               "from 3 to 10 repeats, adds up):")
    out.append("")
    out += table(["Stage", "Wall time", "Runs"], trows, "lrr")
    total = sum(float(_get(times, s, "total_seconds", default=0) or 0) for s in stages)
    out.append("")
    lead = "Total so far" if missing_items(res) else "Total"
    out.append(f"*{lead}: {fmt_seconds(total)}.*")
    return "\n".join(out)


BLOCKS: dict[str, Callable[[Results], str]] = {
    "summary": block_summary,
    "headline": block_headline,
    "lomo_table": block_lomo_table,
    "paired_table": block_paired_table,
    "learning_curve_table": block_learning_curve_table,
    "variants_table": block_variants_table,
    "per_class_table": block_per_class_table,
    "data_table": block_data_table,
    "error_analysis": block_error_analysis,
    "setup_table": block_setup_table,
}


def render_blocks(res: Results) -> dict[str, str]:
    return {name: fn(res).rstrip() for name, fn in BLOCKS.items()}


# ---------------------------------------------------------------------------
# README regions
# ---------------------------------------------------------------------------


class MarkerError(ValueError):
    """Malformed markers: unclosed or duplicated regions."""


@dataclass
class Region:
    name: str
    start: int  # index just after the BEGIN marker
    end: int  # index of the END marker


def find_regions(text: str) -> list[Region]:
    regions: list[Region] = []
    seen: set[str] = set()
    pos = 0
    while True:
        m = BEGIN_RE.search(text, pos)
        if m is None:
            break
        name = m.group(1)
        if name in seen:
            raise MarkerError(f"duplicate region '{name}'")
        seen.add(name)
        end_marker = END_FMT.format(name=name)
        end = text.find(end_marker, m.end())
        nxt = BEGIN_RE.search(text, m.end())
        if end < 0 or (nxt is not None and nxt.start() < end):
            raise MarkerError(f"region '{name}' has no matching '{end_marker}'")
        regions.append(Region(name, m.end(), end))
        pos = end + len(end_marker)
    return regions


@dataclass
class UpdateReport:
    text: str
    changed: list[str]
    unchanged: list[str]
    missing_markers: list[str]  # blocks without a region in the README
    unknown_markers: list[str]  # regions without a block


def update_text(text: str, blocks: Mapping[str, str]) -> UpdateReport:
    """Replace the body of every known region; text outside the markers is untouched."""
    regions = find_regions(text)
    pieces: list[str] = []
    pos = 0
    changed, unchanged, unknown = [], [], []
    for r in regions:
        pieces.append(text[pos:r.start])
        old = text[r.start:r.end]
        if r.name in blocks:
            new = "\n\n" + blocks[r.name].strip("\n") + "\n\n"
            (changed if new != old else unchanged).append(r.name)
            pieces.append(new)
        else:
            unknown.append(r.name)
            pieces.append(old)
        pos = r.end
    pieces.append(text[pos:])
    names = {r.name for r in regions}
    missing = [b for b in blocks if b not in names]
    return UpdateReport("".join(pieces), changed, unchanged, missing, unknown)


def outside_regions(text: str) -> str:
    """The README text with every generated region's body removed (markers kept)."""
    pieces, pos = [], 0
    for r in find_regions(text):
        pieces.append(text[pos:r.start])
        pos = r.end
    pieces.append(text[pos:])
    return "".join(pieces)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def run(readme: Path, results_dir: Path, check: bool = False) -> int:
    if not readme.exists():
        print(f"error: {readme} does not exist", file=sys.stderr)
        return 2
    text = readme.read_text(encoding="utf-8")
    blocks = render_blocks(load_results(results_dir))
    try:
        rep = update_text(text, blocks)
    except MarkerError as exc:
        print(f"error: {readme}: {exc}", file=sys.stderr)
        return 2
    status = 0
    if rep.missing_markers:
        print(f"{readme} has no marker for block(s): {', '.join(rep.missing_markers)} "
              f"(add '{BEGIN_FMT.format(name='NAME')}' ... '{END_FMT.format(name='NAME')}')")
        status = 1
    if rep.unknown_markers:
        print(f"{readme} has marker(s) for unknown block(s): {', '.join(rep.unknown_markers)}")
        status = 1
    if check:
        if rep.changed:
            print(f"out of date: {', '.join(rep.changed)} (run `make readme`)")
            status = 1
        elif status == 0:
            print(f"{readme}: all {len(rep.unchanged)} generated regions are up to date")
        return status
    if rep.text != text:
        readme.write_text(rep.text, encoding="utf-8")
    print(f"updated: {', '.join(rep.changed) or 'none'}; unchanged: {', '.join(rep.unchanged) or 'none'}")
    return status


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    p.add_argument("--readme", type=Path, default=Path("README.md"))
    p.add_argument("--results-dir", type=Path, default=Path("results"))
    p.add_argument("--check", action="store_true", help="exit 1 if any region is out of date")
    args = p.parse_args(argv)
    return run(args.readme, args.results_dir, args.check)


if __name__ == "__main__":
    raise SystemExit(main())
