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
  (no clock, no randomness); the only timestamp shown is ``generated_at`` from
  ``run_config.json``.
* Partial results are visibly partial: a model or stage that has not run renders
  as "not yet run", a model with missing folds as "running: k of 7 folds", and the
  learning-curve block states how many of the planned repeats it is based on.
* Learning curves use only the repeats that are complete (every planned size)
  for every model compared, the same rule as ``visualize.select_complete_repeats``.
  The JSON's own ``summary`` / ``paired_tabpfn_minus_xgboost`` entries are quoted
  only where they cover exactly those repeats (same count); otherwise the means and
  differences are computed here from the per-repeat ``rows``.
* The ``headline`` sentences are chosen by explicit rules (see ``headline_lines``):
  a paired difference whose 95% interval contains 0 is reported as "no clear
  difference", otherwise as "X ahead by d"; learning-curve sizes are listed as
  above / below / level by the sign of the mean difference rounded to 3 decimals.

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
    if used_summary or used_paired:
        st.sources.append(
            "macro F1 from the file's `summary` / `paired_tabpfn_minus_xgboost` entries, which "
            "cover exactly these repeats"
        )
    if computed:
        st.sources.append("macro F1 computed from the per-repeat `rows`")
    st.sources.append("pass F1 computed from the per-repeat `rows`")
    return st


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
}
PAIR_SHORT: dict[str, tuple[str, str]] = {
    "tabpfn_minus_xgboost": ("TabPFN", "XGBoost"),
    "tabpfn_full_minus_tabpfn": ("full context", "capped"),
}

PAIRED_METRICS: tuple[tuple[str, str], ...] = (
    ("end_to_end_pass_f1", "end-to-end pass F1"),
    ("end_to_end_macro_f1", "end-to-end macro F1"),
    ("candidate_pass_f1", "candidate-level pass F1"),
    ("candidate_macro_f1", "candidate-level macro F1"),
)


def paired_sentence(block: Json, a_label: str, b_label: str, a_short: str, b_short: str) -> str:
    """One sentence on a paired comparison, worded by the interval rule."""
    verdicts = {k: _paired_verdict(block.get(k)) for k, _ in PAIRED_METRICS}
    present = [(k, lab) for k, lab in PAIRED_METRICS if verdicts[k] is not None]
    if not present:
        return f"{a_label} vs {b_label}: no paired comparison available yet."

    def dci(k: str) -> str:
        rec = block[k]
        return f"{fmt_signed(rec['difference'])} {fmt_ci(rec['ci95'], 3, signed=True)}"

    folds = block.get("folds") or []
    where = f"on the {len(folds)} held-out matches both have" if folds else "on the shared folds"
    if all(verdicts[k] == "none" for k, _ in present):
        shown = present[0], present[-1]
        detail = "; ".join(f"{lab} {dci(k)}" for k, lab in dict(shown).items())
        return (
            f"{a_label} and {b_label} are statistically indistinguishable {where}: the paired "
            f"95% interval of {a_short} minus {b_short} contains 0 for every metric ({detail})."
        )
    parts = []
    for k, lab in present:
        v = verdicts[k]
        d = _num(block[k]["difference"]) or 0.0
        ci = fmt_ci(block[k]["ci95"], 3, signed=True)
        if v == "a":
            parts.append(f"{lab}: {a_short} ahead by {fmt(abs(d), 3)} {ci}")
        elif v == "b":
            parts.append(f"{lab}: {b_short} ahead by {fmt(abs(d), 3)} {ci}")
        else:
            parts.append(f"{lab}: no clear difference, {dci(k)}")
    return f"{a_label} minus {b_label}, paired {where}: " + "; ".join(parts) + "."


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


def _curve_clause(st: CurveStats) -> str:
    head = f"by training {st.curve} ({len(st.repeats)} of {st.planned} planned repeats)"
    if not ({"tabpfn", "xgboost"} <= set(st.models)) or not st.repeats:
        return f"{head}: not yet available for both TabPFN and XGBoost"

    def short(s: int | None) -> str:
        return size_label(st.curve, s)

    def reach(model: str) -> str:
        s = reach_size(st, model)
        return "no size" if s == "none" else short(s)  # type: ignore[arg-type]

    def listing(sizes: list[int | None], paired: Mapping[int | None, tuple[Any, ...]]) -> str:
        if not sizes:
            return "no size"
        return _join([f"{short(s)} ({paired[s][1]}/{paired[s][2]})" for s in sizes])

    def compare(metric: str, lead: str) -> str:
        cmp = compare_sizes(st, metric)
        paired = st.paired if metric == "macro" else st.paired_pass
        parts = [f"{cat} at {listing(cmp[cat], paired)}" for cat in ("above", "below", "level")
                 if cmp[cat]]
        return f"{lead}: " + "; ".join(parts) if parts else f"{lead}: no paired sizes"

    return (
        f"{head}, TabPFN reaches {round(REACH_SHARE * 100)}% of its own best mean macro F1 at "
        f"{reach('tabpfn')} and XGBoost at {reach('xgboost')}. "
        f"{compare('macro', 'Mean macro F1 of TabPFN vs XGBoost')}. "
        f"{compare('pass', 'Mean pass F1 of TabPFN vs XGBoost')}"
    )


def headline_lines(res: Results) -> list[str]:
    """The 3-5 rule-based bullets that answer the two questions of the repo."""
    cap = _cap(res)
    lines: list[str] = []
    vb = lomo_variant(res, "synced")
    gen = _get(res.get("config"), "generated_at")
    missing = _get(res.get("config"), "missing")
    if missing is None:
        missing = _get(res.get("lomo"), "missing", default=[])
    status = f"*Result files generated {gen}." if gen else "*Result files: no `run_config.json` yet."
    if missing:
        status += f" Still missing: {len(missing)} item(s) of the planned run; see the notes under each table.*"
    else:
        status += " Nothing listed as missing.*"
    lines.append(status)
    lines.append("")
    if vb is None:
        lines.append("- Leave-one-match-out results: not yet run.")
        return lines
    tol = _get(vb, "dataset", "tolerance_s")
    best = _best_model(vb, "end_to_end", "pass")
    if best is None:
        lines.append("- Passes: no model has finished all folds yet.")
    else:
        name, m = best
        f1 = _class_f1(m, "end_to_end", "pass")[0]
        # The best model plus every model directly paired with it (a paired block exists)
        # whose 95% interval on end-to-end pass F1 contains 0.
        names = [name]
        for key, (a, b) in PAIRED_MODELS.items():
            other = b if a == name else a if b == name else None
            if other is None or model_state(vb, other)[0] != "complete":
                continue
            if _paired_verdict(_get(vb, "paired", key, "end_to_end_pass_f1")) == "none":
                names.append(other)
        pair_txt = ""
        if len(names) == 2:
            pair_txt = "; the paired interval of their difference contains 0"
        elif len(names) > 2:
            pair_txt = f"; the paired interval of each difference to {model_label(name, cap)} contains 0"
        models = [model_state(vb, n)[1] for n in names]
        e2e = _join([fmt_val_ci(*_class_f1(mm, "end_to_end", "pass")) for mm in models if mm])
        cand = _join([fmt_val_ci(*_class_f1(mm, "candidate", "pass")) for mm in models if mm])
        who = _join([model_label(n, cap) for n in names])
        rules_state, rules = model_state(vb, "rules")
        rules_txt = ""
        if rules_state == "complete" and rules is not None and name != "rules":
            rules_txt = f"; the rule baseline reaches {fmt(_class_f1(rules, 'end_to_end', 'pass')[0])}"
        lines.append(
            f"- **Passes are detected {_quality_word(float(f1))}.** End to end, "
            + ("the highest-scoring model, " if len(names) == 1
               else f"the {'two' if len(names) == 2 else 'three'} highest-scoring models, ")
            + f"{who}, find{'s' if len(names) == 1 else ''} labelled passes within "
            f"{fmt(tol, 1)} s with F1 {e2e} (leave-one-match-out, bootstrap 95% intervals in "
            f"brackets{pair_txt}); candidate-level pass F1 {cand}{rules_txt}."
        )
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
        cis = [_class_f1(mm, "end_to_end", "shot")[1] for _, mm in shot_models]
        ok = all(isinstance(c, Sequence) and len(c) == 2 and None not in c for c in cis)
        widths = [float(c[1]) - float(c[0]) for c in cis] if ok else []
        wide = " wide" if widths and min(widths) >= 0.1 else ""
        overlap = ""
        if ok and len(cis) > 1:
            lo, hi = max(float(c[0]) for c in cis), min(float(c[1]) for c in cis)
            overlap = (
                "; the intervals overlap, so the shot ranking is not settled" if lo <= hi
                else "; the intervals do not overlap"
            )
        lines.append(
            f"- **Shots are uncertain:** only {fmt_int(n_shots)} labelled shots in {N_MATCHES} "
            f"matches; end-to-end shot F1 (with{wide} intervals) is {_join(parts)}{overlap}."
        )
    best_other = _best_model(vb, "end_to_end", "other")
    if best_other is not None:
        name, m = best_other
        f1 = _num(_class_f1(m, "end_to_end", "other")[0]) or 0.0
        word = "weak" if f1 < 0.4 else "moderate"
        text = (
            f"- **\"Other\" on-ball events (duels, tackles, clearances) are {word}:** the best "
            f"end-to-end F1 is {fmt(f1)}, from "
            + ("the rule baseline" if name == "rules" else model_label(name, cap))
        )
        learned = [
            _num(_class_f1(mm, "end_to_end", "other")[0])
            for nm in ("xgboost", "tabpfn")
            for st_, mm in [model_state(vb, nm)]
            if st_ == "complete" and mm is not None
        ]
        if name == "rules" and learned and all(x is not None and x < f1 for x in learned):
            text += (
                f", and the rule baseline beats both learned models on this class "
                f"(they reach {_join([fmt(x) for x in learned])})"
            )
        lines.append(
            text + ". This class keeps the noisy event clock, so it pulls every macro F1 down."
        )
    paired = _get(vb, "paired", "tabpfn_minus_xgboost")
    if isinstance(paired, Mapping):
        sent = paired_sentence(paired, model_label("tabpfn", cap), "XGBoost", "TabPFN", "XGBoost")
        full = _get(vb, "paired", "tabpfn_full_minus_tabpfn")
        if isinstance(full, Mapping):
            sent += " Without the context cap: " + paired_sentence(
                full, "TabPFN (full context)", model_label("tabpfn", cap),
                "full context", "capped",
            )
        else:
            sent += " TabPFN without the context cap: not yet run."
        lines.append(f"- **Full training size:** {sent}")
    else:
        lines.append("- **Full training size:** TabPFN vs XGBoost paired comparison not yet run.")
    stats = [curve_stats(res, c) for c in CURVES]
    if any(s is None for s in stats):
        lines.append("- **Data efficiency (learning curve):** not yet run.")
    elif all(not s.repeats for s in stats if s is not None):
        planned = max(s.planned for s in stats if s is not None)
        lines.append(
            f"- **Data efficiency (learning curve):** not yet run (0 of {planned} planned repeats "
            f"complete for every model)."
        )
    else:
        clauses = ". ".join(
            (c := _curve_clause(s))[0].upper() + c[1:] for s in stats if s is not None
        )
        lines.append(
            "- **Data efficiency (learning curve, one held-out match per repeat, the same for "
            f"every model; repeats won by TabPFN in brackets):** {clauses}."
        )
    return lines


def block_headline(res: Results) -> str:
    return "\n".join(headline_lines(res))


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
            f"Leave-one-match-out over {ds.get('n_matches', 'n/a')} matches, primary `synced` "
            f"labels (tolerance {fmt(ds.get('tolerance_s'), 1)} s). Each cell: F1 and, in "
            f"brackets, the percentile bootstrap 95% interval ({fmt_int(boot.get('n_boot'))} "
            "resamples of match halves)."
        ),
        "",
    ]
    for level, title in (("end_to_end", "End to end"), ("candidate", "Candidate level")):
        if level == "end_to_end":
            ev = ds.get("events_per_class", {})
            out.append(
                f"**{title}** ({fmt_int(ds.get('n_events'))} labelled events; an event is found "
                f"when a candidate predicted as its class lies within {fmt(ds.get('tolerance_s'), 1)} s, "
                f"one-to-one; macro F1 over pass, shot and other):"
            )
            counts = {c: ev.get(c) for c in ("pass", "shot", "other")}
            unit = "events"
        else:
            cc = ds.get("class_counts", {})
            out.append(
                f"**{title}** ({fmt_int(ds.get('n_rows'))} candidate rows; each candidate "
                f"classified; macro F1 over no event, pass, shot and other):"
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
    pairs = (
        ("tabpfn_minus_xgboost", "tabpfn", "xgboost"),
        ("tabpfn_full_minus_tabpfn", "tabpfn_full", "tabpfn"),
    )
    out = [
        (
            "Paired differences on the same held-out matches (`synced` labels); the bootstrap "
            "resamples match halves and uses the same draws for both models. A 95% interval that "
            "contains 0 means no clear difference."
        ),
        "",
    ]
    rows = []
    notes = []
    for key, a, b in pairs:
        blk = _get(vb, "paired", key)
        comp = f"{model_label(a, cap)} minus {model_label(b, cap)}"
        if not isinstance(blk, Mapping):
            rows.append([comp, "all", "not yet run", "", "", "", ""])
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
        header = ["Training size", *[f"{SHORT_LABELS[m]} macro F1" for m in ms]]
        both = {"tabpfn", "xgboost"} <= set(ms)
        if both:
            header += ["TabPFN minus XGBoost (macro)", "TabPFN wins"]
        header += [f"{SHORT_LABELS[m]} pass F1" for m in ms]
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
                cells.append(f"{wins} of {n}")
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
        if curve == "rows":
            out.append("")
            out.append(
                f"*Beyond {cap:,} training rows TabPFN is fitted on a class-stratified "
                f"{cap:,}-row subsample, while XGBoost and the rules see every row.*"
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
                    fmt(_class_f1(m, "end_to_end", "pass")[0]),
                    fmt(_class_f1(m, "end_to_end", None)[0]),
                    fmt(_class_f1(m, "candidate", "pass")[0]),
                    fmt(_class_f1(m, "candidate", None)[0]),
                ])
        out += table(
            ["Model", "Labels (tolerance)", "End-to-end pass F1", "End-to-end macro F1",
             "Candidate pass F1", "Candidate macro F1"],
            rows,
            "llrrrr",
        )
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
        ["Candidate recall, per-half offset (`rawclock` labels; detector-independent)",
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
            trows.append([f"`{s}`", fmt_seconds(t.get("total_seconds")), fmt_int(t.get("runs")),
                          str(t.get("last_finished", ""))])
        else:
            trows.append([f"`{s}`", "not yet run", "", ""])
    out.append("Measured wall time per stage of `scripts/run_full.sh` on this machine "
               "(summed over runs of the stage; a stage run twice, e.g. learning curves extended "
               "from 3 to 10 repeats, adds up):")
    out.append("")
    out += table(["Stage", "Wall time", "Runs", "Last finished (UTC)"], trows, "lrrl")
    total = sum(float(_get(times, s, "total_seconds", default=0) or 0) for s in stages)
    out.append("")
    out.append(f"*Total so far: {fmt_seconds(total)}. Results generated {cfg.get('generated_at')}.*")
    return "\n".join(out)


BLOCKS: dict[str, Callable[[Results], str]] = {
    "headline": block_headline,
    "lomo_table": block_lomo_table,
    "paired_table": block_paired_table,
    "learning_curve_table": block_learning_curve_table,
    "variants_table": block_variants_table,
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
