"""Usage: check_doc.py <doc.md> [--lines LO HI] [--quiet] [--partial] [--show NAME ...]

Parses a doc-source file, runs every ```python run block and reports:
  * coverage: functions / classes / methods / nested functions of the module that have no entry
    (with --partial, missing entries are listed but do not count as errors)
  * entries whose name or line does not match the code
  * every example block that raised, with its traceback
  * style problems (output too long / too wide)
By default the output of every run block is printed so you can review it. --quiet prints
only problems. --show NAME limits the printed outputs to the named entries.
"""
from __future__ import annotations

import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from doclib import REPO, inventory, parse_file, run_entry  # noqa: E402

args = sys.argv[1:]
quiet = "--quiet" in args
partial = "--partial" in args
show: set[str] = set()
lo, hi = 0, 10**9
if "--lines" in args:
    i = args.index("--lines")
    lo, hi = int(args[i + 1]), int(args[i + 2])
    args = args[:i] + args[i + 3 :]
if "--show" in args:
    i = args.index("--show")
    show = {a for a in args[i + 1 :] if not a.startswith("--")}
path = Path(args[0])
sections = parse_file(path)
problems: list[str] = []
notes: list[str] = []
jobs = []
for sec in sections:
    if sec.kind == "TESTS":
        inv = inventory(REPO / sec.path)
        text = "".join(b.text for b in sec.intro)
        listed = set(re.findall(r"^- `([A-Za-z_][\w.]*)`", text, flags=re.M))
        missing = [q for q in inv if q not in listed]
        extra = [q for q in listed if q not in inv]
        if missing:
            problems.append(f"{sec.path}: tests/helpers without a bullet: {missing}")
        if extra:
            problems.append(f"{sec.path}: bullets that match no function: {extra}")
        continue
    is_py = sec.path.endswith(".py")
    inv = inventory(REPO / sec.path) if is_py else {}
    names = [e.name for e in sec.entries]
    dup = {n for n in names if names.count(n) > 1}
    if dup:
        problems.append(f"{sec.path}: duplicate entries {sorted(dup)}")
    if is_py:
        missing = [q for q in inv if q not in names and lo <= inv[q][0] < hi]
        if missing:
            (notes if partial else problems).append(
                f"{sec.path}: {len(missing)} of {len(inv)} definitions have no entry: {missing}")
        for e in sec.entries:
            if e.name not in inv:
                problems.append(f"{sec.path}: entry {e.name!r} matches no definition in the code")
            else:
                line, kind = inv[e.name]
                if e.line != line:
                    problems.append(f"{e.name}: line should be {line}, not {e.line}")
                if e.kind != kind:
                    problems.append(f"{e.name}: kind should be {kind}, not {e.kind}")
            if not any(b.kind != "md" for b in e.blocks):
                problems.append(f"{e.name}: no example block at all")
    setup_code = [b.text for b in sec.setup if b.kind == "run"]
    if setup_code:
        jobs.append((sec, None, setup_code))
    for e in sec.entries:
        code = [b.text for b in e.blocks if b.kind == "run"]
        if code:
            jobs.append((sec, e, code))


def work(job):
    sec, e, code = job
    setup_code = [b.text for b in sec.setup if b.kind == "run"]
    if e is None:
        return run_entry([], code)
    return run_entry(setup_code, code)


with ThreadPoolExecutor(max_workers=3) as ex:
    results = list(ex.map(work, jobs))

for (sec, e, code), res in zip(jobs, results):
    name = e.name if e else "SETUP"
    for i, r in enumerate(res):
        if r.get("err"):
            problems.append(f"{name} block {i + 1} FAILED:\n{r['err']}")
            continue
        out = r["out"]
        lines = out.splitlines()
        if e is not None and not out.strip() and not r["images"]:
            problems.append(f"{name} block {i + 1}: prints nothing (an example must show its result)")
        if len(lines) > 45:
            problems.append(f"{name} block {i + 1}: output has {len(lines)} lines (keep it under 45)")
        wide = max((len(x) for x in lines), default=0)
        if wide > 110:
            problems.append(f"{name} block {i + 1}: output line of {wide} chars (keep under 110)")
        if not quiet and (not show or name in show):
            print(f"--- {name} [block {i + 1}] " + "-" * 40)
            print(out.rstrip())
            if r["images"]:
                print(f"[{len(r['images'])} image(s), {sum(len(x) for x in r['images']) * 3 // 4 // 1024} KB]")

n_entries = sum(len(s.entries) for s in sections)
print(f"\n== {path.name}: {len(sections)} section(s), {n_entries} entries, {len(jobs)} runnable groups")
for n in notes:
    print("NOTE:", n)
if problems:
    print(f"== {len(problems)} PROBLEM(S):")
    for p in problems:
        print(" *", p)
    sys.exit(1)
print("== OK")
