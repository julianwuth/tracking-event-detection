"""Build the function guide (Markdown pages under docs/guide/) from docs/guide/source/.

Usage, from the repository root, with the project environment and the data in place
(``make data dataset``; TabPFN weights for the two TabPFN examples):

    .venv/bin/python docs/guide/tools/build_md.py            # reuse cached example outputs
    DOC_NOCACHE=1 .venv/bin/python docs/guide/tools/build_md.py   # run every example again

Every ```python run block of the sources is executed and its real output is written under
it. The build fails (exit 1) if an example raises or a definition of a module has no entry.
"""
from __future__ import annotations

import ast
import base64
import hashlib
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from doclib import GUIDE, REPO, Block, Entry, Section, inventory, parse_file, run_entry  # noqa: E402

SOURCE = GUIDE / "source"
IMG = GUIDE / "img"

# (path, page name, one-line role) in pipeline order
MODULES = [
    ("src/tracking_events/schema.py", "schema", "Shared constants and the MatchData container"),
    ("src/tracking_events/data.py", "data", "Download, convert and cache the matches"),
    ("src/tracking_events/candidates.py", "candidates", "Find ball-touch moments with physics rules"),
    ("src/tracking_events/labels.py", "labels", "Put event labels on the candidates"),
    ("src/tracking_events/features.py", "features", "Describe each candidate with numbers"),
    ("src/tracking_events/build_dataset.py", "build_dataset", "Assemble the modelling tables"),
    ("src/tracking_events/models.py", "models", "Rules, XGBoost and TabPFN classifiers"),
    ("src/tracking_events/evaluate.py", "evaluate", "Splits, scores and confidence intervals"),
    ("src/tracking_events/run_experiments.py", "run_experiments", "Run every experiment, write results"),
    ("src/tracking_events/visualize.py", "visualize", "Figures and the pitch animation"),
    ("src/tracking_events/readme_tables.py", "readme_tables", "Regenerate the README numbers"),
    ("scripts/preflight.py", "preflight", "Check data and TabPFN are reachable"),
    ("scripts/preflight_timing.py", "preflight_timing", "Time TabPFN on CPU"),
    ("scripts/run_full.sh", "run_full", "Run all experiment stages in order"),
]
KIND = {"function": "function", "class": "class", "method": "method", "nested": "nested function"}

LINKS: dict[str, dict[str, str]] = {}  # page -> {qualified name: anchor}
GLOBAL: dict[str, list[tuple[str, str]]] = {}  # bare name -> [(page, anchor)]
IMAGES: dict[str, bytes] = {}


def anchor(qual: str) -> str:
    lead = "u-" if qual.startswith("_") else ""
    return lead + qual.strip("_").replace("._", ".u-").replace(".", "--").replace("_", "-")


def fence(text: str, lang: str = "") -> str:
    """A fenced code block whose fence is longer than any run of backticks inside."""
    longest = max((len(m) for m in re.findall(r"`+", text)), default=0)
    ticks = "`" * max(3, longest + 1)
    return f"{ticks}{lang}\n{text.rstrip()}\n{ticks}\n"


# ---------------------------------------------------------------- source code access
class Source:
    def __init__(self, path: str):
        self.lines = (REPO / path).read_text().splitlines()
        self.nodes: dict[str, ast.AST] = {}
        if path.endswith(".py"):

            def walk(node: ast.AST, prefix: str) -> None:
                for ch in ast.iter_child_nodes(node):
                    if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        self.nodes[prefix + ch.name] = ch
                        walk(ch, prefix + ch.name + ".")
                    else:
                        walk(ch, prefix)

            walk(ast.parse("\n".join(self.lines)), "")

    def signature(self, qual: str) -> str | None:
        n = self.nodes.get(qual)
        if n is None:
            return None
        start = min([n.lineno] + [d.lineno for d in n.decorator_list])
        if isinstance(n, ast.ClassDef):
            end = n.lineno
        else:
            end = max(n.body[0].lineno - 1, n.lineno)
            while end > n.lineno and not self.lines[end - 1].rstrip().endswith(":"):
                end -= 1
        text = self.lines[start - 1 : end]
        indent = min(len(x) - len(x.lstrip()) for x in text if x.strip())
        return "\n".join(x[indent:] for x in text)


# ---------------------------------------------------------------- running the examples
def run_blocks(blocks: list[Block], setup: list[str], where: str, errors: list[str]) -> None:
    runnable = [b for b in blocks if b.kind == "run"]
    if not runnable:
        return
    for b, r in zip(runnable, run_entry(setup, [b.text for b in runnable])):
        if r.get("err"):
            errors.append(f"{where}: {r['err'][-800:]}")
        b.out, b.images = r["out"], r["images"]


def run_all(mods: dict[str, list[Section]], extra: list[tuple[str, Entry]]) -> list[str]:
    errors: list[str] = []
    jobs = []
    for secs in mods.values():
        for sec in secs:
            setup = [b.text for b in sec.setup if b.kind == "run"]
            jobs.append((sec.setup, [], f"{sec.src_file}:SETUP"))
            jobs += [(e.blocks, setup, f"{sec.src_file}:{e.name}") for e in sec.entries]
    jobs += [(e.blocks, [], name) for name, e in extra]
    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(lambda j: run_blocks(j[0], j[1], j[2], errors), jobs))
    return errors


# ---------------------------------------------------------------- rendering
def link_names(text: str, page: str, self_anchor: str = "") -> str:
    """Turn `name` into a link when it names an entry of the guide (outside code fences)."""

    def one(m: re.Match) -> str:
        raw = m.group(1)
        name = re.sub(r"\(.*\)$", "", raw)
        target = None
        if name in LINKS.get(page, {}):
            target = (page, LINKS[page][name])
        else:
            head, _, rest = name.partition(".")
            if rest and rest in LINKS.get(head, {}):
                target = (head, LINKS[head][rest])
            elif len(GLOBAL.get(name, [])) == 1:
                target = GLOBAL[name][0]
        if target is None or (target[0] == page and target[1] == self_anchor):
            return m.group(0)
        file = "" if target[0] == page else f"{target[0]}.md"
        return f"[`{raw}`]({file}#{target[1]})"

    out, in_fence = [], False
    for line in text.splitlines(keepends=True):
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        out.append(line if in_fence else re.sub(r"(?<![\[`])`([^`\n]{2,80})`(?![`\]])", one, line))
    return "".join(out)


def render(blocks: list[Block], page: str, self_anchor: str = "") -> str:
    parts = []
    for b in blocks:
        if b.kind == "md":
            parts.append(link_names(b.text.strip("\n"), page, self_anchor) + "\n")
        elif b.kind == "run":
            parts.append(fence(b.text, "python"))
            if (b.out or "").strip():
                parts.append("Output:\n\n" + fence(b.out, "text"))
            for b64 in b.images:
                data = base64.b64decode(b64)
                name = hashlib.sha1(data).hexdigest()[:16] + ".png"
                IMAGES[name] = data
                parts.append(f"![Figure produced by the example above](img/{name})\n")
        else:
            parts.append("Shown, not executed:\n\n" + fence(b.text, "python"))
    return "\n".join(parts)


def module_page(path: str, page: str, role: str, secs: list[Section], tests: list[Section]) -> str:
    src = Source(path)
    entries = sorted(((s, e) for s in secs for e in s.entries), key=lambda se: se[1].line or 0)
    out = [
        f"# {page}\n",
        f"`{path}` · {role} · {len(entries)} definition{'s' if len(entries) != 1 else ''} explained"
        " · [back to the guide](README.md)\n",
        render(secs[0].intro, page),
        "## Contents\n",
    ]
    for _, e in entries:
        indent = "  " * min(e.name.count("."), 2)
        out.append(f"{indent}- [`{e.name}`](#{LINKS[page][e.name]}) · {KIND.get(e.kind, e.kind)}")
    if tests:
        out.append("- [Tests](#tests)")
    out.append("")
    done: set[str] = set()
    for sec, e in entries:
        if sec.src_file not in done:
            done.add(sec.src_file)
            if sec.setup:
                title = "Setup for the examples" + (" in this part of the module" if len(secs) > 1 else "")
                out += [f"## {title}\n", render(sec.setup, page)]
        a = LINKS[page][e.name]
        short = e.name.split(".")[-1]
        tags = KIND.get(e.kind, e.kind)
        if short.startswith("_") and not short.startswith("__"):
            tags += ", internal helper"
        out += [
            "---\n",
            f'<a id="{a}"></a>\n',
            f"## `{e.name}`\n",
            f"*{tags}* · [`{path.split('/')[-1]}:{e.line}`](../../{path}#L{e.line})\n",
        ]
        sig = src.signature(e.name)
        if sig:
            out.append(fence(sig, "python"))
        out.append(render(e.blocks, page, a))
    for t in tests:
        out += ["---\n", '<a id="tests"></a>\n', f"## Tests: `{t.path}`\n", render(t.intro, page)]
    return "\n".join(out).rstrip() + "\n"


def main() -> int:
    mods: dict[str, list[Section]] = {}
    tests: dict[str, list[Section]] = {}
    for f in sorted(SOURCE.glob("[0-9]*.md")):
        for sec in parse_file(f):
            (mods if sec.kind == "MODULE" else tests).setdefault(sec.path, []).append(sec)
    trace = parse_file(SOURCE / "_trace.md")[0].entries[0]
    clocks = parse_file(SOURCE / "_label_clocks.md")[0].entries[0]
    errors = run_all(mods, [("_trace.md", trace), ("_label_clocks.md", clocks)])

    order = [m for m in MODULES if m[0] in mods]
    for path, page, _ in order:
        LINKS[page] = {}
        for sec in mods[path]:
            for e in sec.entries:
                LINKS[page][e.name] = anchor(e.name)
                GLOBAL.setdefault(e.name, []).append((page, anchor(e.name)))
        assert len(set(LINKS[page].values())) == len(LINKS[page]), f"anchor clash in {page}"
        if path.endswith(".py"):
            missing = [q for q in inventory(REPO / path) if q not in LINKS[page]]
            if missing:
                errors.append(f"{path}: no entry for {missing}")

    n_examples = 0
    rows = []
    for path, page, role in order:
        t = tests.get(f"tests/test_{page}.py", [])
        (GUIDE / f"{page}.md").write_text(module_page(path, page, role, mods[path], t))
        n = sum(len(s.entries) for s in mods[path])
        n_examples += sum(1 for s in mods[path] for e in s.entries for b in e.blocks if b.kind == "run")
        rows.append(f"| [`{page}`]({page}.md) | `{path}` | {role} | {n} |")
    n_defs = sum(len(s.entries) for secs in mods.values() for s in secs)
    n_tests = sum(
        len(re.findall(r"^- `", "".join(b.text for b in t.intro), flags=re.M))
        for ts in tests.values()
        for t in ts
    )
    head = subprocess.run(["git", "log", "-1", "--format=%h", "--", "src", "scripts", "tests"],
                          cwd=REPO, capture_output=True, text=True).stdout.strip()

    (GUIDE / "label_clocks.md").write_text(
        "# Label clocks: rawclock and synced side by side\n\n"
        "Why the event times cannot be used as they are, how candidates are found, and how each "
        "variant puts labels on them. Every output block was run on the real data. "
        "[Back to the guide](README.md)\n\n" + render(clocks.blocks, "labels").replace("](#", "](labels.md#").rstrip() + "\n"
    )
    overview = (SOURCE / "_overview.md").read_text()
    for key, value in {
        "{{TRACE}}": render(trace.blocks, "").rstrip(),
        "{{MODULES}}": "\n".join(rows),
        "{{N_DEFS}}": str(n_defs),
        "{{N_EXAMPLES}}": str(n_examples),
        "{{N_TESTS}}": str(n_tests),
        "{{COMMIT}}": head,
    }.items():
        overview = overview.replace(key, value)
    (GUIDE / "README.md").write_text(overview)

    IMG.mkdir(exist_ok=True)
    for old in IMG.glob("*.png"):
        if old.name not in IMAGES:
            old.unlink()
    for name, data in IMAGES.items():
        (IMG / name).write_bytes(data)

    print(f"{len(order)} module pages, {n_defs} definitions, {n_examples} executed examples, "
          f"{n_tests} test bullets, {len(IMAGES)} images")
    for e in errors:
        print("ERROR:", e)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
