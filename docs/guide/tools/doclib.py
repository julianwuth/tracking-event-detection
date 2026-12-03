"""Parse the doc-source format, run the example blocks, check coverage against the code."""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
GUIDE = TOOLS.parent  # docs/guide
REPO = GUIDE.parent.parent  # repository root: examples run with this as working directory
PY = sys.executable  # run the examples with the interpreter that runs the build
CACHE = GUIDE / ".cache"  # git-ignored; one JSON per example group, keyed by its code

FENCE = re.compile(r"^```python (run|norun)\s*$")


@dataclass
class Block:
    kind: str  # "md" | "run" | "norun"
    text: str
    out: str | None = None
    images: list[str] = field(default_factory=list)


@dataclass
class Entry:
    name: str
    line: int | None
    kind: str
    blocks: list[Block]
    src_file: str = ""


@dataclass
class Section:
    kind: str  # "MODULE" | "TESTS"
    path: str
    intro: list[Block]
    setup: list[Block]
    entries: list[Entry]
    src_file: str = ""


def _split_blocks(lines: list[str]) -> list[Block]:
    blocks: list[Block] = []
    buf: list[str] = []
    i = 0
    while i < len(lines):
        m = FENCE.match(lines[i])
        if m:
            if "".join(buf).strip():
                blocks.append(Block("md", "".join(buf)))
            buf = []
            code: list[str] = []
            i += 1
            while i < len(lines) and lines[i].rstrip() != "```":
                code.append(lines[i])
                i += 1
            if i >= len(lines):
                raise ValueError("unterminated ```python run block")
            blocks.append(Block(m.group(1), "".join(code).rstrip() + "\n"))
            i += 1
            continue
        buf.append(lines[i])
        i += 1
    if "".join(buf).strip():
        blocks.append(Block("md", "".join(buf)))
    return blocks


def parse_file(path: Path) -> list[Section]:
    lines = path.read_text().splitlines(keepends=True)
    sections: list[Section] = []
    cur_lines: list[str] = []
    state: dict = {}

    def flush() -> None:
        if not state:
            return
        target = state["target"]
        blocks = _split_blocks(cur_lines)
        if target == "intro":
            state["section"].intro = blocks
        elif target == "setup":
            state["section"].setup = blocks
        else:
            target.blocks = blocks

    in_code = False
    for ln in lines:
        if ln.startswith("```"):
            in_code = not in_code
        if not in_code:
            m = re.match(r"^# (MODULE|TESTS) (\S+)\s*$", ln)
            if m:
                flush()
                sec = Section(m.group(1), m.group(2), [], [], [], src_file=path.name)
                sections.append(sec)
                state = {"section": sec, "target": "intro"}
                cur_lines = []
                continue
            if re.match(r"^## SETUP\s*$", ln):
                flush()
                state["target"] = "setup"
                cur_lines = []
                continue
            m = re.match(r"^## ENTRY (\S+)\s*$", ln)
            if m:
                flush()
                ent = Entry(m.group(1), None, "function", [], src_file=path.name)
                state["section"].entries.append(ent)
                state["target"] = ent
                state["header"] = True
                cur_lines = []
                continue
            if state.get("header") and isinstance(state.get("target"), Entry):
                m = re.match(r"^(line|kind):\s*(\S+)\s*$", ln)
                if m:
                    if m.group(1) == "line":
                        state["target"].line = int(m.group(2))
                    else:
                        state["target"].kind = m.group(2)
                    continue
                if ln.strip() == "":
                    if state["target"].line is not None:
                        state["header"] = False
                    continue
                state["header"] = False
        cur_lines.append(ln)
    flush()
    return sections


# ---------------------------------------------------------------- code inventory
def inventory(py_path: Path) -> dict[str, tuple[int, str]]:
    """qualname -> (line, kind) for every class, function, method and nested function."""
    tree = ast.parse(py_path.read_text())
    out: dict[str, tuple[int, str]] = {}

    def walk(node: ast.AST, prefix: str, parent: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                q = prefix + child.name
                kind = {"class": "method", "func": "nested"}.get(parent, "function")
                out[q] = (child.lineno, kind)
                walk(child, q + ".", "func")
            elif isinstance(child, ast.ClassDef):
                q = prefix + child.name
                out[q] = (child.lineno, "class")
                walk(child, q + ".", "class")
            else:
                walk(child, prefix, parent)

    walk(tree, "", "module")
    return out


# ---------------------------------------------------------------- running examples
def run_entry(setup_code: list[str], blocks: list[str], timeout: int = 300) -> list[dict]:
    """Run code blocks in one fresh interpreter with a shared namespace."""
    payload = json.dumps({"setup": setup_code, "blocks": blocks})
    key = hashlib.sha256(payload.encode()).hexdigest()[:24]
    CACHE.mkdir(exist_ok=True)
    cache_file = CACHE / f"{key}.json"
    if cache_file.exists() and not os.environ.get("DOC_NOCACHE"):
        return json.loads(cache_file.read_text())
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONHASHSEED="0", COLUMNS="100",
               PYTHONWARNINGS="ignore")
    try:
        p = subprocess.run([PY, str(TOOLS / "runner.py")], input=payload, capture_output=True,
                           text=True, cwd=str(REPO), env=env, timeout=timeout)
    except subprocess.TimeoutExpired:
        return [{"out": "", "err": f"TIMEOUT after {timeout}s", "images": []}]
    try:
        res = json.loads(p.stdout.split("\x00RESULT\x00")[-1])
    except Exception:
        return [{"out": p.stdout[-2000:], "err": "runner crashed: " + p.stderr[-3000:], "images": []}]
    if not any(r.get("err") for r in res):
        cache_file.write_text(json.dumps(res))
    return res
