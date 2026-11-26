"""The guides an agent reads through `schema(guide=...)` (v7.1): short Markdown files in `ridgelifter/guides/`, each with exact tool calls.

A guide is `# Title`, then a line `> one-line summary` (the index shows it), then prose and call blocks:

    ```json runnable          a call the guide's test runs, in order, on a fresh project
    {"tool": "add_layer", "args": {...}}
    ```
    ```expect                 optional, right after a call block: what must be true afterwards (shown to the reader as "you should see")
    {"ok": true, "history_id": {"type": "string"}, "@layers.1.center": {"approx": [512, 512], "tol": 0.5}}
    ```
    ```json illustrative      a call shown for the reader that the test does not run (it needs a file, the person, or a long job)
    ```

An expect key is a dotted path into the reply (`warnings.0.code`), or `@path` into the project document (`@layers.1.center`). A value is a literal (equal), or one of
{"approx": number or list, "tol": t}, {"contains": text}, {"len": n}, {"type": "string|number|list|object|bool|null"}, {"gt": n}, {"lt": n}, {"absent": true}.
tests/guide_harness.py runs a guide's runnable calls and checks the expects; tests/tools/test_guides.py runs them all, so a guide that drifts from the interface fails the suite.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from ridgelifter.model import ModelError

GUIDE_DIR = Path(__file__).resolve().parent / "guides"
_FENCE = re.compile(r"^```(?P<info>[^\n]*)\n(?P<body>.*?)^```[ \t]*$", re.S | re.M)


@dataclass
class Block:
    runnable: bool
    call: dict
    expect: dict = field(default_factory=dict)
    line: int = 0


@dataclass
class Guide:
    name: str
    title: str
    summary: str
    text: str
    blocks: list[Block]


def names() -> list[str]:
    return sorted(p.stem for p in GUIDE_DIR.glob("*.md"))


def load(name: str) -> Guide:
    path = GUIDE_DIR / f"{name}.md"
    if not path.is_file() or "/" in name or "\\" in name:
        raise ModelError(f"no guide {name!r}; guides: {names()}")
    return parse(name, path.read_text(encoding="utf-8"))


def parse(name: str, text: str) -> Guide:
    lines = text.strip().splitlines()
    if not lines or not lines[0].startswith("# "):
        raise ModelError(f"guide {name!r}: the first line must be '# Title'")
    summary = next((ln[1:].strip() for ln in lines[1:4] if ln.startswith(">")), "")
    if not summary:
        raise ModelError(f"guide {name!r}: the line after the title must be '> one-line summary'")
    blocks: list[Block] = []
    pending: Block | None = None
    for m in _FENCE.finditer(text):
        info = m.group("info").strip().split()
        line = text[: m.start()].count("\n") + 1
        if info[:1] == ["expect"]:
            if pending is None:
                raise ModelError(f"guide {name!r} line {line}: an expect block must follow a call block")
            pending.expect = _json(name, line, m.group("body"))
            pending = None
        elif info[:1] == ["json"] and len(info) == 2 and info[1] in ("runnable", "illustrative"):
            call = _json(name, line, m.group("body"))
            if not isinstance(call, dict) or "tool" not in call:
                raise ModelError(f"guide {name!r} line {line}: a call block is {{\"tool\": ..., \"args\": {{...}}}}")
            pending = Block(info[1] == "runnable", call, {}, line)
            blocks.append(pending)
        elif info[:1] == ["json"]:
            raise ModelError(f"guide {name!r} line {line}: mark every json block 'json runnable' or 'json illustrative'")
    return Guide(name, lines[0][2:].strip(), summary, text.strip() + "\n", blocks)


def _json(name: str, line: int, body: str):
    try:
        return json.loads(body)
    except json.JSONDecodeError as e:
        raise ModelError(f"guide {name!r} line {line}: not valid JSON ({e})") from e


def index() -> dict:
    """The index served by schema(guide=''): one line per guide."""
    out = {}
    for n in names():
        g = load(n)
        out[n] = f"{g.title}: {g.summary}"
    return {"guides": out, "more": "schema(guide='<name>') returns the guide: prose and exact tool calls"}


def index_line() -> str:
    """The end of the server instructions."""
    if not names():
        return ""
    return "Guides (schema(guide=<name>) returns one, with exact calls): " + "; ".join(f"{n}: {load(n).summary}" for n in names())


def guide_text(name: str | None) -> dict:
    if not name:
        return index()
    g = load(name)
    return {"guide": g.name, "title": g.title, "text": g.text}
