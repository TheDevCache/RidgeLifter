"""v8 A0: the product has one name, RidgeLifter. The old name appears nowhere in the code, the editor's source, the guides, the scripts or the shipped docs.
The allow-list is the CHANGELOG (it says what was renamed). The project opener for the old file extension spells nothing of the old name, so it needs no entry."""

from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OLD = "island" + "gen"  # spelled in two parts so this file does not contain it
SKIP_DIRS = {".git", "node_modules", "__pycache__", "out", "projects", "references", "_backups", "_to_delete", ".pytest_cache", ".ruff_cache", "dist", "data", ".venv"}
SKIP_FILES = {"CHANGELOG.md", "data_root.txt", "requirements.lock", "package-lock.json"}
TEXT = {".py", ".ts", ".js", ".css", ".html", ".json", ".md", ".txt", ".toml", ".bat", ".ini", ".cfg", ".yml", ".yaml", ".svg", ".jsonl"}


def _files():
    for p in REPO.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in TEXT or p.name in SKIP_FILES:
            continue
        if any(part in SKIP_DIRS for part in p.relative_to(REPO).parts[:-1]):
            continue
        yield p


def test_the_old_name_is_nowhere():
    hits = []
    for p in _files():
        rel = p.relative_to(REPO)
        if OLD in str(rel).lower():
            hits.append(f"{rel} (the file name)")
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for n, line in enumerate(text.splitlines(), 1):
            if OLD in line.lower():
                hits.append(f"{rel}:{n}")
                break
    assert not hits, "the old product name is still in: " + ", ".join(hits[:20])
