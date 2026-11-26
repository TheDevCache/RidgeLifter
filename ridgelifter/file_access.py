"""Which files outside the generator folder the engine may touch: only the ones the person chose in the system file dialog.

Tools (and so an agent) can read and write under the generator folder only. A path the person picked in the Windows open / save / folder dialog is granted here, by the
server route that shows the dialog; no tool can grant anything. What was picked (and the last project files, for Open recent) is kept in `recent_files.json` in the generator folder, so a picked mesh stays usable
after a restart (the person picked it once). A granted folder covers everything under it.
"""

from __future__ import annotations

import json
from pathlib import Path

from ridgelifter.paths import CODE_ROOT

RECENT_MAX = 8
GRANTED_MAX = 200
RECENT_FILE = "recent_files.json"
EXPORT_DIRS_FILE = "export_dirs.txt"  # in the data folder (v8 E1; before that beside data_root.txt, which is still read): the extra folders an export may write to. Only the person edits it; no tool reads or writes it (v7.1 B5)
PROTECTED_NAMES = (EXPORT_DIRS_FILE, "data_root.txt")


def _default_export_dirs_file() -> Path:
    return CODE_ROOT / EXPORT_DIRS_FILE


class FileAccess:
    def __init__(self, root: Path, export_dirs_file: Path | None = None):
        self.root = Path(root).resolve()
        self.export_dirs_file = Path(export_dirs_file) if export_dirs_file is not None else self.root / EXPORT_DIRS_FILE
        legacy = _default_export_dirs_file() if export_dirs_file is None else None  # the file the code folder used to hold
        self.export_dirs: list[Path] = self._read_export_dirs()
        if legacy is not None and legacy.resolve() != self.export_dirs_file.resolve():
            self.export_dirs += [d for d in self._read_export_dirs(legacy) if d not in self.export_dirs]
        self.granted: set[Path] = set()
        self._recent: list[str] = []
        self._picked: list[str] = []
        try:
            data = json.loads((self.root / RECENT_FILE).read_text(encoding="utf-8"))
            self._recent = [x for x in data.get("recent", []) if isinstance(x, str)][:RECENT_MAX]
            self._picked = [x for x in data.get("picked", []) if isinstance(x, str)][-GRANTED_MAX:]
        except (OSError, ValueError, AttributeError):
            pass  # no list yet, or an unreadable one: start empty
        for p in (*self._recent, *self._picked):
            self.granted.add(Path(p).resolve())

    def _read_export_dirs(self, file: Path | None = None) -> list[Path]:
        """One absolute folder per line (blank lines and lines starting with # are skipped), read once, when the engine starts."""
        try:
            lines = (file or self.export_dirs_file).read_text(encoding="utf-8-sig").splitlines()
        except OSError:
            return []
        out = []
        for ln in lines:
            ln = ln.strip().strip('"')
            if ln and not ln.startswith("#") and Path(ln).is_absolute():
                out.append(Path(ln).resolve())
        return out

    def export_ok(self, path: str | Path) -> bool:
        """True when an export may write under `path`: the generator folder, a folder the person picked in the dialog, or one listed in export_dirs.txt."""
        p = Path(path).resolve()
        return self.ok(p) or any(p == d or d in p.parents for d in self.export_dirs)

    def ok(self, path: str | Path) -> bool:
        """True when `path` is under the generator folder, or under (or equal to) something the person picked. The files that configure the person's own access are never reachable."""
        p = Path(path).resolve()
        if p.name in PROTECTED_NAMES:
            return False
        for base in (self.root, *self.granted):
            if p == base or base in p.parents:
                return True
        return False

    def grant(self, path: str | Path) -> Path:
        """Allow a path the person picked (kept across restarts)."""
        p = Path(path).resolve()
        self.granted.add(p)
        if str(p) not in self._picked:
            self._picked = [*self._picked, str(p)][-GRANTED_MAX:]
            self._save()
        return p

    def _save(self) -> None:
        try:
            (self.root / RECENT_FILE).write_text(json.dumps({"recent": self._recent, "picked": self._picked}), encoding="utf-8")
        except OSError:
            pass  # a convenience list only: losing it costs nothing

    def recent(self) -> list[str]:
        return list(self._recent)

    def remember(self, path: str | Path) -> None:
        """Put a project file at the top of the recent list (and grant it)."""
        p = str(self.grant(path))
        self._recent = [p, *[x for x in self._recent if x != p]][:RECENT_MAX]
        self._save()
