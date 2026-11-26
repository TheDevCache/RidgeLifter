"""Where the user's data lives: projects/, references/ and out/ are kept OUT of the code folder.

The data folder is, in order: the `--root` argument, the RIDGELIFTER_ROOT environment variable, the first line of `data_root.txt` next to ridgelifter.py
(a local file, not tracked), or - if none of those is set - `Documents\\RidgeLifter` in the user's profile (v8 E1), made on first run. Everything that reads or writes a project,
a reference picture or an output goes through `data_root()`; no other module decides this.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from ridgelifter.log import log

CODE_ROOT = Path(__file__).resolve().parents[1]


EXPORT_DIRS_TEXT = """# Extra folders an export may write to, one per line (full paths). Only you edit this file; the program and an AI agent never do.
# An export may always write under the out/ folder here; to send one to your game project, list that project's folder below, for example:
# C:\\Games\\MyGame\\Content\\Terrain
"""


def default_root() -> Path:
    """%USERPROFILE%\\Documents\\RidgeLifter (the home folder's Documents\\RidgeLifter where there is no USERPROFILE)."""
    home = Path(os.environ.get("USERPROFILE") or Path.home())
    return home / "Documents" / "RidgeLifter"


_IS_WINDOWS = os.name == "nt"
_DRIVE_PATH = re.compile(r"^[A-Za-z]:[\\/]")


def _usable(text: str, where: str) -> Path | None:
    """A path from the arguments, the environment or data_root.txt. A Windows drive path on another system would be taken as a relative folder name and make a stray folder, so it is ignored with a warning."""
    if not _IS_WINDOWS and _DRIVE_PATH.match(text):
        log.warning("%s holds the Windows path %r, which does not exist on this system: ignored (the data folder falls back to the default)", where, text)
        return None
    return Path(text)


def data_root(explicit: str | Path | None = None) -> Path:
    """The folder that owns projects/, references/ and out/."""
    if explicit:
        got = _usable(str(explicit), "the data folder argument")
        if got:
            return got
    env = os.environ.get("RIDGELIFTER_ROOT")
    if env:
        got = _usable(env, "RIDGELIFTER_ROOT")
        if got:
            return got
    f = CODE_ROOT / "data_root.txt"
    if f.is_file():
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                got = _usable(line.strip().strip('"'), "data_root.txt")
                if got:
                    return got
                break
    return default_root()


def ensure_data_folder(root: Path) -> Path:
    """Make the data folder the first time it is used: projects/, references/, out/ and an export_dirs.txt that only explains itself. Never touches what is already there."""
    for d in ("projects", "references", "out"):
        (root / d).mkdir(parents=True, exist_ok=True)
    f = root / "export_dirs.txt"
    if not f.exists():
        f.write_text(EXPORT_DIRS_TEXT, encoding="utf-8")
    return root
