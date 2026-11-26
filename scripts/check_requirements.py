"""Check that every package in requirements.txt is installed in the Python running this script.

    python scripts/check_requirements.py            # prints missing/outdated packages; exit 1 if any
    python scripts/check_requirements.py --quiet    # exit code only

Used by RidgeLifter.bat before launching, so the launcher's check can never drift from requirements.txt
again (the old .bat files each kept their own hard-coded import list, and run_gui.bat's v2 list let the v3
engine start without fastapi). Standard library only; version ranges are checked when `packaging` is available.
"""

from __future__ import annotations

import re
import sys
from importlib import metadata
from pathlib import Path

REQ_FILE = Path(__file__).resolve().parent.parent / "requirements.txt"
_NAME = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")

try:
    from packaging.requirements import Requirement  # optional: lets us check version ranges too
except Exception:  # noqa: BLE001
    Requirement = None


def problems(req_file: Path = REQ_FILE) -> list[str]:
    out: list[str] = []
    for raw in req_file.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        m = _NAME.match(line)
        if not m:
            continue
        name = m.group(1)
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError:
            out.append(f"{line}  (not installed)")
            continue
        if Requirement is not None:
            try:
                req = Requirement(line)
                if req.marker is not None and not req.marker.evaluate():
                    continue
                if req.specifier and not req.specifier.contains(installed, prereleases=True):
                    out.append(f"{line}  (installed {installed})")
            except Exception:  # noqa: BLE001  malformed line: presence check above is enough
                pass
    return out


def main(argv: list[str]) -> int:
    bad = problems()
    if bad and "--quiet" not in argv:
        print(f"Missing or outdated packages for {sys.executable}:")
        for b in bad:
            print(f"  {b}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
