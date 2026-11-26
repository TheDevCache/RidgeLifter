"""Write requirements.lock: the installed version of every package in requirements.txt and of everything those packages need (v6.2 S0, 5.3d section 3.3).

The result is what works on THIS machine; RidgeLifter.bat installs from it when it exists, so a clean machine gets the same versions (numba is picky about numpy)."""

from __future__ import annotations

import re
import sys
from importlib import metadata
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def names_in(requirements: Path) -> list[str]:
    out = []
    for ln in requirements.read_text(encoding="utf-8").splitlines():
        ln = ln.split("#")[0].strip()
        if ln:
            out.append(re.split(r"[<>=!~\[; ]", ln, maxsplit=1)[0])
    return out


def closure(names: list[str]) -> dict[str, str]:
    seen: dict[str, str] = {}
    todo = list(names)
    while todo:
        n = todo.pop()
        key = re.sub(r"[-_.]+", "-", n).lower()
        if key in seen:
            continue
        try:
            d = metadata.distribution(n)
        except metadata.PackageNotFoundError:
            print(f"not installed: {n}")
            continue
        seen[key] = d.version
        for r in d.requires or []:
            if ";" in r and "extra" in r.split(";", 1)[1]:
                continue
            dep = re.split(r"[<>=!~\[; (]", r.strip(), maxsplit=1)[0]
            if ";" in r:  # an environment marker (python_version, platform): keep it only if it holds here
                try:
                    from packaging.markers import Marker

                    if not Marker(r.split(";", 1)[1].strip()).evaluate():
                        continue
                except Exception:  # noqa: BLE001: no packaging module: keep the dependency
                    pass
            todo.append(dep)
    return seen


def main() -> int:
    seen = closure(names_in(REPO / "requirements.txt"))
    lines = [f"{k}=={v}" for k, v in sorted(seen.items())]
    (REPO / "requirements.lock").write_text("# written by lock_requirements.bat on the machine that works; python " + sys.version.split()[0] + "\n" + "\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote requirements.lock: {len(lines)} packages")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
