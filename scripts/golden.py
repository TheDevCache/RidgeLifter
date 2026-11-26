r"""Golden outputs: proof that a restructuring step changed no terrain (v6.2 S0, 5.3d section 2.1).

    python scripts\golden.py freeze projects\my_map.rl.json   copy a project into tests\golden\projects (its frozen copy; do this once per project)
    python scripts\golden.py record                                           evaluate + finish + export every frozen project and store hashes in tests\golden\hashes.json
    python scripts\golden.py check                                            do the same and compare; names the first layer that differs
    options: --only NAME (one project), --resolution N (also at N, for example 4033; slow)

What is hashed, per project: every layer's result (so a failure names the layer), the composed height, the finished height, every PNG of an export, and metadata.json without its
timings. The environment (Python, numpy, scipy, shapely, numba) is stored with the hashes: numba and the numpy fallbacks can differ in the last bits, so a check made in another
environment says so and does not claim a regression. Output goes to the screen and to out\golden_<mode>.txt. A heartbeat line is printed every 20 s.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from ridgelifter.paths import data_root  # noqa: E402
GOLD = REPO / "tests" / "golden"
PROJECTS = GOLD / "projects"
HASHES = GOLD / "hashes.json"
VOLATILE_META = ("seconds", "stage_seconds", "generated_at", "generated_utc", "exported_at", "timestamp", "exported_to")


class Tee:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "w", encoding="utf-8")

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        self.f.write(s + "\n")
        self.f.flush()


class Heartbeat:
    def __init__(self, say, every: float = 20.0):
        self.say, self.every, self.what, self._stop = say, every, "starting", threading.Event()
        self.t0 = time.time()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while not self._stop.wait(self.every):
            self.say(f"  ... still working: {self.what} ({time.time() - self.t0:.0f} s)")

    def stop(self):
        self._stop.set()


def sha(a) -> str:
    import numpy as np

    return hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()


def environment() -> dict:
    import numpy
    import scipy

    env = {"python": platform.python_version(), "platform": platform.system(), "numpy": numpy.__version__, "scipy": scipy.__version__}
    for mod in ("shapely", "numba", "PIL"):
        try:
            env[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001: reported as absent
            env[mod] = None
    return env


def _clean_meta(m):
    if isinstance(m, dict):
        return {k: _clean_meta(v) for k, v in sorted(m.items()) if k not in VOLATILE_META}
    if isinstance(m, list):
        return [_clean_meta(v) for v in m]
    return m


def measure(path: Path, resolution: int | None, say, hb: Heartbeat) -> dict:
    """Hashes for one project file at its own resolution (or at `resolution`)."""
    from ridgelifter.engine import Engine
    from ridgelifter.model import Project
    from ridgelifter.tools import call_tool

    out: dict = {}
    tmp = data_root() / "out" / "golden_tmp" / (path.stem + (f"_{resolution}" if resolution else ""))
    if tmp.exists():
        shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    proj = Project.load(path)
    eng = Engine(tmp, proj, root=data_root())
    hb.what = f"{path.name}: evaluating the layer stack"
    if resolution is None or resolution == proj.world["resolution"]:
        ev = eng.evaluation()
        out["layers"] = {f"{i:02d} {r.name} [{r.kind if hasattr(r, 'kind') else getattr(r, 'type', '?')}]": sha(r.H_after) for i, r in enumerate(ev.results)}
        out["composed_height"] = sha(ev.height)
        hb.what = f"{path.name}: finishing"
        fin = eng.finished()
        out["finished_height"] = sha(fin.height)
    hb.what = f"{path.name}: exporting"
    args = {"out_dir": str(tmp / "export"), "include_project": False}
    if resolution:
        args["resolution"] = resolution
    res = call_tool(eng, "export", args)
    files = {}
    for p in sorted((tmp / "export").iterdir()):
        if p.suffix.lower() == ".png":
            files[p.name] = hashlib.sha1(p.read_bytes()).hexdigest()
        elif p.name == "metadata.json":
            meta = _clean_meta(json.loads(p.read_text(encoding="utf-8")))
            files[p.name] = hashlib.sha1(json.dumps(meta, sort_keys=True).encode()).hexdigest()
    out["export"] = files
    out["height_sha1_reported"] = res.get("height_sha1")
    say(f"  {path.name}: {len(out.get('layers', {}))} layers, {len(files)} export files hashed")
    return out


def compare(old, new, where="") -> list[str]:
    diffs: list[str] = []
    if isinstance(old, dict) and isinstance(new, dict):
        for k in sorted(set(old) | set(new)):
            if k not in old:
                diffs.append(f"{where}/{k}: new")
            elif k not in new:
                diffs.append(f"{where}/{k}: missing now")
            else:
                diffs += compare(old[k], new[k], f"{where}/{k}")
    elif old != new:
        diffs.append(f"{where}: differs")
    return diffs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["freeze", "record", "check"])
    ap.add_argument("project", nargs="?")
    ap.add_argument("--only")
    ap.add_argument("--resolution", type=int)
    a = ap.parse_args()
    say = Tee(data_root() / "out" / f"golden_{a.mode}.txt")
    if a.mode == "freeze":
        if not a.project:
            say("freeze needs a project file: python scripts\\golden.py freeze projects\\NAME.rl.json")
            return 2
        src = Path(a.project)
        src = src if src.is_absolute() else REPO / src
        PROJECTS.mkdir(parents=True, exist_ok=True)
        dst = PROJECTS / src.name
        shutil.copyfile(src, dst)
        sys.path.insert(0, str(REPO))
        import tests.structure.test_no_personal_info as pii

        found = pii.scan([dst])
        if found:
            dst.unlink()
            say("NOT frozen: the project file would publish personal information:\n" + "\n".join(found))
            return 3
        say(f"frozen {dst} ({dst.stat().st_size:,} bytes). Next: golden_record.bat")
        return 0
    files = sorted(PROJECTS.glob("*.rl.json"))
    if a.only:
        files = [f for f in files if f.name.startswith(a.only)]
    if not files:
        say("no frozen projects in tests\\golden\\projects: run golden_freeze.bat first")
        return 2
    env = environment()
    say(f"environment: {env}")
    hb = Heartbeat(say)
    result: dict = {}
    t0 = time.time()
    for f in files:
        say(f"{f.name} ...")
        entry = {"native": measure(f, None, say, hb)}
        if a.resolution:
            entry[str(a.resolution)] = measure(f, a.resolution, say, hb)
        result[f.name] = entry
    hb.stop()
    say(f"measured {len(files)} project(s) in {time.time() - t0:.0f} s")
    if a.mode == "record":
        old = json.loads(HASHES.read_text(encoding="utf-8")) if HASHES.exists() else {"projects": {}}
        old["environment"] = env
        old["projects"].update(result)
        HASHES.write_text(json.dumps(old, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        say(f"recorded {HASHES}")
        return 0
    if not HASHES.exists():
        say("no tests\\golden\\hashes.json yet: run golden_record.bat on the untouched code first")
        return 2
    gold = json.loads(HASHES.read_text(encoding="utf-8"))
    diffs: list[str] = []
    for name, entry in result.items():
        if name not in gold["projects"]:
            diffs.append(f"{name}: not recorded")
            continue
        for key, val in entry.items():
            diffs += compare(gold["projects"][name].get(key), val, f"{name}/{key}")
    same_env = gold.get("environment") == env
    if not diffs:
        say("GOLDEN OK: every hash is identical" + ("" if same_env else f" (recorded in another environment: {gold.get('environment')})"))
        return 0
    say(f"GOLDEN DIFFERS in {len(diffs)} place(s):")
    for d in diffs[:60]:
        say("  " + d)
    if not same_env:
        say(f"NOTE: the hashes were recorded in a different environment ({gold.get('environment')}); numba and numpy fallbacks can differ in the last bits. Record again here before trusting a difference.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
