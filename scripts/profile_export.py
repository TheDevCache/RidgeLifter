"""Where does an export spend its time? (5.3.1f A8.) Evaluates a project on the export grid layer by layer, then runs the finishing pass stage by stage, and prints the slowest of each.
Usage: python scripts/profile_export.py <project.rl.json> [--res 4033] [--cprofile]
The target is 90 s for the whole thing at 4033 (the v5 export took about 35 s; the v6 one about 5.5 minutes). --cprofile adds the 15 slowest functions of the slowest stage.
Nothing is written except out/profile_export.txt (the same table)."""
from __future__ import annotations

import argparse
import cProfile
import pstats
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ridgelifter.compose import LayerCache, evaluate  # noqa: E402
from ridgelifter.finish import finish  # noqa: E402
from ridgelifter.model import Project  # noqa: E402
from ridgelifter.preview import at_resolution  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("project", nargs="?", default=None, help="left out: the largest project in the data folder's projects folder (the real map)")
ap.add_argument("--res", type=int, default=None, help="left out: 2049, then 4033")
ap.add_argument("--cprofile", action="store_true")
a = ap.parse_args()

lines: list[str] = []


def _real_map() -> str:
    root = Path(__file__).resolve().parents[1]
    data = Path((root / "data_root.txt").read_text(encoding="utf-8").strip()) if (root / "data_root.txt").exists() else root
    every = list((data / "projects").glob("*.rl.json"))
    found = sorted((f for f in every if "v7" in f.name), key=lambda f: f.stat().st_mtime, reverse=True) or sorted(every, key=lambda f: f.stat().st_size, reverse=True)  # the newest with v7 in its name, else the largest
    if not found:
        sys.exit(f"no project found in {data / 'projects'}; give one as the first argument")
    return str(found[0])


def say(s: str = "") -> None:
    print(s, flush=True)
    lines.append(s)
    try:  # written as it goes, so a crash or a window closed early still leaves the numbers so far
        out_dir = Path(__file__).resolve().parents[1] / "out"
        out_dir.mkdir(exist_ok=True)
        (out_dir / "profile_export.txt").write_text("\n".join(lines), encoding="utf-8")
    except OSError:
        pass


a.project = a.project or _real_map()


def run(res: int) -> None:
    global proj
    proj = Project.load(a.project)
    p = at_resolution(proj, res) if res != proj.world["resolution"] else proj
    say(f"{Path(a.project).name}: {len(p.layers)} layers, {p.world['resolution']} cells at {p.world['metres_per_pixel']:.2f} m")
    t0 = time.perf_counter()
    ev = evaluate(p, LayerCache(budget_bytes=1_200_000_000))
    t_eval = time.perf_counter() - t0
    say(f"\nstack evaluation: {t_eval:.1f} s")
    rows = sorted(((r.seconds, p.layers[k]["name"], p.layers[k]["type"]) for k, r in enumerate(ev.results)), reverse=True)
    for sec, name, typ in rows[:12]:
        say(f"  {sec:8.2f} s  {name} ({typ})")
    t1 = time.perf_counter()
    prof = cProfile.Profile() if a.cprofile else None
    if prof:
        prof.enable()
    fin = finish(p, ev)
    if prof:
        prof.disable()
    t_fin = time.perf_counter() - t1
    say(f"\nfinishing pass: {t_fin:.1f} s")
    for stage, sec in sorted(fin.timings.items(), key=lambda kv: -kv[1])[:12]:
        say(f"  {sec:8.2f} s  {stage}")
    total = t_eval + t_fin
    say(f"\ntotal {total:.1f} s (target 90 s): {'OK' if total <= 90 else 'OVER'}")
    if prof:
        say("\nslowest functions of the finishing pass (cumulative):")
        import io

        buf = io.StringIO()
        pstats.Stats(prof, stream=buf).sort_stats("cumulative").print_stats(15)
        say(buf.getvalue())


for _res in ([a.res] if a.res else [2049, 4033]):
    try:
        run(_res)
    except Exception:  # noqa: BLE001 - a failed run is written to the log, not lost with the window
        import traceback

        say(f"FAILED at {_res}:\n" + traceback.format_exc())
    say("\n" + "=" * 60 + "\n")
out = Path(__file__).resolve().parents[1] / "out"
out.mkdir(exist_ok=True)
(out / "profile_export.txt").write_text("\n".join(lines), encoding="utf-8")
