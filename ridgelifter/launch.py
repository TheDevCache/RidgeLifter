"""Start the RidgeLifter engine: one process that owns the document.

    python ridgelifter.py                      # http://127.0.0.1:8765 , opens the editor if one is built
    python ridgelifter.py --project my_island  # open projects/my_island.rl.json
    python ridgelifter.py --port 8800 --no-browser

The editor (browser) and the MCP server are both clients of this process. It listens on 127.0.0.1 only.
"""

from __future__ import annotations

import argparse
import sys
import webbrowser
from pathlib import Path

from ridgelifter import session
from ridgelifter.engine import Engine
from ridgelifter.paths import data_root, ensure_data_folder
from ridgelifter.server import create_app
from ridgelifter.toolkit import _resolve_path

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_PORT = 8765


def build_engine(project: str | None, root: Path | None = None):
    root = ensure_data_folder(data_root(root))
    workdir = root / "out" / "v3"
    (root / "projects").mkdir(parents=True, exist_ok=True)
    eng = Engine(workdir, root=root)
    path = _resolve_path(eng, project) if project else None
    if path is not None:
        eng.open(path)
    note = session.restore_autosave(eng, path)  # edits made after the last save survive a restart (5.3.1f A6)
    if note:
        print(f"[ridgelifter] {note}", file=sys.stderr)
    return eng


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--project", help="project name or path (projects/<name>.rl.json)")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--root", help="the data folder that owns projects/, references/ and out/ (default: RIDGELIFTER_ROOT, then data_root.txt, then Documents\\RidgeLifter in your user folder, made on first run); tool paths are confined to it")
    args = ap.parse_args(argv)

    import uvicorn

    eng = build_engine(args.project, Path(args.root) if args.root else None)
    dist = ROOT / "editor" / "dist"
    app = create_app(eng, static_dir=dist if dist.exists() else None)
    url = f"http://127.0.0.1:{args.port}/"
    print(f"[ridgelifter] engine on {url}  (project: {eng.project.meta.get('name')}, {len(eng.project.layers)} layers)", flush=True)
    if dist.exists() and not args.no_browser:
        webbrowser.open(url)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
    return 0

