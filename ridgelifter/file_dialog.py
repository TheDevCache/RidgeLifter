"""The system file dialog (Windows: the standard Open / Save / Select-folder dialogs), shown on the machine the engine runs on.

It runs in a separate Python process: a dialog needs a main thread and its own message loop, and the engine's request threads have neither. The process uses tkinter, whose
file dialogs on Windows are the native common dialogs. Returns the chosen path, or None when the person cancelled.
"""

from __future__ import annotations

import json
import subprocess
import sys

from ridgelifter.kernel import ModelError

KINDS = {
    "project": [("RidgeLifter project", "*.rl.json *.island.json"), ("JSON", "*.json")],
    "mesh": [("Guide mesh or heightmap", "*.obj *.glb *.gltf *.fbx *.png *.tif *.tiff *.npy"), ("All files", "*.*")],
    "any": [("All files", "*.*")],
}

_SCRIPT = r"""
import json, sys
from tkinter import Tk, filedialog
a = json.loads(sys.argv[1])
root = Tk()
root.withdraw()
root.attributes("-topmost", True)
root.update()
ft = [tuple(x) for x in a["filetypes"]]
kw = {"title": a["title"], "parent": root}
if a["initial_dir"]:
    kw["initialdir"] = a["initial_dir"]
if a["mode"] == "open":
    r = filedialog.askopenfilename(filetypes=ft, **kw)
elif a["mode"] == "save":
    r = filedialog.asksaveasfilename(filetypes=ft, initialfile=a["name"], **kw)
else:
    r = filedialog.askdirectory(mustexist=False, **kw)
root.destroy()
print(json.dumps(r or None))
"""


def pick(mode: str, title: str, kind: str = "any", initial_dir: str | None = None, name: str = "") -> str | None:
    """mode: open | save | folder. kind: project | mesh | any (the file-type list). A save path for a project gets `.rl.json` if it has no extension of its own."""
    if mode not in ("open", "save", "folder"):
        raise ModelError("mode must be open, save or folder")
    args = {"mode": mode, "title": title, "filetypes": KINDS.get(kind, KINDS["any"]), "initial_dir": initial_dir or "", "name": name}
    try:
        r = subprocess.run([sys.executable, "-c", _SCRIPT, json.dumps(args)], capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise ModelError(f"could not show the file dialog: {e}") from e
    if r.returncode != 0:
        raise ModelError("could not show the file dialog (tkinter is part of the standard Python install on Windows; this Python has none): " + (r.stderr.strip().splitlines() or ["no message"])[-1])
    path = json.loads(r.stdout.strip().splitlines()[-1]) if r.stdout.strip() else None
    if path and mode == "save" and kind == "project" and not path.lower().endswith(".json"):
        path += ".rl.json"
    return path
