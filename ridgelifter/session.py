"""Working-session safety (5.3.1f phase A): named snapshots, undo of a labelled group, and restoring the autosave after a restart.

These act on an `Engine` and know nothing of the tools: `tools_project.project` and `tools_project.history` call them.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from ridgelifter.engine import Engine, diff_projects, state_hash
from ridgelifter.model import ModelError, Project
from ridgelifter.model_consts import LEGACY_EXT, PROJECT_EXT, project_stem

_LABEL_OK = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\- ]{0,59}$")


# ---------------------------------------------------------------------------
# Snapshots: <project>.snapshots/<label>.rl.json, never overwritten
# ---------------------------------------------------------------------------


def snapshot_dir(eng: Engine) -> Path:
    if eng.path is not None:
        return eng.path.with_name(project_stem(eng.path.name) + ".snapshots")
    return eng.workdir / "_session.snapshots" / eng.session_id


def _file(eng: Engine, label: str) -> Path:
    if not isinstance(label, str) or not _LABEL_OK.match(label):
        raise ModelError("a snapshot label is 1 to 60 letters, digits, spaces, '_', '-' or '.', starting with a letter or digit")
    f = snapshot_dir(eng) / f"{label}{PROJECT_EXT}"
    old = f.with_name(f"{label}{LEGACY_EXT}")
    return old if old.exists() and not f.exists() else f  # snapshots taken before the rename keep their file


def take(eng: Engine, label: str) -> dict:
    with eng.lock:
        if eng.ephemeral:
            raise ModelError("a snapshot cannot be taken in a dry run (the copy writes no files)")
        f = _file(eng, label)
        if f.exists():
            raise ModelError(f"a snapshot named {label!r} already exists; snapshots are never overwritten, pick another label (they are: {[s['label'] for s in listing(eng)]})")
        f.parent.mkdir(parents=True, exist_ok=True)
        eng.project.save(f)
        return {"snapshot": label, "layers": len(eng.project.layers), "file": str(f), "history_id": eng.history[-1]["id"] if eng.history else None}


def listing(eng: Engine) -> list[dict]:
    d = snapshot_dir(eng)
    if not d.is_dir():
        return []
    rows = []
    for f in sorted([*d.glob("*" + PROJECT_EXT), *d.glob("*" + LEGACY_EXT)], key=lambda x: x.stat().st_mtime):
        rows.append({"label": project_stem(f.name), "time": f.stat().st_mtime, "bytes": f.stat().st_size})
    return rows


def _load(eng: Engine, label: str) -> Project:
    f = _file(eng, label)
    if not f.exists():
        raise ModelError(f"no snapshot {label!r}; snapshots: {[s['label'] for s in listing(eng)]}")
    return Project.load(f)


def restore(eng: Engine, label: str, reason: str | None = None) -> dict:
    """Put the project back to a snapshot as ONE undoable edit (history shows it as 'restore')."""
    proj = _load(eng, label)

    def fn(p: Project) -> None:
        p.world, p.layers, p.views, p.meta = proj.world, proj.layers, proj.views, proj.meta

    r = eng.edit("restore", reason or f"restored snapshot {label!r}", fn)
    return {"restored": label, **r}


def compare(eng: Engine, label: str, other: str | None = None) -> dict:
    """What differs between a snapshot (a) and the current project, or between two snapshots."""
    a = _load(eng, label).to_dict()
    b = _load(eng, other).to_dict() if other else eng.project.to_dict()
    return {"a": label, "b": other or "current", **diff_projects(a, b)}


def diff_states(eng: Engine, a: str, b: str | None, load_path) -> dict:
    """Compare two project states by layer name. a and b are each 'current', a path to a .rl.json, or 'history:<entry id>' (the state right after that edit)."""

    def load(ref: str) -> dict:
        if ref == "current":
            return eng.project.to_dict()
        if ref.startswith("history:"):
            return Engine.project_from_history(eng.history_path, eng.epoch, ref.split(":", 1)[1])[0].to_dict()
        return Project.load(load_path(ref)).to_dict()

    return diff_projects(load(a), load(b if b is not None else "current"))


# ---------------------------------------------------------------------------
# Undo a labelled group
# ---------------------------------------------------------------------------


def undo_label(eng: Engine, label: str, force: bool = False, reason: str | None = None) -> dict:
    """Undo every edit that carries `label`, newest first. Refused whole (nothing undone) if later edits OUTSIDE the group touch the same fields, unless force."""
    with eng.lock:
        group = [e for e in eng.history if e.get("label") == label and e["tool"] != "undo" and not eng._is_undone(e["id"])]
        if not group:
            labels = sorted({e["label"] for e in eng.history if e.get("label")})
            raise ModelError(f"no edit labelled {label!r} left to undo; labels in this session: {labels}")
        ids = {e["id"] for e in group}
        bad = []
        for e in group:
            bad += [c for c in eng.conflicts_of(e["id"], e["ops"], skip=ids) if c not in bad]
        if bad and not force:
            raise ModelError("later edits outside the group touch the same fields, nothing was undone: " + json.dumps(bad) + " (undo those first, or pass force=true)")
        undone = []
        for e in reversed(group):
            r = eng.undo(e["id"], reason or f"undo group {label!r}", force=True)
            undone.append({"undid": e["id"], "summary": e["summary"], **({"undo_id": r["entry"]["id"]} if r.get("entry") else {})})
        return {"ok": True, "label": label, "undone": undone}


# ---------------------------------------------------------------------------
# Autosave: nothing is lost on a restart
# ---------------------------------------------------------------------------


def restore_autosave(eng: Engine, project_path: Path | None) -> str | None:
    """At startup, bring back the edits made after the last save. `project_path` is the file about to be opened (None: whatever the autosave belonged to).
    Restored only if that file is still exactly what the autosave was made from. Returns a one-line note, or None when there was nothing to restore."""
    auto, meta_f = eng.workdir / "_autosave.rl.json", eng.workdir / "_autosave.json"
    if not auto.exists():
        return None
    try:
        meta = json.loads(meta_f.read_text(encoding="utf-8")) if meta_f.exists() else {"path": None, "base_hash": None}
        owner = Path(meta["path"]) if meta.get("path") else None
        if project_path is not None and (owner is None or owner.resolve() != Path(project_path).resolve()):
            return None  # the autosave belongs to another project
        if project_path is None and owner is not None and not owner.exists():
            return None
        base = state_hash(Project.load(owner).to_dict()) if owner is not None else None
        if owner is not None and base != meta.get("base_hash"):
            return f"the autosave was made from an older {owner.name}; it was not restored (kept as {auto.name})"
        proj = Project.load(auto)
        eng._swap_project(proj, owner)
        eng.saved_hash = base if base is not None else state_hash(Project().to_dict())
        return f"restored unsaved edits to {owner.name if owner else 'an unsaved project'} from the autosave"
    except Exception as e:  # noqa: BLE001 - a bad autosave never stops the engine from starting
        return f"could not restore the autosave ({e}); starting from the file"

