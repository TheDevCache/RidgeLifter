"""The engine: ONE owner of the document. Edits, history, undo, replay, diff, events.

Every change to the project goes through `Engine.edit(tool, reason, fn)`: `fn` mutates a deep copy,
the copy is validated, the difference is computed as a list of ops, applied, logged (append-only,
next to the project file) and announced to subscribers. Undo and replay are the same ops run
backwards or forwards, so the log is a complete record.
"""

from __future__ import annotations

import contextlib
import contextvars
import copy
import hashlib
import json
import threading
import time
import secrets
import shutil
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ridgelifter.log import attach_file, swallowed
from ridgelifter.file_access import FileAccess
from ridgelifter.compose import Evaluation, LayerCache, evaluate, materialise_spines
from ridgelifter.diagnostics import diagnose
from ridgelifter.model import ModelError, Project, normalise_layer
from ridgelifter import guide as _guide, jobs as _jobs
from ridgelifter import outside_files as OF
from ridgelifter.finish import FinishCache, finish, finish_key
from ridgelifter.stack_hints import stack_warnings
from ridgelifter.diagnostics import soaring_warnings
from ridgelifter.soaring import get_config
from ridgelifter.compose import verify_enabled
from ridgelifter.partition import materialise_cells
from ridgelifter.model import new_project
from ridgelifter.model_consts import LEGACY_EXT, PROJECT_EXT, project_stem

_WHO: contextvars.ContextVar[str] = contextvars.ContextVar("ridgelifter_who", default="agent")


@contextlib.contextmanager
def acting_as(who: str):
    tok = _WHO.set(who)
    try:
        yield
    finally:
        _WHO.reset(tok)


def current_who() -> str:
    return _WHO.get()


_LABEL: contextvars.ContextVar[str | None] = contextvars.ContextVar("ridgelifter_label", default=None)


@contextlib.contextmanager
def labelled(label: str | None):
    """Every edit committed inside this block carries `label`, so a group of edits can be undone together (5.3.1f A5)."""
    tok = _LABEL.set(label or None)
    try:
        yield
    finally:
        _LABEL.reset(tok)


def current_label() -> str | None:
    return _LABEL.get()


def state_hash(d: dict) -> str:
    return hashlib.sha1(json.dumps(d, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Ops: the unit of history
# ---------------------------------------------------------------------------


def diff_ops(old: dict, new: dict) -> list[dict]:
    """The ops that turn project dict `old` into `new`. Order of application: remove, add, set, order, world."""
    ops: list[dict] = []
    if old["world"] != new["world"]:
        ops.append({"op": "world_set", "old": old["world"], "new": new["world"]})
    if old.get("meta") != new.get("meta"):
        ops.append({"op": "meta_set", "old": old.get("meta", {}), "new": new.get("meta", {})})
    if old.get("views") != new.get("views"):
        ops.append({"op": "views_set", "old": old.get("views", []), "new": new.get("views", [])})
    old_by = {x["id"]: x for x in old["layers"]}
    new_by = {x["id"]: x for x in new["layers"]}
    for lid, lay in old_by.items():
        if lid not in new_by:
            ops.append({"op": "layer_remove", "id": lid, "layer": lay})
    for lid, lay in new_by.items():
        if lid not in old_by:
            ops.append({"op": "layer_add", "id": lid, "layer": lay})
    for lid, lay in new_by.items():
        if lid in old_by and old_by[lid] != lay:
            keys = {k: {"old": old_by[lid].get(k), "new": lay.get(k)} for k in sorted(set(lay) | set(old_by[lid])) if old_by[lid].get(k) != lay.get(k)}
            ops.append({"op": "layer_set", "id": lid, "keys": keys})
    old_order, new_order = [x["id"] for x in old["layers"]], [x["id"] for x in new["layers"]]
    if old_order != new_order:
        ops.append({"op": "layers_order", "old": old_order, "new": new_order})
    return ops


_APPLY_RANK = {"layer_remove": 0, "layer_add": 1, "layer_set": 2, "layers_order": 3, "world_set": 4, "meta_set": 4, "views_set": 4}


def apply_ops(proj: dict, ops: list[dict]) -> dict:
    """Apply ops to a project dict (returns a NEW dict)."""
    out = copy.deepcopy(proj)
    layers = out["layers"]
    for op in sorted(ops, key=lambda o: _APPLY_RANK[o["op"]]):
        kind = op["op"]
        if kind == "layer_remove":
            layers[:] = [x for x in layers if x["id"] != op["id"]]
        elif kind == "layer_add":
            if any(x["id"] == op["id"] for x in layers):
                raise ModelError(f"cannot add layer {op['layer']['name']!r}: it already exists")
            layers.append(copy.deepcopy(op["layer"]))
        elif kind == "layer_set":
            lay = next((x for x in layers if x["id"] == op["id"]), None)
            if lay is None:
                raise ModelError(f"layer {op['id']} no longer exists")
            for k, v in op["keys"].items():
                if v["new"] is None and k not in lay:
                    continue
                lay[k] = copy.deepcopy(v["new"])
        elif kind == "layers_order":
            pos = {lid: i for i, lid in enumerate(op["new"])}
            layers.sort(key=lambda x: pos.get(x["id"], len(pos)))
        elif kind == "world_set":
            out["world"] = copy.deepcopy(op["new"])
        elif kind == "meta_set":
            out["meta"] = copy.deepcopy(op["new"])
        elif kind == "views_set":
            out["views"] = copy.deepcopy(op["new"])
    return out


def invert_ops(ops: list[dict]) -> list[dict]:
    inv = []
    for op in ops:
        kind = op["op"]
        if kind == "layer_remove":
            inv.append({"op": "layer_add", "id": op["id"], "layer": op["layer"]})
        elif kind == "layer_add":
            inv.append({"op": "layer_remove", "id": op["id"], "layer": op["layer"]})
        elif kind == "layer_set":
            inv.append({"op": "layer_set", "id": op["id"], "keys": {k: {"old": v["new"], "new": v["old"]} for k, v in op["keys"].items()}})
        elif kind in ("layers_order", "world_set", "meta_set", "views_set"):
            inv.append({**op, "old": op["new"], "new": op["old"]})
    return inv


# ---------------------------------------------------------------------------
# Readable summaries (summaries by default, full values on demand)
# ---------------------------------------------------------------------------


def _short(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    s = json.dumps(v) if not isinstance(v, str) else v
    return s if len(s) <= 40 else s[:37] + "..."


def summarise_change(key: str, old: Any, new: Any) -> str:
    if isinstance(old, (int, float)) and isinstance(new, (int, float)) and not isinstance(old, bool):
        return f"{key} {_short(old)} -> {_short(new)}"
    if isinstance(old, dict) and isinstance(new, dict) and "points" in old and "points" in new:
        a, b = old["points"], new["points"]
        if len(a) != len(b):
            return f"{key}: points {len(a)} -> {len(b)}"
        moved = [i for i, (p, q) in enumerate(zip(a, b)) if p != q]
        if moved:
            return f"{key}: moved point(s) {moved}"
        return f"{key}: changed"
    if isinstance(old, dict) and isinstance(new, dict):
        ch = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
        return f"{key}: {', '.join(ch)} changed" if ch else f"{key}: changed"
    if isinstance(old, (str, bool)) or old is None:
        return f"{key} {_short(old)} -> {_short(new)}"
    return f"{key}: changed"


def summarise_ops(ops: list[dict], names: dict[str, str]) -> str:
    parts = []
    for op in ops:
        k = op["op"]
        if k == "layer_add":
            parts.append(f"added {op['layer']['type']} '{op['layer']['name']}'")
        elif k == "layer_remove":
            parts.append(f"removed '{op['layer']['name']}'")
        elif k == "layer_set":
            nm = names.get(op["id"], op["id"])
            parts.append(f"'{nm}': " + ", ".join(summarise_change(key, v["old"], v["new"]) for key, v in op["keys"].items()))
        elif k == "layers_order":
            o, n = op["old"], op["new"]
            if [i for i in o if i in n] != [i for i in n if i in o]:
                parts.append("reordered layers")
        elif k == "world_set":
            ch = [f"{key} {_short(op['old'].get(key))} -> {_short(op['new'].get(key))}" for key in sorted(op["new"]) if op["old"].get(key) != op["new"].get(key)]
            parts.append("world: " + ", ".join(ch))
        elif k == "meta_set":
            parts.append("project info")
        elif k == "views_set":
            parts.append("views")
    return "; ".join(parts) or "no change"


def touched(ops: list[dict]) -> set[tuple[str, str]]:
    """(layer id, key) pairs an entry wrote; structural ops use key '*'."""
    t: set[tuple[str, str]] = set()
    for op in ops:
        if op["op"] == "layer_set":
            t |= {(op["id"], k) for k in op["keys"]}
        elif op["op"] in ("layer_add", "layer_remove"):
            t.add((op["id"], "*"))
        elif op["op"] == "world_set":
            t |= {("world", k) for k in op["new"] if op["old"].get(k) != op["new"].get(k)}
    return t


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


FINE_SECONDS_PER_CELL = 2e-6  # v7.3 A3: the least a first look at a finer grid is taken to cost per cell (the stack alone took about 3 s per million cells at 4033 on the real map)
FINE_FINISH_SECONDS_PER_CELL = 1.5e-6


class Engine:
    def __init__(self, workdir: str | Path, project: Project | None = None, path: str | Path | None = None, root: str | Path | None = None, ephemeral: bool = False):
        """ephemeral (v8 A1): a copy that only measures (a dry run, the lock guard): it reads files from `root` like the real engine, and writes NOTHING: no autosave, no history file, no log file, no folder for itself."""
        self.ephemeral = ephemeral
        self.workdir = Path(workdir)
        if not ephemeral:
            self.workdir.mkdir(parents=True, exist_ok=True)
            attach_file(self.workdir / "engine.log")  # quiet failures (see ridgelifter/log.py) end up here
        # every file path a tool is given must resolve under `root` (the generator folder); default: the workdir
        self.root = Path(root).resolve() if root else self.workdir.resolve()
        self.access = FileAccess(self.root)  # files outside the root the person picked in the system dialog

        _guide.set_root(self.root)
        _guide.set_access(self.access)
        self.lock = threading.RLock()
        self.project = project or Project()
        self.path: Path | None = Path(path) if path else None
        self.version = 0
        self.epoch = 0
        self.history: list[dict] = []
        self.cache = LayerCache()
        self.subscribers: list[Callable[[dict], None]] = []
        self._ev: Evaluation | None = None
        self._ev_version = -1

        self.finish_cache = FinishCache()
        self._file_stamps: dict = {}
        self.finish_state = {"running": False, "last_seconds": None}
        self._warnings: list[dict] = []
        self._soar_cache: tuple | None = None
        self._batch: dict | None = None
        self._change_prev = None  # composed height before the latest edit
        self._change_version = 0
        self.eval_estimate_s = 0.0  # seconds a full evaluation takes on this map, measured (0 until one has run)
        self.status_text = ""
        self.session_id = secrets.token_hex(4)  # one per unsaved project: its snapshots live in their own folder
        self.hires: dict | None = None  # the full-resolution preview state (ridgelifter/preview.py): its own project copy, layer cache and finish cache
        self.saved_hash = state_hash(self.project.to_dict())  # the project as last saved, opened or created: `unsaved` compares against it
        self._open_history()

    # -- events ------------------------------------------------------------------------
    def subscribe(self, fn: Callable[[dict], None]) -> Callable[[], None]:
        self.subscribers.append(fn)
        return lambda: self.subscribers.remove(fn) if fn in self.subscribers else None

    def _emit(self, event: dict) -> None:
        for fn in list(self.subscribers):
            try:
                fn(event)
            except Exception:  # noqa: BLE001 - a dead client must never break an edit
                swallowed("engine.publish", "a subscriber failed and was skipped")

    # -- history file --------------------------------------------------------------------
    @property
    def history_path(self) -> Path:
        if self.path is not None:
            return self.path.with_name(self.path.stem + ".history.jsonl")
        return self.workdir / "_session.history.jsonl"

    def _append(self, rec: dict) -> None:
        if self.ephemeral:
            return
        with self.history_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")

    def _open_history(self) -> None:
        """Continue the log if its last state is the project we hold; otherwise start a new epoch."""
        hp = self.history_path
        last_epoch, last_hash, entries = 0, None, []
        if hp.exists():
            for line in hp.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec.get("type") == "epoch":
                    last_epoch, last_hash, entries = rec["epoch"], rec["state_hash"], []
                elif rec.get("type") == "edit":
                    last_hash = rec["state_hash"]
                    entries.append(rec)
        cur = state_hash(self.project.to_dict())
        if last_hash == cur and hp.exists():
            self.epoch, self.history = last_epoch, entries
        else:
            self.epoch = last_epoch + 1
            self.history = []
            self._append({"type": "epoch", "epoch": self.epoch, "time": time.time(), "state_hash": cur, "project": self.project.to_dict()})

    def _swap_project(self, project: Project, path: Path | None) -> None:
        self.project, self.path = project, path
        self.status_text = ""  # v7.2 A12: the previous project's activity text does not carry over
        self.session_id = secrets.token_hex(4)
        self.saved_hash = state_hash(project.to_dict())
        self.cache.clear()
        self._ev = None
        self.version += 1
        self._open_history()
        self._emit({"type": "project", "version": self.version, "path": str(path) if path else None})

    def reload_files(self) -> None:
        """Forget everything read from the files outside the project (guide meshes, heightmaps, reference pictures) and evaluate again from disk."""
        OF.clear_all()
        with self.lock:
            self.cache.clear()
            self.finish_cache = FinishCache()
            self._ev = None
            self.version += 1
            self._emit({"type": "project", "version": self.version, "path": str(self.path) if self.path else None})

    # -- evaluation ---------------------------------------------------------------------
    def evaluation(self, force: bool = False) -> Evaluation:
        with self.lock:
            if force or self._ev is None or self._ev_version != self.version or self._file_stamps != OF.stamps(self.project, self.root):  # v7.2 A5: a file overwritten on disk is read again
                _guide.set_root(self.root)
                _guide.set_access(self.access)
                self._ev = evaluate(self.project, self.cache, force=force, prev=self._ev)
                if self._ev.computed:  # v7.2 B3: what a full evaluation costs here, from the layers that really ran
                    self.eval_estimate_s = self._ev.seconds / len(self._ev.computed) * max(len(self.project.layers), 1)
                self._ev_version = self.version
                self._file_stamps = OF.stamps(self.project, self.root)
                self._warnings = diagnose(self.project, self._ev)
                try:
                    self._warnings = list(self._warnings) + stack_warnings(self.project, self._ev)
                except Exception:  # noqa: BLE001: a layer-order hint must never break an evaluation
                    swallowed("engine.evaluation", "the layer-order hints could not be computed")
            return self._ev

    def read_estimate_s(self, final: bool = False, n: int | None = None) -> float:
        """Seconds a read (render, check, sample) is expected to take now: a new evaluation if the document changed since the last one, plus the finishing pass for a `final` view that is not cached.
        v7.3 A3: a read on another grid (`n`, the cells of its side, already resolved by preview.resolve; None = the editing grid) is a new evaluation of the whole map there unless that grid is already kept:
        the times measured on the editing grid are scaled by the number of cells, with a floor per cell so that a quick editing grid cannot make the first export-grid look seem quick."""
        if n is not None:
            st = self.hires
            if st is not None and st["n"] == n and st["version"] == self.version and (st["finished"] or not final):
                return 0.0
            cells = (n / max(int(self.project.world["resolution"]), 1)) ** 2
            base = max(float(self.eval_estimate_s or 0.0), float(self._ev.seconds) if self._ev is not None else 0.0)
            est = max(base * cells, FINE_SECONDS_PER_CELL * n * n)
            if final:
                est += max(float(self.finish_state.get("last_seconds") or 0.0) * cells, FINE_FINISH_SECONDS_PER_CELL * n * n)
            return est
        stale = self._ev is None or self._ev_version != self.version or self._file_stamps != OF.stamps(self.project, self.root)
        est = self.eval_estimate_s if stale and self.eval_estimate_s else 0.0
        if final and (self.finish_state.get("last_seconds") or 0.0) > 0:
            try:
                cached = self.finish_cache.get(finish_key(self.project, self.evaluation())) is not None if not stale else False
            except Exception:  # noqa: BLE001 - only an estimate of the waiting time: if the cache cannot be looked at, assume a full finish
                cached = False
            if not cached:
                est += float(self.finish_state["last_seconds"])
        return est

    def warnings(self) -> list[dict]:
        with self.lock:
            ev = self.evaluation()
            base = list(self._warnings)
            proj, ver = self.project, self._ev_version
            enabled = bool(get_config(proj)["enabled"])
            hit = self._soar_cache if self._soar_cache and self._soar_cache[0] == ver else None
        if not enabled:
            return base
        if hit is None:  # about a second at 1009, so outside the lock (an edit's preview never waits for it) and once per version
            hit = (ver, soaring_warnings(proj, ev))
            with self.lock:
                if self._ev_version == ver:
                    self._soar_cache = hit
        return base + list(hit[1])

    def finished(self, progress=None):
        """The finished result (noise, erosion, water, masks) of the current composition: computed outside the lock,
        cached by the composition hash plus the detail settings, so an unchanged project returns instantly."""

        progress = progress or _jobs.hook()
        with self.lock:
            ev = self.evaluation()
            proj = self.project
            key = finish_key(proj, ev)
            hit = self.finish_cache.get(key)
        if hit is not None:
            if not verify_enabled():
                return hit
            # v6 2.2: verification on: a cache hit is recomputed and compared; a difference is reported and the fresh result replaces the stale one
            fresh = finish(proj, ev, progress)
            if not np.array_equal(hit.height, fresh.height):
                self.finish_cache.verify_failures.append({"what": "finished result", "max_abs_diff_m": round(float(np.abs(hit.height.astype(np.float64) - fresh.height).max()), 4)})
                self.finish_cache.put(key, fresh)
                return fresh
            return hit
        self.finish_state["running"] = True
        try:
            fin = finish(proj, ev, progress)
        finally:
            self.finish_state["running"] = False
        self.finish_state["last_seconds"] = fin.seconds
        self.finish_cache.put(key, fin)
        return fin

    @contextlib.contextmanager
    def viewing(self, view: dict):
        """Show every read tool another version of the same island for the length of the block (a finer grid: preview.py). Holds the engine lock, so nothing edits meanwhile.
        `view` carries project, cache, finish_cache, ev and warnings; everything is put back afterwards, even on an error."""
        with self.lock:
            keep = (self.project, self.cache, self.finish_cache, self._ev, self._ev_version, self._warnings, self._soar_cache)
            self.project, self.cache, self.finish_cache = view["project"], view["cache"], view["finish_cache"]
            self._ev, self._ev_version, self._warnings, self._soar_cache = view["ev"], self.version, view["warnings"], None
            try:
                yield
            finally:
                self.project, self.cache, self.finish_cache, self._ev, self._ev_version, self._warnings, self._soar_cache = keep

    # -- the one way to change the document ---------------------------------------------------
    def edit(self, tool: str, reason: str | None, fn: Callable[[Project], Any], who: str | None = None) -> dict:
        who = who or current_who()
        with self.lock:
            old = self.project.to_dict()
            work = Project.from_dict(old)
            result = fn(work)
            new_dict = work.to_dict()
            # every layer goes back through the validator, so a bad edit is refused whole
            canon = Project(new_dict["world"], [normalise_layer(x) for x in new_dict["layers"]], new_dict["views"], new_dict["meta"])
            canon.validate()
            materialise_spines(canon)  # a mountain fill's default spine is computed once and stored
            try:
                materialise_cells(canon)  # every partition cell gets a stored label point
            except ModelError:
                raise
            except Exception:  # noqa: BLE001 - a partition that cannot be cut is diagnosed (W_PARTITION_FAILED), never fatal here
                swallowed("engine.edit", "partition cell labels could not be stored")
            new_dict = canon.to_dict()
            ops = diff_ops(old, new_dict)
            if not ops:
                return {"changed": False, "result": result}
            names = {x["id"]: x["name"] for x in old["layers"]} | {x["id"]: x["name"] for x in new_dict["layers"]}
            entry = self._commit(tool, who, reason, ops, new_dict, names, canon)
            return {"changed": True, "entry": self._brief(entry), "result": result}

    def _commit(self, tool: str, who: str, reason: str | None, ops: list[dict], new_dict: dict, names: dict, canon: Project, undoes: str | None = None) -> dict:
        if self._batch is not None:  # batch: apply now so later ops see it, log once at the end
            self._note_change_basis()
            self.project = canon
            self.version += 1
            self._change_version = self.version
            self._batch["ops_before"].append(ops)
            return {"id": "(batch)", "ops": ops, "summary": summarise_ops(ops, names), "tool": tool, "who": who}
        entry = {
            "type": "edit",
            "id": secrets.token_hex(4),
            "seq": len(self.history) + 1,
            "epoch": self.epoch,
            "time": time.time(),
            "who": who,
            "tool": tool,
            "reason": reason,
            "summary": summarise_ops(ops, names),
            "layers": sorted({names.get(o.get("id"), "") for o in ops if o.get("id")} - {""}),
            "ops": ops,
            "undoes": undoes,
            "state_hash": state_hash(new_dict),
        }
        if current_label():
            entry["label"] = current_label()
        self._note_change_basis()
        self.project = canon
        self.version += 1
        self._change_version = self.version
        self.history.append(entry)
        self._append(entry)
        self._autosave()
        self._emit({"type": "edit", "version": self.version, "entry": self._brief(entry)})
        return entry

    def _note_change_basis(self) -> None:
        """Remember the composed height of the state BEFORE an edit (only when it is already evaluated: no extra work), so the
        editor can outline what the edit changed. A batch keeps the first basis."""
        if self._batch is not None and self._change_prev is not None:
            return  # a batch keeps the basis of its first edit
        fresh = self._ev is not None and self._ev_version == self.version
        self._change_prev = self._ev.height if fresh else None

    def change_outline(self, threshold_m: float = 1.0) -> tuple[bytes | None, dict]:
        """(PNG of the outline of the cells whose COMPOSED height changed by more than `threshold_m` in the last edit, info).
        The composition is used, not the finished result, so erosion noise does not light up the island."""
        import io

        import numpy as np
        from PIL import Image
        from scipy import ndimage

        with self.lock:
            ev = self.evaluation()
            prev, ver = self._change_prev, self._change_version
            w = self.project.world
            info = {"version": ver, "extent_m": self.project.extent_m, "area_km2": 0.0, "threshold_m": threshold_m}
            if prev is None or prev.shape != ev.height.shape:
                return None, info
            mask = np.abs(ev.height - prev) > threshold_m
            if not mask.any():
                return None, info
            info["area_km2"] = round(float(mask.sum()) * (w["metres_per_pixel"] ** 2) / 1e6, 3)
            mask = ndimage.binary_closing(mask, iterations=2) | mask
            edge = mask & ~ndimage.binary_erosion(mask)
            edge = ndimage.binary_dilation(edge)
            img = np.zeros(mask.shape + (4,), dtype=np.uint8)
            img[edge] = (255, 210, 60, 255)
            buf = io.BytesIO()
            Image.fromarray(img, "RGBA").save(buf, format="PNG")
            return buf.getvalue(), info

    @staticmethod
    def _brief(entry: dict) -> dict:
        return {k: entry[k] for k in ("id", "seq", "epoch", "time", "who", "tool", "reason", "summary", "layers", "undoes", "label") if k in entry}

    @property
    def unsaved(self) -> bool:
        """True when the project differs from the file it was opened from or last saved to (5.3.1f A6)."""
        return state_hash(self.project.to_dict()) != self.saved_hash

    def _autosave(self) -> None:
        """After every edit: the project itself, and which file it belongs to and the state that file was in, so a restart can restore it (session.restore_autosave)."""
        if self.ephemeral:
            return
        try:
            self.project.save(self.workdir / "_autosave.rl.json")
            (self.workdir / "_autosave.json").write_text(json.dumps({"path": str(self.path) if self.path else None, "base_hash": self.saved_hash, "time": time.time()}), encoding="utf-8")
        except OSError:
            swallowed("engine.autosave", "the autosave could not be written")

    @contextlib.contextmanager
    def batch(self, tool: str = "batch", reason: str | None = None):
        """Atomic group of edits: one history entry, one re-evaluation; any error restores the start state."""
        with self.lock:
            if self._batch is not None:
                yield
                return
            start = self.project.to_dict()
            self._batch = {"ops_before": []}
            self._change_prev = None
            who = current_who()
            try:
                yield
            except BaseException:
                self.project = Project.from_dict(start)
                self.version += 1
                self._batch = None
                raise
            self._batch = None
            end = self.project.to_dict()
            ops = diff_ops(start, end)
            if ops:
                names = {x["id"]: x["name"] for x in start["layers"]} | {x["id"]: x["name"] for x in end["layers"]}
                self._commit(tool, who, reason, ops, end, names, self.project)

    # -- history, undo, replay, diff ---------------------------------------------------------------
    def history_view(self, limit: int = 20, full: bool = False, layer: str | None = None) -> list[dict]:
        rows = self.history
        if layer:
            rows = [e for e in rows if layer in e.get("layers", [])]
        rows = rows[-limit:]
        out = []
        for e in rows:
            d = dict(e) if full else self._brief(e)
            d["undone"] = self._is_undone(e["id"])  # an undo that has been redone no longer counts as undone
            out.append(d)
        return out

    def _is_undone(self, entry_id: str) -> bool:
        """True if some later undo of this entry is itself still in force (undoing an undo is a redo)."""
        by_target: dict[str, list[str]] = {}
        for x in self.history:
            if x.get("undoes"):
                by_target.setdefault(x["undoes"], []).append(x["id"])

        def undone(i: str, depth: int = 0) -> bool:
            return depth < 50 and any(not undone(u, depth + 1) for u in by_target.get(i, []))

        return undone(entry_id)

    def _find(self, entry_id: str) -> tuple[int, dict]:
        idx = next((i for i, e in enumerate(self.history) if e["id"] == entry_id), None)
        if idx is None:
            raise ModelError(f"no history entry {entry_id!r} in this epoch (recent: {[e['id'] for e in self.history[-5:]]})")
        return idx, self.history[idx]

    def conflicts_of(self, entry_id: str, ops: list[dict], skip: set[str] = frozenset()) -> list[dict]:
        """Later edits (not in `skip`, not undos of this entry) that wrote any field `ops` wrote."""
        idx, _ = self._find(entry_id)
        mine = touched(ops)
        return [{"id": e["id"], "summary": e["summary"], "who": e["who"]} for e in self.history[idx + 1 :] if e["id"] not in skip and e.get("undoes") != entry_id and mine & touched(e["ops"])]

    def undo(self, entry_id: str, reason: str | None = None, force: bool = False, layer: str | None = None, skip: set[str] = frozenset()) -> dict:
        """Undo one past edit; `layer` undoes only that layer's part of it (the rest of the entry stays, and is listed in `left_in_place`)."""
        with self.lock:
            idx, target = self._find(entry_id)
            if self._is_undone(entry_id):
                raise ModelError(f"entry {entry_id} was already undone")
            ops, left = target["ops"], []
            if layer is not None:
                lid = self.project.layer(layer)["id"] if any(x["name"] == layer or x["id"] == layer for x in self.project.layers) else layer
                ops = [o for o in target["ops"] if o.get("id") == lid]
                left = [o for o in target["ops"] if o.get("id") != lid]
                if not ops:
                    raise ModelError(f"edit {entry_id} did not change layer {layer!r}; it changed {target.get('layers')}")
            conflicts = self.conflicts_of(entry_id, ops, skip)
            if conflicts and not force:
                raise ModelError("later edits touch the same layer fields: " + json.dumps(conflicts) + " (undo those first, or pass force=true)")
            new_dict = apply_ops(self.project.to_dict(), invert_ops(ops))
            canon = Project.from_dict(new_dict)
            diff = diff_ops(self.project.to_dict(), new_dict)
            if not diff:
                return {"changed": False, "note": "the project already matches the state before that edit"}
            names = {x["id"]: x["name"] for x in self.project.layers} | {x["id"]: x["name"] for x in new_dict["layers"]}
            entry = self._commit("undo", current_who(), reason or f"undo {entry_id}", diff, new_dict, names, canon, undoes=None if layer is not None else entry_id)
            out = {"changed": True, "entry": self._brief(entry)}
            if left:
                out["left_in_place"] = summarise_ops(left, names)
            return out

    @staticmethod
    def read_history(path: str | Path) -> list[dict]:
        out = []
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        return out

    @classmethod
    def project_from_history(cls, path: str | Path, epoch: int | None = None, upto: str | None = None) -> tuple[Project, int]:
        """Rebuild the project at a point in an epoch of a history file (the recovery path)."""
        recs = cls.read_history(path)
        epochs = [r["epoch"] for r in recs if r.get("type") == "epoch"]
        if not epochs:
            raise ModelError(f"{path} has no epochs")
        epoch = epoch if epoch is not None else epochs[-1]
        base = next((r for r in recs if r.get("type") == "epoch" and r["epoch"] == epoch), None)
        if base is None:
            raise ModelError(f"no epoch {epoch} in {path} (has {epochs})")
        proj = base["project"]
        n = 0
        for r in recs:
            if r.get("type") == "edit" and r["epoch"] == epoch:
                proj = apply_ops(proj, r["ops"])
                n += 1
                if upto and r["id"] == upto:
                    break
        else:
            if upto:
                raise ModelError(f"no entry {upto!r} in epoch {epoch}")
        return Project.from_dict(proj), n

    def replay(self, path: str | Path, epoch: int | None = None, upto: str | None = None, reason: str | None = None) -> dict:
        proj, n = self.project_from_history(path, epoch, upto)
        new_dict = proj.to_dict()

        def fn(p: Project) -> None:
            p.world, p.layers, p.views, p.meta = proj.world, proj.layers, proj.views, proj.meta

        r = self.edit("replay", reason or f"replayed {n} edits from {Path(path).name}", fn)
        return {"replayed_edits": n, **r}

    # -- files -------------------------------------------------------------------------------------
    def save(self, path: str | Path | None = None, overwrite: bool = True) -> dict:
        with self.lock:
            target = Path(path) if path else self.path
            if target is not None and target.name.endswith(LEGACY_EXT):  # v8 A0: a project opened from before the rename is saved under the new extension, its history copied along
                target = target.with_name(project_stem(target.name) + PROJECT_EXT)
                old_h = self.history_path
                new_h = target.with_name(target.stem + ".history.jsonl")
                if old_h.exists() and not new_h.exists():
                    shutil.copyfile(old_h, new_h)
            if target is None:
                raise ModelError("this project has no file yet: pass a path (for example projects/my_island.rl.json)")
            if path and Path(path).exists() and Path(path) != self.path and not overwrite:
                raise ModelError(f"{path} exists; pass overwrite=true to replace it")
            self.project.save(target)
            self.saved_hash = state_hash(self.project.to_dict())
            moved = self.path != target
            self.path = target
            if moved:
                self._open_history()
            self._emit({"type": "project", "version": self.version, "path": str(target)})  # the editor re-reads it, so the unsaved dot goes out
            return {"saved_to": str(target), "layers": len(self.project.layers)}

    def open(self, path: str | Path) -> dict:
        with self.lock:
            proj = Project.load(path)
            self._swap_project(proj, Path(path))
            return {"opened": str(path), "layers": len(proj.layers), "epoch": self.epoch}

    def new(self, resolution: int, metres_per_pixel: float, name: str) -> dict:
        with self.lock:
            self._swap_project(new_project(resolution, metres_per_pixel, name), None)
            return {"new_project": name, "resolution": resolution, "metres_per_pixel": metres_per_pixel}

    def say(self, text: str, who: str | None = None) -> None:
        self.status_text = text
        self._emit({"type": "status", "who": who or current_who(), "text": text, "time": time.time()})


# ---------------------------------------------------------------------------
# Diff between two projects, by layer name
# ---------------------------------------------------------------------------


def diff_projects(a: dict, b: dict) -> dict:
    by_a = {x["name"]: x for x in a["layers"]}
    by_b = {x["name"]: x for x in b["layers"]}
    out: dict = {"world": [], "added": [], "removed": [], "changed": [], "reordered": False}
    for k in sorted(set(a["world"]) | set(b["world"])):
        if a["world"].get(k) != b["world"].get(k):
            out["world"].append(f"{k} {_short(a['world'].get(k))} -> {_short(b['world'].get(k))}")
    out["added"] = sorted(set(by_b) - set(by_a))
    out["removed"] = sorted(set(by_a) - set(by_b))
    for name in sorted(set(by_a) & set(by_b)):
        la, lb = by_a[name], by_b[name]
        ch = [summarise_change(k, la.get(k), lb.get(k)) for k in sorted(set(la) | set(lb)) if k != "id" and la.get(k) != lb.get(k)]
        if ch:
            out["changed"].append({"layer": name, "changes": ch})
    common_a = [x["name"] for x in a["layers"] if x["name"] in by_b]
    common_b = [x["name"] for x in b["layers"] if x["name"] in by_a]
    out["reordered"] = common_a != common_b
    return out
