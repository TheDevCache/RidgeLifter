"""The system file dialog: only a path the person picked is allowed outside the generator folder; the dialog itself is replaced by a stub (it needs a screen)."""

from __future__ import annotations

import json
import subprocess

import pytest
from fastapi.testclient import TestClient

from ridgelifter import file_dialog
from ridgelifter.engine import Engine
from ridgelifter.file_access import FileAccess
from ridgelifter.kernel import ModelError
from ridgelifter.server import create_app
from ridgelifter.toolkit import _resolve_path


def test_a_path_outside_the_root_is_refused_until_it_is_picked(tmp_path):
    root, other = tmp_path / "root", tmp_path / "other"
    root.mkdir(), other.mkdir()
    a = FileAccess(root)
    assert a.ok(root / "projects" / "a.rl.json")
    assert not a.ok(other / "x.rl.json")
    a.grant(other / "x.rl.json")
    assert a.ok(other / "x.rl.json") and not a.ok(other / "y.rl.json")
    a.grant(other / "dir")  # a picked folder covers what is under it
    assert a.ok(other / "dir" / "sub" / "f.png")
    assert FileAccess(root).ok(other / "x.rl.json")  # kept across a restart


def test_recent_list_keeps_the_newest_eight(tmp_path):
    a = FileAccess(tmp_path)
    for i in range(10):
        a.remember(tmp_path / f"p{i}.rl.json")
    assert [p.split("p")[-1] for p in a.recent()][0].startswith("9")
    assert len(FileAccess(tmp_path).recent()) == 8


def test_tools_resolve_a_picked_path_only(tmp_path):
    eng = Engine(tmp_path / "w")
    out = tmp_path / "elsewhere" / "m.rl.json"
    with pytest.raises(ModelError):
        _resolve_path(eng, str(out))
    eng.access.grant(out)
    assert _resolve_path(eng, str(out)) == out.resolve()


def test_pick_runs_a_dialog_process_and_adds_the_project_extension(monkeypatch):
    seen = {}

    def fake(cmd, **kw):
        seen["args"] = json.loads(cmd[-1])
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps("C:/maps/isle") + "\n", stderr="")

    monkeypatch.setattr(file_dialog.subprocess, "run", fake)
    assert file_dialog.pick("save", "Save", "project", None, "a.rl.json") == "C:/maps/isle.rl.json"
    assert seen["args"]["mode"] == "save" and seen["args"]["name"] == "a.rl.json"
    with pytest.raises(ModelError):
        file_dialog.pick("sideways", "x")


def test_pick_cancel_and_missing_tkinter(monkeypatch):
    monkeypatch.setattr(file_dialog.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout="null\n", stderr=""))
    assert file_dialog.pick("open", "Open") is None
    monkeypatch.setattr(file_dialog.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, stdout="", stderr="ModuleNotFoundError: No module named 'tkinter'"))
    with pytest.raises(ModelError, match="tkinter"):
        file_dialog.pick("open", "Open")


def test_the_pick_route_grants_what_the_dialog_returned(tmp_path, monkeypatch):
    eng = Engine(tmp_path / "w")
    target = tmp_path / "away" / "isle.rl.json"
    monkeypatch.setattr("ridgelifter.server_files.pick", lambda *a, **k: str(target))
    c = TestClient(create_app(eng), base_url="http://127.0.0.1:8765")
    assert not eng.access.ok(target)
    assert c.post("/api/pick", json={"mode": "save", "kind": "project"}).json() == {"path": str(target)}
    assert eng.access.ok(target)
    assert c.post("/api/recent", json={"path": str(tmp_path / "never" / "x.json")}).status_code == 400
