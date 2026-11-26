"""v7.2 B3: a read estimated over 15 s runs as a job; job(action="wait") collects it."""

from __future__ import annotations

import pytest

from ridgelifter import dispatch
from tests.fixtures import C, mk


def test_a_slow_read_becomes_a_job_and_wait_returns_its_result(tmp_path, monkeypatch):
    e = mk(tmp_path)
    e.evaluation()
    monkeypatch.setattr(type(e), "read_estimate_s", lambda self, final=False: 40.0)
    out = C(e, "check", kinds=["warnings"])
    assert out["job"] and out["estimate_s"] == 40.0
    res = C(e, "job", action="wait", id=out["job"], timeout_s=20)
    assert res["state"] == "done" and "result" in res


def test_wait_without_the_job_finishing_returns_progress(tmp_path):
    import threading

    e = mk(tmp_path)
    gate = threading.Event()
    from ridgelifter.toolkit import job_manager

    j = job_manager(e).start("slow", {}, lambda: gate.wait(5))
    r = C(e, "job", action="wait", id=j.id, timeout_s=0.5)
    assert r["state"] in ("queued", "running")
    gate.set()
    assert C(e, "job", action="wait", id=j.id, timeout_s=5)["state"] == "done"


def test_the_editor_is_never_made_to_wait_on_a_job(tmp_path, monkeypatch):
    e = mk(tmp_path)
    monkeypatch.setattr(type(e), "read_estimate_s", lambda self, final=False: 99.0)
    assert "job" not in C(e, "check", kinds=["warnings"], _who="user") if isinstance(C(e, "check", kinds=["warnings"], _who="user"), dict) else True


def test_a_fast_read_is_unchanged(tmp_path):
    e = mk(tmp_path)
    assert isinstance(C(e, "check", kinds=["warnings"]), list)
