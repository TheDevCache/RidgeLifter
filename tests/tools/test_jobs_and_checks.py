"""Background jobs, height_region, check_cache and check_stack, cross sections and 3D renders."""

from __future__ import annotations

import sys
from pathlib import Path
import time
import json

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

pytest.importorskip("shapely")
from ridgelifter import jobs as JOBS  # noqa: E402
from ridgelifter.model import ModelError  # noqa: E402
from tests.fixtures import C, m, mk  # noqa: E402


def test_job_runs_reports_and_cancels():
    mgr = JOBS.JobManager()

    def work():
        hook = JOBS.hook()
        for k in range(50):
            hook("step", k / 50)
            time.sleep(0.01)
        return {"ok": True}

    j = mgr.start("t", {}, work)
    for _ in range(300):
        if j.state in ("done", "failed"):
            break
        time.sleep(0.02)
    assert j.state == "done" and j.result == {"ok": True} and j.progress == 1.0

    def long():
        hook = JOBS.hook()
        for k in range(1000):
            hook("loop", 0.1)
            time.sleep(0.01)

    j2 = mgr.start("t", {}, long)
    time.sleep(0.1)
    j2.cancel.set()
    for _ in range(300):
        if j2.state != "running":
            break
        time.sleep(0.02)
    assert j2.state == "cancelled"


def test_job_failure_is_reported_not_raised():
    mgr = JOBS.JobManager()
    j = mgr.start("t", {}, lambda: 1 / 0)
    for _ in range(200):
        if j.state == "failed":
            break
        time.sleep(0.02)
    assert j.state == "failed" and "ZeroDivisionError" in j.error


def test_job_tools_for_an_unknown_job(tmp_path):
    eng = mk(tmp_path)
    with pytest.raises(ModelError):
        C(eng, "job", action="status", id="nope")
    assert C(eng, "job") == []


def test_height_region_returns_the_numbers_in_the_reply_with_the_stats(tmp_path):
    eng = mk(tmp_path)
    r = C(eng, "sample", at="region", args={"size": 64})
    a = np.array(r["heights_m"])
    assert max(a.shape) <= 64 and list(a.shape) == r["shape"] and "path" not in r
    assert r["max_m"] >= float(a.max()) - 0.1 and r["step"] >= 1
    assert len(json.dumps(r)) < 64 * 1024
    r2 = C(eng, "sample", at="region", args={"region": [0.4, 0.4, 0.6, 0.6], "space": "norm", "rows": [0, 8], "cols": [0, 5]})
    assert np.array(r2["heights_m"]).shape == (8, 5) and r2["step"] == 1
    with pytest.raises(ModelError, match="smaller window"):
        C(eng, "sample", at="region", args={"rows": [0, 300], "cols": [0, 300]})


def test_cross_section_ground_mode_leaves_out_the_layers(tmp_path):
    eng = mk(tmp_path)
    full = C(eng, "sample", at="line", args={"p0": [0.1, 0.5], "p1": [0.9, 0.5], "output": "data"})
    ground = C(eng, "sample", at="line", args={"p0": [0.1, 0.5], "p1": [0.9, 0.5], "output": "data", "mode": "ground"})
    assert "layers_after" in full and "layers_after" not in ground
    assert ground["ground_m"] == full["ground_m"]


def test_render_3d_target_runs(tmp_path):
    eng = mk(tmp_path)
    r = C(eng, "render", view="3d", size=256, args={"target": [0.5, 0.5], "distance": 0.2})
    assert r is not None


def test_check_cache_finds_nothing_stale_on_a_plain_project(tmp_path):
    eng = mk(tmp_path)
    r = C(eng, "check", kinds=["cache"])
    assert r["stale_layers"] == []


def test_check_stack_is_quiet_on_a_plain_project(tmp_path):
    eng = mk(tmp_path)
    assert [w for w in C(eng, "check", kinds=["stack"]) if w["code"] == "W_STACK_COVERED"] == []


def test_check_stack_flags_a_zone_covered_by_one_above(tmp_path):
    eng = mk(tmp_path, base=60, rise=0)
    sq = [m(0.4, 0.4), m(0.6, 0.4), m(0.6, 0.6), m(0.4, 0.6)]
    big = [m(0.35, 0.35), m(0.65, 0.35), m(0.65, 0.65), m(0.35, 0.65)]
    C(eng, "add_layer", type="zone", name="Under", points=sq, space="m", props={"op": "extrude", "height_m": 80, "height_mode": "relative", "edges": {"default": {"type": "cliff", "width_m": 50}}})
    C(eng, "add_layer", type="zone", name="Over", points=big, space="m", props={"op": "set", "height_m": 150, "height_mode": "absolute", "edges": {"default": {"type": "cliff", "width_m": 50}}, "combine": "over"})
    codes = [w["code"] for w in C(eng, "check", kinds=["stack"])]
    assert "W_STACK_COVERED" in codes
