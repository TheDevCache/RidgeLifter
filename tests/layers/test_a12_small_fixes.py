"""v7.2 A12 and 2.1: the small fixes found while writing the guides."""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

from tests.fixtures import C, EXT, MPP, mk


def test_a_small_island_is_warned_that_it_sits_on_the_shore_ramp(tmp_path):
    from ridgelifter.engine import Engine
    from ridgelifter.model import new_project
    from tests.fixtures import RES

    assert "W_ISLAND_ON_RAMP" not in [w["code"] for w in mk(tmp_path / "a").warnings()]
    e = Engine(tmp_path / "b", new_project(RES, MPP))
    s = 700.0 / EXT
    C(e, "add_layer", type="island", name="Tiny", points=[[0.5, 0.5], [0.5 + s, 0.5], [0.5 + s, 0.5 + s], [0.5, 0.5 + s]], space="norm")
    w = [x for x in e.warnings() if x["code"] == "W_ISLAND_ON_RAMP"]
    assert w and w[0]["layer"] == "Tiny"


def test_a_float_tiff_guide_defaults_to_z_scale_1(tmp_path):
    e = mk(tmp_path)
    (e.root / "references").mkdir(exist_ok=True)
    a = np.full((33, 33), 100.0, dtype=np.float32)
    Image.fromarray(a, mode="F").save(e.root / "references" / "d.tif")
    C(e, "add_layer", type="mesh", name="D", props={"path": "references/d.tif"})
    assert e.project.layer("D")["place"]["z_scale"] == 1.0


def test_a_new_project_does_not_keep_the_activity_text_or_the_snapshots(tmp_path):
    e = mk(tmp_path)
    e.say("doing a thing")
    C(e, "project", action="snapshot", args={"label": "one"})
    assert [s["label"] for s in C(e, "project", action="snapshots")["snapshots"]] == ["one"]
    C(e, "project", action="new", args={"resolution": 129, "metres_per_pixel": 16.0, "name": "fresh"})
    assert C(e, "project", action="info")["status"] == ""
    assert C(e, "project", action="snapshots")["snapshots"] == []


def test_export_orientation_text_says_row_0_is_the_north_edge():
    import core.export as X
    import inspect

    src = inspect.getsource(X)
    assert "normalised y = 0" not in src and "row 0 = north edge" in src


def test_lines_json_width_is_the_width_as_set(tmp_path):
    from ridgelifter.export_extras import lines_document

    e = mk(tmp_path)
    pts = [[3000.0, 3000.0], [3400.0, 3000.0], [3800.0, 3100.0]]
    C(e, "add_layer", type="network", name="Road", points=pts, space="m", props={"kind": "path", "defaults": {"width_m": 8}})
    ev = e.evaluation()
    doc = lines_document(e.project, ev, ev.height, 0.0, "sea", ["path"])
    assert doc["lines"] and set(doc["lines"][0]["width_m"]) == {8.0}


def test_a_guide_is_read_from_disk_each_time(tmp_path, monkeypatch):
    from pathlib import Path

    from ridgelifter import guides as GD

    text = (GD.GUIDE_DIR / "water.md").read_text(encoding="utf-8")
    monkeypatch.setattr(GD, "GUIDE_DIR", tmp_path)
    (tmp_path / "x.md").write_text(text, encoding="utf-8")
    first = json.dumps(GD.guide_text("x"))
    (tmp_path / "x.md").write_text(text.replace("\n> ", "\n> EDITED-MARK ", 1), encoding="utf-8")
    assert "EDITED-MARK" in json.dumps(GD.guide_text("x")) and "EDITED-MARK" not in first


def test_exporting_twice_lists_only_what_each_export_wrote(tmp_path):
    e = mk(tmp_path)
    out = tmp_path / "ex"
    a = C(e, "export", out_dir=str(out), formats=["r16"])
    b = C(e, "export", out_dir=str(out))
    names = lambda r: json.dumps(r.get("files", r))  # noqa: E731
    assert "heightmap.r16" in names(a) and "heightmap.r16" not in names(b)
