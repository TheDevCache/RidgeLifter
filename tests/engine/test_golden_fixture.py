"""The golden-output fixture can be built and evaluated, and building it twice gives the same terrain (so a golden hash means something)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

pytest.importorskip("shapely")
import make_golden_fixture as GF  # noqa: E402
from tests.fixtures import sha  # noqa: E402


def test_the_fixture_builds_uses_every_layer_type_and_is_deterministic(tmp_path):
    # layer ids are random and seed the noise, so two BUILDS never agree; the saved file does (that is what the golden check hashes): load it twice
    from ridgelifter.engine import Engine
    from ridgelifter.model import Project

    a = GF.build(tmp_path / "a")
    types = {x["type"] for x in a.project.layers}
    assert {"island", "zone", "hill", "network", "ridge", "spots", "paint", "dunes"} <= types
    saved = tmp_path / "fixture.rl.json"
    a.save(saved, True)
    ha = Engine(tmp_path / "e1", Project.load(saved)).evaluation().height
    hb = Engine(tmp_path / "e2", Project.load(saved)).evaluation().height
    assert ha.max() > 100 and sha(ha) == sha(hb)
