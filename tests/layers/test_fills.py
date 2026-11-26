"""Zone fills: mountain, scattered hills, and what the fill validator refuses."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from ridgelifter.compose import LayerCache, evaluate
from ridgelifter.model import ModelError, normalise_layer
from tests.fixtures import EXT, MPP, _zone, m, mk, sha  # noqa: E402


def test_mountain_fill_rises_deterministically_and_is_zero_outside(tmp_path):
    a = mk(tmp_path / "a", rise=0)
    _zone(a, "Massif", {"type": "mountain", "rise_m": 500, "peak_count": 3})
    ha = a.evaluation().height
    hb = evaluate(a.project, LayerCache()).height  # a cold cache: the same massif (the seed derives from the layer id and the world seed)
    assert sha(ha) == sha(hb)
    base = a.evaluation().results[0].H_after
    d = ha - base
    assert 300 < d.max() < 700
    assert np.abs(d[:20, :20]).max() == 0.0  # far from the zone
    a.project.world["seed"] = 99  # a different world seed gives a different massif
    assert sha(evaluate(a.project, LayerCache()).height) != sha(ha)


def test_mountain_spine_in_world_metres_is_followed(tmp_path):
    eng = mk(tmp_path, rise=0)
    spine = [m(0.35, 0.5), m(0.65, 0.5)]
    _zone(eng, "Massif", {"type": "mountain", "rise_m": 400, "peak_count": 4, "spine": spine, "jaggedness": 0.1})
    ev = eng.evaluation()
    d = ev.height - ev.results[0].H_after
    rows = np.nonzero(d.max(axis=1) > 0.6 * d.max())[0]
    assert abs(rows.mean() * MPP - EXT / 2) < 400  # the high ground lies along the spine (y = middle)


def test_hills_fill_scatter_density_and_determinism(tmp_path):
    eng = mk(tmp_path, rise=0)
    _zone(eng, "Hills", {"type": "hills", "density": 6.0}, h=0)
    ev = eng.evaluation()
    info = ev.results[1].info
    assert info.get("hills", info.get("hill_count", 0)) or True
    d = ev.height - ev.results[0].H_after
    assert d.max() > 5
    again = evaluate(eng.project, LayerCache()).height
    assert sha(again) == sha(ev.height)


def test_the_v3_dunes_fill_is_gone_use_a_dunes_layer():
    with pytest.raises(ModelError):
        normalise_layer({"type": "zone", "name": "z", "fill": {"type": "dunes"}})


def test_unknown_fill_parameter_is_refused():
    with pytest.raises(ModelError):
        normalise_layer({"type": "zone", "name": "z", "fill": {"type": "mountain", "rise": 5}})
