"""v6.2 S0 (5.3d section 3.2): a background export and edits on another thread at the same time.

Background jobs evaluate the stack on a job thread while editor requests evaluate on server threads. The dune caches, the guide cache and the lazily built kernels are shared by both,
so they are bounded caches with a lock (ridgelifter/cache.py). This test makes an export job and 50 edits overlap, twice, and checks that the job finishes, that no edit fails
and that the caches stay within their budgets. Needs the engine (shapely), so it only runs on the user's machine; it is slow."""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

pytest.importorskip("shapely")

from ridgelifter.layers import dunes as DU  # noqa: E402
from ridgelifter.cache import BoundedCache  # noqa: E402
from tests.fixtures import C, m, mk  # noqa: E402

FOOT = [m(0.02, 0.02), m(0.98, 0.02), m(0.98, 0.98), m(0.02, 0.98)]


def test_bounded_cache_keeps_its_budget_under_eight_threads():
    c = BoundedCache(max_items=3, limit_bytes=1000)
    errors: list[Exception] = []

    def work(t: int) -> None:
        try:
            for i in range(3000):
                c.put(f"{t}-{i % 11}", i, 50)
                c.get(f"{t}-{(i + 4) % 11}")
                if i % 700 == 0:
                    c.clear()
        except Exception as ex:  # noqa: BLE001: collected and asserted below
            errors.append(ex)

    threads = [threading.Thread(target=work, args=(t,)) for t in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors
    assert len(c) <= 3 and c.nbytes <= 1000 and c.nbytes == 50 * len(c)


@pytest.mark.slow
def test_an_export_job_and_fifty_edits_at_once(tmp_path):
    eng = mk(tmp_path, base=40, rise=0)
    C(eng, "add_layer", type="dunes", name="Dunes", points=FOOT, space="m", props={"height_m": [8.0, 80.0], "grow_distance_m": 2500.0})
    C(eng, "generate", kind="dune_crests", layer="Dunes")
    lay = eng.project.layer("Dunes")
    assert lay["nodes"], "the generator made no crests, so there is nothing to edit"
    ids = [n["id"] for n in lay["nodes"]][:10]
    for rnd in range(2):
        started = C(eng, "export", out_dir=str(tmp_path / f"exp{rnd}"), background=True)
        failures: list[str] = []
        for i in range(50):
            try:
                C(eng, "update_item", layer="Dunes", path=f"nodes[{ids[i % len(ids)]}]", value={"height_m": 10.0 + (i % 7) * 4.0})
            except Exception as ex:  # noqa: BLE001: any failure is a finding
                failures.append(f"edit {i}: {type(ex).__name__}: {ex}")
        deadline = time.time() + 600
        while time.time() < deadline:
            st = C(eng, "job", action="status", id=started["job"], with_result=False)
            if st["state"] in ("done", "failed", "cancelled"):
                break
            time.sleep(0.5)
        assert not failures, failures
        assert st["state"] == "done", st
        assert DU._CREST_CACHE.nbytes <= DU._CREST_CACHE_LIMIT
        assert len(DU._BODY_CACHE) <= 3
