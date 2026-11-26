"""Shared test setup. The dune caches are process-wide (they make a single-node edit fast in the editor); between tests they only hold memory, so they are emptied."""

import pytest


@pytest.fixture(autouse=True)
def _empty_dune_caches():
    yield
    try:
        from ridgelifter.layers import dunes

        dunes._BODY_CACHE.clear()
        dunes._CREST_CACHE.clear()
    except Exception:  # noqa: BLE001: tests that never import the dunes module
        pass


# Tests that take 20 s or more each (measured 2026-10-05; together about 10 of the 11 minutes). `run_tests.bat fast` skips them, `run_tests.bat full` runs everything.
SLOW = {
    "test_dunes_layer.py::test_crests_grow_inland_from_the_shore",
    "test_dunes_layer.py::test_the_finished_surface_is_sand_over_the_field",
    "test_dunes_layer.py::test_dunes_layer_builds_and_reports",
    "test_dunes_layer.py::test_dunes_never_build_into_the_sea",
    "test_dunes_layer.py::test_the_same_project_gives_the_same_bytes",
    "test_dunes_layer.py::test_no_slope_exceeds_the_angle_of_repose_plus_one_degree",
    "test_dunes_layer.py::test_moving_a_footprint_vertex_only_changes_heights_near_that_edge",
    "test_dunes_layer.py::test_grow_from_a_line",
    "test_dunes_engine.py::test_regenerate_without_keep_replaces_everything_and_is_repeatable",
    "test_dunes_engine.py::test_an_edit_hands_a_generated_crest_to_you_and_regenerate_keeps_it_byte_for_byte",
    "test_dunes_engine.py::test_the_finish_keeps_the_crests_crisp_and_painted_as_sand",
    "test_dunes_engine.py::test_the_same_project_gives_the_same_bytes",
    "test_dunes_engine.py::test_the_generator_makes_linked_networks_on_a_real_island",
    "test_dunes_engine.py::test_generation_is_one_history_entry_and_undoes",
    "test_concurrency.py::test_an_export_job_and_fifty_edits_at_once",
    "test_v8_d.py::test_a_close_3d_render_uses_a_window_on_a_fine_grid_and_says_the_cell_size",
    "test_v8_d.py::test_the_fine_window_shows_more_detail_than_the_map_grid",
}


def pytest_configure(config):
    from ridgelifter import arg_rules

    arg_rules.STRICT = False  # module-scoped fixtures (the editor tests build their map once) run before the per-test fixture below; the old way is their default too
    config.addinivalue_line("markers", "slow: takes 20 s or more; skipped by run_tests.bat fast")
    config.addinivalue_line("markers", "strict_spaces: the v7.2 A1 check (a position needs its space) is on for this test")


def pytest_collection_modifyitems(config, items):
    for item in items:
        tail = item.nodeid.replace("\\", "/").split("/")[-1]
        if tail in SLOW:
            item.add_marker(pytest.mark.slow)


@pytest.fixture(autouse=True)
def _spaces_default_for_old_tests(request):
    """v7.2 A1 refuses a position without a `space` (an agent call). Most tests were written before that and rely on the old default, so the check is off for them;
    tests/tools/test_arg_rules.py and the guide tests ask for it with the `strict_spaces` marker."""
    from ridgelifter import arg_rules

    was = arg_rules.STRICT
    arg_rules.STRICT = request.node.get_closest_marker("strict_spaces") is not None
    yield
    arg_rules.STRICT = was
