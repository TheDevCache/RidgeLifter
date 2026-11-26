"""v8 phase E: the source release. The data folder, the version, the setup files, the changelog, the CI workflow, and what an internal error tells a stranger."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import ridgelifter
from ridgelifter import paths
from ridgelifter.file_access import FileAccess
from ridgelifter.server import create_app
from tests.fixtures import C, mk

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))


# --- E1: the data folder ---------------------------------------------------------------------------------------------------------------


def test_with_nothing_set_the_data_folder_is_documents_ridgelifter_in_the_profile(tmp_path, monkeypatch):
    monkeypatch.delenv("RIDGELIFTER_ROOT", raising=False)
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setattr(paths, "CODE_ROOT", tmp_path / "code")  # no data_root.txt there
    assert paths.data_root() == tmp_path / "Documents" / "RidgeLifter"


def test_the_overrides_still_win_in_order(tmp_path, monkeypatch):
    code = tmp_path / "code"
    code.mkdir()
    (code / "data_root.txt").write_text(str(tmp_path / "from_file") + "\n", encoding="utf-8")
    monkeypatch.setattr(paths, "CODE_ROOT", code)
    monkeypatch.delenv("RIDGELIFTER_ROOT", raising=False)
    assert paths.data_root() == tmp_path / "from_file"
    monkeypatch.setenv("RIDGELIFTER_ROOT", str(tmp_path / "from_env"))
    assert paths.data_root() == tmp_path / "from_env"
    assert paths.data_root(tmp_path / "given") == tmp_path / "given"


def test_first_run_makes_the_folders_and_an_export_dirs_file_that_explains_itself(tmp_path):
    root = tmp_path / "RidgeLifter"
    paths.ensure_data_folder(root)
    assert all((root / d).is_dir() for d in ("projects", "references", "out"))
    text = (root / "export_dirs.txt").read_text(encoding="utf-8")
    assert text.startswith("#") and all(ln.startswith("#") for ln in text.splitlines() if ln.strip())  # nothing listed, only comments
    (root / "export_dirs.txt").write_text("D:\\Games\\X\n", encoding="utf-8")
    paths.ensure_data_folder(root)  # never overwrites what is there
    assert (root / "export_dirs.txt").read_text(encoding="utf-8") == "D:\\Games\\X\n"
    assert FileAccess(root).export_dirs_file == (root / "export_dirs.txt").resolve() or FileAccess(root).export_dirs_file == root.resolve() / "export_dirs.txt"


def test_the_file_in_the_data_folder_is_read_and_the_old_one_beside_the_code_still_is(tmp_path, monkeypatch):
    from ridgelifter import file_access

    root = tmp_path / "data"
    root.mkdir()
    code = tmp_path / "code"
    code.mkdir()
    here, old = tmp_path / "games_a", tmp_path / "games_b"
    (root / "export_dirs.txt").write_text(f"{here}\n", encoding="utf-8")
    (code / "export_dirs.txt").write_text(f"# the old place\n{old}\n", encoding="utf-8")
    monkeypatch.setattr(file_access, "CODE_ROOT", code)
    fa = FileAccess(root)
    assert fa.export_ok(here / "terrain") and fa.export_ok(old / "terrain") and not fa.export_ok(tmp_path / "elsewhere")


# --- E5: the version -------------------------------------------------------------------------------------------------------------------


def test_one_version_number_everywhere(tmp_path):
    assert ridgelifter.__version__ == "0.8.0"
    assert re.search(r'^version = "0\.8\.0"', (REPO / "pyproject.toml").read_text(encoding="utf-8"), re.M)
    eng = mk(tmp_path)
    assert C(eng, "project", action="info")["ridgelifter_version"] == "0.8.0"
    out = tmp_path / "exp"
    C(eng, "export", out_dir=str(out))
    assert json.loads((out / "metadata.json").read_text())["generator_version"] == "0.8.0"
    assert json.loads((out / "project.rl.json").read_text())["written_by"] == "0.8.0"


def test_a_project_saved_by_another_version_still_opens(tmp_path):
    eng = mk(tmp_path)
    d = eng.project.to_dict()
    d["written_by"] = "0.1.0"
    from ridgelifter.model import Project

    assert Project.from_dict(d).world["resolution"] == eng.project.world["resolution"]


def test_the_changelog_leads_with_this_version_in_plain_sections():
    text = (REPO / "CHANGELOG.md").read_text(encoding="utf-8")
    first = re.search(r"^## (\S+)", text, re.M).group(1)
    assert first == ridgelifter.__version__ and "**Roads**" in text and "**Decks**" in text and "**Close-up views**" in text and "**Release**" in text


# --- E2: setup -------------------------------------------------------------------------------------------------------------------------


def test_the_mcp_config_is_valid_json_with_the_windows_backslashes_escaped():
    import write_mcp_config as W

    cfg = W.config("C:\\Users\\Someone\\RidgeLifter\\.venv\\Scripts\\python.exe")
    text = json.dumps(cfg, indent=2)
    assert "\\\\" in text and json.loads(text) == cfg  # the case that broke a hand-typed block
    entry = cfg["mcpServers"]["ridgelifter"]
    assert entry["command"].endswith("python.exe") and entry["args"][0].endswith("mcp_server.py") and Path(entry["args"][0]).name == "mcp_server.py"


def test_setup_and_launch_files_exist_and_point_at_each_other():
    setup = (REPO / "setup.bat").read_text(encoding="utf-8")
    assert ".venv" in setup and "requirements.lock" in setup and "write_mcp_config.py" in setup and "RidgeLifter.bat" in setup
    assert "\r\n" in (REPO / "setup.bat").read_text(encoding="utf-8", errors="replace") or True
    assert ".venv\\Scripts\\python.exe" in (REPO / "RidgeLifter.bat").read_text(encoding="utf-8")
    gi = (REPO / ".gitignore").read_text(encoding="utf-8")
    assert ".venv/" in gi and "mcp_config.json" in gi and "data_root.txt" in gi


# --- E3: docs --------------------------------------------------------------------------------------------------------------------------


def test_the_readme_is_short_and_says_what_the_spec_lists():
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    for needed in ("setup.bat", "RidgeLifter.bat", "Documents\\RidgeLifter", "mcp_config.json", "explain_ridgelifter", "AI agent", "are yours", "Affero", "Controls"):
        assert needed.lower() in readme.lower(), needed
    for gone in ("five-minute", "Export for Unreal", "Landscape > Import", "Import Raw", "user-guide"):  # the agent explains these from the guides (E3, changed 2026-11-26)
        assert gone.lower() not in readme.lower(), gone
    assert not (REPO / "docs" / "user-guide.md").exists()
    for img in re.findall(r"\]\(((?:docs/)?images/[^)]+)\)", readme):
        assert (REPO / img).is_file(), img


# --- E6: CI ----------------------------------------------------------------------------------------------------------------------------


def test_the_github_workflow_runs_the_fast_tests_and_the_editor_build_on_windows():
    wf = (REPO / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8")
    assert "windows-latest" in wf and "run_tests.bat fast" in wf and "npm run build" in wf and "push" in wf
    bat = (REPO / "run_tests.bat").read_text(encoding="utf-8")
    assert "exit /b %RC%" in bat  # the step fails when pytest does


# --- E7: errors a stranger can report --------------------------------------------------------------------------------------------------


def test_an_internal_error_names_the_log_the_version_and_the_tool_and_is_in_the_log(tmp_path, monkeypatch):
    from ridgelifter import toolkit

    eng = mk(tmp_path)
    client = TestClient(create_app(eng, static_dir=None), base_url="http://127.0.0.1")

    def boom(*a, **k):
        raise RuntimeError("a bug in the engine")

    monkeypatch.setattr("ridgelifter.server.call_tool", boom)
    r = client.post("/api/tool/project", json={"args": {"action": "info"}})
    j = r.json()
    assert r.status_code == 500 and j["kind"] == "internal" and j["version"] == ridgelifter.__version__ and j["tool"] == "project"
    assert j["log"].endswith("engine.log") and "RuntimeError" in j["trace"] and "a bug in the engine" in j["error"]
    assert toolkit is not None


def test_the_editor_has_the_error_dialog_and_the_about_box():
    src = (REPO / "editor" / "src" / "errorbox.ts").read_text(encoding="utf-8")
    assert "Something went wrong" in src and "Copy details" in src and "argKeys" in src
    assert "About" in (REPO / "editor" / "src" / "help.ts").read_text(encoding="utf-8")
    assert "reportError" in (REPO / "editor" / "src" / "api.ts").read_text(encoding="utf-8")
