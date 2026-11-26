"""Where the data folder comes from: --root, then RIDGELIFTER_ROOT, then data_root.txt, then the code folder."""

from __future__ import annotations

from pathlib import Path

from ridgelifter import paths


def test_a_drive_path_is_used_on_windows_and_ignored_with_a_warning_elsewhere(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(paths, "CODE_ROOT", tmp_path)
    monkeypatch.delenv("RIDGELIFTER_ROOT", raising=False)
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "profile"))
    (tmp_path / "data_root.txt").write_text("E:\\Projects\\Data\n", encoding="utf-8")
    monkeypatch.setattr(paths, "_IS_WINDOWS", False)
    with caplog.at_level("WARNING", logger="ridgelifter"):
        got = paths.data_root()
    assert got == tmp_path / "profile" / "Documents" / "RidgeLifter" and "Windows path" in caplog.text  # no stray folder named after the path
    monkeypatch.setattr(paths, "_IS_WINDOWS", True)
    assert paths.data_root() == Path("E:\\Projects\\Data")


def test_the_data_folder_comes_from_the_argument_then_the_environment_then_the_file_then_documents(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "CODE_ROOT", tmp_path)
    monkeypatch.delenv("RIDGELIFTER_ROOT", raising=False)
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "profile"))
    monkeypatch.setattr(paths, "_IS_WINDOWS", True)  # the file below holds a Windows path
    assert paths.data_root() == tmp_path / "profile" / "Documents" / "RidgeLifter"  # v8 E1: not the code folder any more
    (tmp_path / "data_root.txt").write_text('\n  "D:\\somewhere else"  \n', encoding="utf-8")
    assert paths.data_root() == Path("D:\\somewhere else")
    monkeypatch.setenv("RIDGELIFTER_ROOT", str(tmp_path / "env"))
    assert paths.data_root() == tmp_path / "env"
    assert paths.data_root(tmp_path / "arg") == tmp_path / "arg"


def test_an_empty_data_root_file_is_ignored(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "CODE_ROOT", tmp_path)
    monkeypatch.delenv("RIDGELIFTER_ROOT", raising=False)
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "profile"))
    (tmp_path / "data_root.txt").write_text("\n\n", encoding="utf-8")
    assert paths.data_root() == tmp_path / "profile" / "Documents" / "RidgeLifter"
