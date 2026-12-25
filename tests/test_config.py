from pathlib import Path

import pytest

from solarwind_tools.config import REPO_ROOT, resolve_dir

ENV = "SOLARWIND_TEST_DIR"


@pytest.fixture
def local_file(tmp_path, monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    return tmp_path / "local_paths.toml"


def test_default_is_inside_the_repository(local_file):
    assert resolve_dir(ENV, "data_dir", "Data", local_file) == REPO_ROOT / "Data"


def test_local_file_overrides_default(local_file, tmp_path):
    folder = tmp_path / "Meu Drive" / "Dados"
    local_file.write_text(f'data_dir = "{folder.as_posix()}"', encoding="utf-8")
    assert resolve_dir(ENV, "data_dir", "Data", local_file) == folder.resolve()


def test_environment_variable_has_priority(local_file, tmp_path, monkeypatch):
    local_file.write_text('data_dir = "ignored"', encoding="utf-8")
    monkeypatch.setenv(ENV, str(tmp_path))
    assert resolve_dir(ENV, "data_dir", "Data", local_file) == tmp_path.resolve()


def test_home_is_expanded(local_file):
    local_file.write_text('data_dir = "~/solarwind"', encoding="utf-8")
    expected = (Path.home() / "solarwind").resolve()
    assert resolve_dir(ENV, "data_dir", "Data", local_file) == expected


def test_file_saved_with_bom_is_accepted(local_file):
    local_file.write_text('data_dir = "Other"', encoding="utf-8-sig")
    assert resolve_dir(ENV, "data_dir", "Data", local_file) == REPO_ROOT / "Other"
