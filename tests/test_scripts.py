"""Checks that keep the scripts runnable on any computer."""

import re

import pytest

from solarwind_tools.config import REPO_ROOT

SCRIPTS = sorted((REPO_ROOT / "Scripts").rglob("*.py"))


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_script_compiles_and_has_no_fixed_paths(script):
    source = script.read_text(encoding="utf-8")
    compile(source, str(script), "exec")
    assert not re.search(r"[A-Za-z]:\\|/Users/|/home/", source)
