"""Run every module's built-in synthetic check suite under pytest."""
from __future__ import annotations

import importlib

import pytest

from mirage.cli import SELF_TEST_MODULES


@pytest.mark.parametrize("name", SELF_TEST_MODULES)
def test_module_synthetic_checks(name: str) -> None:
    mod = importlib.import_module(name)
    check = getattr(mod, "_synthetic_checks", None)
    assert callable(check), f"{name} has no _synthetic_checks"
    assert check(), f"{name} synthetic checks failed"
