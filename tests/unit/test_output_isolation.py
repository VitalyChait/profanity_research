"""O9: the test session never writes into the repository's production data/ or results/."""

from __future__ import annotations

from pathlib import Path

import pytest

from minorsafe import utils

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def test_output_roots_are_redirected_away_from_production():
    assert not _inside(utils.DATA_DIR, REPO_ROOT / "data")
    assert not _inside(utils.RESULTS_DIR, REPO_ROOT / "results")
    # Configs are read from the repository as usual.
    assert _inside(utils.CONFIG_DIR, REPO_ROOT / "configs")
