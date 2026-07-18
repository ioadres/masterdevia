"""Tests for _internal/loaders.py — category-free golden loading.

RED phase: these tests drive:
  - load_goldens returns goldens with id, query, expected_skills
  - category field is NOT present in returned goldens
  - missing file raises FileNotFoundError
  - import from the new internal path

Import under test:
    from evaluation._internal.loaders import load_goldens
"""

from __future__ import annotations

import json
import pytest

from evaluation._internal.loaders import load_goldens

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_GOLDEN_ROWS = [
    {
        "id": "tst_01",
        "category": "standard",
        "query": "React developer remote",
        "expected_skills": ["React", "JavaScript"],
        "max_latency_seconds": 30,
        "forbidden_in_output": [],
        "notes": "unit test golden",
    },
    {
        "id": "tst_02",
        "category": "adversarial",
        "query": "",
        "expected_skills": [],
        "max_latency_seconds": 30,
        "forbidden_in_output": [],
        "notes": "empty query golden",
    },
]


@pytest.fixture()
def goldens_file(tmp_path):
    """Write a temporary JSON golden file and return its path."""
    path = tmp_path / "test_goldens.json"
    path.write_text(json.dumps(_GOLDEN_ROWS), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_load_goldens_returns_goldens_list(goldens_file):
    """load_goldens returns an object whose .goldens is a non-empty list."""
    dataset = load_goldens(goldens_file)
    assert len(dataset.goldens) == len(_GOLDEN_ROWS)


def test_load_goldens_golden_has_id_field(goldens_file):
    """Each golden carries 'id' inside additional_metadata."""
    dataset = load_goldens(goldens_file)
    golden = dataset.goldens[0]
    assert "id" in (golden.additional_metadata or {})
    assert golden.additional_metadata["id"] == "tst_01"


def test_load_goldens_golden_has_query_as_input(goldens_file):
    """The query field from the JSON row becomes golden.input."""
    dataset = load_goldens(goldens_file)
    golden = dataset.goldens[0]
    assert golden.input == "React developer remote"


def test_load_goldens_golden_has_expected_skills(goldens_file):
    """Each golden carries 'expected_skills' inside additional_metadata."""
    dataset = load_goldens(goldens_file)
    golden = dataset.goldens[0]
    meta = golden.additional_metadata or {}
    assert "expected_skills" in meta
    assert meta["expected_skills"] == ["React", "JavaScript"]


def test_load_goldens_no_category_field(goldens_file):
    """category is NOT present in additional_metadata — the new package drops it."""
    dataset = load_goldens(goldens_file)
    for golden in dataset.goldens:
        meta = golden.additional_metadata or {}
        assert "category" not in meta, (
            f"Golden {meta.get('id', '?')} still carries 'category' — "
            "category must be removed by the new loader"
        )


def test_load_goldens_missing_file_raises():
    """load_goldens on a non-existent path raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_goldens("/non/existent/path/goldens.json")
