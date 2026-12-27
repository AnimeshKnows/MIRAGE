"""Tests for the CC0 model index, fuzzy search and loader."""
from __future__ import annotations

from pathlib import Path

import pytest

from mirage.library.index import ModelEntry, ModelIndex
from mirage.library.loader import load_entry, load_model, normalize_mesh
from mirage.library.search import filter_by_tag, search, suggest_tags

ROOT = Path(__file__).resolve().parents[1]
INDEX_PATH = ROOT / "data" / "library" / "index.json"


@pytest.fixture
def index() -> ModelIndex:
    return ModelIndex.load(INDEX_PATH)


def test_bundled_index_is_valid(index: ModelIndex) -> None:
    assert len(index) >= 10
    assert all(e.license == "CC0" for e in index)
    assert len({e.id for e in index}) == len(index)


def test_fuzzy_search_and_tags(index: ModelIndex) -> None:
    hits = search(index, "cube", limit=5)
    assert hits and all(0.0 <= r.score <= 1.0 for r in hits)
    assert len(search(index, "", limit=3)) == 3
    tagged = search(index, "", tags=["basic"], limit=20)
    assert tagged and all("basic" in r.entry.tags for r in tagged)
    assert all("basic" in e.tags for e in filter_by_tag(index.entries(), ["basic"]))


def test_suggest_tags(index: ModelIndex) -> None:
    tags = suggest_tags(index, "ba", limit=5)
    assert isinstance(tags, list) and len(tags) <= 5


def test_index_add_remove_round_trip(tmp_path: Path) -> None:
    idx = ModelIndex()
    entry = ModelEntry(id="custom_1", name="Test Cube", tags=["test"], generator="box")
    idx.add(entry)
    assert idx.get("custom_1") == entry
    with pytest.raises(ValueError):
        idx.add(entry)
    p = tmp_path / "index.json"
    idx.save(p)
    assert ModelIndex.load(p).get("custom_1") == entry
    assert idx.remove("custom_1") == entry
    assert idx.get("custom_1") is None


def test_load_procedural_and_glb_round_trip(index: ModelIndex, tmp_path: Path) -> None:
    mesh = load_entry(index.entries()[0], target_size=2.0, root=ROOT)
    assert len(mesh.vertices) > 0 and len(mesh.faces) > 0
    assert max(mesh.extents) == pytest.approx(2.0, abs=1e-4)
    centered = normalize_mesh(mesh, target_size=1.0)
    assert max(centered.extents) == pytest.approx(1.0, abs=1e-4)
    out = tmp_path / "model.glb"
    import trimesh
    trimesh.Scene([mesh]).export(out)
    loaded = load_model(out, target_size=1.5)
    assert len(loaded.faces) > 0 and max(loaded.extents) == pytest.approx(1.5, abs=1e-3)
