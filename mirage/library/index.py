"""Static CC0 model library index for MIRAGE.

Provides a small JSON-backed catalog of 3D model entries. Entries may point to a
local model file (``path``) or describe a procedural primitive (``generator``)
that can be built at load time. This keeps the starter library honest: no fake
external URLs or fabricated third-party assets.

External CC0 model files can be added by placing the file on disk and setting
the entry's ``path`` (relative to the library root or absolute). Use ``source``
and ``license`` to record provenance.

Self-test:  python -m mirage.library.index
"""
from __future__ import annotations

import json
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence

SCHEMA_VERSION = 1


def _clean_text(value: Any, field_name: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string")
    text = value.strip()
    if not text and not allow_empty:
        raise ValueError(f"{field_name} must not be empty")
    return text


def _clean_tags(tags: Any) -> List[str]:
    if tags is None:
        return []
    if not isinstance(tags, (list, tuple)):
        raise ValueError("tags must be a list of strings")
    cleaned: List[str] = []
    seen: set[str] = set()
    for item in tags:
        if not isinstance(item, str):
            raise ValueError("tags must contain only strings")
        tag = item.strip().lower()
        if not tag or tag in seen:
            continue
        seen.add(tag)
        cleaned.append(tag)
    return cleaned


@dataclass(slots=True)
class ModelEntry:
    """One catalog entry describing a loadable or procedural 3D model."""

    id: str
    name: str
    tags: List[str] = field(default_factory=list)
    license: str = "CC0"
    source: str = ""
    path: Optional[str] = None
    generator: Optional[str] = None
    description: str = ""

    def __post_init__(self) -> None:
        self.id = _clean_text(self.id, "id")
        self.name = _clean_text(self.name, "name")
        self.tags = _clean_tags(self.tags)
        self.license = _clean_text(self.license, "license")
        self.source = _clean_text(self.source, "source", allow_empty=True)
        self.description = _clean_text(self.description, "description", allow_empty=True)
        if self.path is not None:
            self.path = _clean_text(self.path, "path")
        if self.generator is not None:
            self.generator = _clean_text(self.generator, "generator").lower()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelEntry":
        if not isinstance(data, dict):
            raise ValueError("entry must be an object")
        known = {"id", "name", "tags", "license", "source", "path", "generator", "description"}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"entry has unknown fields: {sorted(unknown)}")
        return cls(
            id=data.get("id", ""),
            name=data.get("name", ""),
            tags=data.get("tags", []),
            license=data.get("license", "CC0"),
            source=data.get("source", ""),
            path=data.get("path"),
            generator=data.get("generator"),
            description=data.get("description", ""),
        )


class ModelIndex:
    """In-memory model catalog with JSON persistence."""

    def __init__(self, entries: Optional[Sequence[ModelEntry]] = None) -> None:
        self._entries: List[ModelEntry] = []
        self._by_id: Dict[str, ModelEntry] = {}
        for entry in entries or []:
            self.add(entry)

    @classmethod
    def load(cls, path: str | Path) -> "ModelIndex":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("index JSON must be an object")
        version = data.get("version", SCHEMA_VERSION)
        if version != SCHEMA_VERSION:
            raise ValueError(f"unsupported index version: {version!r}")
        raw_entries = data.get("entries", [])
        if not isinstance(raw_entries, list):
            raise ValueError("entries must be a list")
        index = cls()
        for item in raw_entries:
            index.add(ModelEntry.from_dict(item))
        return index

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": SCHEMA_VERSION,
            "entries": [entry.to_dict() for entry in self._entries],
        }
        tmp = target.with_suffix(target.suffix + ".tmp")
        text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(target)

    def add(self, entry: ModelEntry) -> None:
        if not isinstance(entry, ModelEntry):
            raise TypeError("entry must be a ModelEntry")
        if entry.id in self._by_id:
            raise ValueError(f"duplicate entry id: {entry.id!r}")
        self._entries.append(entry)
        self._by_id[entry.id] = entry

    def remove(self, entry_id: str) -> ModelEntry:
        entry_id = _clean_text(entry_id, "id")
        entry = self._by_id.pop(entry_id, None)
        if entry is None:
            raise KeyError(entry_id)
        self._entries = [e for e in self._entries if e.id != entry_id]
        return entry

    def get(self, entry_id: str) -> Optional[ModelEntry]:
        if not isinstance(entry_id, str):
            return None
        return self._by_id.get(entry_id.strip())

    def entries(self) -> List[ModelEntry]:
        return list(self._entries)

    def all_tags(self) -> List[str]:
        tags = {tag for entry in self._entries for tag in entry.tags}
        return sorted(tags)

    def sizes(self) -> Dict[str, int]:
        return {"entries": len(self._entries), "tags": len(self.all_tags())}

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self) -> Iterator[ModelEntry]:
        return iter(self._entries)


# ---- self-test ----------------------------------------------------------------
def _synthetic_checks() -> bool:
    results: List[bool] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")

    e = ModelEntry(
        id="cube",
        name="Cube",
        tags=["Shape", "basic", "shape"],
        license="CC0",
        source="procedural (MIRAGE)",
        generator="box",
        description="A unit cube.",
    )
    check("entry normalizes tags", e.tags == ["shape", "basic"])
    check("round trip dict", ModelEntry.from_dict(e.to_dict()) == e)

    try:
        ModelEntry(id="", name="x")
        check("rejects empty id", False)
    except ValueError:
        check("rejects empty id", True)

    try:
        ModelEntry.from_dict({"id": "x", "name": "X", "oops": 1})
        check("rejects unknown field", False)
    except ValueError:
        check("rejects unknown field", True)

    idx = ModelIndex([e])
    idx.add(ModelEntry(id="sphere", name="Sphere", tags=["shape"], generator="sphere"))
    check("len/iter", len(idx) == 2 and [x.id for x in idx] == ["cube", "sphere"])
    check("get", idx.get("cube") is e and idx.get("missing") is None)
    check("all_tags sorted unique", idx.all_tags() == ["basic", "shape"])
    check("sizes", idx.sizes() == {"entries": 2, "tags": 2})

    try:
        idx.add(ModelEntry(id="cube", name="Dup", generator="box"))
        check("rejects duplicate id", False)
    except ValueError:
        check("rejects duplicate id", True)

    removed = idx.remove("cube")
    check("remove returns entry", removed.id == "cube" and len(idx) == 1)
    try:
        idx.remove("cube")
        check("remove missing raises", False)
    except KeyError:
        check("remove missing raises", True)

    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "nested" / "index.json"
        idx2 = ModelIndex([e, ModelEntry(id="cone", name="Cone", tags=["shape"], generator="cone")])
        idx2.save(path)
        loaded = ModelIndex.load(path)
        check("save/load round trip", [x.to_dict() for x in loaded] == [x.to_dict() for x in idx2])
        check("atomic tmp cleaned", not path.with_suffix(".json.tmp").exists())

        bad = Path(d) / "bad.json"
        bad.write_text('{"version": 99, "entries": []}', encoding="utf-8")
        try:
            ModelIndex.load(bad)
            check("rejects bad version", False)
        except ValueError:
            check("rejects bad version", True)

    return all(results)


if __name__ == "__main__":
    print("Synthetic checks:")
    sys.exit(0 if _synthetic_checks() else 1)
