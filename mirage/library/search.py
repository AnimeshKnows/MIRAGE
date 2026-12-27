"""Fuzzy search over the MIRAGE model library index.

Search scores are normalized to 0..1 and combine name, tag, and description
matching via rapidfuzz. Tag filters use AND semantics.

Self-test:  python -m mirage.library.search
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import List, Optional, Sequence

from rapidfuzz import fuzz, process

from .index import ModelEntry, ModelIndex


@dataclass(slots=True)
class SearchResult:
    """A scored search hit."""

    entry: ModelEntry
    score: float


def _normalize_score(value: float) -> float:
    # rapidfuzz returns 0..100.
    score = float(value) / 100.0
    if score < 0.0:
        return 0.0
    if score > 1.0:
        return 1.0
    return score


def _entry_haystack(entry: ModelEntry) -> str:
    # Name is most important; tags and description provide secondary signal.
    tags = " ".join(entry.tags)
    return " ".join(part for part in (entry.name, tags, entry.description, entry.id) if part).strip()


def _score_entry(entry: ModelEntry, query: str) -> float:
    q = query.strip().lower()
    if not q:
        return 1.0
    name = entry.name.lower()
    tags = " ".join(entry.tags).lower()
    desc = entry.description.lower()
    ident = entry.id.lower()

    name_score = float(fuzz.WRatio(q, name))
    tag_score = float(fuzz.WRatio(q, tags)) if tags else 0.0
    desc_score = float(fuzz.WRatio(q, desc)) if desc else 0.0
    id_score = float(fuzz.WRatio(q, ident))

    # Token-set ratio helps multi-word queries like "office chair".
    token_score = float(fuzz.token_set_ratio(q, _entry_haystack(entry).lower()))
    blended = (0.50 * name_score) + (0.20 * tag_score) + (0.15 * desc_score) + (0.05 * id_score) + (0.10 * token_score)

    # Small exact/prefix bonuses for predictable behavior.
    if q == name or q == ident:
        blended = max(blended, 100.0)
    elif name.startswith(q) or ident.startswith(q) or q in tags.split():
        blended = max(blended, 95.0)
    elif q in name or q in desc:
        blended = max(blended, 85.0)

    return _normalize_score(blended)


def _coerce_entries(index: ModelIndex | Sequence[ModelEntry]) -> List[ModelEntry]:
    if isinstance(index, ModelIndex):
        return index.entries()
    if isinstance(index, (list, tuple)):
        entries = list(index)
    else:
        # Accept any sequence-like input.
        entries = list(index)
    for entry in entries:
        if not isinstance(entry, ModelEntry):
            raise TypeError("index must contain ModelEntry objects")
    return entries


def _normalize_tags(tags: Optional[Sequence[str]]) -> List[str]:
    if tags is None:
        return []
    cleaned: List[str] = []
    seen: set[str] = set()
    for tag in tags:
        if not isinstance(tag, str):
            raise TypeError("tags must be strings")
        t = tag.strip().lower()
        if not t or t in seen:
            continue
        seen.add(t)
        cleaned.append(t)
    return cleaned


def filter_by_tag(entries: Sequence[ModelEntry], tags: Optional[Sequence[str]] = None) -> List[ModelEntry]:
    """Filter entries by tags using AND semantics."""
    required = _normalize_tags(tags)
    if not required:
        return list(entries)
    out: List[ModelEntry] = []
    for entry in entries:
        entry_tags = set(entry.tags)
        if all(tag in entry_tags for tag in required):
            out.append(entry)
    return out


def search(
    index: ModelIndex | Sequence[ModelEntry],
    query: str,
    tags: Optional[Sequence[str]] = None,
    limit: int = 20,
    min_score: float = 0.0,
) -> List[SearchResult]:
    """Search entries by fuzzy text match with optional tag filtering.

    Empty query returns all tag-filtered entries in original order with score 1.0.
    """
    if not isinstance(query, str):
        raise TypeError("query must be a string")
    if not isinstance(limit, int) or limit < 0:
        raise ValueError("limit must be a non-negative int")
    min_score_f = float(min_score)
    if min_score_f < 0.0 or min_score_f > 1.0:
        raise ValueError("min_score must be between 0 and 1")

    entries = filter_by_tag(_coerce_entries(index), tags)
    if limit == 0:
        return []

    q = query.strip()
    if not q:
        results = [SearchResult(entry=e, score=1.0) for e in entries]
        return results[:limit]

    scored: List[SearchResult] = []
    # rapidfuzz.process ranks the combined haystacks; we blend that with per-field
    # WRatio scores so tags/description/id influence the result consistently.
    choices = {i: _entry_haystack(e) for i, e in enumerate(entries)}
    ranked = process.extract(q, choices, scorer=fuzz.WRatio, limit=None)
    haystack_scores = {i: float(score) for _choice, score, i in ranked}

    for entry, i in zip(entries, range(len(entries))):
        blended = (0.20 * haystack_scores.get(i, 0.0)) + (80.0 * _score_entry(entry, q))
        if q == entry.name.lower() or q == entry.id.lower():
            blended = max(blended, 100.0)
        score = _normalize_score(blended)
        if score >= min_score_f:
            scored.append(SearchResult(entry=entry, score=score))

    scored.sort(key=lambda r: (-r.score, r.entry.name.lower(), r.entry.id))
    return scored[:limit]


def suggest_tags(index: ModelIndex | Sequence[ModelEntry], prefix: str, limit: int = 10) -> List[str]:
    """Suggest known tags matching a prefix (case-insensitive)."""
    if not isinstance(prefix, str):
        raise TypeError("prefix must be a string")
    if not isinstance(limit, int) or limit < 0:
        raise ValueError("limit must be a non-negative int")
    entries = _coerce_entries(index)
    p = prefix.strip().lower()
    tags = sorted({tag for e in entries for tag in e.tags})
    if not p:
        return tags[:limit]
    matches = [t for t in tags if t.startswith(p)]
    # Add fuzzy tag matches after prefix matches for convenience.
    if len(matches) < limit:
        remaining = [t for t in tags if t not in matches]
        fuzzy = process.extract(p, remaining, scorer=fuzz.WRatio, limit=limit)
        for tag, score, _idx in fuzzy:
            if score >= 70 and tag not in matches:
                matches.append(tag)
            if len(matches) >= limit:
                break
    return matches[:limit]


# ---- self-test ----------------------------------------------------------------
def _synthetic_checks() -> bool:
    from .index import ModelEntry, ModelIndex

    results: List[bool] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")

    idx = ModelIndex([
        ModelEntry(id="cube", name="Cube", tags=["shape", "basic"], description="A boxy cube"),
        ModelEntry(id="sphere", name="Sphere", tags=["shape", "round"], description="Round ball"),
        ModelEntry(id="coffee-mug", name="Coffee Mug", tags=["kitchen", "container"], description="Mug with handle"),
        ModelEntry(id="office-chair", name="Office Chair", tags=["furniture", "seat"], description="Chair for desk"),
    ])

    r = search(idx, "cube")
    check("exact name ranks first", bool(r) and r[0].entry.id == "cube" and r[0].score >= 0.9, f"(top={r[0].entry.id if r else None} score={r[0].score if r else None:.2f})")

    r = search(idx, "cofee mug")  # typo
    check("typo finds coffee mug", bool(r) and r[0].entry.id == "coffee-mug", f"(top={r[0].entry.id if r else None})")

    r = search(idx, "", tags=["shape"])
    check("empty query returns filtered in order", [x.entry.id for x in r] == ["cube", "sphere"] and all(x.score == 1.0 for x in r))

    r = search(idx, "chair", tags=["shape"])
    check("tag AND filter excludes non-matching entries",
          all(x.entry.id != "office-chair" for x in r) and all(x.score < 0.5 for x in r))

    r = search(idx, "chair", tags=["shape"], min_score=0.5)
    check("tag AND filter + min_score yields no hits", r == [])

    r = search(idx, "round shape", tags=["shape"], limit=1)
    check("limit respected", len(r) == 1)

    r = search(idx, "cube", min_score=0.999)
    check("min_score filters", all(x.score >= 0.999 for x in r))

    check("filter_by_tag AND", [e.id for e in filter_by_tag(idx.entries(), ["shape", "round"])] == ["sphere"])
    check("suggest_tags prefix", suggest_tags(idx, "sh") == ["shape"])
    check("suggest_tags empty", suggest_tags(idx, "", limit=2) == ["basic", "container"])

    try:
        search(idx, "cube", limit=-1)
        check("rejects bad limit", False)
    except ValueError:
        check("rejects bad limit", True)

    try:
        search(idx, "cube", min_score=2.0)
        check("rejects bad min_score", False)
    except ValueError:
        check("rejects bad min_score", True)

    return all(results)


if __name__ == "__main__":
    print("Synthetic checks:")
    sys.exit(0 if _synthetic_checks() else 1)
