"""Selection state for the headless 3D editor.

A Selection is an unordered set of object ids; selection_bounds() reports the
axis-aligned world-space bounds of the selected objects in a Scene.

Self-test: python -m mirage.editor.selection
"""
from __future__ import annotations

import sys
from typing import Iterable, List, Optional, Set, Union

import numpy as np

from .scene import Scene

IdLike = Union[str, Iterable[str]]


def _as_ids(ids: IdLike) -> Iterable[str]:
    if isinstance(ids, str):
        return (ids,)
    out: List[str] = []
    for item in ids:
        if not isinstance(item, str):
            raise TypeError(f"object ids must be str, got {type(item).__name__}")
        out.append(item)
    return out


class Selection:
    """Mutable set of selected object ids."""

    def __init__(self, ids: IdLike = ()) -> None:
        self._ids: Set[str] = set(_as_ids(ids))

    # ------------------------------------------------------------------ accessors

    @property
    def ids(self) -> Set[str]:
        """Return a copy of the selected id set."""
        return set(self._ids)

    def is_empty(self) -> bool:
        """True if nothing is selected."""
        return not self._ids

    def __contains__(self, id: object) -> bool:
        return id in self._ids

    def __len__(self) -> int:
        return len(self._ids)

    def __iter__(self):
        return iter(self._ids)

    def __bool__(self) -> bool:
        return bool(self._ids)

    # ------------------------------------------------------------------ mutations

    def select(self, ids: IdLike, additive: bool = False) -> Selection:
        """Select ids; replace the current selection unless additive=True."""
        new = set(_as_ids(ids))
        if not additive:
            self._ids = new
        else:
            self._ids.update(new)
        return self

    def deselect(self, ids: IdLike) -> Selection:
        """Remove ids from the selection (no error for unknown ids)."""
        self._ids.difference_update(_as_ids(ids))
        return self

    def toggle(self, ids: IdLike) -> Selection:
        """Flip membership of each id."""
        for item in _as_ids(ids):
            if item in self._ids:
                self._ids.remove(item)
            else:
                self._ids.add(item)
        return self

    def clear(self) -> Selection:
        """Empty the selection."""
        self._ids.clear()
        return self

    def prune(self, scene: Scene | Iterable[str]) -> Selection:
        """Drop ids that no longer exist in scene (or in an explicit id collection)."""
        if hasattr(scene, "get"):
            self._ids = {i for i in self._ids if scene.get(i) is not None}
        else:
            valid = set(_as_ids(scene))  # type: ignore[arg-type]
            self._ids.intersection_update(valid)
        return self


def _resolve_ids(selection: Union[Selection, IdLike, None]) -> Set[str]:
    if selection is None:
        return set()
    if isinstance(selection, Selection):
        return selection.ids
    return set(_as_ids(selection))


def selected_objects(scene: Scene, selection: Union[Selection, IdLike, None]) -> List:
    """Return selected objects in scene order (ignoring ids not present in scene)."""
    wanted = _resolve_ids(selection)
    if not wanted:
        return []
    return [obj for obj in scene.objects() if obj.id in wanted]


def selection_bounds(
    scene: Scene,
    selection: Union[Selection, IdLike, None],
) -> Optional[np.ndarray]:
    """Return combined (2, 3) world bounds of selected objects, or None if empty."""
    objs = selected_objects(scene, selection)
    if not objs:
        return None
    bounds = np.stack([obj.world_bounds() for obj in objs], axis=0)
    lo = bounds[:, 0, :].min(axis=0)
    hi = bounds[:, 1, :].max(axis=0)
    return np.stack([lo, hi], axis=0)


# ---- self-test ----------------------------------------------------------------
def _synthetic_checks() -> bool:
    results: List[bool] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")

    from .scene import make_primitive

    scene = Scene()
    a = make_primitive("box", size=1.0, object_id="a")
    b = make_primitive("box", size=1.0, object_id="b")
    c = make_primitive("box", size=1.0, object_id="c")
    a.position = np.array([-2.0, 0.0, 0.0])
    b.position = np.array([1.0, 3.0, 0.0])
    c.position = np.array([10.0, 10.0, 10.0])
    scene.add(a)
    scene.add(b)
    scene.add(c)

    sel = Selection()
    check("starts empty", sel.is_empty() and len(sel) == 0 and sel.ids == set())
    sel.select("a")
    check("select single str", sel.ids == {"a"} and "a" in sel and not sel.is_empty())
    sel.select(["b", "c"], additive=True)
    check("additive select", sel.ids == {"a", "b", "c"})
    sel.deselect("c")
    check("deselect", sel.ids == {"a", "b"})
    sel.toggle(["b", "c"])
    check("toggle", sel.ids == {"a", "c"})
    sel.select("b")
    check("non-additive replaces", sel.ids == {"b"})
    ids_copy = sel.ids
    ids_copy.add("hack")
    check("ids property returns a copy", "hack" not in sel)

    check("selected_objects in scene order",
          [o.id for o in selected_objects(scene, sel)] == ["b"])
    bounds = selection_bounds(scene, sel)
    check("single-object bounds", bounds is not None and np.allclose(bounds, b.world_bounds()))
    sel.select(["a", "b"])
    bounds = selection_bounds(scene, sel)
    expected = np.array([[-2.5, -0.5, -0.5], [1.5, 3.5, 0.5]])
    check("combined bounds", bounds is not None and np.allclose(bounds, expected))
    sel.select(["a", "missing", "b"])
    check("unknown ids ignored", [o.id for o in selected_objects(scene, sel)] == ["a", "b"])
    check("raw set accepted as selection",
          [o.id for o in selected_objects(scene, {"c"})] == ["c"])

    sel.select(["a", "ghost"])
    sel.prune(scene)
    check("prune drops missing ids", sel.ids == {"a"})
    scene.remove("a")
    sel.prune(scene)
    check("prune after removal", sel.is_empty())
    check("empty selection bounds is None", selection_bounds(scene, sel) is None)
    sel.select("b").clear()
    check("clear", sel.is_empty())
    return all(results)


if __name__ == "__main__":
    print("Synthetic checks:")
    sys.exit(0 if _synthetic_checks() else 1)
