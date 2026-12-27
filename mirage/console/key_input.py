"""Keyboard bindings and non-blocking key reading for the console interface.

Pure mapping/queue logic needs no terminal; `read_key()` uses msvcrt on Windows
and returns None on other platforms or when no key is available.

Self-test:  python -m mirage.console.key_input
"""
from __future__ import annotations

import sys
from collections import deque
from enum import Enum
from typing import Deque, Dict, Optional

from mirage.gesture.events import EventType, Gesture, GestureEvent, Hand


class KeyAction(str, Enum):
    UNDO = "undo"
    REDO = "redo"
    DUPLICATE = "duplicate"
    DELETE = "delete"
    TOGGLE_SNAP = "toggle_snap"
    TOGGLE_HOLO = "toggle_holo"
    DRAW = "draw"
    EXTRUDE = "extrude"
    REVOLVE = "revolve"
    SELECT_ALL = "select_all"
    DESELECT = "deselect"
    STATUS = "status"
    HELP = "help"
    QUIT = "quit"
    COLOR_NEXT = "color_next"
    EXPORT = "export"


DEFAULT_BINDINGS: Dict[str, KeyAction] = {
    "ctrl+z": KeyAction.UNDO,
    "z": KeyAction.UNDO,
    "ctrl+y": KeyAction.REDO,
    "y": KeyAction.REDO,
    "d": KeyAction.DUPLICATE,
    "del": KeyAction.DELETE,
    "backspace": KeyAction.DELETE,
    "g": KeyAction.TOGGLE_SNAP,
    "h": KeyAction.TOGGLE_HOLO,
    "p": KeyAction.DRAW,
    "e": KeyAction.EXTRUDE,
    "r": KeyAction.REVOLVE,
    "a": KeyAction.SELECT_ALL,
    "esc": KeyAction.DESELECT,
    "s": KeyAction.STATUS,
    "?": KeyAction.HELP,
    "q": KeyAction.QUIT,
    "c": KeyAction.COLOR_NEXT,
    "x": KeyAction.EXPORT,
}

PALETTE = (
    (0.0, 0.9, 1.0, 1.0),   # cyan
    (0.2, 1.0, 0.5, 1.0),   # mint
    (1.0, 0.4, 0.8, 1.0),   # magenta
    (1.0, 0.8, 0.2, 1.0),   # amber
    (0.6, 0.5, 1.0, 1.0),   # violet
)


def normalize_key(key: str) -> str:
    """Normalize a key name: lowercase, trim, map Windows escape/control names."""
    k = str(key).strip().lower()
    if k in ("\x1b", "escape"):
        return "esc"
    if k in ("\x08",):
        return "backspace"
    if k in ("\x7f", "\x08", "delete"):
        return "del" if k != "\x08" else "backspace"
    if k.startswith("ctrl+"):
        return "ctrl+" + k[5:].strip()
    return k


def resolve_key(key: str, bindings: Optional[Dict[str, KeyAction]] = None) -> Optional[KeyAction]:
    table = DEFAULT_BINDINGS if bindings is None else bindings
    return table.get(normalize_key(key))


def actions_from_events(events) -> list[KeyAction]:
    """Map gesture events to console actions (used when no keyboard is present)."""
    mapping = {
        (Gesture.POINT, EventType.START): KeyAction.DRAW,
        (Gesture.PINCH, EventType.START): KeyAction.DUPLICATE,
        (Gesture.FIST, EventType.START): KeyAction.DELETE,
        (Gesture.PALM, EventType.START): KeyAction.DESELECT,
        (Gesture.SWIPE_LEFT, EventType.TRIGGER): KeyAction.UNDO,
    }
    out: list[KeyAction] = []
    for ev in events:
        if ev.hand is Hand.BOTH:
            continue
        action = mapping.get((ev.gesture, ev.type))
        if action is not None:
            out.append(action)
    return out


class KeyInput:
    """A small FIFO of actions fed by keys or gesture events."""

    def __init__(self, bindings: Optional[Dict[str, KeyAction]] = None) -> None:
        self.bindings = dict(DEFAULT_BINDINGS if bindings is None else bindings)
        self._queue: Deque[KeyAction] = deque()

    def push_key(self, key: str) -> Optional[KeyAction]:
        action = resolve_key(key, self.bindings)
        if action is not None:
            self._queue.append(action)
        return action

    def push_events(self, events) -> list[KeyAction]:
        acts = actions_from_events(events)
        self._queue.extend(acts)
        return acts

    def bind(self, key: str, action: KeyAction) -> None:
        self.bindings[normalize_key(key)] = action

    def next(self) -> Optional[KeyAction]:
        return self._queue.popleft() if self._queue else None

    def drain(self) -> list[KeyAction]:
        out = list(self._queue)
        self._queue.clear()
        return out

    @property
    def pending(self) -> int:
        return len(self._queue)


def read_key() -> Optional[str]:
    """Return one key press without blocking on Windows; None elsewhere or if idle."""
    if sys.platform != "win32":
        return None
    try:
        import msvcrt
    except ImportError:
        return None
    if not msvcrt.kbhit():
        return None
    ch = msvcrt.getwch()
    if ch in ("\x00", "\xe0"):
        code = msvcrt.getwch()
        return {
            "H": "up", "P": "down", "K": "left", "M": "right",
            "S": "del", "G": "home", "O": "end",
        }.get(code, code)
    if ch == "\x03":
        return "ctrl+c"
    return ch


# ---- self-test ----------------------------------------------------------------
def _synthetic_checks() -> bool:
    results: list[bool] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")

    check("normalize_key maps escape and ctrl", normalize_key("\x1b") == "esc"
          and normalize_key(" CTRL+Z ") == "ctrl+z")
    check("resolve_key known and unknown", resolve_key("z") is KeyAction.UNDO
          and resolve_key("ctrl+y") is KeyAction.REDO and resolve_key("F12") is None)

    ki = KeyInput()
    check("push_key queues only bound actions", ki.push_key("d") is KeyAction.DUPLICATE
          and ki.push_key("F12") is None and ki.pending == 1)
    check("drain empties queue", ki.drain() == [KeyAction.DUPLICATE] and ki.pending == 0)
    ki.bind("k", KeyAction.QUIT)
    check("custom binding works", ki.push_key("k") is KeyAction.QUIT and ki.next() is KeyAction.QUIT
          and ki.next() is None)

    ev = GestureEvent(type=EventType.TRIGGER, gesture=Gesture.SWIPE_LEFT, hand=Hand.RIGHT, timestamp=1.0)
    check("swipe maps to UNDO", actions_from_events([ev]) == [KeyAction.UNDO])
    ev2 = GestureEvent(type=EventType.START, gesture=Gesture.POINT, hand=Hand.LEFT, timestamp=2.0)
    check("point start maps to DRAW", actions_from_events([ev2]) == [KeyAction.DRAW])
    check("read_key is non-fatal", read_key() in (None,) or isinstance(read_key(), str))
    return all(results)


if __name__ == "__main__":
    print("Synthetic checks:")
    sys.exit(0 if _synthetic_checks() else 1)
