"""MIRAGE console package: keyboard bindings, status display and text REPL.

Names are loaded lazily (PEP 562), so importing the package does not pull in
the editor, drawing or library modules until a name is used.
"""
from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any, List

_EXPORTS = {
    "KeyAction": ".key_input",
    "DEFAULT_BINDINGS": ".key_input",
    "PALETTE": ".key_input",
    "KeyInput": ".key_input",
    "normalize_key": ".key_input",
    "resolve_key": ".key_input",
    "actions_from_events": ".key_input",
    "read_key": ".key_input",
    "StatusBar": ".status",
    "status_from_state": ".status",
    "REPL": ".repl",
    "PROMPT": ".repl",
    "HELP": ".repl",
    "parse_color": ".repl",
}

__all__ = sorted(_EXPORTS)

if TYPE_CHECKING:
    from .key_input import (DEFAULT_BINDINGS, PALETTE, KeyAction, KeyInput,
                            actions_from_events, normalize_key, read_key, resolve_key)
    from .repl import HELP, PROMPT, REPL, parse_color
    from .status import StatusBar, status_from_state


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> List[str]:
    return sorted(set(globals()) | set(__all__))
