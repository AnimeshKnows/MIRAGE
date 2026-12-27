"""MIRAGE evaluation package: false triggers, latency, and aggregated reports.

Names are loaded lazily (PEP 562), so `import mirage.eval` does not pull in
numpy or rich until one of these names is first used.
"""
from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any, List

_EXPORTS = {
    "FalseTriggerCounter": ".false_triggers",
    "count_from_events": ".false_triggers",
    "StageTiming": ".latency",
    "LatencyTracker": ".latency",
    "EvaluationReport": ".report",
    "check_data_warnings": ".report",
}

__all__ = sorted(_EXPORTS)

if TYPE_CHECKING:  # for editors and type checkers only, never executed at runtime
    from .false_triggers import FalseTriggerCounter, count_from_events
    from .latency import LatencyTracker, StageTiming
    from .report import EvaluationReport, check_data_warnings


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value  # cache so __getattr__ runs once per name
    return value


def __dir__() -> List[str]:
    return sorted(set(globals()) | set(__all__))
