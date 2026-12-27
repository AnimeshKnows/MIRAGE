"""Runtime configuration for MIRAGE, with defaults that work out of the box.

Sections mirror the constructor defaults of `mirage.tracking.camera.Camera`,
`mirage.tracking.one_euro.HandSmoother`, `mirage.gesture.state_machine.GestureStateMachine`,
and `mirage.gesture.swipe.SwipeDetector`. Paths are relative to the project root
unless absolute. `from_yaml` merges known sections over the defaults and ignores
unknown keys (e.g. the ML training sections in `ml/configs/base.yaml`); bad values
in a known section raise a clear `ValueError`.

Self-test:  python -m mirage.config
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config.yaml"


def _require_number(name: str, value: Any, *, lo: float, inclusive: bool = False,
                    hi: Optional[float] = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    v = float(value)
    ok = (v >= lo) if inclusive else (v > lo)
    if hi is not None:
        ok = ok and v <= hi
    if not ok:
        bound = f">= {lo}" if inclusive else f"> {lo}"
        if hi is not None:
            bound += f" and <= {hi}"
        raise ValueError(f"{name} must be {bound}, got {value!r}")
    return v


def _require_int(name: str, value: Any, *, lo: int, inclusive: bool = True) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        else:
            raise ValueError(f"{name} must be an integer, got {value!r}")
    v = int(value)
    if (v < lo) if inclusive else (v <= lo):
        raise ValueError(f"{name} must be {'>=' if inclusive else '>'} {lo}, got {value!r}")
    return v


def _require_bool(name: str, value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in ("true", "false", "yes", "no", "1", "0", "on", "off"):
        return value.strip().lower() in ("true", "yes", "1", "on")
    raise ValueError(f"{name} must be a boolean, got {value!r}")


def _resolve_path(value: Any) -> Path:
    p = Path(value).expanduser()
    return p if p.is_absolute() else ROOT / p


def _path_str(p: Path) -> str:
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return str(p)


@dataclass
class CameraConfig:
    device: int = 0
    width: int = 640
    height: int = 480
    fps: int = 30
    mirror: bool = True

    def __post_init__(self) -> None:
        self.device = _require_int("camera.device", self.device, lo=0)
        self.width = _require_int("camera.width", self.width, lo=1)
        self.height = _require_int("camera.height", self.height, lo=1)
        self.fps = _require_int("camera.fps", self.fps, lo=1)
        self.mirror = _require_bool("camera.mirror", self.mirror)


@dataclass
class SmoothingConfig:
    min_cutoff: float = 1.0
    beta: float = 5.0
    world_beta: float = 50.0
    d_cutoff: float = 1.0
    max_gap_ms: int = 500

    def __post_init__(self) -> None:
        self.min_cutoff = _require_number("smoothing.min_cutoff", self.min_cutoff, lo=0.0)
        self.beta = _require_number("smoothing.beta", self.beta, lo=0.0, inclusive=True)
        self.world_beta = _require_number("smoothing.world_beta", self.world_beta, lo=0.0, inclusive=True)
        self.d_cutoff = _require_number("smoothing.d_cutoff", self.d_cutoff, lo=0.0)
        self.max_gap_ms = _require_int("smoothing.max_gap_ms", self.max_gap_ms, lo=1)


@dataclass
class GestureConfig:
    """Debounce / hysteresis parameters for `mirage.gesture.state_machine`."""

    enter_threshold: float = 0.7
    exit_threshold: float = 0.5
    enter_time_s: float = 0.12
    exit_time_s: float = 0.15
    max_gap_s: float = 0.5

    def __post_init__(self) -> None:
        self.enter_threshold = _require_number("gesture.enter_threshold", self.enter_threshold,
                                               lo=0.0, hi=1.0)
        self.exit_threshold = _require_number("gesture.exit_threshold", self.exit_threshold,
                                              lo=0.0, hi=1.0)
        if not 0.0 < self.exit_threshold <= self.enter_threshold <= 1.0:
            raise ValueError("need 0 < gesture.exit_threshold <= gesture.enter_threshold <= 1")
        self.enter_time_s = _require_number("gesture.enter_time_s", self.enter_time_s,
                                            lo=0.0, inclusive=True)
        self.exit_time_s = _require_number("gesture.exit_time_s", self.exit_time_s,
                                           lo=0.0, inclusive=True)
        self.max_gap_s = _require_number("gesture.max_gap_s", self.max_gap_s, lo=0.0)


@dataclass
class SwipeConfig:
    """Defaults passed to `mirage.gesture.swipe.SwipeDetector`."""

    window_s: float = 0.4
    min_distance: float = 0.25       # fraction of frame width
    min_speed: float = 0.8           # frame widths per second
    max_vertical_ratio: float = 0.6
    cooldown_s: float = 0.8
    min_samples: int = 3

    def __post_init__(self) -> None:
        self.window_s = _require_number("swipe.window_s", self.window_s, lo=0.0)
        self.min_distance = _require_number("swipe.min_distance", self.min_distance, lo=0.0)
        self.min_speed = _require_number("swipe.min_speed", self.min_speed, lo=0.0)
        self.max_vertical_ratio = _require_number("swipe.max_vertical_ratio", self.max_vertical_ratio, lo=0.0)
        self.cooldown_s = _require_number("swipe.cooldown_s", self.cooldown_s, lo=0.0, inclusive=True)
        self.min_samples = _require_int("swipe.min_samples", self.min_samples, lo=2)


@dataclass
class SnappingConfig:
    step: float = 0.25
    rotation_degrees: float = 15.0
    enabled: bool = True

    def __post_init__(self) -> None:
        self.step = _require_number("snapping.step", self.step, lo=0.0)
        self.rotation_degrees = _require_number("snapping.rotation_degrees", self.rotation_degrees, lo=0.0)
        self.enabled = _require_bool("snapping.enabled", self.enabled)


@dataclass
class PathsConfig:
    root: Path = field(default_factory=lambda: ROOT)
    users_dir: Path = field(default_factory=lambda: ROOT / "data" / "users")
    library_index: Path = field(default_factory=lambda: ROOT / "data" / "library" / "index.json")
    models_base: Path = field(default_factory=lambda: ROOT / "models" / "base")

    def __post_init__(self) -> None:
        self.root = _resolve_path(self.root)
        self.users_dir = _resolve_path(self.users_dir)
        self.library_index = _resolve_path(self.library_index)
        self.models_base = _resolve_path(self.models_base)


@dataclass
class EditorConfig:
    default_color: Tuple[float, float, float, float] = (0.0, 0.85, 1.0, 1.0)  # RGBA in 0..1
    default_size: float = 1.0
    default_extrude_depth: float = 0.25
    default_revolve_segments: int = 32

    def __post_init__(self) -> None:
        color = tuple(self.default_color)
        if len(color) != 4:
            raise ValueError("editor.default_color must have 4 values (RGBA)")
        for i, c in enumerate(color):
            _require_number(f"editor.default_color[{i}]", c, lo=0.0, inclusive=True, hi=1.0)
        self.default_color = tuple(float(c) for c in color)  # type: ignore[assignment]
        self.default_size = _require_number("editor.default_size", self.default_size, lo=0.0)
        self.default_extrude_depth = _require_number("editor.default_extrude_depth",
                                                     self.default_extrude_depth, lo=0.0)
        self.default_revolve_segments = _require_int("editor.default_revolve_segments",
                                                     self.default_revolve_segments, lo=3)


@dataclass
class RuntimeConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    smoothing: SmoothingConfig = field(default_factory=SmoothingConfig)
    gesture: GestureConfig = field(default_factory=GestureConfig)
    swipe: SwipeConfig = field(default_factory=SwipeConfig)
    snapping: SnappingConfig = field(default_factory=SnappingConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    editor: EditorConfig = field(default_factory=EditorConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "RuntimeConfig":
        """Load a YAML override file over the defaults. Unknown keys are ignored."""
        path = Path(path)
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, Mapping):
            raise ValueError(f"config {path} must be a YAML mapping")
        cfg = cls()
        path_aliases = {"data_users": "users_dir", "library": "library_index"}
        for sec in fields(cfg):
            overrides = raw.get(sec.name)
            if overrides is None:
                continue
            if not isinstance(overrides, Mapping):
                raise ValueError(f"config section {sec.name!r} must be a mapping")
            current = getattr(cfg, sec.name)
            known = {f.name for f in fields(current)}
            merged: Dict[str, Any] = {}
            for key, value in overrides.items():
                name = path_aliases.get(key, key) if sec.name == "paths" else key
                if name not in known:
                    continue
                merged[name] = _coerce(getattr(current, name), value, f"{sec.name}.{name}")
            setattr(cfg, sec.name, replace(current, **merged))
        return cfg

    def to_dict(self) -> Dict[str, Any]:
        """Plain YAML/JSON-friendly dictionary (paths relative to the project root)."""
        out: Dict[str, Any] = {}
        for sec in fields(self):
            section = getattr(self, sec.name)
            row: Dict[str, Any] = {}
            for f in fields(section):
                value = getattr(section, f.name)
                if isinstance(value, Path):
                    row[f.name] = str(value) if f.name == "root" else _path_str(value)
                elif isinstance(value, tuple):
                    row[f.name] = list(value)
                else:
                    row[f.name] = value
            out[sec.name] = row
        return out

    def save(self, path: str | Path) -> Path:
        """Write this config to YAML atomically (via a `.tmp` sibling) and return its path."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(yaml.safe_dump(self.to_dict(), sort_keys=True), encoding="utf-8")
        tmp.replace(path)
        return path


def _coerce(current: Any, value: Any, name: str) -> Any:
    if isinstance(current, Path):
        return _resolve_path(value)
    if isinstance(current, bool):
        return _require_bool(name, value)
    if isinstance(current, int):
        if isinstance(value, bool):
            raise ValueError(f"{name} must be an integer, got {value!r}")
        if isinstance(value, str):
            try:
                return int(value)
            except ValueError:
                raise ValueError(f"{name} must be an integer, got {value!r}") from None
        return value
    if isinstance(current, float):
        if isinstance(value, bool):
            raise ValueError(f"{name} must be a number, got {value!r}")
        return value
    if isinstance(current, tuple):
        if not isinstance(value, (list, tuple)):
            raise ValueError(f"{name} must be a sequence of {len(current)} numbers")
        return tuple(value)
    return value


# ---- self-test ----------------------------------------------------------------
def _synthetic_checks() -> bool:
    import tempfile

    results: list[bool] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")

    from mirage.gesture.state_machine import GestureStateMachine
    from mirage.gesture.swipe import SwipeDetector
    from mirage.gesture.events import Hand
    from mirage.tracking.one_euro import HandSmoother

    cfg = RuntimeConfig()
    sm = GestureStateMachine(Hand.RIGHT, **cfg.gesture.__dict__)
    sd = SwipeDetector(Hand.RIGHT, **cfg.swipe.__dict__)
    hs = HandSmoother(**cfg.smoothing.__dict__)
    check("defaults match gesture/tracking constructors",
          sm.enter_threshold == cfg.gesture.enter_threshold and sd.window_s == cfg.swipe.window_s
          and hs._img_kw["max_gap_ms"] == cfg.smoothing.max_gap_ms)
    check("default paths exist in this repo",
          cfg.paths.users_dir.is_dir() and cfg.paths.library_index.exists()
          and cfg.paths.models_base.is_dir() and cfg.paths.root == ROOT)
    check("editor and snapping defaults usable by REPL",
          cfg.snapping.enabled and cfg.snapping.step == 0.25 and len(cfg.editor.default_color) == 4
          and cfg.editor.default_size > 0 and cfg.editor.default_revolve_segments >= 3)

    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        override = d / "override.yaml"
        override.write_text(
            "camera:\n  device: 2\n  mirror: false\n"
            "snapping:\n  step: 0.5\n"
            "paths:\n  users_dir: data/users_alice\n"
            "seed: 0\nmlp:\n  hidden: [128, 64]\n",
            encoding="utf-8",
        )
        c2 = RuntimeConfig.from_yaml(override)
        check("from_yaml merges over defaults, ignores unknown keys",
              c2.camera.device == 2 and c2.camera.mirror is False and c2.camera.width == 640
              and c2.snapping.step == 0.5 and c2.snapping.enabled is True
              and c2.paths.users_dir == ROOT / "data" / "users_alice")
        check("ml/configs/base.yaml loads with defaults intact",
              RuntimeConfig.from_yaml(ROOT / "ml" / "configs" / "base.yaml").camera.fps == 30)

        out = d / "saved.yaml"
        c2.save(out)
        check("save / from_yaml round trip", RuntimeConfig.from_yaml(out).to_dict() == c2.to_dict()
              and not list(d.glob("*.tmp")))

        for label, text in {
            "bad threshold": "gesture:\n  enter_threshold: 0.2\n  exit_threshold: 0.5\n",
            "bad camera width": "camera:\n  width: -1\n",
            "bad section type": "camera: 7\n",
            "bad color": "editor:\n  default_color: [0, 2]\n",
        }.items():
            p = d / "bad.yaml"
            p.write_text(text, encoding="utf-8")
            try:
                RuntimeConfig.from_yaml(p)
                check(f"rejects {label}", False)
            except ValueError:
                check(f"rejects {label}", True)
    return all(results)


if __name__ == "__main__":
    print("Synthetic checks:")
    sys.exit(0 if _synthetic_checks() else 1)
