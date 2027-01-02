"""Command-line entry point for MIRAGE: `python -m mirage <command>`.

Commands:
  repl             interactive console editor
  demo             run a scripted headless end-to-end demo (no camera)
  live             camera + hand tracking + gestures + holographic preview window
  camera           camera interface: live feed, hand/gesture readout, training capture
  record           record labeled gesture samples (delegates to gesture.recorder)
  config           print the effective runtime configuration
  selftest         run all built-in synthetic self-tests and report pass/fail

Self-test:  python -m mirage.cli --self-test
"""
from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path
from typing import Optional, Sequence

from mirage.config import RuntimeConfig

SELF_TEST_MODULES = (
    "mirage.tracking.normalize",
    "mirage.tracking.one_euro",
    "mirage.tracking.crop",
    "mirage.gesture.model",
    "mirage.gesture.personalize",
    "mirage.gesture.recorder",
    "mirage.editor.scene",
    "mirage.editor.selection",
    "mirage.editor.snapping",
    "mirage.editor.transform",
    "mirage.editor.commands",
    "mirage.editor.exporter",
    "mirage.draw.stroke",
    "mirage.draw.simplify",
    "mirage.draw.geometry",
    "mirage.library.index",
    "mirage.library.search",
    "mirage.library.loader",
    "mirage.eval.false_triggers",
    "mirage.eval.latency",
    "mirage.eval.report",
    "mirage.config",
    "mirage.storage.profiles",
    "mirage.console.key_input",
    "mirage.console.status",
    "mirage.console.repl",
    "mirage.render",
    "mirage.live",
    "mirage.camera_app",
)


def _cmd_repl(args: argparse.Namespace) -> int:
    from mirage.console.repl import REPL
    cfg = RuntimeConfig.from_yaml(args.config) if args.config else RuntimeConfig()
    return REPL(config=cfg).run()


def _cmd_demo(args: argparse.Namespace) -> int:
    """Exercise scene, commands, drawing, library, export and status without a camera."""
    import io
    import tempfile

    from mirage.console.repl import REPL
    out = io.StringIO()
    cfg = RuntimeConfig()
    with tempfile.TemporaryDirectory() as d:
        cfg.paths.library_index = Path(d) / "index.json"
        cfg.paths.users_dir = Path(d) / "users"
        repl = REPL(config=cfg, stdin=io.StringIO(""), stdout=out)
        lines = [
            "add box 1.5 #00ffff",
            "duplicate",
            lambda: f"transform {next(iter(repl.selection.ids))} --pos 1.25 0.5 0.0",
            "library search cube",
            "library add prim-cylinder 0.8",
            "draw start", "draw add 0 0", "draw add 1 0", "draw add 1 1",
            "draw add 0 1", "draw close", "draw extrude 0.25",
            f"export {Path(args.out) if args.out else Path(d) / 'demo.glb'}",
            "status",
        ]
        for item in lines:
            line = item() if callable(item) else item
            if not repl.execute(line):
                break
    print(out.getvalue())
    print(f"Demo completed: {len(repl.scene)} objects, {len(repl.stack.history)} commands")
    return 0


def _cmd_live(args: argparse.Namespace) -> int:
    from mirage.live import run_live
    cfg = RuntimeConfig.from_yaml(args.config) if args.config else RuntimeConfig()
    return run_live(
        config=cfg,
        preview=not args.no_preview,
        seconds=float(args.seconds),
        frames=int(args.frames),
        device=args.device,
        source=args.source,
    )


def _cmd_camera(args: argparse.Namespace) -> int:
    from mirage.camera_app import run_args
    return run_args(args)


def _cmd_record(args: argparse.Namespace) -> int:
    from mirage.gesture import recorder
    return recorder.main(args.rest)


def _cmd_config(args: argparse.Namespace) -> int:
    import json
    cfg = RuntimeConfig.from_yaml(args.config) if args.config else RuntimeConfig()
    print(json.dumps(cfg.to_dict(), indent=2, default=str))
    return 0


def _cmd_selftest(args: argparse.Namespace) -> int:
    modules = args.modules or SELF_TEST_MODULES
    passed, failed, skipped = 0, 0, []
    for name in modules:
        try:
            mod = importlib.import_module(name)
            check = getattr(mod, "_synthetic_checks", None)
            if check is None:
                skipped.append(name)
                continue
            print(f"== {name} ==")
            ok = bool(check())
            if ok:
                passed += 1
            else:
                failed += 1
                print(f"  [FAIL] {name}")
        except Exception as e:
            failed += 1
            print(f"  [ERROR] {name}: {type(e).__name__}: {e}")
    print(f"\nSelf-tests: {passed} passed, {failed} failed, {len(skipped)} without checks")
    return 0 if failed == 0 else 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="mirage", description="MIRAGE console editor and gesture ML toolkit")
    sub = ap.add_subparsers(dest="command")
    p = sub.add_parser("repl", help="interactive console editor")
    p.add_argument("--config", type=Path, default=None)
    p.set_defaults(func=_cmd_repl)

    p = sub.add_parser("demo", help="scripted headless end-to-end demo (no camera)")
    p.add_argument("--out", type=Path, default=None, help="output .glb/.obj path")
    p.set_defaults(func=_cmd_demo)

    p = sub.add_parser("live", help="live webcam session with holographic preview")
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--no-preview", action="store_true", help="run headless without the preview window")
    p.add_argument("--seconds", type=float, default=0.0, help="stop after N seconds (0 = until q/ESC)")
    p.add_argument("--frames", type=int, default=0, help="stop after N frames (0 = no frame limit)")
    p.add_argument("--device", type=int, default=None, help="camera device index")
    p.add_argument("--source", default=None,
                   help="camera index, video file, or phone stream URL "
                        "(e.g. http://192.168.1.23:8080/video)")
    p.set_defaults(func=_cmd_live)

    p = sub.add_parser("camera",
                       help="camera interface with live hand/gesture readout and training capture")
    from mirage.camera_app import add_cli_arguments
    add_cli_arguments(p)
    p.set_defaults(func=_cmd_camera)

    p = sub.add_parser("record", help="record labeled gesture samples from the webcam")
    p.add_argument("rest", nargs=argparse.REMAINDER)
    p.set_defaults(func=_cmd_record)

    p = sub.add_parser("config", help="print effective runtime configuration")
    p.add_argument("--config", type=Path, default=None)
    p.set_defaults(func=_cmd_config)

    p = sub.add_parser("selftest", help="run all built-in synthetic self-tests")
    p.add_argument("modules", nargs="*", help="specific modules (default: all)")
    p.set_defaults(func=_cmd_selftest)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 0
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main(["selftest"] if "--self-test" in sys.argv else None))
