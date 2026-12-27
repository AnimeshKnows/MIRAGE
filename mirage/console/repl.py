"""Text REPL for the MIRAGE console editor.

Every editor operation goes through the same scene/selection/command-stack core as
the gesture dispatcher, so commands can be driven by a human, by keys or by tests.

Self-test:  python -m mirage.console.repl
"""
from __future__ import annotations

import shlex
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, TextIO

import numpy as np

from mirage.config import RuntimeConfig
from mirage.console.status import StatusBar, status_from_state
from mirage.draw.geometry import stroke_to_mesh
from mirage.draw.simplify import simplify_stroke
from mirage.draw.stroke import StrokeCapture
from mirage.editor.commands import (
    AddObject,
    CommandStack,
    DuplicateObject,
    RecolorObject,
    RemoveObject,
    RenameObject,
    SetVisibility,
    TransformObject,
)
from mirage.editor.scene import Object3D, Scene, make_primitive
from mirage.editor.selection import Selection
from mirage.editor.snapping import snap_position, snap_rotation, snap_scale
from mirage.library.index import ModelIndex
from mirage.library.loader import load_entry, load_model
from mirage.library.search import search as search_library
from mirage.storage.profiles import ProfileStore

PROMPT = "mirage> "
HELP = """Commands:
  help                                 show this help
  status                               show scene and gesture status
  list                                 list objects
  add <primitive> [size] [hex|r,g,b]   add box|sphere|cylinder|cone|torus|icosphere|capsule
  select <id|all|none> [add]           change selection
  delete [id]                          delete selection (or id)
  duplicate [id]                       duplicate selection (or id)
  transform <id> --pos x y z | --rot x y z | --scale s [s s]   (rot in radians)
  color <hex|r,g,b>                    recolor selection
  rename <id> <name>                   rename object
  visibility <on|off> [id]             toggle visibility
  snap <on|off|step <value>>           configure grid snapping
  undo | redo | history                command stack
  draw start [x y] | add x y | close | extrude <depth> | revolve <segments> | cancel
  library search <query> [tags...]     fuzzy search the model index
  library add <id> [size]              place an index entry in the scene
  import <path.glb|obj> [size]         load a GLB/OBJ file
  export <path.glb|obj>                export the scene (or selection)
  profile save <user> <state.json> | load <user> | list
  quit | exit                          leave the REPL"""


def parse_color(value: str) -> tuple[float, float, float, float]:
    """Parse '#rrggbb', 'r,g,b' or 'r,g,b,a' into 0..1 RGBA."""
    s = value.strip().lstrip("#")
    if len(s) == 6 and all(c in "0123456789abcdefABCDEF" for c in s):
        return tuple(int(s[i:i + 2], 16) / 255.0 for i in (0, 2, 4)) + (1.0,)
    parts = [p.strip() for p in s.split(",")]
    if len(parts) in (3, 4):
        vals = [float(p) for p in parts]
        if all(0.0 <= v <= 1.0 for v in vals):
            return tuple(vals) + (1.0,) if len(vals) == 3 else tuple(vals)  # type: ignore[return-value]
    raise ValueError(f"bad color {value!r}: use #rrggbb or r,g,b in 0..1")


def _vec3(tokens: Sequence[str]) -> np.ndarray:
    if len(tokens) != 3:
        raise ValueError("expected 3 numbers")
    out = np.array([float(t) for t in tokens], dtype=np.float64)
    if not np.all(np.isfinite(out)):
        raise ValueError("values must be finite")
    return out


class REPL:
    """Stateful command interpreter. I/O is injectable for tests."""

    def __init__(
        self,
        scene: Optional[Scene] = None,
        selection: Optional[Selection] = None,
        stack: Optional[CommandStack] = None,
        index: Optional[ModelIndex] = None,
        profiles: Optional[ProfileStore] = None,
        config: Optional[RuntimeConfig] = None,
        stdin: Optional[TextIO] = None,
        stdout: Optional[TextIO] = None,
    ) -> None:
        self.config = config or RuntimeConfig()
        self.scene = scene or Scene()
        self.selection = selection or Selection()
        self.stack = stack or CommandStack()
        if index is not None:
            self.index = index
        else:
            idx_path = self.config.paths.library_index
            bundled = RuntimeConfig().paths.library_index
            self.index = ModelIndex.load(idx_path if idx_path.exists() else bundled)
        self.profiles = profiles or ProfileStore(self.config.paths.users_dir)
        self.stdin = stdin or sys.stdin
        self.stdout = stdout or sys.stdout
        self.snap_enabled = bool(self.config.snapping.enabled)
        self.snap_step = float(self.config.snapping.step)
        self.holo_enabled = True
        self.capture: Optional[StrokeCapture] = None
        self.current_stroke = None
        self.running = False
        self.last_status = StatusBar()
        self.commands: Dict[str, Any] = {
            "help": self._cmd_help,
            "status": self._cmd_status,
            "list": self._cmd_list,
            "add": self._cmd_add,
            "select": self._cmd_select,
            "delete": self._cmd_delete,
            "duplicate": self._cmd_duplicate,
            "transform": self._cmd_transform,
            "color": self._cmd_color,
            "rename": self._cmd_rename,
            "visibility": self._cmd_visibility,
            "snap": self._cmd_snap,
            "undo": self._cmd_undo,
            "redo": self._cmd_redo,
            "history": self._cmd_history,
            "draw": self._cmd_draw,
            "library": self._cmd_library,
            "import": self._cmd_import,
            "export": self._cmd_export,
            "profile": self._cmd_profile,
            "quit": self._cmd_quit,
            "exit": self._cmd_quit,
        }

    def _say(self, text: str) -> None:
        print(text, file=self.stdout)

    def _target_ids(self, arg: Optional[str] = None) -> List[str]:
        self.selection.prune(self.scene)
        if arg is not None:
            if self.scene.get(arg) is None:
                raise ValueError(f"unknown object id {arg!r}")
            return [arg]
        return list(self.selection.ids)

    def execute(self, line: str) -> bool:
        """Run one command line. Returns False when the REPL should stop."""
        line = line.strip()
        if not line or line.startswith("#"):
            return True
        try:
            # posix=False keeps Windows backslashes in paths intact; strip quotes after.
            tokens = [
                t[1:-1] if len(t) >= 2 and t[0] == t[-1] and t[0] in ("'", '"') else t
                for t in shlex.split(line, posix=False)
            ]
        except ValueError as e:
            self._say(f"ERROR: {e}")
            return True
        cmd, args = tokens[0].lower(), tokens[1:]
        handler = self.commands.get(cmd)
        if handler is None:
            self._say(f"ERROR: unknown command {cmd!r}; type 'help'")
            return True
        try:
            return handler(args) is not False
        except (ValueError, KeyError, FileNotFoundError, RuntimeError, OSError) as e:
            self._say(f"ERROR: {e}")
            return True

    def run(self) -> int:
        self.running = True
        self._say("MIRAGE console editor. Type 'help' for commands, 'quit' to exit.")
        while self.running:
            try:
                line = input(PROMPT) if self.stdin is sys.stdin else self.stdin.readline()
            except EOFError:
                break
            if self.stdin is not sys.stdin and line == "":
                break
            if not self.execute(line):
                break
        return 0

    def status(self) -> StatusBar:
        self.selection.prune(self.scene)
        self.last_status = status_from_state(
            self.scene, self.selection, self.stack,
            snap_enabled=self.snap_enabled, snap_step=self.snap_step,
            holo_enabled=self.holo_enabled,
        )
        return self.last_status

    # ---- command handlers -----------------------------------------------------
    def _cmd_help(self, args: Sequence[str]) -> None:
        self._say(HELP)

    def _cmd_status(self, args: Sequence[str]) -> None:
        self._say(self.status().render())

    def _cmd_list(self, args: Sequence[str]) -> None:
        if len(self.scene) == 0:
            self._say("(scene is empty)")
            return
        for obj in self.scene.objects():
            mark = "*" if obj.id in self.selection.ids else " "
            p = obj.position
            self._say(f"{mark} {obj.id:10s} {obj.name:20s} {obj.kind:10s} "
                      f"pos=({p[0]:.2f},{p[1]:.2f},{p[2]:.2f}) "
                      f"faces={len(obj.mesh.faces)} {'holo' if obj.holo else 'plain'}")
        self.selection.prune(self.scene)

    def _cmd_add(self, args: Sequence[str]) -> None:
        if not args:
            raise ValueError("usage: add <primitive> [size] [color]")
        kind = args[0].lower()
        size = float(args[1]) if len(args) > 1 else float(self.config.editor.default_size)
        color = parse_color(args[2]) if len(args) > 2 else tuple(self.config.editor.default_color)
        obj = make_primitive(kind, size=size, color=color, name=f"{kind}_{len(self.scene) + 1}")
        obj.holo = self.holo_enabled
        self.stack.do(AddObject(obj), self.scene)
        self.selection.select([obj.id])
        self._say(f"added {obj.id} ({kind})")

    def _cmd_select(self, args: Sequence[str]) -> None:
        if not args:
            raise ValueError("usage: select <id|all|none> [add]")
        target = args[0].lower()
        additive = len(args) > 1 and args[1].lower() == "add"
        if target == "all":
            self.selection.select([o.id for o in self.scene.objects()], additive=additive)
        elif target == "none":
            self.selection.clear()
        else:
            self.selection.select([target], additive=additive)
        self._say(f"selected: {', '.join(self.selection.ids) or '-'}")

    def _cmd_delete(self, args: Sequence[str]) -> None:
        ids = self._target_ids(args[0] if args else None)
        if not ids:
            raise ValueError("nothing selected")
        for oid in ids:
            self.stack.do(RemoveObject(oid, scene=self.scene), self.scene)
        self.selection.deselect(ids)
        self._say(f"deleted {', '.join(ids)}")

    def _cmd_duplicate(self, args: Sequence[str]) -> None:
        ids = self._target_ids(args[0] if args else None)
        if not ids:
            raise ValueError("nothing selected")
        new_ids = []
        for oid in ids:
            cmd = DuplicateObject(oid, scene=self.scene)
            new = self.stack.do(cmd, self.scene)
            new_ids.append(new if isinstance(new, str) else cmd.created_id)
        self.selection.select(new_ids)
        self._say(f"duplicated -> {', '.join(new_ids)}")

    def _cmd_transform(self, args: Sequence[str]) -> None:
        if not args:
            raise ValueError("usage: transform <id> --pos|--rot|--scale <values>")
        obj = self.scene.get(args[0])
        if obj is None:
            raise ValueError(f"unknown object {args[0]!r}")
        if len(args) < 2:
            raise ValueError("expected --pos, --rot or --scale")
        flag = args[1].lower()
        if flag == "--pos":
            after = _vec3(args[2:5])
            if self.snap_enabled:
                after = snap_position(after, self.snap_step, True)
        elif flag == "--rot":
            after = _vec3(args[2:5])
            if self.snap_enabled:
                after = snap_rotation(after, self.config.snapping.rotation_degrees, True)
        elif flag == "--scale":
            vals = [float(v) for v in args[2:]]
            after = np.array(vals * 3 if len(vals) == 1 else vals, dtype=np.float64)
            if after.shape != (3,) or not np.all(np.isfinite(after)) or np.any(after <= 0):
                raise ValueError("scale needs 1 or 3 positive numbers")
            if self.snap_enabled:
                after = snap_scale(after, self.snap_step, True)
        else:
            raise ValueError(f"unknown transform flag {flag!r}")
        field = {"--pos": "position", "--rot": "rotation", "--scale": "scale"}[flag]
        self.stack.do(TransformObject(obj.id, scene=self.scene, **{field: after}), self.scene)
        self._say(f"{obj.id} {field} = {np.round(after, 3).tolist()}")

    def _cmd_color(self, args: Sequence[str]) -> None:
        if not args:
            raise ValueError("usage: color <hex|r,g,b>")
        ids = self._target_ids()
        if not ids:
            raise ValueError("nothing selected")
        color = parse_color(args[0])
        for oid in ids:
            self.stack.do(RecolorObject(oid, color, scene=self.scene), self.scene)
        self._say(f"colored {', '.join(ids)}")

    def _cmd_rename(self, args: Sequence[str]) -> None:
        if len(args) != 2:
            raise ValueError("usage: rename <id> <name>")
        self.stack.do(RenameObject(args[0], args[1], scene=self.scene), self.scene)
        self._say(f"renamed {args[0]} -> {args[1]}")

    def _cmd_visibility(self, args: Sequence[str]) -> None:
        if not args or args[0].lower() not in ("on", "off"):
            raise ValueError("usage: visibility <on|off> [id]")
        visible = args[0].lower() == "on"
        ids = self._target_ids(args[1] if len(args) > 1 else None)
        if not ids:
            raise ValueError("nothing selected")
        for oid in ids:
            self.stack.do(SetVisibility(oid, visible, scene=self.scene), self.scene)
        self._say(f"visibility {'on' if visible else 'off'}: {', '.join(ids)}")

    def _cmd_snap(self, args: Sequence[str]) -> None:
        if not args:
            self._say(f"snap {'ON' if self.snap_enabled else 'OFF'} step={self.snap_step:g}")
            return
        a = args[0].lower()
        if a in ("on", "off"):
            self.snap_enabled = a == "on"
        elif a == "step" and len(args) > 1:
            self.snap_step = float(args[1])
            if self.snap_step <= 0:
                raise ValueError("step must be > 0")
            self.snap_enabled = True
        else:
            raise ValueError("usage: snap <on|off|step <value>>")
        self._say(f"snap {'ON' if self.snap_enabled else 'OFF'} step={self.snap_step:g}")

    def _cmd_undo(self, args: Sequence[str]) -> None:
        label = self.stack.undo(self.scene)
        self.selection.prune(self.scene)
        self._say(f"undo: {label or 'nothing to undo'}")

    def _cmd_redo(self, args: Sequence[str]) -> None:
        label = self.stack.redo(self.scene)
        self.selection.prune(self.scene)
        self._say(f"redo: {label or 'nothing to redo'}")

    def _cmd_history(self, args: Sequence[str]) -> None:
        hist = list(self.stack.history)
        self._say("\n".join(f"{i + 1:3d}. {h}" for i, h in enumerate(hist)) or "(empty)")

    def _cmd_draw(self, args: Sequence[str]) -> None:
        from mirage.draw.stroke import Stroke
        if not args:
            raise ValueError("usage: draw start|add x y|close|extrude <depth>|revolve <segments>|cancel")
        sub = args[0].lower()
        if sub == "start":
            self.capture = StrokeCapture(min_distance=float(args[1]) if len(args) > 1 else 0.01)
            if len(args) >= 3:
                self.capture.add_point(np.array([float(args[1]), float(args[2])]))
                if len(args) > 3:
                    self.capture.add_point(np.array([float(args[3]), float(args[4])]))
            self._say("stroke started")
            return
        if self.capture is None:
            raise ValueError("no active stroke; run 'draw start'")
        if sub == "add":
            if len(args) != 3:
                raise ValueError("usage: draw add <x> <y>")
            self.capture.add_point(np.array([float(args[1]), float(args[2])]))
            self._say(f"stroke points: {self.capture.n_points}")
        elif sub == "close":
            stroke = self.capture.finish()
            stroke.closed = True
            self.current_stroke = simplify_stroke(stroke, 0.005)
            self._say(f"stroke closed: {self.current_stroke.n_points} points")
        elif sub in ("extrude", "revolve", "finish"):
            stroke = self.current_stroke or simplify_stroke(self.capture.finish(), 0.005)
            kw: Dict[str, Any] = {}
            if sub == "extrude" and len(args) > 1:
                kw["depth"] = float(args[1])
            if sub == "revolve" and len(args) > 1:
                kw["segments"] = int(args[1])
            mode = "revolve" if sub == "revolve" else "extrude"
            mesh = stroke_to_mesh(stroke, mode=mode, **kw)
            obj = Object3D(
                id=self.scene.next_id(mode), name=f"{mode}_{len(self.scene) + 1}",
                kind=mode, mesh=mesh, color=tuple(self.config.editor.default_color),
                holo=self.holo_enabled,
            )
            self.stack.do(AddObject(obj), self.scene)
            self.selection.select([obj.id])
            self.capture, self.current_stroke = None, None
            self._say(f"created {obj.id} ({mode}, {len(mesh.faces)} faces)")
        elif sub == "cancel":
            self.capture, self.current_stroke = None, None
            self._say("stroke cancelled")
        else:
            raise ValueError(f"unknown draw command {sub!r}")

    def _cmd_library(self, args: Sequence[str]) -> None:
        if not args:
            raise ValueError("usage: library search <query> | library add <id>")
        sub = args[0].lower()
        if sub == "search":
            query = " ".join(args[1:]) if len(args) > 1 else ""
            hits = search_library(self.index, query, limit=15)
            if not hits:
                self._say("(no matches)")
            for r in hits:
                self._say(f"  {r.entry.id:18s} {r.entry.name:22s} {r.score:.2f} "
                          f"[{', '.join(r.entry.tags)}] ({r.entry.license})")
        elif sub == "add":
            if len(args) < 2:
                raise ValueError("usage: library add <id> [size]")
            entry = self.index.get(args[1])
            if entry is None:
                raise ValueError(f"unknown library id {args[1]!r}")
            size = float(args[2]) if len(args) > 2 else float(self.config.editor.default_size)
            mesh = load_entry(entry, target_size=size, root=self.config.paths.root)
            obj = Object3D(
                id=self.scene.next_id(entry.id), name=entry.name, kind="library",
                mesh=mesh, color=tuple(self.config.editor.default_color), holo=self.holo_enabled,
                metadata={"library_id": entry.id, "license": entry.license},
            )
            self.stack.do(AddObject(obj), self.scene)
            self.selection.select([obj.id])
            self._say(f"placed {obj.id} ({entry.name}, {entry.license})")
        elif sub == "list":
            for e in self.index.entries():
                self._say(f"  {e.id:18s} {e.name:22s} [{', '.join(e.tags)}]")
        else:
            raise ValueError(f"unknown library command {sub!r}")

    def _cmd_import(self, args: Sequence[str]) -> None:
        if not args:
            raise ValueError("usage: import <path.glb|obj> [size]")
        size = float(args[1]) if len(args) > 1 else float(self.config.editor.default_size)
        path = Path(args[0])
        mesh = load_model(path, target_size=size)
        obj = Object3D(
            id=self.scene.next_id("mesh"), name=path.stem, kind="mesh", mesh=mesh,
            color=tuple(self.config.editor.default_color), holo=self.holo_enabled,
            metadata={"source": str(path)},
        )
        self.stack.do(AddObject(obj), self.scene)
        self.selection.select([obj.id])
        self._say(f"imported {obj.id} from {path} ({len(mesh.faces)} faces)")

    def _cmd_export(self, args: Sequence[str]) -> None:
        from mirage.editor.exporter import export_scene
        if not args:
            raise ValueError("usage: export <path.glb|obj>")
        path = Path(args[0])
        ids = list(self.selection.ids) if len(args) > 1 and args[1] == "--selection" else None
        export_scene(self.scene, path, selection=ids)
        self._say(f"exported {path}")

    def _cmd_profile(self, args: Sequence[str]) -> None:
        import json
        if not args:
            raise ValueError("usage: profile save|load|list")
        sub = args[0].lower()
        if sub == "list":
            users = self.profiles.list_users()
            self._say(", ".join(users) or "(no profiles)")
        elif sub == "save" and len(args) == 3:
            state = json.loads(Path(args[2]).read_text(encoding="utf-8"))
            self.profiles.save_state(args[1], state)
            self._say(f"saved profile {args[1]}")
        elif sub == "load" and len(args) == 2:
            state = self.profiles.load_state(args[1])
            if state is None:
                raise ValueError(f"no profile for {args[1]!r}")
            self._say(json.dumps(state, sort_keys=True, default=str))
        else:
            raise ValueError("usage: profile save <user> <state.json> | load <user> | list")

    def _cmd_quit(self, args: Sequence[str]) -> bool:
        self.running = False
        self._say("bye")
        return False


# ---- self-test ----------------------------------------------------------------
def _synthetic_checks() -> bool:
    import io
    import tempfile

    results: list[bool] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")

    out = io.StringIO()
    with tempfile.TemporaryDirectory() as d:
        cfg = RuntimeConfig()
        cfg.paths.library_index = Path(d) / "index.json"
        cfg.paths.users_dir = Path(d) / "users"
        repl = REPL(config=cfg, stdin=io.StringIO(""), stdout=out)
        hex_rgba = parse_color("#00ffcc")
        check("parse_color hex and rgb", all(abs(a - b) < 1e-6 for a, b in zip(hex_rgba, (0.0, 1.0, 0.8, 1.0)))
              and parse_color("0.5, 0.25, 1") == (0.5, 0.25, 1.0, 1.0))
        check("add primitive", repl.execute("add box 2.0 #00ffff") and len(repl.scene) == 1)
        oid = next(iter(repl.selection.ids))
        check("duplicate and undo/redo", repl.execute("duplicate")
              and len(repl.scene) == 2 and repl.execute("undo") and len(repl.scene) == 1
              and repl.execute("redo") and len(repl.scene) == 2)
        check("transform with snapping", repl.execute(f"transform {oid} --pos 0.3 0.6 0.1")
              and np.allclose(repl.scene.get(oid).position, [0.25, 0.5, 0.0]))
        check("color and rename", repl.execute("color 1,0,0") and repl.execute(f"rename {oid} hero")
              and repl.scene.get(oid).name == "hero")
        check("library search and place", repl.execute("library search cube")
              and "cube" in out.getvalue().lower() and repl.execute("library add prim-cylinder 0.8")
              and len(repl.scene) == 3)
        script = ["draw start", "draw add 0 0", "draw add 1 0", "draw add 1 1",
                  "draw add 0 1", "draw close", "draw extrude 0.3"]
        check("draw -> extrude", all(repl.execute(s) for s in script) and len(repl.scene) == 4)
        check("status renders", repl.execute("status") and "objects 4" in out.getvalue())
        p = Path(d) / "scene.glb"
        check("export glb", repl.execute(f"export {p}") and p.exists() and p.stat().st_size > 0)
        check("delete and undo", repl.execute(f"delete {oid}") and len(repl.scene) == 3
              and repl.execute("undo") and len(repl.scene) == 4)
        check("quit stops loop", repl.execute("quit") is False)
        check("unknown command is non-fatal", repl.execute("bogus") and "ERROR" in out.getvalue())
    return all(results)


if __name__ == "__main__":
    print("Synthetic checks:")
    sys.exit(0 if _synthetic_checks() else 1)
