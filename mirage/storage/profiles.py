"""Per-user profile storage under `data/users/<user>/`.

Each user gets a folder holding `profile.json` (personalization state written
atomically via a `.tmp` sibling) and any recorded gesture samples. Sample files
are written by delegating to `mirage.gesture.recorder.save_samples` with the
user folder as root, so they use the same `.npz` format and validation rules.
User names follow the recorder's `_NAME_RE` (1-32 letters, digits, '_' or '-').

Self-test:  python -m mirage.storage.profiles
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

from ..gesture.recorder import _NAME_RE, load_samples, save_samples

ROOT = Path(__file__).resolve().parents[2]
STATE_FILE = "profile.json"


def _check_user(user: str) -> str:
    if not isinstance(user, str) or not _NAME_RE.match(user):
        raise ValueError(f"user must be 1-32 chars of letters, digits, '_' or '-', got {user!r}")
    return user


def _json_safe(value: Any) -> Any:
    """Convert numpy scalars/arrays and Paths so personalization state round-trips."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return str(value)


@dataclass
class ProfileStore:
    root: Path = ROOT / "data" / "users"

    def user_dir(self, user: str) -> Path:
        """Folder for `user` (created on write, not on lookup)."""
        return self.root / _check_user(user)

    def profile_path(self, user: str) -> Path:
        """Path to `profile.json` for `user`."""
        return self.user_dir(user) / STATE_FILE

    def save_state(self, user: str, state: Dict[str, Any]) -> Path:
        """Write a user's personalization state as JSON atomically; return the path."""
        if not isinstance(state, dict):
            raise ValueError("state must be a dict")
        path = self.profile_path(user)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(_json_safe(state), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(path)
        return path

    def load_state(self, user: str) -> Optional[Dict[str, Any]]:
        """Load the user's state dict, or None if no profile has been saved."""
        path = self.profile_path(user)
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"profile {path} does not contain a JSON object")
        return data

    def delete_state(self, user: str) -> bool:
        """Remove the user's `profile.json` (leaving samples intact). True if it existed."""
        path = self.profile_path(user)
        if not path.exists():
            return False
        path.unlink()
        return True

    def list_users(self) -> List[str]:
        """Sorted names of user folders under `root` with valid names."""
        if not self.root.is_dir():
            return []
        return sorted(p.name for p in self.root.iterdir() if p.is_dir() and _NAME_RE.match(p.name))

    def save_samples(
        self,
        user: str,
        gesture: str,
        X: np.ndarray,
        handedness: Sequence[str],
        crops: Optional[np.ndarray] = None,
    ) -> Path:
        """Record one `.npz` sample file for `user`; returns its path (never overwrites)."""
        folder = self.user_dir(user)
        return save_samples(
            folder, user, "personal", "default", gesture, X, handedness, crops=crops,
            extra={"user": user, "source": "profile"},
        )

    def load_samples_for(self, user: str) -> List[Dict[str, Any]]:
        """Load all recorded `.npz` files for `user`, sorted by path."""
        folder = self.user_dir(user)
        if not folder.is_dir():
            return []
        files = sorted(p for p in folder.rglob("*.npz") if not p.name.endswith(".tmp.npz"))
        return [load_samples(p) for p in files]


# ---- self-test ----------------------------------------------------------------
def _synthetic_checks() -> bool:
    import tempfile

    from ..gesture.model import FEATURE_DIM
    from ..tracking.crop import CROP_SIZE

    results: list[bool] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")

    with tempfile.TemporaryDirectory() as d:
        store = ProfileStore(Path(d) / "users")
        check("missing user loads as None", store.load_state("anna") is None)
        check("profile_path follows user folder layout",
              store.profile_path("anna") == store.root / "anna" / "profile.json")

        state = {"enabled": True, "alpha": 0.5, "temperature": 20.0,
                 "class_order": ["point", "pinch", "fist", "palm", "idle"],
                 "has_prototype": np.array([True, False, False, False, False]),
                 "prototypes": np.zeros((5, 3), dtype=np.float32)}
        p = store.save_state("anna", state)
        loaded = store.load_state("anna")
        check("save/load state round trip (including numpy arrays)",
              loaded is not None and loaded["enabled"] is True and loaded["alpha"] == 0.5
              and loaded["has_prototype"] == [True, False, False, False, False]
              and loaded["prototypes"] == [[0.0, 0.0, 0.0]] * 5
              and p.exists() and not list(store.root.rglob("*.tmp")))
        check("list_users shows saved user", store.list_users() == ["anna"])

        store.save_state("ben", {"enabled": False})
        check("list_users is sorted", store.list_users() == ["anna", "ben"])
        check("delete_state removes only the profile", store.delete_state("anna") is True
              and store.delete_state("anna") is False and store.load_state("anna") is None
              and store.load_state("ben") == {"enabled": False})

        for bad in ("", "../evil", "a/b", "bad name", "x" * 33):
            try:
                store.save_state(bad, {})
                check(f"rejects user {bad!r}", False)
            except ValueError:
                check(f"rejects user {bad!r}", True)

        rng = np.random.default_rng(0)
        X = rng.normal(size=(6, FEATURE_DIM)).astype(np.float32)
        hands = ["Right"] * 6
        f1 = store.save_samples("anna", "pinch", X, hands)
        check("save_samples delegates to recorder under the user folder",
              f1.exists() and store.root / "anna" in f1.parents and f1.name.startswith("pinch_"))
        crops = np.zeros((6, CROP_SIZE, CROP_SIZE, 3), dtype=np.uint8)
        f2 = store.save_samples("anna", "fist", X, hands, crops=crops)
        recs = store.load_samples_for("anna")
        check("load_samples_for returns the recorded dicts",
              len(recs) == 2 and {r["meta"]["gesture"] for r in recs} == {"pinch", "fist"}
              and any(r["crops"] is not None and np.array_equal(r["crops"], crops) for r in recs)
              and f2.exists())
        check("load_samples_for unknown user returns []", store.load_samples_for("nobody") == [])
        check("no temp files left", not list(store.root.rglob("*.tmp*")))
    return all(results)


if __name__ == "__main__":
    print("Synthetic checks:")
    sys.exit(0 if _synthetic_checks() else 1)
