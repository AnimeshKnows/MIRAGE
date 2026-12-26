"""Evaluate a trained gesture model on unseen people and write the numbers for the results table.

Reads   models/base/mlp.pt                (ml/scripts/train_mlp.py)
        data/processed/dataset.npz        (ml/scripts/prepare_dataset.py)
Writes  results/eval_<name>_<split>.json  headline metrics, per-class, per-person, per-lighting, idle rates
        results/eval_<name>_<split>_confusion.png   (only if matplotlib is installed)

What it reports (plan section 5.5):
  - top-1 accuracy and macro-F1 on the chosen split (default: test = people never seen in training)
  - per-class precision / recall / F1 and the confusion matrix
  - per-person and per-lighting accuracy, so one lucky or unlucky person cannot hide
  - idle errors: idle shown as an active gesture (annoying false trigger) and an active gesture
    swallowed as idle (editor feels dead). This is a per-frame proxy; the real false-triggers-per-minute
    number comes from mirage/eval/false_triggers.py running the full state machine.
  - a cluster bootstrap 95% interval over PEOPLE (frames from one person are not independent)
  - the rule-based model on the same samples, as the floor the MLP has to beat

Run from the project root:
    python -m ml.scripts.evaluate
    python -m ml.scripts.evaluate --split val
    python -m ml.scripts.evaluate --model models/base/mlp.pt --no-rules
    python -m ml.scripts.evaluate --self-test
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from ml.scripts.prepare_dataset import load_dataset
from ml.scripts.train_mlp import (DEFAULT_CONFIG, ROOT, load_checkpoint, load_config,
                                  predict_logits, save_confusion_png, score)

SPLIT_CHOICES = ("test", "val", "train", "all")


# ---- metrics ------------------------------------------------------------------
def class_report(cm: np.ndarray, names: Sequence[str]) -> List[Dict[str, Any]]:
    """Per-class precision, recall, F1, support from a confusion matrix. None where undefined."""
    rows = []
    for i, name in enumerate(names):
        tp, support, predicted = int(cm[i, i]), int(cm[i].sum()), int(cm[:, i].sum())
        recall = tp / support if support else None
        precision = tp / predicted if predicted else None
        if support == 0:
            f1 = None
        else:
            p, r = precision or 0.0, recall
            f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        rows.append({"class": name, "support": support, "precision": precision, "recall": recall, "f1": f1})
    return rows


def idle_errors(y: np.ndarray, pred: np.ndarray, idle: int) -> Dict[str, Any]:
    """False-active: true idle predicted as a gesture. Swallowed: true gesture predicted as idle."""
    is_idle, active = y == idle, y != idle
    return {
        "idle_n": int(is_idle.sum()),
        "idle_shown_as_gesture": float((pred[is_idle] != idle).mean()) if is_idle.any() else None,
        "active_n": int(active.sum()),
        "gesture_swallowed_as_idle": float((pred[active] == idle).mean()) if active.any() else None,
    }


def group_accuracy(values: np.ndarray, y: np.ndarray, pred: np.ndarray) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for v in sorted(set(str(x) for x in values)):
        m = values == v
        out[v] = {"n": int(m.sum()), "accuracy": float((y[m] == pred[m]).mean())}
    return out


def people_bootstrap(person: np.ndarray, y: np.ndarray, pred: np.ndarray,
                     n_boot: int = 1000, seed: int = 0) -> Optional[Dict[str, float]]:
    """95% interval for pooled accuracy, resampling whole people. None with fewer than 2 people."""
    ids = sorted(set(str(p) for p in person))
    if len(ids) < 2 or n_boot < 1:
        return None
    correct = np.array([(y[person == p] == pred[person == p]).sum() for p in ids], dtype=np.float64)
    total = np.array([(person == p).sum() for p in ids], dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(ids), size=(n_boot, len(ids)))
    accs = correct[draws].sum(axis=1) / total[draws].sum(axis=1)
    lo, hi = np.percentile(accs, [2.5, 97.5])
    return {"low": float(lo), "high": float(hi), "n_people": len(ids), "n_boot": int(n_boot)}


def evaluate_predictions(ds: Dict[str, Any], mask: np.ndarray, pred_all: np.ndarray,
                         n_boot: int = 1000, seed: int = 0) -> Dict[str, Any]:
    """All metrics for the samples selected by mask. pred_all is aligned with ds['y']."""
    names: List[str] = ds["class_names"]
    y, pred, person = ds["y"][mask], pred_all[mask], ds["person"][mask]
    s = score(y, pred, len(names))
    cm = np.array(s["confusion"])
    out: Dict[str, Any] = {
        "n": s["n"], "n_people": int(len(set(person))),
        "accuracy": s["accuracy"], "macro_f1": s["macro_f1"],
        "accuracy_ci95_over_people": people_bootstrap(person, y, pred, n_boot, seed),
        "per_class": class_report(cm, names),
        "confusion": s["confusion"],
        "idle": idle_errors(y, pred, names.index("idle")),
        "per_person": group_accuracy(person, y, pred),
    }
    if "lighting" in ds:
        out["per_lighting"] = group_accuracy(ds["lighting"][mask], y, pred)
    return out


def rule_based_predictions(X: np.ndarray) -> np.ndarray:
    from mirage.gesture.model import RuleBasedGestureModel
    model = RuleBasedGestureModel()
    return np.array([int(np.argmax(model.predict(x))) for x in X], dtype=np.int64)


# ---- printing -----------------------------------------------------------------
def _fmt(v: Optional[float]) -> str:
    return "  n/a" if v is None else f"{v:5.3f}"


def print_report(title: str, r: Dict[str, Any], names: Sequence[str]) -> None:
    print(f"\n== {title}: {r['n']} samples, {r['n_people']} people ==")
    ci = r["accuracy_ci95_over_people"]
    ci_txt = f"  95% CI over people [{ci['low']:.3f}, {ci['high']:.3f}]" if ci else "  (CI needs 2+ people)"
    print(f"accuracy {r['accuracy']:.3f}  macro-F1 {r['macro_f1']:.3f}{ci_txt}")
    print(f"{'class':8s} {'prec':>5s} {'recall':>6s} {'f1':>5s} {'n':>6s}")
    for c in r["per_class"]:
        print(f"{c['class']:8s} {_fmt(c['precision'])} {_fmt(c['recall'])}  {_fmt(c['f1'])} {c['support']:6d}")
    i = r["idle"]
    print(f"idle shown as a gesture: {_fmt(i['idle_shown_as_gesture'])} (of {i['idle_n']})   "
          f"gesture swallowed as idle: {_fmt(i['gesture_swallowed_as_idle'])} (of {i['active_n']})")
    print("per person:  " + "  ".join(f"{p} {v['accuracy']:.3f} (n={v['n']})" for p, v in r["per_person"].items()))
    if "per_lighting" in r:
        print("per lighting: " + "  ".join(f"{p} {v['accuracy']:.3f} (n={v['n']})" for p, v in r["per_lighting"].items()))
    print("confusion (rows true, cols predicted):", list(names))
    for n_, row in zip(names, r["confusion"]):
        print(f"  {n_:6s} {row}")


# ---- run ----------------------------------------------------------------------
def run(model_path: Path, split: str, cfg: Dict[str, Any], dataset_path: Optional[Path] = None,
        compare_rules: bool = True, n_boot: int = 1000, results_dir: Optional[Path] = None) -> int:
    if split not in SPLIT_CHOICES:
        print(f"ERROR: --split must be one of {SPLIT_CHOICES}")
        return 1
    model_path = Path(model_path)
    if not model_path.exists():
        print(f"ERROR: no model at {model_path}. Train first: python -m ml.scripts.train_mlp")
        return 1
    ds_path = Path(dataset_path) if dataset_path else ROOT / cfg["data"]["dataset"]
    if not ds_path.exists():
        print(f"ERROR: no dataset at {ds_path}. Build it first: python -m ml.scripts.prepare_dataset")
        return 1

    ds = load_dataset(ds_path)
    model, ck = load_checkpoint(model_path)
    if ck["class_names"] != ds["class_names"]:
        print(f"ERROR: model classes {ck['class_names']} differ from dataset classes {ds['class_names']}")
        return 1
    mask = np.ones(len(ds["y"]), dtype=bool) if split == "all" else ds["split"] == split
    if not mask.any():
        sp = ds["meta"]["splits"]
        print(f"ERROR: the {split!r} split is empty (people: train {sp['train']} val {sp['val']} test {sp['test']}). "
              "Record more people or pass --test-people to prepare_dataset.")
        return 1
    if split in ("train", "all"):
        print(f"WARNING: '{split}' includes people the model trained on. Do NOT report these numbers as unseen-person accuracy.")

    pred = predict_logits(model, ds["X"].astype(np.float32), torch.device("cpu")).argmax(1)
    seed = int(cfg.get("seed", 0))
    names = ds["class_names"]
    result: Dict[str, Any] = {"model": str(model_path), "split": split, "seed": seed,
                              "people_in_split": sorted(set(str(p) for p in ds["person"][mask])),
                              "mlp": evaluate_predictions(ds, mask, pred, n_boot, seed)}
    print_report(f"MLP on {split}", result["mlp"], names)

    if compare_rules:
        rb = evaluate_predictions(ds, mask, _expand(rule_based_predictions(ds["X"][mask]), mask), n_boot, seed)
        result["rule_based"] = rb
        print_report(f"Rule-based baseline on {split}", rb, names)
        print(f"\nMLP minus rule-based: accuracy {result['mlp']['accuracy'] - rb['accuracy']:+.3f}, "
              f"macro-F1 {result['mlp']['macro_f1'] - rb['macro_f1']:+.3f}")

    out_dir = Path(results_dir) if results_dir else ROOT / cfg["eval"]["results_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"eval_{model_path.stem}_{split}"
    (out_dir / f"{stem}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nSaved {out_dir / (stem + '.json')}")
    if save_confusion_png(np.array(result["mlp"]["confusion"]), names, out_dir / f"{stem}_confusion.png",
                          f"{model_path.stem}, {split} people"):
        print(f"Saved {out_dir / (stem + '_confusion.png')}")
    return 0


def _expand(pred_masked: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Place predictions for the masked samples back into a full-length array."""
    full = np.zeros(len(mask), dtype=np.int64)
    full[mask] = pred_masked
    return full


# ---- self-test ----------------------------------------------------------------
def _write_dataset(path: Path, ds: Dict[str, Any]) -> None:
    n = len(ds["y"])
    meta = {"class_names": ds["class_names"], "splits": ds["meta"]["splits"], "feature_dim": 63}
    np.savez_compressed(path, X=ds["X"], y=ds["y"], person=ds["person"].astype("U32"), split=ds["split"].astype("U5"),
                        lighting=np.array(["bright" if i % 2 else "dim" for i in range(n)], dtype="U32"),
                        camera=np.array(["front"] * n, dtype="U32"), handedness=np.array(["Right"] * n, dtype="U5"),
                        fps=np.full(n, 10.0, dtype=np.float32), class_names=np.array(ds["class_names"]),
                        meta=np.array(json.dumps(meta)))


def _synthetic_checks() -> bool:
    from ml.scripts.train_mlp import _fake_dataset, save_checkpoint, train

    results: List[bool] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")

    # hand-made confusion matrix
    cm = np.array([[8, 2, 0], [1, 9, 0], [0, 0, 0]])
    rep = class_report(cm, ["a", "b", "c"])
    check("precision/recall/F1 from confusion matrix",
          abs(rep[0]["recall"] - 0.8) < 1e-9 and abs(rep[0]["precision"] - 8 / 9) < 1e-9 and abs(rep[1]["f1"] - 2 * (9 / 11) * 0.9 / (9 / 11 + 0.9)) < 1e-9)
    check("class with no samples is n/a, not zero", rep[2]["recall"] is None and rep[2]["f1"] is None and rep[2]["precision"] is None)

    # idle error rates against a hand count
    y = np.array([4, 4, 4, 4, 0, 0, 1, 2])
    p = np.array([4, 0, 4, 1, 4, 0, 1, 2])
    ie = idle_errors(y, p, 4)
    check("idle errors match a hand count", ie["idle_shown_as_gesture"] == 0.5 and abs(ie["gesture_swallowed_as_idle"] - 0.25) < 1e-9)
    check("idle errors with no idle samples give None", idle_errors(np.array([0, 1]), np.array([0, 1]), 4)["idle_shown_as_gesture"] is None)

    # bootstrap
    person = np.array(list("aabbcc"))
    yy, pp = np.array([0, 0, 1, 1, 2, 2]), np.array([0, 0, 1, 0, 2, 2])
    b1, b2 = people_bootstrap(person, yy, pp, 500, 0), people_bootstrap(person, yy, pp, 500, 0)
    check("bootstrap is deterministic and brackets accuracy", b1 == b2 and b1["low"] <= 5 / 6 <= b1["high"], f"({b1})")
    check("bootstrap needs 2+ people", people_bootstrap(np.array(["a", "a"]), np.array([0, 1]), np.array([0, 1])) is None)

    # full pipeline on a trained fake model
    cfg = load_config(DEFAULT_CONFIG)
    cfg["mlp"]["epochs"] = 15
    rng = np.random.default_rng(0)
    ds = _fake_dataset(rng, ["a", "b", "c", "d", "e", "f"])
    cpu = torch.device("cpu")
    model, _ = train(ds, cfg, seed=0, quiet=True, device=cpu)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        save_checkpoint(model, d / "mlp.pt", ds, cfg, 0, {})
        _write_dataset(d / "ds.npz", ds)
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = run(d / "mlp.pt", "test", cfg, d / "ds.npz", True, 200, d / "res")
        check("run() succeeds", rc == 0, "" if rc == 0 else buf.getvalue()[-300:])
        out = json.loads((d / "res" / "eval_mlp_test.json").read_text())
        te = ds["split"] == "test"
        manual = float((predict_logits(model, ds["X"][te], cpu).argmax(1) == ds["y"][te]).mean())
        check("JSON accuracy equals a manual computation", abs(out["mlp"]["accuracy"] - manual) < 1e-9)
        check("per-person counts sum to split size", sum(v["n"] for v in out["mlp"]["per_person"].values()) == int(te.sum()))
        check("per-lighting present", set(out["mlp"]["per_lighting"]) == {"bright", "dim"})
        check("rule-based baseline reported on the same samples", out["rule_based"]["n"] == out["mlp"]["n"])
        check("test split with one person has no CI", out["mlp"]["accuracy_ci95_over_people"] is None)

        with contextlib.redirect_stdout(io.StringIO()):
            rc_all = run(d / "mlp.pt", "all", cfg, d / "ds.npz", False, 100, d / "res")
        check("'all' split runs and warns", rc_all == 0 and "rule_based" not in json.loads((d / "res" / "eval_mlp_all.json").read_text()))
        with contextlib.redirect_stdout(io.StringIO()):
            rc_model = run(d / "nope.pt", "test", cfg, d / "ds.npz")
            rc_data = run(d / "mlp.pt", "test", cfg, d / "nope.npz")
            rc_split = run(d / "mlp.pt", "dev", cfg, d / "ds.npz")
        check("missing model returns error", rc_model == 1)
        check("missing dataset returns error", rc_data == 1)
        check("bad split name returns error", rc_split == 1)

        ds_ne = dict(ds)
        ds_ne["split"] = np.where(ds["split"] == "test", "train", ds["split"])
        ds_ne["meta"] = {"splits": {"train": ["a", "d", "e", "f"], "val": ["b"], "test": []}}
        _write_dataset(d / "ds_notest.npz", ds_ne)
        with contextlib.redirect_stdout(io.StringIO()):
            rc_empty = run(d / "mlp.pt", "test", cfg, d / "ds_notest.npz")
        check("empty test split returns error", rc_empty == 1)
    return all(results)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate a trained gesture model on unseen people.")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--model", type=Path, default=None, help="checkpoint (default: models/base/mlp.pt)")
    ap.add_argument("--split", choices=SPLIT_CHOICES, default="test")
    ap.add_argument("--no-rules", action="store_true", help="skip the rule-based baseline")
    ap.add_argument("--boot", type=int, default=1000, help="bootstrap resamples (0 disables the interval)")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        print("Synthetic checks:")
        return 0 if _synthetic_checks() else 1

    cfg = load_config(args.config)
    model_path = args.model or ROOT / cfg["mlp"]["out_dir"] / f"{cfg['mlp']['name']}.pt"
    try:
        return run(model_path, args.split, cfg, None, not args.no_rules, args.boot)
    except (RuntimeError, ValueError) as e:
        print(f"ERROR: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())    