"""Train the CNN baseline: MobileNetV3-small on 96x96 hand crops (model B in the ablation).

Reads   data/processed/dataset_crops.npz   (python -m ml.scripts.prepare_dataset --crops)
Writes  models/base/cnn.pt                 checkpoint: weights, class names, preprocessing info
        results/cnn_metrics.json           val/test metrics, per-person accuracy, latency, size

Input convention: float32 RGB in [0, 1], shape (B, 3, 96, 96). ImageNet normalization happens
INSIDE the model, so export and runtime code feed raw [0, 1] pixels.

Splits come from the dataset (by person). No horizontal-flip augmentation: crops of left hands
are already mirrored to look like right hands, so a flip would create shapes that never occur.

Run from the project root:
    python -m ml.scripts.train_cnn
    python -m ml.scripts.train_cnn --epochs 30 --no-pretrained
    python -m ml.scripts.train_cnn --self-test
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, f1_score
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from ml.scripts.prepare_dataset import DEFAULT_OUT_CROPS, load_dataset
from mirage.tracking.crop import CROP_SIZE

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = ROOT / "models" / "base" / "cnn.pt"
DEFAULT_METRICS = ROOT / "results" / "cnn_metrics.json"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
EMBED_DIM = 1024


# ---- model --------------------------------------------------------------------
class GestureCNN(nn.Module):
    """MobileNetV3-small backbone + 5-way head. embed() gives the 1024-d penultimate vector."""

    def __init__(self, num_classes: int = 5, pretrained: bool = True, dropout: float = 0.2) -> None:
        super().__init__()
        self.pretrained_loaded = False
        backbone = None
        if pretrained:
            try:
                backbone = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
                self.pretrained_loaded = True
            except Exception as e:  # offline, blocked download, corrupt cache
                print(f"WARNING: could not load ImageNet weights ({e}); training from scratch.")
        if backbone is None:
            backbone = mobilenet_v3_small(weights=None)
        self.features = backbone.features
        self.pool = backbone.avgpool
        self.embed_head = backbone.classifier[:3]        # Linear(576, 1024), Hardswish, Dropout
        self.embed_head[2].p = float(dropout)
        self.fc = nn.Linear(EMBED_DIM, num_classes)
        for m in self.modules():       # torchvision uses momentum 0.01: running stats lag badly on small datasets
            if isinstance(m, nn.BatchNorm2d):
                m.momentum = 0.1
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.mean) / self.std
        return self.embed_head(self.pool(self.features(x)).flatten(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.embed(x))


def count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def load_checkpoint(path: Path, device: str = "cpu") -> Tuple[GestureCNN, Dict[str, Any]]:
    """Load models/base/cnn.pt. Returns (model in eval mode, meta dict with class_names etc.)."""
    ckpt = torch.load(Path(path), map_location=device, weights_only=True)
    meta = ckpt["meta"]
    model = GestureCNN(len(meta["class_names"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), meta


# ---- data helpers -------------------------------------------------------------
def load_crops_dataset(path: Path) -> Dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Build it with: python -m ml.scripts.prepare_dataset --crops")
    data = load_dataset(path)
    if "crops" not in data:
        raise ValueError(f"{path} has no crops. Rebuild with: python -m ml.scripts.prepare_dataset --crops")
    return data


def _to_float(crops_u8: np.ndarray) -> torch.Tensor:
    """(B, H, W, 3) uint8 -> (B, 3, H, W) float32 in [0, 1]."""
    t = torch.from_numpy(np.ascontiguousarray(crops_u8))
    return t.permute(0, 3, 1, 2).float().div_(255.0).contiguous()


def augment(x: torch.Tensor) -> torch.Tensor:
    """Per-sample random affine + lighting augmentation on a float batch (B, 3, H, W) in [0, 1]."""
    b, dev = x.shape[0], x.device

    def rnd(lo: float, hi: float) -> torch.Tensor:
        return torch.empty(b, device=dev).uniform_(lo, hi)

    ang = rnd(-15.0, 15.0) * math.pi / 180.0
    scale = rnd(0.9, 1.1)
    tx, ty = rnd(-0.16, 0.16), rnd(-0.16, 0.16)           # grid units: 0.16 = 8% of the width
    theta = torch.zeros(b, 2, 3, device=dev)
    theta[:, 0, 0] = torch.cos(ang) / scale
    theta[:, 0, 1] = -torch.sin(ang) / scale
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = torch.sin(ang) / scale
    theta[:, 1, 1] = torch.cos(ang) / scale
    theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    x = x * rnd(0.6, 1.4).view(b, 1, 1, 1)                                   # brightness
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - mean) * rnd(0.7, 1.3).view(b, 1, 1, 1) + mean                   # contrast
    x = x * torch.empty(b, 3, 1, 1, device=dev).uniform_(0.9, 1.1)           # color balance
    x = x + torch.randn_like(x) * rnd(0.0, 0.03).view(b, 1, 1, 1)            # sensor noise
    return x.clamp_(0.0, 1.0)


@torch.no_grad()
def predict_logits(model: nn.Module, crops_u8: np.ndarray, device: torch.device, batch_size: int = 256) -> np.ndarray:
    model.eval()
    out: List[np.ndarray] = []
    for s in range(0, len(crops_u8), batch_size):
        xb = _to_float(crops_u8[s:s + batch_size]).to(device)
        out.append(model(xb).float().cpu().numpy())
    if not out:
        return np.zeros((0, model.fc.out_features), dtype=np.float32)
    return np.concatenate(out)


# ---- metrics ------------------------------------------------------------------
def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_names: Sequence[str]) -> Dict[str, Any]:
    c = len(class_names)
    labels_present = sorted(int(v) for v in set(y_true.tolist()))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(c)))
    rows = cm.sum(axis=1)
    recall = {class_names[i]: (float(cm[i, i] / rows[i]) if rows[i] > 0 else None) for i in range(c)}
    out: Dict[str, Any] = {
        "n": int(len(y_true)),
        "accuracy": float((y_true == y_pred).mean()),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels_present, average="macro", zero_division=0)),
        "per_class_recall": recall,
        "confusion": cm.tolist(),
    }
    if "idle" in class_names:
        i = list(class_names).index("idle")
        if rows[i] > 0:   # idle frames the model calls a gesture = the source of false triggers
            out["idle_called_gesture_rate"] = float(1.0 - cm[i, i] / rows[i])
    return out


def measure_latency_ms(model: nn.Module, n: int = 100) -> Dict[str, float]:
    """Single-crop CPU latency of the model alone (no camera, no MediaPipe)."""
    m = copy.deepcopy(model).cpu().eval()
    x = torch.rand(1, 3, CROP_SIZE, CROP_SIZE)
    times: List[float] = []
    with torch.no_grad():
        for i in range(n + 10):
            t = time.perf_counter()
            m(x)
            if i >= 10:
                times.append((time.perf_counter() - t) * 1000.0)
    arr = np.array(times)
    return {"mean": float(arr.mean()), "p95": float(np.percentile(arr, 95))}


def _check_person_disjoint(person: np.ndarray, split: np.ndarray) -> None:
    for p in sorted(set(person.tolist())):
        s = set(split[person == p].tolist())
        if len(s) > 1:
            raise RuntimeError(f"person {p!r} appears in several splits {sorted(s)}: splits must be by person")


# ---- training -----------------------------------------------------------------
def train(data: Dict[str, Any], args: argparse.Namespace, device: torch.device, log=print) -> Dict[str, Any]:
    crops = np.asarray(data["crops"])
    y = np.asarray(data["y"], dtype=np.int64)
    split = np.asarray(data["split"]).astype(str)
    person = np.asarray(data["person"]).astype(str)
    class_names = [str(c) for c in data["class_names"]]
    c = len(class_names)

    if crops.ndim != 4 or crops.shape[3] != 3 or crops.dtype != np.uint8:
        raise ValueError(f"crops must be uint8 (N, H, W, 3), got {crops.dtype} {crops.shape}")
    if not (len(crops) == len(y) == len(split) == len(person)):
        raise ValueError("crops, y, split and person must have the same length")
    if len(y) == 0 or y.min() < 0 or y.max() >= c:
        raise ValueError("labels are empty or outside the class range")
    _check_person_disjoint(person, split)

    tr_idx = np.flatnonzero(split == "train")
    va, te = split == "val", split == "test"
    if len(tr_idx) < 2:
        raise RuntimeError("need at least 2 training samples")

    warnings: List[str] = []
    if not va.any():
        warnings.append("no validation split: all epochs run and the LAST weights are kept (no early stopping).")
    if not te.any():
        warnings.append("no test split: no held-out accuracy is reported.")
    if set(person[split == "train"].tolist()) == set(person.tolist()):
        warnings.append("every person is in train: there is NO unseen-person evaluation. Do not report these numbers.")
    absent = [class_names[i] for i in range(c) if not (y[tr_idx] == i).any()]
    if absent:
        warnings.append(f"classes with no training samples: {absent}")
    for w in warnings:
        log(f"WARNING: {w}")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    model = GestureCNN(c, pretrained=args.pretrained, dropout=args.dropout).to(device)
    counts = np.bincount(y[tr_idx], minlength=c).astype(np.float64)
    present = counts > 0
    w = np.full(c, 0.25)
    w[present] = np.clip(counts[present].sum() / (present.sum() * counts[present]), 0.25, 4.0)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=device),
                                    label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))

    def evaluate(mask: np.ndarray) -> Dict[str, Any]:
        logits = predict_logits(model, crops[mask], device)
        return compute_metrics(y[mask], logits.argmax(axis=1), class_names)

    history: List[Dict[str, Any]] = []
    best: Dict[str, Any] = {"key": (-1.0, -1.0), "epoch": 0, "state": None}
    bad_epochs = 0
    log(f"Training on {len(tr_idx)} crops from {len(set(person[tr_idx].tolist()))} people "
        f"({'val ' + str(int(va.sum())) if va.any() else 'no val'}), device={device}, "
        f"pretrained={'yes' if model.pretrained_loaded else 'no'}")

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        order = rng.permutation(tr_idx)
        loss_sum, ok, seen = 0.0, 0, 0
        for s in range(0, len(order), args.batch_size):
            chunk = order[s:s + args.batch_size]
            if len(chunk) < 2:                      # BatchNorm cannot train on a single sample
                continue
            xb = _to_float(crops[chunk]).to(device)
            if args.augment:
                xb = augment(xb)
            yb = torch.from_numpy(y[chunk]).to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            loss_sum += float(loss.item()) * len(chunk)
            ok += int((logits.argmax(dim=1) == yb).sum().item())
            seen += len(chunk)
        scheduler.step()

        row: Dict[str, Any] = {
            "epoch": epoch, "train_loss": loss_sum / max(seen, 1), "train_acc": ok / max(seen, 1),
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        if va.any():
            m = evaluate(va)
            row["val_acc"], row["val_macro_f1"] = m["accuracy"], m["macro_f1"]
            key = (m["macro_f1"], m["accuracy"])
            if key > best["key"]:
                best = {"key": key, "epoch": epoch, "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
                bad_epochs = 0
            else:
                bad_epochs += 1
        row["seconds"] = time.perf_counter() - t0
        history.append(row)
        log(f"epoch {epoch:3d}  loss {row['train_loss']:.3f}  train_acc {row['train_acc']:.3f}"
            + (f"  val_acc {row['val_acc']:.3f}  val_f1 {row['val_macro_f1']:.3f}" if va.any() else "")
            + f"  ({row['seconds']:.1f}s)")
        if va.any() and bad_epochs >= args.patience:
            log(f"early stop: no val improvement for {args.patience} epochs")
            break

    if va.any() and best["state"] is not None:
        model.load_state_dict(best["state"])
        best_epoch = int(best["epoch"])
    else:
        best_epoch = len(history)
    model.eval()

    pred_all = predict_logits(model, crops, device).argmax(axis=1)
    per_person = {}
    for p in sorted(set(person.tolist())):
        m = person == p
        per_person[p] = {"split": str(split[m][0]), "n": int(m.sum()), "accuracy": float((pred_all[m] == y[m]).mean())}

    return {
        "model": model, "class_names": class_names, "best_epoch": best_epoch, "history": history,
        "val": compute_metrics(y[va], pred_all[va], class_names) if va.any() else None,
        "test": compute_metrics(y[te], pred_all[te], class_names) if te.any() else None,
        "per_person": per_person, "warnings": warnings,
        "pretrained_loaded": bool(model.pretrained_loaded),
    }


# ---- output -------------------------------------------------------------------
def _args_dict(args: argparse.Namespace) -> Dict[str, Any]:
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items() if k != "self_test"}


def save_checkpoint(path: Path, model: GestureCNN, class_names: Sequence[str], args: argparse.Namespace) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "arch": "mobilenet_v3_small", "crop_size": CROP_SIZE, "class_names": list(class_names),
        "pretrained_init": bool(model.pretrained_loaded),
        "input": "RGB float32 in [0,1], NCHW; ImageNet normalization is inside the model",
        "args": _args_dict(args),
    }
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "meta": meta}, tmp)
    tmp.replace(path)


def write_metrics(path: Path, result: Dict[str, Any], model_path: Path, args: argparse.Namespace) -> Dict[str, Any]:
    model: GestureCNN = result["model"]
    n_params = count_params(model)
    report = {
        "model": "mobilenet_v3_small_cnn", "input": f"{CROP_SIZE}x{CROP_SIZE} RGB hand crop",
        "params": n_params, "size_fp32_mb": n_params * 4 / 1e6,
        "checkpoint_mb": Path(model_path).stat().st_size / 1e6,
        "latency_cpu_ms": measure_latency_ms(model),
        "pretrained_init": result["pretrained_loaded"], "best_epoch": result["best_epoch"],
        "class_names": result["class_names"], "val": result["val"], "test": result["test"],
        "per_person": result["per_person"], "history": result["history"],
        "warnings": result["warnings"], "args": _args_dict(args),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    tmp.replace(path)
    return report


# ---- cli ----------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Train the MobileNetV3-small hand-crop gesture classifier.")
    ap.add_argument("--data", type=Path, default=DEFAULT_OUT_CROPS)
    ap.add_argument("--out-model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--out-metrics", type=Path, default=DEFAULT_METRICS)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=6, help="early stopping on val macro-F1 (needs a val split)")
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--no-pretrained", dest="pretrained", action="store_false", help="random init instead of ImageNet")
    ap.add_argument("--no-augment", dest="augment", action="store_false")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--self-test", action="store_true")
    return ap


def _pick_device(name: str) -> torch.device:
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("--device cuda requested but CUDA is not available")
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


# ---- self-test ----------------------------------------------------------------
def _synthetic_checks() -> bool:
    results: List[bool] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")

    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    classes = ["point", "pinch", "fist", "palm", "idle"]
    palette = [(230, 30, 30), (30, 230, 30), (30, 30, 230), (230, 230, 30), (30, 230, 230)]
    s = CROP_SIZE

    def make(n_per_class: int, who: str, split_name: str):
        imgs, ys = [], []
        for k in range(len(classes)):
            for _ in range(n_per_class):
                img = rng.integers(0, 40, size=(s, s, 3)).astype(np.uint8)
                y0, x0 = int(rng.integers(4, 36)), int(rng.integers(4, 36))
                img[y0:y0 + 56, x0:x0 + 56] = palette[k]
                imgs.append(img)
                ys.append(k)
        n = len(ys)
        return np.stack(imgs), np.array(ys), np.array([who] * n), np.array([split_name] * n)

    parts = [make(12, f"p{i}", "train") for i in range(3)] + [make(8, "p3", "val"), make(8, "p4", "test")]
    data = {
        "crops": np.concatenate([p[0] for p in parts]), "y": np.concatenate([p[1] for p in parts]),
        "person": np.concatenate([p[2] for p in parts]), "split": np.concatenate([p[3] for p in parts]),
        "class_names": classes,
    }
    ap = build_parser()
    args = ap.parse_args(["--epochs", "12", "--batch-size", "32", "--lr", "2e-3", "--no-pretrained"])
    quiet = lambda *_a, **_k: None
    dev = torch.device("cpu")

    m = GestureCNN(5, pretrained=False)
    m.eval()
    x = torch.rand(4, 3, s, s)
    check("forward and embed shapes", m(x).shape == (4, 5) and m.embed(x).shape == (4, EMBED_DIM))
    check("single-sample eval works", m(x[:1]).shape == (1, 5))

    aug = augment(x)
    check("augment keeps shape and range, changes pixels",
          aug.shape == x.shape and float(aug.min()) >= 0.0 and float(aug.max()) <= 1.0 and not torch.allclose(aug, x))

    cm = compute_metrics(np.array([0, 1, 2, 4, 4]), np.array([0, 1, 2, 4, 0]), classes)
    check("metrics on known predictions", abs(cm["accuracy"] - 0.8) < 1e-9
          and abs(cm["idle_called_gesture_rate"] - 0.5) < 1e-9 and cm["per_class_recall"]["palm"] is None
          and np.array(cm["confusion"]).shape == (5, 5))

    res = train(data, args, dev, log=quiet)
    check("learns a separable synthetic task (unseen people)",
          res["val"]["accuracy"] > 0.7 and res["test"]["accuracy"] > 0.7,
          f"(val {res['val']['accuracy']:.2f}, test {res['test']['accuracy']:.2f})")
    check("per-person report covers everyone", set(res["per_person"]) == {f"p{i}" for i in range(5)})

    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "cnn.pt"
        save_checkpoint(path, res["model"], classes, args)
        loaded, meta = load_checkpoint(path)
        xin = torch.rand(3, 3, s, s)
        with torch.no_grad():
            same = torch.allclose(res["model"].eval()(xin), loaded(xin), atol=1e-5)
        check("checkpoint round trip gives identical logits", same and meta["class_names"] == classes)
        report = write_metrics(Path(d) / "m.json", res, path, args)
        check("metrics json written", (Path(d) / "m.json").exists() and report["params"] > 100_000
              and report["latency_cpu_ms"]["mean"] > 0 and not list(Path(d).glob("*.tmp")))

    keep = np.flatnonzero(data["split"] == "train")[:33]          # 33 rows: last batch of 32 has 1 sample
    only_train = {k: (v[keep] if isinstance(v, np.ndarray) else v) for k, v in data.items()}
    args2 = ap.parse_args(["--epochs", "2", "--batch-size", "32", "--no-pretrained"])
    r2 = train(only_train, args2, dev, log=quiet)
    check("no val/test split and a 1-sample tail batch do not crash",
          r2["val"] is None and r2["test"] is None and any("NO unseen-person" in w for w in r2["warnings"]))

    bad = dict(data)
    bad["split"] = data["split"].copy()
    bad["split"][np.flatnonzero(data["person"] == "p0")[0]] = "test"
    try:
        train(bad, args2, dev, log=quiet)
        check("person in two splits raises", False)
    except RuntimeError:
        check("person in two splits raises", True)

    try:
        train({**data, "crops": data["crops"].astype(np.float32)}, args2, dev, log=quiet)
        check("float crops raise", False)
    except ValueError:
        check("float crops raise", True)

    try:
        load_crops_dataset(Path(tempfile.gettempdir()) / "definitely_missing_dataset.npz")
        check("missing dataset gives a clear error", False)
    except FileNotFoundError:
        check("missing dataset gives a clear error", True)
    return all(results)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.self_test:
        print("Synthetic checks (CPU, about a minute):")
        return 0 if _synthetic_checks() else 1
    try:
        device = _pick_device(args.device)
        data = load_crops_dataset(args.data)
        result = train(data, args, device)
        save_checkpoint(args.out_model, result["model"], result["class_names"], args)
        report = write_metrics(args.out_metrics, result, args.out_model, args)
    except (RuntimeError, ValueError, FileNotFoundError) as e:
        print(f"ERROR: {e}")
        return 1

    print(f"\nBest epoch {result['best_epoch']} | {report['params']:,} params | "
          f"{report['checkpoint_mb']:.1f} MB | CPU {report['latency_cpu_ms']['mean']:.1f} ms/crop")
    for name in ("val", "test"):
        m = result[name]
        print(f"{name:5s}: " + (f"acc {m['accuracy']:.3f}  macro-F1 {m['macro_f1']:.3f}  (n={m['n']})" if m else "none"))
    print(f"Saved {args.out_model} and {args.out_metrics}")
    return 0


if __name__ == "__main__":
    sys.exit(main())