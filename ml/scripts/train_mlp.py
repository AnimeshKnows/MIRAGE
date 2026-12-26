"""Train the landmark MLP (Model A): 63 normalized landmark features -> 5 gesture classes.

Reads   data/processed/dataset.npz        (ml/scripts/prepare_dataset.py, split by PERSON)
Config  ml/configs/base.yaml              (section `mlp`)
Writes  models/base/mlp.pt                weights + normalization + class names + metrics
        results/mlp_metrics.json          val/test accuracy, macro-F1, per-class, confusion, size, latency
        results/mlp_confusion.png         (only if matplotlib is installed)

The last hidden layer (64-d) is the embedding that gesture/personalize.py uses for prototypes.
Input standardization lives inside the model, so export_onnx.py can feed raw normalized features.

Run from the project root:
    python -m ml.scripts.train_mlp
    python -m ml.scripts.train_mlp --epochs 50 --seed 1
    python -m ml.scripts.train_mlp --self-test
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import yaml
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch import nn

from ml.scripts.prepare_dataset import load_dataset

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "ml" / "configs" / "base.yaml"
_EPS = 1e-8
WRIST, MIDDLE_MCP = 0, 9


# ---- model --------------------------------------------------------------------
class GestureMLP(nn.Module):
    """Standardize -> [Linear, BatchNorm, ReLU, Dropout] x N -> Linear. embed() returns the last hidden layer."""

    def __init__(self, in_dim: int, hidden: Sequence[int], n_classes: int, dropout: float = 0.2) -> None:
        super().__init__()
        if not hidden:
            raise ValueError("hidden must have at least one layer")
        self.register_buffer("mean", torch.zeros(in_dim))
        self.register_buffer("std", torch.ones(in_dim))
        layers: List[nn.Module] = []
        d = in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(d, n_classes)
        self.embed_dim = d

    def set_normalization(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.std.copy_(torch.as_tensor(np.maximum(std, 1e-3), dtype=torch.float32))

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return self.body((x - self.mean) / self.std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(x))


# ---- augmentation (torch twin of mirage.gesture.personalize.augment) -----------
def _rotations(angles: torch.Tensor) -> torch.Tensor:
    """(N, 3) radians about x, y, z -> (N, 3, 3)."""
    cx, cy, cz = torch.cos(angles).unbind(1)
    sx, sy, sz = torch.sin(angles).unbind(1)
    one, zero = torch.ones_like(cx), torch.zeros_like(cx)
    rx = torch.stack([one, zero, zero, zero, cx, -sx, zero, sx, cx], 1).view(-1, 3, 3)
    ry = torch.stack([cy, zero, sy, zero, one, zero, -sy, zero, cy], 1).view(-1, 3, 3)
    rz = torch.stack([cz, -sz, zero, sz, cz, zero, zero, zero, one], 1).view(-1, 3, 3)
    return rz @ ry @ rx


def augment_batch(x: torch.Tensor, max_deg: float, noise: float, prob: float,
                  gen: Optional[torch.Generator] = None) -> torch.Tensor:
    """Small random rotation + noise on (N, 63) features, then wrist to origin and palm length back to 1."""
    n = x.shape[0]
    pts = x.view(n, 21, 3)
    ang = (torch.rand(n, 3, generator=gen, device=x.device) * 2 - 1) * np.deg2rad(max_deg)
    pts = torch.einsum("nij,nkj->nki", _rotations(ang), pts)
    pts = pts + torch.randn(pts.shape, generator=gen, device=x.device) * noise
    pts = pts - pts[:, WRIST:WRIST + 1, :]
    palm = pts[:, MIDDLE_MCP, :].norm(dim=1).clamp_min(_EPS)
    pts = (pts / palm[:, None, None]).reshape(n, 63)
    keep = (torch.rand(n, 1, generator=gen, device=x.device) < prob)
    return torch.where(keep, pts, x)


# ---- helpers ------------------------------------------------------------------
def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def class_weights_from(y: np.ndarray, n_classes: int) -> np.ndarray:
    """Inverse-frequency weights, mean 1 over present classes. Missing classes get weight 1."""
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    w = np.ones(n_classes)
    present = counts > 0
    w[present] = counts[present].sum() / (present.sum() * counts[present])
    w[present] /= w[present].mean()
    return w.astype(np.float32)


@torch.no_grad()
def predict_logits(model: nn.Module, X: np.ndarray, device: torch.device, bs: int = 2048) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        xb = torch.as_tensor(X[i:i + bs], dtype=torch.float32, device=device)
        out.append(model(xb).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, model.head.out_features), dtype=np.float32)


def score(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> Dict[str, Any]:
    """Accuracy, macro-F1 (over classes present in y_true), per-class recall, confusion matrix."""
    labels_present = sorted(set(int(v) for v in y_true))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
    recall = [float(cm[i, i] / cm[i].sum()) if cm[i].sum() else None for i in range(n_classes)]
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels_present, average="macro", zero_division=0)),
        "per_class_recall": recall,
        "confusion": cm.tolist(),
    }


def latency_ms(model: nn.Module, in_dim: int, device: torch.device, n: int = 300) -> float:
    """Mean single-sample forward time on CPU, the case that matters per frame."""
    m = copy.deepcopy(model).to("cpu").eval()
    x = torch.randn(1, in_dim)
    with torch.no_grad():
        for _ in range(30):
            m(x)
        t = time.perf_counter()
        for _ in range(n):
            m(x)
    return (time.perf_counter() - t) / n * 1000.0


def save_confusion_png(cm: np.ndarray, names: Sequence[str], path: Path, title: str) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    cmn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(cmn, vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                    color="white" if cmn[i, j] > 0.5 else "black", fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


# ---- training -----------------------------------------------------------------
def train(ds: Dict[str, Any], cfg: Dict[str, Any], seed: int, quiet: bool = False,
          device: Optional[torch.device] = None) -> Tuple[GestureMLP, Dict[str, Any]]:
    """Train on the train split, early stop on val macro-F1. Returns (best model, info)."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mc = cfg["mlp"]
    names: List[str] = ds["class_names"]
    n_classes, in_dim = len(names), int(cfg["data"]["feature_dim"])
    X, y, split = ds["X"].astype(np.float32), ds["y"].astype(np.int64), ds["split"]
    if X.shape[1] != in_dim:
        raise ValueError(f"dataset has {X.shape[1]} features, config says {in_dim}")

    tr, va = split == "train", split == "val"
    if not tr.any():
        raise RuntimeError("no train samples; check the split in prepare_dataset")
    warns: List[str] = []
    has_val = bool(va.any())
    if not has_val:
        warns.append("no validation split: training for the full epoch budget and keeping the LAST epoch. "
                     "Record more people (4+) so val and test are unseen people.")

    set_seed(seed)
    Xtr, ytr = X[tr], y[tr]
    model = GestureMLP(in_dim, mc["hidden"], n_classes, float(mc["dropout"])).to(device)
    model.set_normalization(Xtr.mean(axis=0), Xtr.std(axis=0))

    cw = None
    if mc.get("class_weights") == "auto":
        cw = torch.as_tensor(class_weights_from(ytr, n_classes), device=device)
    loss_fn = nn.CrossEntropyLoss(weight=cw, label_smoothing=float(mc["label_smoothing"]))
    opt = torch.optim.AdamW(model.parameters(), lr=float(mc["lr"]), weight_decay=float(mc["weight_decay"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(mc["epochs"]))

    ag = mc["augment"]
    Xt = torch.as_tensor(Xtr, device=device)
    yt = torch.as_tensor(ytr, device=device)
    bs = int(mc["batch_size"])
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    best_f1, best_state, best_epoch, bad = -1.0, None, 0, 0
    history: List[Dict[str, float]] = []
    for epoch in range(1, int(mc["epochs"]) + 1):
        model.train()
        perm = torch.randperm(len(Xt), generator=gen, device=device)
        total, nb = 0.0, 0
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            if len(idx) < 2:          # BatchNorm cannot train on a single sample
                continue
            xb = augment_batch(Xt[idx], float(ag["max_rot_deg"]), float(ag["noise"]), float(ag["prob"]), gen)
            loss = loss_fn(model(xb), yt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.item())
            nb += 1
        sched.step()

        row = {"epoch": epoch, "train_loss": total / max(nb, 1)}
        if has_val:
            vp = predict_logits(model, X[va], device).argmax(1)
            s = score(y[va], vp, n_classes)
            row.update(val_acc=s["accuracy"], val_f1=s["macro_f1"])
            if s["macro_f1"] > best_f1 + 1e-6:
                best_f1, best_epoch, bad = s["macro_f1"], epoch, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                bad += 1
        history.append(row)
        if not quiet and (epoch == 1 or epoch % 10 == 0 or (has_val and bad == 0)):
            extra = f" val_acc {row['val_acc']:.3f} val_f1 {row['val_f1']:.3f}" if has_val else ""
            print(f"epoch {epoch:3d} loss {row['train_loss']:.4f}{extra}")
        if has_val and bad >= int(mc["patience"]):
            if not quiet:
                print(f"early stop at epoch {epoch} (best epoch {best_epoch}, val_f1 {best_f1:.3f})")
            break

    if has_val and best_state is not None:
        model.load_state_dict(best_state)
    else:
        best_epoch = history[-1]["epoch"]
    model.eval()
    return model, {"history": history, "best_epoch": best_epoch,
                   "best_val_f1": best_f1 if has_val else None, "warnings": warns}


def evaluate_splits(model: GestureMLP, ds: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    n_classes = len(ds["class_names"])
    for s in ("train", "val", "test"):
        m = ds["split"] == s
        if m.any():
            pred = predict_logits(model, ds["X"][m].astype(np.float32), device).argmax(1)
            out[s] = score(ds["y"][m], pred, n_classes)
    return out


def save_checkpoint(model: GestureMLP, path: Path, ds: Dict[str, Any], cfg: Dict[str, Any],
                    seed: int, metrics: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({
        "state_dict": model.state_dict(),
        "in_dim": int(cfg["data"]["feature_dim"]),
        "hidden": list(cfg["mlp"]["hidden"]),
        "dropout": float(cfg["mlp"]["dropout"]),
        "class_names": ds["class_names"],
        "seed": seed,
        "metrics": metrics,
    }, tmp)
    tmp.replace(path)


def load_checkpoint(path: Path, device: Optional[torch.device] = None) -> Tuple[GestureMLP, Dict[str, Any]]:
    """Used by evaluate.py, export_onnx.py and personalize_eval.py."""
    ck = torch.load(Path(path), map_location=device or "cpu", weights_only=False)
    model = GestureMLP(ck["in_dim"], ck["hidden"], len(ck["class_names"]), ck["dropout"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck


def run(cfg: Dict[str, Any], seed: int, results_dir: Path, out_dir: Path) -> int:
    ds = load_dataset(ROOT / cfg["data"]["dataset"])
    if ds["class_names"] != list(cfg["data"]["class_names"]):
        print(f"ERROR: dataset classes {ds['class_names']} differ from config {cfg['data']['class_names']}")
        return 1
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sp = ds["meta"]["splits"]
    print(f"device {device} | people train {sp['train']} val {sp['val']} test {sp['test']}")

    model, info = train(ds, cfg, seed, device=device)
    for w in info["warnings"]:
        print(f"WARNING: {w}")
    metrics = evaluate_splits(model, ds, device)

    names = ds["class_names"]
    params = sum(p.numel() for p in model.parameters())
    size_kb = params * 4 / 1024
    lat = latency_ms(model, int(cfg["data"]["feature_dim"]), device)
    print(f"\nparams {params} (~{size_kb:.1f} KB fp32) | single-sample CPU latency {lat:.3f} ms")
    for s, m in metrics.items():
        print(f"{s:5s} n={m['n']:5d} acc {m['accuracy']:.3f} macro-F1 {m['macro_f1']:.3f}")
    if "test" in metrics:
        print("\nTest confusion (rows true, cols predicted):", names)
        for n_, row in zip(names, metrics["test"]["confusion"]):
            print(f"  {n_:6s} {row}")
    else:
        print("\nNo test split: do not report accuracy from this run (see prepare_dataset warnings).")

    ckpt = out_dir / f"{cfg['mlp']['name']}.pt"
    save_checkpoint(model, ckpt, ds, cfg, seed, metrics)
    results_dir.mkdir(parents=True, exist_ok=True)
    report = {"seed": seed, "best_epoch": info["best_epoch"], "best_val_f1": info["best_val_f1"],
              "params": params, "size_kb_fp32": size_kb, "latency_ms_cpu": lat,
              "splits": sp, "class_names": names, "metrics": metrics, "history": info["history"]}
    (results_dir / "mlp_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if "test" in metrics and save_confusion_png(np.array(metrics["test"]["confusion"]), names,
                                                results_dir / "mlp_confusion.png", "MLP, unseen test people"):
        print(f"Saved {results_dir / 'mlp_confusion.png'}")
    print(f"Saved {ckpt}\nSaved {results_dir / 'mlp_metrics.json'}")
    return 0


# ---- self-test ----------------------------------------------------------------
def _fake_dataset(rng: np.random.Generator, people: Sequence[str], n_per: int = 60) -> Dict[str, Any]:
    """Class-specific hand-like clusters with per-person offsets, already in normalized form."""
    names = ["point", "pinch", "fist", "palm", "idle"]
    protos = rng.normal(0, 0.6, size=(5, 21, 3))
    Xs, ys, ps, sp = [], [], [], []
    split_of = {p: ("test" if i == 0 else "val" if i == 1 else "train") for i, p in enumerate(people)}
    for p in people:
        quirk = rng.normal(0, 0.03, size=(1, 21, 3))
        for c in range(5):
            pts = protos[c] + quirk + rng.normal(0, 0.05, size=(n_per, 21, 3))
            pts = pts - pts[:, 0:1, :]
            pts = pts / np.linalg.norm(pts[:, 9, :], axis=1)[:, None, None]
            Xs.append(pts.reshape(n_per, 63).astype(np.float32))
            ys += [c] * n_per
            ps += [p] * n_per
            sp += [split_of[p]] * n_per
    return {"X": np.concatenate(Xs), "y": np.array(ys, dtype=np.int64), "person": np.array(ps),
            "split": np.array(sp), "class_names": names,
            "meta": {"splits": {s: sorted(p for p, v in split_of.items() if v == s) for s in ("train", "val", "test")}}}


def _synthetic_checks() -> bool:
    results: List[bool] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")

    cfg = load_config(DEFAULT_CONFIG)
    cfg["mlp"]["epochs"] = 40
    cfg["mlp"]["patience"] = 8
    cpu = torch.device("cpu")
    rng = np.random.default_rng(0)
    ds = _fake_dataset(rng, ["a", "b", "c", "d", "e"])

    # augmentation keeps the normalization contract
    x = torch.as_tensor(ds["X"][:200])
    xa = augment_batch(x, 8.0, 0.01, 1.0, torch.Generator().manual_seed(0)).view(-1, 21, 3)
    check("augment keeps wrist at origin", bool(torch.allclose(xa[:, 0], torch.zeros(200, 3), atol=1e-5)))
    check("augment keeps palm length 1", bool(torch.allclose(xa[:, 9].norm(dim=1), torch.ones(200), atol=1e-4)))
    check("augment changes the data", float((xa.reshape(200, 63) - x).abs().mean()) > 1e-4)
    check("augment prob=0 is identity", bool(torch.equal(augment_batch(x, 8.0, 0.01, 0.0), x)))

    # class weights
    w = class_weights_from(np.array([0] * 90 + [1] * 10), 3)
    check("class weights favor the rare class, mean 1, missing class stays 1",
          w[1] > w[0] and abs(float(w[[0, 1]].mean()) - 1.0) < 1e-5 and abs(float(w[2]) - 1.0) < 1e-5)

    # training learns the synthetic task on unseen people
    m1, info = train(ds, cfg, seed=0, quiet=True, device=cpu)
    te = ds["split"] == "test"
    acc = float((predict_logits(m1, ds["X"][te], cpu).argmax(1) == ds["y"][te]).mean())
    check("learns synthetic task on unseen test person", acc > 0.9, f"(acc {acc:.3f}, best epoch {info['best_epoch']})")

    # determinism
    m2, _ = train(ds, cfg, seed=0, quiet=True, device=cpu)
    l1, l2 = predict_logits(m1, ds["X"][:50], cpu), predict_logits(m2, ds["X"][:50], cpu)
    check("same seed gives same weights", np.allclose(l1, l2, atol=1e-5))

    # checkpoint round trip, embedding shape, standardization is inside the model
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "m.pt"
        save_checkpoint(m1, p, ds, cfg, 0, {})
        m3, ck = load_checkpoint(p)
        check("checkpoint reload reproduces logits", np.allclose(l1, predict_logits(m3, ds["X"][:50], cpu), atol=1e-5))
        check("checkpoint keeps class names", ck["class_names"] == ds["class_names"])
        check("no temp file left", not list(Path(d).glob("*.tmp")))
    emb = m1.embed(torch.as_tensor(ds["X"][:7]))
    check("embedding is (N, 64)", tuple(emb.shape) == (7, 64))

    # no validation split: still trains, warns, keeps last epoch
    ds_nv = dict(ds)
    ds_nv["split"] = np.where(ds["split"] == "val", "train", ds["split"])
    cfg_nv = copy.deepcopy(cfg)
    cfg_nv["mlp"]["epochs"] = 3
    _, info_nv = train(ds_nv, cfg_nv, seed=0, quiet=True, device=cpu)
    check("no val split warns and uses last epoch", bool(info_nv["warnings"]) and info_nv["best_epoch"] == 3)

    # no train split fails loudly
    ds_nt = dict(ds)
    ds_nt["split"] = np.full(len(ds["y"]), "test")
    try:
        train(ds_nt, cfg, seed=0, quiet=True, device=cpu)
        check("empty train split raises", False)
    except RuntimeError:
        check("empty train split raises", True)

    # wrong feature dimension fails loudly
    ds_bad = dict(ds)
    ds_bad["X"] = ds["X"][:, :60]
    try:
        train(ds_bad, cfg, seed=0, quiet=True, device=cpu)
        check("wrong feature dim raises", False)
    except ValueError:
        check("wrong feature dim raises", True)

    # scoring handles a class missing from y_true
    s = score(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]), 5)
    check("score handles absent classes", s["per_class_recall"][4] is None and abs(s["accuracy"] - 0.75) < 1e-9)
    return all(results)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Train the landmark MLP gesture classifier.")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--epochs", type=int, default=None, help="override mlp.epochs")
    ap.add_argument("--seed", type=int, default=None, help="override seed")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        print("Synthetic checks:")
        return 0 if _synthetic_checks() else 1

    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg["mlp"]["epochs"] = args.epochs
    seed = args.seed if args.seed is not None else int(cfg["seed"])
    try:
        return run(cfg, seed, ROOT / cfg["eval"]["results_dir"], ROOT / cfg["mlp"]["out_dir"])
    except (RuntimeError, ValueError, FileNotFoundError) as e:
        print(f"ERROR: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())