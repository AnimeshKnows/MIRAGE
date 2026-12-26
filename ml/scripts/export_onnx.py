"""Export the trained MLP to ONNX (fp32 + int8) for in-browser or onnxruntime inference.

Reads   models/base/mlp.pt                 (ml/scripts/train_mlp.py)
        data/processed/dataset.npz         (optional, used for parity checks on real samples)
Writes  models/base/mlp.onnx               fp32, input "features" (N, 63) -> "logits" (N, 5), "embedding" (N, 64)
        models/base/mlp.int8.onnx          dynamic int8 weights (skipped with --no-quantize)
        models/base/mlp.meta.json          class names, shapes, output names, opset (read by the runtime)
        results/export_report.json         sizes, parity errors, int8 agreement, latency

Standardization is inside the graph, so the runtime feeds raw normalized features (63 floats).
Softmax is NOT in the graph: apply it on the logits (personalize.py expects probabilities).
Note: *.onnx is in .gitignore. Re-export after retraining; do not commit the files.

Run from the project root:
    python -m ml.scripts.export_onnx
    python -m ml.scripts.export_onnx --no-quantize
    python -m ml.scripts.export_onnx --self-test
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from torch import nn

from ml.scripts.prepare_dataset import load_dataset
from ml.scripts.train_mlp import DEFAULT_CONFIG, ROOT, GestureMLP, load_checkpoint, load_config

FP32_TOL = 1e-4          # max abs logit difference allowed between PyTorch and onnxruntime fp32
INT8_MIN_AGREEMENT = 0.98  # warn below this argmax agreement with fp32
INPUT_NAME, OUTPUT_NAMES = "features", ["logits", "embedding"]


class ExportNet(nn.Module):
    """Wraps GestureMLP so one forward returns (logits, embedding)."""

    def __init__(self, model: GestureMLP) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor):
        emb = self.model.embed(x)
        return self.model.head(emb), emb


def _require_runtime():
    try:
        import onnx
        import onnxruntime as ort
    except ImportError as e:
        raise RuntimeError(f"{e.name} is not installed. Run: pip install -r requirements-train.txt") from e
    return onnx, ort


def export_fp32(model: GestureMLP, path: Path, in_dim: int, opset: int) -> None:
    onnx, _ = _require_runtime()
    net = ExportNet(model).eval().cpu()
    dummy = torch.zeros(1, in_dim)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.onnx")
    kwargs = dict(input_names=[INPUT_NAME], output_names=OUTPUT_NAMES, opset_version=opset,
                  dynamic_axes={INPUT_NAME: {0: "batch"}, "logits": {0: "batch"}, "embedding": {0: "batch"}})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            torch.onnx.export(net, (dummy,), str(tmp), dynamo=False, **kwargs)   # legacy exporter, no onnxscript needed
        except TypeError:                                                         # older torch has no `dynamo` argument
            torch.onnx.export(net, (dummy,), str(tmp), **kwargs)
    onnx.checker.check_model(onnx.load(str(tmp)))
    tmp.replace(path)


def quantize_int8(src: Path, dst: Path) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic
    tmp = dst.with_name(dst.stem + ".tmp.onnx")
    root = logging.getLogger()
    prev = root.level
    root.setLevel(logging.ERROR)                     # silence the "run pre-processing" advisory
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            quantize_dynamic(str(src), str(tmp), weight_type=QuantType.QInt8)
    finally:
        root.setLevel(prev)
    tmp.replace(dst)


def _session(path: Path):
    _, ort = _require_runtime()
    so = ort.SessionOptions()
    so.log_severity_level = 3
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def run_onnx(sess, X: np.ndarray, bs: int = 2048) -> Dict[str, np.ndarray]:
    outs: Dict[str, List[np.ndarray]] = {n: [] for n in OUTPUT_NAMES}
    for i in range(0, len(X), bs):
        res = sess.run(OUTPUT_NAMES, {INPUT_NAME: X[i:i + bs].astype(np.float32)})
        for n, r in zip(OUTPUT_NAMES, res):
            outs[n].append(r)
    return {n: np.concatenate(v) for n, v in outs.items()}


def latency_ms(sess, in_dim: int, n: int = 500) -> float:
    x = np.random.default_rng(0).normal(size=(1, in_dim)).astype(np.float32)
    for _ in range(50):
        sess.run(OUTPUT_NAMES, {INPUT_NAME: x})
    t = time.perf_counter()
    for _ in range(n):
        sess.run(OUTPUT_NAMES, {INPUT_NAME: x})
    return (time.perf_counter() - t) / n * 1000.0


def parity_samples(model: GestureMLP, dataset_path: Optional[Path], n: int = 2000, seed: int = 0):
    """Real samples if a dataset exists, otherwise random inputs around the training mean. Returns (X, y_or_None, source)."""
    if dataset_path is not None and Path(dataset_path).exists():
        ds = load_dataset(Path(dataset_path))
        test = ds["split"] == "test"
        use = test if test.any() else np.ones(len(ds["y"]), dtype=bool)
        X, y = ds["X"][use].astype(np.float32), ds["y"][use]
        if len(X) > n:
            idx = np.random.default_rng(seed).choice(len(X), n, replace=False)
            X, y = X[idx], y[idx]
        return X, y, ("dataset test split" if test.any() else "dataset (no test split, all people)")
    rng = np.random.default_rng(seed)
    mean, std = model.mean.numpy(), model.std.numpy()
    return (mean + rng.normal(size=(n, len(mean))) * std).astype(np.float32), None, "random inputs (no dataset)"


def export(model_path: Path, out_dir: Path, results_dir: Path, opset: int, quantize: bool,
           dataset_path: Optional[Path] = None) -> Dict[str, Any]:
    """Export, verify and report. Raises RuntimeError on a failed parity check."""
    model, ck = load_checkpoint(model_path)
    in_dim = int(ck["in_dim"])
    stem = Path(model_path).stem
    fp32_path, int8_path = out_dir / f"{stem}.onnx", out_dir / f"{stem}.int8.onnx"
    meta_path = out_dir / f"{stem}.meta.json"

    export_fp32(model, fp32_path, in_dim, opset)
    sess = _session(fp32_path)

    X, y, source = parity_samples(model, dataset_path)
    with torch.no_grad():
        emb_t = model.embed(torch.as_tensor(X))
        logits_t = model.head(emb_t).numpy()
        emb_t = emb_t.numpy()
    out = run_onnx(sess, X)
    d_logits = float(np.abs(out["logits"] - logits_t).max())
    d_emb = float(np.abs(out["embedding"] - emb_t).max())
    if max(d_logits, d_emb) > FP32_TOL:
        raise RuntimeError(f"fp32 ONNX differs from PyTorch (logits {d_logits:.2e}, embedding {d_emb:.2e}, tol {FP32_TOL:.0e})")

    one = sess.run(OUTPUT_NAMES, {INPUT_NAME: X[:1]})
    seven = sess.run(OUTPUT_NAMES, {INPUT_NAME: X[:7]})
    if one[0].shape != (1, len(ck["class_names"])) or seven[0].shape[0] != 7 or one[1].shape[1] != model.embed_dim:
        raise RuntimeError("dynamic batch axis or output shapes are wrong in the exported graph")

    report: Dict[str, Any] = {
        "model": str(model_path), "opset": opset, "parity_source": source, "parity_n": int(len(X)),
        "fp32": {"path": str(fp32_path), "size_kb": fp32_path.stat().st_size / 1024,
                 "max_abs_logit_diff_vs_torch": d_logits, "max_abs_embedding_diff_vs_torch": d_emb,
                 "latency_ms_cpu": latency_ms(sess, in_dim)},
        "warnings": [],
    }
    pred32 = out["logits"].argmax(1)
    if y is not None:
        report["fp32"]["accuracy_on_parity_samples"] = float((pred32 == y).mean())

    if quantize:
        try:
            quantize_int8(fp32_path, int8_path)
            qs = _session(int8_path)
            qo = run_onnx(qs, X)
            agree = float((qo["logits"].argmax(1) == pred32).mean())
            report["int8"] = {"path": str(int8_path), "size_kb": int8_path.stat().st_size / 1024,
                              "argmax_agreement_with_fp32": agree,
                              "max_abs_logit_diff_vs_fp32": float(np.abs(qo["logits"] - out["logits"]).max()),
                              "latency_ms_cpu": latency_ms(qs, in_dim)}
            if y is not None:
                report["int8"]["accuracy_on_parity_samples"] = float((qo["logits"].argmax(1) == y).mean())
            if agree < INT8_MIN_AGREEMENT:
                report["warnings"].append(f"int8 agrees with fp32 on only {agree:.1%} of samples; ship the fp32 model")
        except Exception as e:                       # quantization is optional, fp32 export already succeeded
            report["int8"] = None
            report["warnings"].append(f"int8 quantization skipped: {e}")
    else:
        report["int8"] = None

    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"class_names": ck["class_names"], "feature_dim": in_dim, "embedding_dim": int(model.embed_dim),
            "input": INPUT_NAME, "outputs": OUTPUT_NAMES, "softmax_in_graph": False, "opset": opset,
            "files": {"fp32": fp32_path.name, "int8": int8_path.name if report["int8"] else None}}
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "export_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def print_report(r: Dict[str, Any]) -> None:
    f = r["fp32"]
    print(f"parity samples: {r['parity_n']} ({r['parity_source']})")
    print(f"fp32: {f['size_kb']:.1f} KB | max |logit diff| vs torch {f['max_abs_logit_diff_vs_torch']:.2e} | "
          f"onnxruntime CPU {f['latency_ms_cpu']:.3f} ms/sample")
    if r["int8"]:
        q = r["int8"]
        print(f"int8: {q['size_kb']:.1f} KB | argmax agreement with fp32 {q['argmax_agreement_with_fp32']:.1%} | "
              f"max |logit diff| {q['max_abs_logit_diff_vs_fp32']:.3f} | {q['latency_ms_cpu']:.3f} ms/sample")
    for w in r["warnings"]:
        print(f"WARNING: {w}")


# ---- self-test ----------------------------------------------------------------
def _synthetic_checks() -> bool:
    from ml.scripts.evaluate import _write_dataset
    from ml.scripts.train_mlp import _fake_dataset, save_checkpoint, train

    results: List[bool] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")

    cfg = load_config(DEFAULT_CONFIG)
    cfg["mlp"]["epochs"] = 10
    ds = _fake_dataset(np.random.default_rng(0), ["a", "b", "c", "d", "e"])
    model, _ = train(ds, cfg, seed=0, quiet=True, device=torch.device("cpu"))

    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        save_checkpoint(model, d / "mlp.pt", ds, cfg, 0, {})
        _write_dataset(d / "ds.npz", ds)

        rep = export(d / "mlp.pt", d / "out", d / "res", 17, True, d / "ds.npz")
        check("fp32 matches PyTorch", rep["fp32"]["max_abs_logit_diff_vs_torch"] < FP32_TOL,
              f"({rep['fp32']['max_abs_logit_diff_vs_torch']:.1e})")
        check("embedding matches PyTorch", rep["fp32"]["max_abs_embedding_diff_vs_torch"] < FP32_TOL)
        check("parity uses the dataset test split", rep["parity_source"] == "dataset test split")
        check("int8 file written and smaller than fp32", rep["int8"] is not None and rep["int8"]["size_kb"] < rep["fp32"]["size_kb"],
              f"({rep['fp32']['size_kb']:.1f} -> {rep['int8']['size_kb']:.1f} KB)" if rep["int8"] else "")
        check("int8 agrees with fp32 on most samples", rep["int8"] is not None and rep["int8"]["argmax_agreement_with_fp32"] >= INT8_MIN_AGREEMENT,
              f"({rep['int8']['argmax_agreement_with_fp32']:.1%})" if rep["int8"] else "")

        meta = json.loads((d / "out" / "mlp.meta.json").read_text())
        check("meta has class names, dims and file names",
              meta["class_names"] == ds["class_names"] and meta["feature_dim"] == 63 and meta["embedding_dim"] == 64
              and meta["files"] == {"fp32": "mlp.onnx", "int8": "mlp.int8.onnx"})
        check("report json written", (d / "res" / "export_report.json").exists())
        check("no temp files left", not list((d / "out").glob("*.tmp.onnx")))

        sess = _session(d / "out" / "mlp.onnx")
        shapes = [sess.run(OUTPUT_NAMES, {INPUT_NAME: ds["X"][:n]})[0].shape for n in (1, 3, 50)]
        check("dynamic batch size works", shapes == [(1, 5), (3, 5), (50, 5)])
        raw = ds["X"][:20]                                  # un-standardized input: standardization must be inside the graph
        with torch.no_grad():
            ref = model(torch.as_tensor(raw)).numpy()
        check("standardization is inside the graph", np.allclose(sess.run(OUTPUT_NAMES, {INPUT_NAME: raw})[0], ref, atol=1e-4))

        rep2 = export(d / "mlp.pt", d / "out2", d / "res2", 17, False, None)
        check("--no-quantize skips int8 and meta says so",
              rep2["int8"] is None and not (d / "out2" / "mlp.int8.onnx").exists()
              and json.loads((d / "out2" / "mlp.meta.json").read_text())["files"]["int8"] is None)
        check("falls back to random inputs without a dataset", rep2["parity_source"].startswith("random"))

        try:
            export(d / "missing.pt", d / "o3", d / "r3", 17, False)
            check("missing checkpoint raises", False)
        except FileNotFoundError:
            check("missing checkpoint raises", True)
    return all(results)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Export the trained MLP to ONNX (fp32 and int8).")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--model", type=Path, default=None, help="checkpoint (default: models/base/mlp.pt)")
    ap.add_argument("--out-dir", type=Path, default=None, help="default: models/base")
    ap.add_argument("--no-quantize", action="store_true", help="skip the int8 copy")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        print("Synthetic checks:")
        try:
            return 0 if _synthetic_checks() else 1
        except RuntimeError as e:
            print(f"ERROR: {e}")
            return 1

    cfg = load_config(args.config)
    model_path = args.model or ROOT / cfg["mlp"]["out_dir"] / f"{cfg['mlp']['name']}.pt"
    out_dir = args.out_dir or ROOT / cfg["mlp"]["out_dir"]
    try:
        rep = export(model_path, out_dir, ROOT / cfg["eval"]["results_dir"], int(cfg["export"]["onnx_opset"]),
                     bool(cfg["export"]["quantize"]) and not args.no_quantize, ROOT / cfg["data"]["dataset"])
    except FileNotFoundError:
        print(f"ERROR: no model at {model_path}. Train first: python -m ml.scripts.train_mlp")
        return 1
    except RuntimeError as e:
        print(f"ERROR: {e}")
        return 1
    print_report(rep)
    print(f"Saved {out_dir / (model_path.stem + '.onnx')}" + (f", {out_dir / (model_path.stem + '.int8.onnx')}" if rep["int8"] else "")
          + f", {out_dir / (model_path.stem + '.meta.json')}, {ROOT / cfg['eval']['results_dir'] / 'export_report.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())