"""Measure what per-user personalization buys, on people the base model never saw.

Reads   models/base/mlp.pt, data/processed/dataset.npz
Writes  results/personalize_eval.json      accuracy vs number of recorded samples, per method and per person
        results/personalize_curve.png      (only if matplotlib is installed)

Simulation of the app flow, per person:
  1. The person "records" k samples per gesture (k in 5, 10, 15, 20, random draws, repeated).
  2. Each method adapts using ONLY those samples, including its own held-out guard:
       base              the trained MLP, unchanged
       prototype_embed   mirage.gesture.personalize.PrototypePersonalizer on the MLP's 64-d embedding (the shipped method)
       prototype_raw     the same personalizer on raw landmarks (shows whether the embedding helps)
       finetune_head     last layer only, anchored to the base weights, with the same held-out guard
  3. Accuracy is measured on that person's OTHER samples, never on the recorded ones.

Evaluation split (no leakage between recorded and evaluated samples):
  cross-session  (person has 2+ lighting/camera sessions) record from one session, evaluate on the others.
                 Every session takes a turn as the recording session. This is the realistic case.
  same-session   (only one session) record from the first half of each gesture's frames, evaluate on the
                 second half. Frames are highly correlated, so this is OPTIMISTIC; the report says so.

Guarded numbers are what users get: when a method does not strictly beat the base model on its own
held-out samples it switches itself off, and the accuracy reported for that draw is the base model's.

Run from the project root:
    python -m ml.scripts.personalize_eval
    python -m ml.scripts.personalize_eval --people test --repeats 10 --counts 5 10 20
    python -m ml.scripts.personalize_eval --self-test
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from mirage.gesture.events import MODEL_CLASSES, NUM_MODEL_CLASSES
from mirage.gesture.personalize import PrototypePersonalizer, augment
from ml.scripts.prepare_dataset import load_dataset
from ml.scripts.train_mlp import DEFAULT_CONFIG, ROOT, GestureMLP, load_checkpoint, load_config

METHODS = ("prototype_embed", "prototype_raw", "finetune_head")
ALL_METHODS = ("base",) + METHODS
PEOPLE_CHOICES = ("unseen", "test", "val", "all")
FEATURE_DIM = 63

# last-layer fine-tuning settings (anchored to the base weights so 15 samples cannot wreck the model)
FT_STEPS, FT_LR, FT_L2, FT_N_AUG = 200, 0.05, 1e-3, 5
HOLDOUT_EVERY, MIN_PER_CLASS = 4, 5          # same values as PrototypePersonalizer


# ---- model helpers --------------------------------------------------------------
@torch.no_grad()
def embed(model: GestureMLP, X: np.ndarray) -> np.ndarray:
    return model.embed(torch.as_tensor(np.asarray(X, dtype=np.float32))).numpy()


@torch.no_grad()
def base_probs(model: GestureMLP, X: np.ndarray) -> np.ndarray:
    return torch.softmax(model(torch.as_tensor(np.asarray(X, dtype=np.float32))), dim=1).numpy()


class MlpGestureModel:
    """Adapter so the MLP satisfies mirage.gesture.model.GestureModel: (63,) -> (5,) probabilities."""

    def __init__(self, model: GestureMLP) -> None:
        self.model = model.eval()

    def predict(self, features: np.ndarray) -> np.ndarray:
        return base_probs(self.model, np.asarray(features, dtype=np.float32).reshape(1, -1))[0]


def prototype_probs(p: PrototypePersonalizer, base_p: np.ndarray, E_eval: np.ndarray) -> np.ndarray:
    """Vectorized twin of PrototypePersonalizer.predict for a whole evaluation set."""
    if not p.enabled or p.prototypes is None:
        return base_p
    proto_p = p._proto_probs(E_eval, p.prototypes, p.has_prototype)
    return (1.0 - p.alpha) * base_p + p.alpha * proto_p


def finetune_head(model: GestureMLP, X: np.ndarray, y: np.ndarray, seed: int) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Fine-tune only the last layer. Returns (W, b), or None when it should stay on the base model."""
    X, y = np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.int64)
    hold = np.zeros(len(y), dtype=bool)
    for c in range(NUM_MODEL_CLASSES):
        idx = np.flatnonzero(y == c)
        hold[idx[(np.arange(len(idx)) % HOLDOUT_EVERY) == HOLDOUT_EVERY - 1]] = True
    Xt, yt, Xh, yh = X[~hold], y[~hold], X[hold], y[hold]
    if len(yh) < 4 or not any((yt == c).sum() >= MIN_PER_CLASS for c in range(NUM_MODEL_CLASSES)):
        return None

    W0, b0 = model.head.weight.detach().clone(), model.head.bias.detach().clone()

    def fit(Xs: np.ndarray, ys: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(seed)
        E = torch.as_tensor(embed(model, augment(Xs, FT_N_AUG, rng)))
        t = torch.as_tensor(np.tile(ys, FT_N_AUG + 1))
        W, b = W0.clone().requires_grad_(True), b0.clone().requires_grad_(True)
        opt = torch.optim.Adam([W, b], lr=FT_LR)
        for _ in range(FT_STEPS):
            loss = F.cross_entropy(E @ W.T + b, t) + FT_L2 * (((W - W0) ** 2).sum() + ((b - b0) ** 2).sum())
            opt.zero_grad()
            loss.backward()
            opt.step()
        return W.detach(), b.detach()

    W, b = fit(Xt, yt)
    Eh = torch.as_tensor(embed(model, Xh))
    base_acc = float(((Eh @ W0.T + b0).argmax(1).numpy() == yh).mean())
    new_acc = float(((Eh @ W.T + b).argmax(1).numpy() == yh).mean())
    if new_acc <= base_acc + 1e-9:                     # must STRICTLY beat the base model, like the prototype guard
        return None
    return fit(X, y)


# ---- scenarios ------------------------------------------------------------------
def build_scenarios(ds: Dict[str, Any], person: str) -> Tuple[str, List[Dict[str, Any]], List[str]]:
    """Recording/evaluation index sets for one person. Returns (mode, scenarios, notes). Never overlapping."""
    y = ds["y"]
    idx = np.flatnonzero(ds["person"] == person)
    notes: List[str] = []
    if "lighting" in ds and "camera" in ds:
        sess = np.array([f"{l}|{c}" for l, c in zip(ds["lighting"][idx], ds["camera"][idx])])
    else:
        sess = np.full(len(idx), "all")
    sessions = sorted(set(sess))
    scenarios: List[Dict[str, Any]] = []

    if len(sessions) >= 2:
        mode = "cross-session"
        for s in sessions:
            rec, ev = idx[sess == s], idx[sess != s]
            if all((y[rec] == c).any() and (y[ev] == c).any() for c in range(NUM_MODEL_CLASSES)):
                scenarios.append({"name": s, "pool": {c: rec[y[rec] == c] for c in range(NUM_MODEL_CLASSES)}, "eval": ev})
            else:
                notes.append(f"{person}: session {s} skipped (a gesture is missing in the recording or evaluation part)")
    else:
        mode = "same-session"
        pool, ev_parts = {}, []
        for c in range(NUM_MODEL_CLASSES):
            ic = idx[y[idx] == c]
            if len(ic) < 2:
                notes.append(f"{person}: gesture {MODEL_CLASSES[c].value} has fewer than 2 samples")
                pool = {}
                break
            half = len(ic) // 2
            pool[c], ev = ic[:half], ic[half:]
            ev_parts.append(ev)
        if pool:
            scenarios.append({"name": sessions[0], "pool": pool, "eval": np.concatenate(ev_parts)})
    return mode, scenarios, notes


def run_scenario(model: GestureMLP, ds: Dict[str, Any], sc: Dict[str, Any], k: int, repeats: int,
                 seed_key: Sequence[int], methods: Sequence[str]) -> Dict[str, Any]:
    """Average accuracy over `repeats` random draws of k recorded samples per gesture."""
    X, y = ds["X"].astype(np.float32), ds["y"]
    ev = sc["eval"]
    Xe, ye = X[ev], y[ev]
    Ee = embed(model, Xe)
    bp = base_probs(model, Xe)
    base_acc = float((bp.argmax(1) == ye).mean())
    base = MlpGestureModel(model)
    emb_fn = lambda A: embed(model, A)  # noqa: E731

    acc = {m: [] for m in methods}
    enabled = {m: [] for m in methods}
    for r in range(repeats):
        rng = np.random.default_rng([*seed_key, k, r])
        pick = np.concatenate([rng.choice(sc["pool"][c], size=k, replace=False) for c in range(NUM_MODEL_CLASSES)])
        pick = pick[rng.permutation(len(pick))]
        Xr, yr = X[pick], y[pick]
        seed = int(rng.integers(0, 2**31 - 1))

        if "prototype_embed" in methods:
            p = PrototypePersonalizer(base, embedder=emb_fn, seed=seed)
            p.fit(Xr, yr)
            acc["prototype_embed"].append(float((prototype_probs(p, bp, Ee).argmax(1) == ye).mean()))
            enabled["prototype_embed"].append(float(p.enabled))
        if "prototype_raw" in methods:
            p = PrototypePersonalizer(base, seed=seed)
            p.fit(Xr, yr)
            acc["prototype_raw"].append(float((prototype_probs(p, bp, Xe).argmax(1) == ye).mean()))
            enabled["prototype_raw"].append(float(p.enabled))
        if "finetune_head" in methods:
            wb = finetune_head(model, Xr, yr, seed)
            if wb is None:
                acc["finetune_head"].append(base_acc)
                enabled["finetune_head"].append(0.0)
            else:
                logits = torch.as_tensor(Ee) @ wb[0].T + wb[1]
                acc["finetune_head"].append(float((logits.argmax(1).numpy() == ye).mean()))
                enabled["finetune_head"].append(1.0)
    return {"n_eval": int(len(ye)), "base": base_acc,
            **{m: {"accuracy": float(np.mean(acc[m])), "enabled_rate": float(np.mean(enabled[m]))} for m in methods}}


# ---- aggregation ----------------------------------------------------------------
def _mean_std(values: List[float]) -> Dict[str, Any]:
    a = np.asarray(values, dtype=np.float64)
    return {"mean": float(a.mean()), "std": float(a.std()) if len(a) > 1 else None,
            "min": float(a.min()), "max": float(a.max()), "n_people": int(len(a))}


def evaluate_people(model: GestureMLP, ds: Dict[str, Any], people: Sequence[str], counts: Sequence[int],
                    repeats: int, seed: int, methods: Sequence[str] = METHODS) -> Dict[str, Any]:
    """Full sweep. People-level numbers: each person counts once, however many frames they have."""
    per_person: Dict[str, Dict[str, Any]] = {}
    notes: List[str] = []
    for pi, person in enumerate(people):
        mode, scenarios, n = build_scenarios(ds, person)
        notes += n
        per_person[person] = {"mode": mode, "n_scenarios": len(scenarios), "by_k": {}}
        for k in counts:
            runs = []
            for si, sc in enumerate(scenarios):
                if all(len(sc["pool"][c]) >= k for c in range(NUM_MODEL_CLASSES)):
                    runs.append(run_scenario(model, ds, sc, k, repeats, (seed, pi, si), methods))
            if not runs:
                notes.append(f"{person}: k={k} skipped (fewer than {k} recorded samples for some gesture)")
                continue
            w = np.array([r["n_eval"] for r in runs], dtype=np.float64)
            w = w / w.sum()                                   # weight scenarios by evaluation size
            entry = {"n_runs": len(runs), "base": float(sum(wi * r["base"] for wi, r in zip(w, runs)))}
            for m in methods:
                entry[m] = {"accuracy": float(sum(wi * r[m]["accuracy"] for wi, r in zip(w, runs))),
                            "enabled_rate": float(sum(wi * r[m]["enabled_rate"] for wi, r in zip(w, runs)))}
            per_person[person]["by_k"][str(k)] = entry

    by_k: Dict[str, Any] = {}
    for k in counts:
        rows = {p: v["by_k"][str(k)] for p, v in per_person.items() if str(k) in v["by_k"]}
        if not rows:
            continue
        agg: Dict[str, Any] = {"people": sorted(rows), "base": _mean_std([r["base"] for r in rows.values()]), "methods": {}}
        for m in methods:
            accs = [r[m]["accuracy"] for r in rows.values()]
            deltas = [r[m]["accuracy"] - r["base"] for r in rows.values()]
            agg["methods"][m] = {
                "accuracy": _mean_std(accs), "delta_vs_base": _mean_std(deltas),
                "enabled_rate": float(np.mean([r[m]["enabled_rate"] for r in rows.values()])),
                "per_person": {p: r[m]["accuracy"] for p, r in rows.items()},
            }
        agg["per_person_base"] = {p: r["base"] for p, r in rows.items()}
        by_k[str(k)] = agg
    return {"by_k": by_k, "per_person": per_person, "notes": notes}


# ---- reporting ------------------------------------------------------------------
def _cell(d: Dict[str, Any]) -> str:
    return f"{d['mean']:.3f}" + (f" ±{d['std']:.3f}" if d["std"] is not None else "")


def print_report(res: Dict[str, Any], methods: Sequence[str]) -> None:
    print("\nAccuracy on the person's OTHER samples, mean over people (±std across people); 'on' = share of draws where the guard enabled it")
    print(f"{'k':>3s}  {'base':>13s}" + "".join(f"  {m:>22s}" for m in methods))
    for k, agg in res["by_k"].items():
        cells = ""
        for m in methods:
            md = agg["methods"][m]
            text = _cell(md["accuracy"]) + " (on {:.0%})".format(md["enabled_rate"])
            cells += "  " + text.rjust(22)
        print(f"{k:>3s}  {_cell(agg['base']):>13s}{cells}")
    print("\nPaired change vs base (mean over people):")
    for k, agg in res["by_k"].items():
        print(f"  k={k:>2s} " + "  ".join(f"{m} {agg['methods'][m]['delta_vs_base']['mean']:+.3f}" for m in methods)
              + f"   [people: {', '.join(agg['people'])}]")
    modes = sorted({v["mode"] for v in res["per_person"].values()})
    print("\nevaluation mode per person: " + ", ".join(f"{p}={v['mode']}" for p, v in res["per_person"].items()))
    if "same-session" in modes:
        print("WARNING: same-session people use a temporal split of one session; frames are correlated, so "
              "personalization gains there are optimistic. Record a second lighting or camera session for an honest number.")
    for n in res["notes"]:
        print(f"note: {n}")


def save_plot(res: Dict[str, Any], methods: Sequence[str], path: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    ks = [int(k) for k in res["by_k"]]
    if not ks:
        return False
    fig, ax = plt.subplots(figsize=(6, 4.2))
    series = {"base": [res["by_k"][str(k)]["base"] for k in ks]}
    series.update({m: [res["by_k"][str(k)]["methods"][m]["accuracy"] for k in ks] for m in methods})
    for name, vals in series.items():
        mean = np.array([v["mean"] for v in vals])
        std = np.array([v["std"] or 0.0 for v in vals])
        ax.errorbar(ks, mean, yerr=std, marker="o", capsize=3, label=name, linestyle="--" if name == "base" else "-")
    ax.set_xlabel("recorded samples per gesture")
    ax.set_ylabel("accuracy on other samples")
    ax.set_xticks(ks)
    ax.set_ylim(0, 1.02)
    ax.set_title("Personalization on unseen people (mean ± std across people)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


# ---- run ------------------------------------------------------------------------
def select_people(ds: Dict[str, Any], which: str) -> List[str]:
    if which == "all":
        mask = np.ones(len(ds["y"]), dtype=bool)
    elif which == "unseen":
        mask = np.isin(ds["split"], ["val", "test"])
    else:
        mask = ds["split"] == which
    return sorted(set(str(p) for p in ds["person"][mask]))


def run(model_path: Path, which: str, cfg: Dict[str, Any], counts: Optional[Sequence[int]] = None,
        repeats: Optional[int] = None, seed: Optional[int] = None, dataset_path: Optional[Path] = None,
        results_dir: Optional[Path] = None, plot: bool = True) -> int:
    if which not in PEOPLE_CHOICES:
        print(f"ERROR: --people must be one of {PEOPLE_CHOICES}")
        return 1
    model_path = Path(model_path)
    if not model_path.exists():
        print(f"ERROR: no model at {model_path}. Train first: python -m ml.scripts.train_mlp")
        return 1
    ds_path = Path(dataset_path) if dataset_path else ROOT / cfg["data"]["dataset"]
    if not ds_path.exists():
        print(f"ERROR: no dataset at {ds_path}. Build it first: python -m ml.scripts.prepare_dataset")
        return 1
    counts = sorted(set(int(c) for c in (counts or cfg["eval"]["personalize_sample_counts"])))
    repeats = int(repeats if repeats is not None else cfg["eval"]["personalize_repeats"])
    seed = int(seed if seed is not None else cfg.get("seed", 0))
    if repeats < 1 or not counts or counts[0] < 1:
        print("ERROR: need repeats >= 1 and sample counts >= 1")
        return 1

    ds = load_dataset(ds_path)
    model, ck = load_checkpoint(model_path)
    if ck["class_names"] != ds["class_names"] or ds["class_names"] != [g.value for g in MODEL_CLASSES]:
        print(f"ERROR: class order mismatch: model {ck['class_names']}, dataset {ds['class_names']}")
        return 1
    people = select_people(ds, which)
    if not people:
        print(f"ERROR: no people in the {which!r} group. Record more people so val/test exist "
              "(or run with --people all, which is optimistic because the base model trained on them).")
        return 1
    if which == "all":
        print("WARNING: 'all' includes people the base model trained on. Do NOT report these as unseen-person numbers.")
    if len(people) < 2:
        print(f"WARNING: only {len(people)} person in this group; no spread across people can be reported.")

    res = evaluate_people(model, ds, people, counts, repeats, seed)
    if not res["by_k"]:
        for n in res["notes"]:
            print(f"note: {n}")
        print("ERROR: nothing could be evaluated. Each person needs all 5 gestures with at least k samples to record from.")
        return 1
    print(f"people ({which}): {', '.join(people)} | counts {counts} | {repeats} draws each | seed {seed}")
    print_report(res, METHODS)

    out_dir = Path(results_dir) if results_dir else ROOT / cfg["eval"]["results_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    out = {"model": str(model_path), "people_group": which, "people": people, "counts": counts, "repeats": repeats,
           "seed": seed, "finetune": {"steps": FT_STEPS, "lr": FT_LR, "l2_anchor": FT_L2, "n_aug": FT_N_AUG},
           "methods": list(ALL_METHODS), **res}
    (out_dir / "personalize_eval.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_dir / 'personalize_eval.json'}")
    if plot and save_plot(res, METHODS, out_dir / "personalize_curve.png"):
        print(f"Saved {out_dir / 'personalize_curve.png'}")
    return 0


# ---- self-test ------------------------------------------------------------------
def _norm(pts: np.ndarray) -> np.ndarray:
    pts = pts - pts[:, 0:1, :]
    return (pts / np.linalg.norm(pts[:, 9, :], axis=1)[:, None, None]).reshape(len(pts), 63).astype(np.float32)


def _fake_ds(rng: np.random.Generator, sessions: Sequence[str] = ("bright", "dim"), n: int = 40) -> Dict[str, Any]:
    """People a-d train, e val (normal), f test (labels permuted: the base model is wrong on them)."""
    names = [g.value for g in MODEL_CLASSES]
    protos = rng.normal(0, 0.6, size=(5, 21, 3))
    people = ["a", "b", "c", "d", "e", "f"]
    split_of = {"a": "train", "b": "train", "c": "train", "d": "train", "e": "val", "f": "test"}
    Xs, ys, ps, sp, li = [], [], [], [], []
    for p in people:
        for s in sessions:
            for c in range(5):
                src = (c + 1) % 5 if p == "f" else c
                Xs.append(_norm(protos[src] + rng.normal(0, 0.05, size=(n, 21, 3))))
                ys += [c] * n
                ps += [p] * n
                sp += [split_of[p]] * n
                li += [s] * n
    N = len(ys)
    return {"X": np.concatenate(Xs), "y": np.array(ys, dtype=np.int64), "person": np.array(ps), "split": np.array(sp),
            "lighting": np.array(li), "camera": np.array(["front"] * N), "class_names": names,
            "meta": {"splits": {s: sorted(p for p, v in split_of.items() if v == s) for s in ("train", "val", "test")}}}


def _synthetic_checks() -> bool:
    from ml.scripts.evaluate import _write_dataset
    from ml.scripts.train_mlp import save_checkpoint, train

    results: List[bool] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")

    cfg = load_config(DEFAULT_CONFIG)
    cfg["mlp"]["epochs"] = 25
    ds = _fake_ds(np.random.default_rng(0))
    model, _ = train(ds, cfg, seed=0, quiet=True, device=torch.device("cpu"))

    # scenarios never overlap, and cross-session keeps sessions apart
    mode, scs, _ = build_scenarios(ds, "f")
    ok_disjoint = all(not set(ev["eval"]) & set(i for v in ev["pool"].values() for i in v) for ev in scs)
    sess_ok = all(set(ds["lighting"][sc["eval"]]) == {"bright", "dim"} - {sc["name"].split("|")[0]} for sc in scs)
    check("cross-session: recorded and evaluated samples are disjoint, sessions apart",
          mode == "cross-session" and len(scs) == 2 and ok_disjoint and sess_ok)
    ds1 = _fake_ds(np.random.default_rng(0), sessions=("bright",))
    mode1, scs1, _ = build_scenarios(ds1, "f")
    check("single session: temporal split, disjoint, both halves non-empty",
          mode1 == "same-session" and len(scs1) == 1
          and not set(scs1[0]["eval"]) & set(i for v in scs1[0]["pool"].values() for i in v)
          and all(len(v) > 0 for v in scs1[0]["pool"].values()) and len(scs1[0]["eval"]) > 0)

    # vectorized prototype path equals the shipped per-sample predict()
    sc = scs[0]
    rng = np.random.default_rng(1)
    pick = np.concatenate([rng.choice(sc["pool"][c], 10, replace=False) for c in range(5)])
    p = PrototypePersonalizer(MlpGestureModel(model), embedder=lambda A: embed(model, A), seed=3)
    rep = p.fit(ds["X"][pick], ds["y"][pick])
    Xe = ds["X"][sc["eval"][:30]]
    vec = prototype_probs(p, base_probs(model, Xe), embed(model, Xe))
    loop = np.stack([p.predict(x) for x in Xe])
    check("vectorized prototype probs equal PrototypePersonalizer.predict", np.allclose(vec, loop, atol=1e-5),
          f"(guard {'ON' if rep.enabled else 'OFF'})")

    # sweep
    res = evaluate_people(model, ds, ["e", "f"], [5, 10], repeats=3, seed=0)
    k10 = res["by_k"]["10"]
    base_f, proto_f = k10["per_person_base"]["f"], k10["methods"]["prototype_embed"]["per_person"]["f"]
    check("person with permuted gestures: base is wrong", base_f < 0.2, f"(base {base_f:.2f})")
    check("prototype personalization fixes that person", proto_f > 0.9, f"({proto_f:.2f})")
    ft_f = k10["methods"]["finetune_head"]["per_person"]["f"]
    check("last-layer fine-tuning improves that person", ft_f > base_f + 0.3, f"({base_f:.2f} -> {ft_f:.2f})")
    base_e = k10["per_person_base"]["e"]
    worst = min(k10["methods"][m]["per_person"]["e"] for m in METHODS)
    check("person the base already handles: guard prevents harm", worst >= base_e - 0.03,
          f"(base {base_e:.2f}, worst method {worst:.2f})")
    check("people-level stats present", k10["methods"]["prototype_embed"]["accuracy"]["n_people"] == 2
          and k10["methods"]["prototype_embed"]["accuracy"]["std"] is not None)

    res2 = evaluate_people(model, ds, ["e", "f"], [5, 10], repeats=3, seed=0)
    check("same seed gives identical results", json.dumps(res, sort_keys=True) == json.dumps(res2, sort_keys=True))

    skip = evaluate_people(model, ds, ["f"], [5, 500], repeats=1, seed=0)
    check("k larger than the recorded pool is skipped with a note",
          "500" not in skip["by_k"] and any("k=500 skipped" in n for n in skip["notes"]))

    miss = {**ds, "y": np.where((ds["person"] == "f") & (ds["y"] == 4), 3, ds["y"])}
    _, scs_m, notes_m = build_scenarios(miss, "f")
    check("person missing a gesture yields no scenarios and a note", scs_m == [] and bool(notes_m))

    # end to end
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        save_checkpoint(model, d / "mlp.pt", ds, cfg, 0, {})
        _write_dataset(d / "ds.npz", ds)
        with contextlib.redirect_stdout(io.StringIO()):
            rc = run(d / "mlp.pt", "unseen", cfg, [5, 10], 2, 0, d / "ds.npz", d / "res", plot=True)
            rc_model = run(d / "nope.pt", "unseen", cfg, dataset_path=d / "ds.npz", results_dir=d / "r2")
            rc_data = run(d / "mlp.pt", "unseen", cfg, dataset_path=d / "nope.npz", results_dir=d / "r2")
            rc_grp = run(d / "mlp.pt", "dev", cfg, dataset_path=d / "ds.npz", results_dir=d / "r2")
            rc_cnt = run(d / "mlp.pt", "unseen", cfg, [0], 2, 0, d / "ds.npz", d / "r2")
        check("run() succeeds and writes json", rc == 0 and (d / "res" / "personalize_eval.json").exists())
        out = json.loads((d / "res" / "personalize_eval.json").read_text())
        check("json lists people, counts and methods", out["people"] == ["e", "f"] and out["counts"] == [5, 10]
              and "prototype_embed" in out["methods"])
        check("error paths return 1", rc_model == 1 and rc_data == 1 and rc_grp == 1 and rc_cnt == 1)

        only_train = {**ds, "split": np.full(len(ds["y"]), "train")}
        only_train["meta"] = {"splits": {"train": sorted(set(ds["person"])), "val": [], "test": []}}
        _write_dataset(d / "ds_tr.npz", only_train)
        with contextlib.redirect_stdout(io.StringIO()):
            rc_none = run(d / "mlp.pt", "unseen", cfg, dataset_path=d / "ds_tr.npz", results_dir=d / "r3")
        check("no unseen people returns 1", rc_none == 1)
    return all(results)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate per-user personalization on unseen people.")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--model", type=Path, default=None, help="checkpoint (default: models/base/mlp.pt)")
    ap.add_argument("--people", choices=PEOPLE_CHOICES, default="unseen", help="unseen = val + test people")
    ap.add_argument("--counts", type=int, nargs="+", default=None, help="recorded samples per gesture, e.g. 5 10 15 20")
    ap.add_argument("--repeats", type=int, default=None, help="random draws per count")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        print("Synthetic checks:")
        return 0 if _synthetic_checks() else 1

    cfg = load_config(args.config)
    model_path = args.model or ROOT / cfg["mlp"]["out_dir"] / f"{cfg['mlp']['name']}.pt"
    try:
        return run(model_path, args.people, cfg, args.counts, args.repeats, args.seed, None, None, not args.no_plot)
    except (RuntimeError, ValueError) as e:
        print(f"ERROR: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())