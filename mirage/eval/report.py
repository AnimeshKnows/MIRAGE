"""Aggregate evaluation numbers into a single report (dict / Markdown / JSON).

`check_data_warnings` mirrors the data-integrity guards in
`ml/scripts/prepare_dataset.py` and `ml/scripts/train_cnn.py` so that numbers
from a single person, empty val/test splits, or classes absent from training are
flagged as unusable instead of being reported as results.

Self-test:  python -m mirage.eval.report
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

SPLITS = ("train", "val", "test")


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _people(values: Any) -> Optional[set[str]]:
    """Extract a set of person names from a sequence of strings, if that is what `values` is."""
    if isinstance(values, (str, bytes, Mapping)) or not isinstance(values, Sequence):
        return None
    if not values or not all(isinstance(v, (str, bytes)) for v in values):
        return None
    return {v.decode() if isinstance(v, bytes) else str(v) for v in values}


def _split_size(splits: Mapping[str, Any], name: str) -> int:
    value = splits.get(name)
    if value is None:
        return 0
    if _is_number(value):
        return int(value)
    try:
        return len(value)
    except TypeError:
        return 1 if value else 0


def _train_class_counts(dataset_meta: Mapping[str, Any]) -> Optional[Dict[str, int]]:
    """Find per-class training counts in dataset_meta, if recorded."""
    names = dataset_meta.get("class_names")
    raw = None
    for key in ("train_class_counts", "train_counts"):
        if key in dataset_meta:
            raw = dataset_meta[key]
            break
    if raw is None and isinstance(dataset_meta.get("class_counts"), Mapping):
        raw = dataset_meta["class_counts"].get("train")
    if raw is None and isinstance(dataset_meta.get("counts"), Mapping):
        raw = dataset_meta["counts"].get("train")
    if raw is None:
        return None
    if isinstance(raw, Mapping):
        return {str(k): int(v) for k, v in raw.items()}
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        if names is None or len(names) != len(raw):
            return None
        return {str(k): int(v) for k, v in zip(names, raw)}
    return None


def check_data_warnings(dataset_meta: Mapping[str, Any], splits: Mapping[str, Any]) -> List[str]:
    """Return explicit warnings when the dataset cannot support honest results.

    Covers a single person (no unseen-person evaluation), empty val/test splits,
    every person being in train, and classes with zero training samples.
    `splits` maps split name to a list of people or a sample count, as in
    `data/processed/dataset.npz`'s `meta["splits"]`.
    """
    dataset_meta = dataset_meta or {}
    splits = splits if splits else (dataset_meta.get("splits") or {})
    warnings: List[str] = []

    all_people = _people(dataset_meta.get("people"))
    if all_people is None:
        all_people = set()
        for name in SPLITS:
            all_people |= _people(splits.get(name)) or set()
    n_people = dataset_meta.get("n_people")
    if n_people is not None and not all_people:
        n_people = int(n_people)
    else:
        n_people = len(all_people)

    if n_people == 1:
        warnings.append(
            "only one person recorded: everything is train, so there is NO unseen-person "
            "test set. Do not report accuracy from this split."
        )

    if _split_size(splits, "val") == 0:
        warnings.append("no validation split: all epochs run and the LAST weights are kept (no early stopping).")
    if _split_size(splits, "test") == 0:
        warnings.append("no test split: no held-out accuracy is reported.")

    train_people = _people(splits.get("train"))
    if all_people and train_people and train_people == all_people and n_people > 1:
        warnings.append("every person is in train: there is NO unseen-person evaluation. "
                        "Do not report these numbers.")

    counts = _train_class_counts(dataset_meta)
    if counts is not None:
        absent = [name for name, count in counts.items() if count == 0]
        if absent:
            warnings.append(f"classes with no training samples: {absent}")
    return warnings


def _flatten(value: Any, prefix: str = "", out: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Flatten nested mappings into dotted scalar rows for Markdown rendering."""
    out = {} if out is None else out
    if isinstance(value, Mapping):
        for k in sorted(value, key=str):
            key = f"{prefix}.{k}" if prefix else str(k)
            _flatten(value[k], key, out)
    elif isinstance(value, (list, tuple)) and value and all(not isinstance(x, (Mapping, list, tuple)) for x in value):
        out[prefix] = ", ".join(str(x) for x in value)
    else:
        out[prefix] = value
    return out


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4g}"
    if isinstance(value, (list, tuple, Mapping)):
        return json.dumps(value, sort_keys=True, default=str)
    return str(value)


@dataclass
class EvaluationReport:
    """Optional evaluation sections plus warnings about data validity."""

    title: str = "MIRAGE evaluation report"
    model_metrics: Optional[Dict[str, Any]] = None
    false_triggers: Optional[Dict[str, Any]] = None
    latency: Optional[Dict[str, Any]] = None
    model_size: Optional[Dict[str, Any]] = None
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Plain JSON-serializable dictionary of all present sections."""
        return {
            "title": self.title,
            "model_metrics": None if self.model_metrics is None else dict(self.model_metrics),
            "false_triggers": None if self.false_triggers is None else dict(self.false_triggers),
            "latency": None if self.latency is None else dict(self.latency),
            "model_size": None if self.model_size is None else dict(self.model_size),
            "warnings": list(self.warnings),
        }

    def to_markdown(self) -> str:
        """Human-readable Markdown with one table per present section."""
        lines = [f"# {self.title}", ""]
        sections = (
            ("Model metrics", self.model_metrics),
            ("False triggers", self.false_triggers),
            ("Latency", self.latency),
            ("Model size", self.model_size),
        )
        for heading, section in sections:
            lines += [f"## {heading}", ""]
            if not section:
                lines += ["- none", ""]
                continue
            rows = _flatten(section)
            lines += ["| Metric | Value |", "| --- | --- |"]
            for key, value in rows.items():
                cell = _fmt(value).replace("|", "\\|")
                lines.append(f"| {key} | {cell} |")
            lines.append("")
        lines += ["## Warnings", ""]
        if self.warnings:
            lines += [f"- {w}" for w in self.warnings]
        else:
            lines += ["- none"]
        return "\n".join(lines) + "\n"

    def to_json(self, path: str | Path) -> Path:
        """Write the report atomically (via a `.tmp` sibling) and return its path."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True, default=str) + "\n",
                       encoding="utf-8")
        tmp.replace(path)
        return path

    def print_summary(self) -> None:
        """Print the Markdown report using `rich` when present, plain text otherwise."""
        text = self.to_markdown()
        try:
            from rich.console import Console
            from rich.markdown import Markdown
        except ImportError:
            print(text)
            return
        Console().print(Markdown(text))


# ---- self-test ----------------------------------------------------------------
def _synthetic_checks() -> bool:
    import contextlib
    import io
    import tempfile

    results: list[bool] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")

    good_meta = {"class_names": ["point", "pinch", "fist", "palm", "idle"],
                 "train_class_counts": {"point": 10, "pinch": 10, "fist": 10, "palm": 10, "idle": 10},
                 "n_people": 6}
    good_splits = {"train": ["a", "b", "c", "d"], "val": ["e"], "test": ["f"]}
    check("valid multi-person dataset has no warnings", check_data_warnings(good_meta, good_splits) == [])

    w1 = check_data_warnings({"class_names": ["point", "pinch"], "train_class_counts": {"point": 0, "pinch": 5}},
                             {"train": ["solo"], "val": [], "test": []})
    check("single person, empty val/test, missing class are all flagged",
          any("one person" in w for w in w1) and any("no validation" in w for w in w1)
          and any("no test" in w for w in w1) and any("classes with no training samples" in w for w in w1),
          f"({len(w1)} warnings)")

    w2 = check_data_warnings({"people": ["a", "b"], "class_names": ["a", "b"],
                              "class_counts": {"train": [0, 3]}},
                             {"train": ["a", "b"], "val": ["a"], "test": ["b"]})
    check("every person in train is flagged", any("every person is in train" in w for w in w2)
          and any("classes with no training samples" in w for w in w2))

    rep = EvaluationReport(
        model_metrics={"test": {"accuracy": 0.91, "macro_f1": 0.89}},
        false_triggers={"false_triggers": 2, "rate_per_minute": 0.4},
        latency={"fps": 29.8, "total": {"p95": 41.2}},
        model_size={"checkpoint_mb": 6.2, "quantized_mb": 1.7},
        warnings=w1,
    )
    d = rep.to_dict()
    check("to_dict includes all sections", set(d) == {"title", "model_metrics", "false_triggers",
                                                     "latency", "model_size", "warnings"})
    md = rep.to_markdown()
    check("to_markdown renders sections and warnings",
          "## Model metrics" in md and "test.accuracy | 0.91" in md
          and "## False triggers" in md and "## Latency" in md and "## Model size" in md
          and any(w in md for w in w1))

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rep.print_summary()
    check("print_summary prints content", "MIRAGE evaluation" in buf.getvalue())

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "nested" / "report.json"
        rep.to_json(path)
        check("to_json writes valid JSON atomically",
              path.exists() and json.loads(path.read_text(encoding="utf-8")) == d
              and not list(path.parent.glob("*.tmp")))
    return all(results)


if __name__ == "__main__":
    print("Synthetic checks:")
    sys.exit(0 if _synthetic_checks() else 1)
