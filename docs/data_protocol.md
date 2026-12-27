# Data protocol

## Recording layout

`mirage.gesture.recorder` writes one `.npz` per gesture recording:

```text
data/raw/<person>/<lighting>_<camera>/<gesture>_<YYYYmmdd-HHMMSS>.npz
    X           (N, 63) float32     normalized landmarks (wrist origin, palm length 1, left mirrored)
    handedness  (N,)    str         "Left" / "Right"
    crops       (N,96,96,3) uint8   RGB hand crops, optional (omitted with --no-crops)
    meta        str (JSON)          person, lighting, camera, gesture, n_samples, fps, class_order, ...
```

The folder is the person: **splits are made by person, never by frame.**
`data/raw/` is gitignored — do not publish raw recordings of other people without consent.

## Collection targets

- **People:** you plus at least 5 others (6 total) for the base model.
- **Gestures:** `point`, `pinch`, `fist`, `palm`, `idle` (100+ samples per class per person for the base dataset; 15–20 samples per gesture for per-user personalization).
- **Conditions:** 2–3 lighting conditions and 2 camera positions per person.
- **`idle` class:** resting hand, half-open transitions, partial hands — this class controls false triggers and must be labeled carefully.
- **Spacing:** `SampleCollector` enforces `min_interval_s` (default 0.2 s) so consecutive frames are not duplicates.

## Splitting and evaluation

`ml/scripts/prepare_dataset.py` assigns whole people to train/val/test (20% test,
15% val for >= 4 people, or explicit `--test-people` / `--val-people`). It warns
loudly when there is only one person or a missing class. Headline metrics must
come from the `test` split (unseen people) only; `evaluate.py` additionally
reports a cluster bootstrap over people, per-lighting breakdown, and idle errors
(idle shown as a gesture; gesture swallowed as idle). Real false-triggers-per-minute
comes from running the full state machine with `mirage.eval.false_triggers`.

## Current state (not reportable)

Only one person (`animesh`), two lighting conditions (`bright`, `dim`), one camera
position (`front`). `dataset.npz` has 20 samples (fist/palm only);
`dataset_crops.npz` has 700 samples with `point` missing. Everything is in train;
there is no unseen-person evaluation.
