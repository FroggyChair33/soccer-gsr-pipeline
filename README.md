# Game State Reconstruction for Soccer Broadcast Video

A six-stage computer vision pipeline that turns single-camera soccer
broadcast video into full **Game State Reconstruction (GSR)**: every
player's position, team, and identity, projected onto a 2D pitch map,
frame by frame. Built and evaluated against the
[SoccerNet-GSR](https://www.soccer-net.org/tasks/game-state-reconstruction)
benchmark using the official **GS-HOTA** metric and the real
`sn-trackeval` scoring tool, with a direct, same-split comparison to the
published GSR-Baseline.

**This is a benchmark reimplementation, not a leaderboard attempt.** The
goal was to build a complete, honestly-evaluated pipeline — including a
calibration ablation that isolates exactly where the score gap to the
baseline comes from — not to chase state-of-the-art. See
[`RESULTS.md`](RESULTS.md) for the full write-up: every bug found, how it
was root-caused and fixed, and every measured number.

## Pipeline

```
broadcast video
      │
      ▼
 1. Ingest            parse SoccerNet-GSR labels into a simple
                       FrameRecord schema
      │
      ▼
 2. Detection          pretrained YOLO (COCO "person" class, no
                       fine-tuning)
      │
      ▼
 3. Tracking           ByteTrack (via `supervision`)
      │
      ▼
 4. Team affiliation   pool torso-crop color features per track,
                       cluster (k=2); referees flagged as color
                       outliers, goalkeepers resolved by pitch
                       position
      │
      ▼
 5. Pitch calibration  ResNet-18 + heatmap head predicts 26 canonical
                       pitch keypoints; RANSAC homography fit, graded
                       both with model keypoints and with GT keypoints
                       (the calibration ablation)
      │
      ▼
 6. Reconstruction     tracks + per-frame homography + team label →
                       pitch coordinates → sn-trackeval prediction
                       schema → GS-HOTA
```

## Results

Final config, scored on the **test split (49 sequences)** — a genuine
same-split comparison to the published baseline:

| Metric | This project | Published GSR-Baseline |
|---|---|---|
| GS-HOTA, estimated calibration | **13.35%** | 22.26% |
| GS-HOTA, GT calibration ablation | **33.12%** | — |
| Tracking-only (image-space) HOTA | 55.40% | — |
| Team affiliation accuracy | 72.9% | — |

The GT-calibration ablation — scoring the same pipeline with the
dataset's real annotated keypoints instead of the model's predicted
ones — reaches **33.12%, which exceeds the baseline's full-pipeline
number**. That pinpoints the gap precisely: detection, tracking, and
reconstruction here are competitive with a published baseline; pitch
*calibration specifically* is the weak link, and the mechanism behind
that gap (keypoint correspondence redundancy per frame) is measured and
explained in `RESULTS.md`.

`RESULTS.md` also covers four real, independently root-caused bugs
hit along the way (a masked-loss "phantom keypoint" failure, a
sub-pixel heatmap-target bug that collapsed training, an implicit
dependency on phantom keypoint padding, and a stale safety-check
threshold) — plus an honestly-reported, not-yet-fixed finding on
team-affiliation accuracy.

## Project layout

```
src/gsr/
  ingest/          Labels-GameState.json parsing
  detection/        YOLO wrapper + recall/precision evaluation
  tracking/         ByteTrack wrapper
  team/             color-feature extraction, clustering, evaluation
  calibration/      keypoint heatmap model, training, homography fitting
  reconstruct/      pipeline orchestration, prediction writer
  eval/             sn-trackeval integration, resumable-run progress
scripts/            standalone entry points (full evaluation run,
                    detection/calibration/team diagnostics)
tests/unit/         ground-truth-driven unit tests per stage
```

## Running it

Requires a CUDA GPU, Python 3.11+, and the SoccerNet-GSR dataset
(`SoccerNetData/SoccerNet/SN-GSR-2025/`, not included in this repo) plus
a clone of [`sn-trackeval`](https://github.com/SoccerNet/sn-trackeval)
under `third_party/`.

```bash
python -m venv .venv
.venv/Scripts/activate       # or source .venv/bin/activate
pip install -r requirements-lock.txt

pytest tests/unit            # run the test suite

python scripts/run_full_evaluation.py --split valid   # or --split test
```

The evaluation run is resumable — it checkpoints progress per
sequence group, so it can be safely interrupted and re-run with the
same `--out-root`.

## Tech stack

PyTorch (CUDA), YOLO (`ultralytics`), `supervision` (ByteTrack),
OpenCV (homography fitting), scikit-learn (team clustering),
`sn-trackeval` (official GS-HOTA scoring).
