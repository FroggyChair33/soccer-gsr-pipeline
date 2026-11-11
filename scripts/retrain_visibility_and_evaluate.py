"""Overnight job: retrains the keypoint model with the new visibility head
(see heatmap_model.py / train_keypoints.py), then runs the full 58-sequence
evaluation against the new checkpoint, so the before/after comparison is
ready without further action.
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from gsr.calibration.train_keypoints import train

DATASET_ROOT = ROOT / "SoccerNetData" / "SoccerNet" / "SN-GSR-2025"
CHECKPOINT = ROOT / "outputs" / "calibration" / "keypoint_model_visibility.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    train_dirs = sorted(str(p) for p in (DATASET_ROOT / "train").iterdir() if p.name.startswith("SNGS"))
    print(f"training on {len(train_dirs)} sequences, device={DEVICE}", flush=True)

    t0 = time.time()
    train(train_dirs, epochs=40, batch_size=16, lr=5e-4, device=DEVICE, checkpoint_path=str(CHECKPOINT))
    print(f"training finished in {time.time() - t0:.0f}s", flush=True)

    if not CHECKPOINT.exists():
        print("ERROR: checkpoint was not saved -- skipping evaluation", flush=True)
        return

    print("\n=== Starting full 58-sequence evaluation with the new checkpoint ===\n", flush=True)
    subprocess.run(
        [
            sys.executable, str(ROOT / "scripts" / "run_full_evaluation.py"),
            "--checkpoint", str(CHECKPOINT),
            "--out-root", str(ROOT / "outputs" / "full_eval_visibility"),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
