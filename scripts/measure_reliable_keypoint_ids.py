"""Re-derives RELIABLE_KEYPOINT_IDS (predict.py) for a given checkpoint: per-id
image-space error between the model's confidence-gated prediction and the GT
line-intersection keypoint, across validation sequences. Must be rerun whenever
the checkpoint changes -- a prior checkpoint's reliable-id set does not
transfer (confirmed: see the visibility-head checkpoint postmortem, where the
old set collapsed frame coverage from 93.8% to 2.7%)."""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2
import torch

from gsr.calibration.dataset import INPUT_H, INPUT_W
from gsr.calibration.heatmap_model import KeypointHeatmapModel
from gsr.calibration.keypoints import extract_gt_keypoints
from gsr.calibration.predict import CONFIDENCE_THRESHOLD, decode_heatmaps
from gsr.calibration.reliability import per_id_pixel_errors, select_reliable_ids
from gsr.ingest.gamestate_parser import list_sequence_frames, parse_image_sizes, parse_pitch_lines

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 10 sequences spanning all 6 (game, half) groups in the valid split, not just
# the 3 originally used for the phantom-keypoint investigation -- a wider,
# denser sample reduces the risk of excluding (or wrongly keeping) an id on too
# few observations (the first pass had ids with as few as 5-7 samples).
SEQS = [
    "SNGS-021", "SNGS-022", "SNGS-027", "SNGS-029", "SNGS-036",
    "SNGS-039", "SNGS-047", "SNGS-049", "SNGS-078", "SNGS-086",
]
MAX_MEDIAN_ERROR_PX = 150.0
MIN_SAMPLES = 5
SAMPLE_STRIDE = 2  # every 2nd frame, up from every 5th -- denser per-id sampling


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=str(ROOT / "outputs" / "calibration" / "keypoint_model_full.pt"))
    args = parser.parse_args()
    checkpoint = Path(args.checkpoint)

    model = KeypointHeatmapModel(pretrained=False)
    model.load_state_dict(torch.load(checkpoint, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()

    id_errors = defaultdict(list)
    for seq in SEQS:
        seq_dir = ROOT / "SoccerNetData" / "SoccerNet" / "SN-GSR-2025" / "valid" / seq
        labels_path = str(seq_dir / "Labels-GameState.json")
        sizes = parse_image_sizes(labels_path)
        lines = parse_pitch_lines(labels_path)
        frame_paths = dict(list_sequence_frames(str(seq_dir)))

        for frame_id in list(sizes.keys())[::SAMPLE_STRIDE]:
            img_w, img_h = sizes[frame_id]
            gt = extract_gt_keypoints(lines.get(frame_id, {}), img_w, img_h)
            if not gt:
                continue

            frame = cv2.imread(frame_paths[frame_id])
            frame = cv2.resize(frame, (INPUT_W, INPUT_H))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype("float32") / 255.0
            frame = frame.transpose(2, 0, 1)
            with torch.no_grad():
                x = torch.from_numpy(frame).unsqueeze(0).to(DEVICE)
                heatmaps = model(x)[0].cpu().numpy()
            predicted = decode_heatmaps(heatmaps, img_w, img_h, threshold=CONFIDENCE_THRESHOLD)

            for kp_id, error in per_id_pixel_errors(predicted, gt).items():
                id_errors[kp_id].append(error)

    print(f"{'id':>3} {'n':>5} {'median_px':>10}")
    for kp_id in sorted(id_errors):
        errors = id_errors[kp_id]
        median = sorted(errors)[len(errors) // 2]
        print(f"{kp_id:>3} {len(errors):>5} {median:>10.1f}")

    reliable = select_reliable_ids(id_errors, max_median_error=MAX_MEDIAN_ERROR_PX, min_samples=MIN_SAMPLES)
    print(f"\nRELIABLE_KEYPOINT_IDS = {sorted(reliable)!r}")


if __name__ == "__main__":
    main()
