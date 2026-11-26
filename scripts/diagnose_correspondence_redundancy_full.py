"""Full-split (58 sequence) confirmation of the correspondence-redundancy finding from
the 5-sequence sample investigated earlier: a direct homography fit's accuracy (measured
by GT pitch-line-keypoint reprojection error, independent of player detection) correlates
with how many keypoint correspondences RANSAC had to work with, not with which model/
threshold produced them -- a bare 4-point fit has zero outlier margin.

Single config: today's actual production pipeline (keypoint_model_focal.pt, threshold=0.15,
RELIABLE_KEYPOINT_IDS, aggregation window 20, jump-guard at MAX_HOMOGRAPHY_JUMP_METERS). No
variant sweep needed here -- that was already settled; this just asks whether the n_corr-vs-
error relationship holds at full scale, not just on the 5-sequence sample.

Resumable: appends one JSON line per completed sequence to OUT_PATH and skips any sequence
already recorded there, so a kill partway through only costs the in-flight sequence.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

from gsr.calibration.apply import _fill_gaps_by_interpolation, _is_implausible_jump
from gsr.calibration.heatmap_model import KeypointHeatmapModel
from gsr.calibration.homography import fit_homography, project_point
from gsr.calibration.keypoints import CANONICAL_KEYPOINTS, extract_gt_keypoints
from gsr.calibration.predict import predict_sequence_keypoints
from gsr.ingest.gamestate_parser import parse_image_sizes, parse_labels_file, parse_pitch_lines

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATASET_ROOT = ROOT / "SoccerNetData" / "SoccerNet" / "SN-GSR-2025" / "valid"
OUT_PATH = ROOT / "outputs" / "correspondence_redundancy_full.jsonl"


def load_model():
    model = KeypointHeatmapModel(pretrained=False)
    model.load_state_dict(torch.load(ROOT / "outputs" / "calibration" / "keypoint_model_focal.pt", map_location=DEVICE))
    model.to(DEVICE).eval()
    return model


def fit_with_n_corr(frame_kp, player_records_by_frame):
    """Same two-pass algorithm as production (apply.resolve_pitch_calibration), but also
    records each direct fit's correspondence count -- production throws that away once
    h is computed."""
    frame_ids = sorted(frame_kp)
    homographies, n_corr = {}, {}
    last_good_h = None
    for frame_id in frame_ids:
        kps = frame_kp.get(frame_id, {})
        image_pts = list(kps.values())
        world_pts = [CANONICAL_KEYPOINTS[kp_id][2] for kp_id in kps]
        h = fit_homography(image_pts, world_pts)
        if h is not None and last_good_h is not None:
            if _is_implausible_jump(h, last_good_h, player_records_by_frame.get(frame_id, [])):
                h = None
        if h is not None:
            last_good_h = h
        homographies[frame_id] = h
        n_corr[frame_id] = len(kps)
    filled = _fill_gaps_by_interpolation(frame_ids, homographies)
    return filled, homographies, n_corr


def gt_reprojection_errors_m(h, lines, img_w, img_h):
    if h is None:
        return []
    gt_kps = extract_gt_keypoints(lines, img_w, img_h)
    errors = []
    for kp_id, (x, y) in gt_kps.items():
        wx, wy = CANONICAL_KEYPOINTS[kp_id][2]
        px, py = project_point(h, x, y)
        if np.isfinite(px) and np.isfinite(py):
            errors.append(float(np.hypot(px - wx, py - wy)))
    return errors


def already_done():
    if not OUT_PATH.exists():
        return set()
    seqs = set()
    for line in OUT_PATH.read_text().splitlines():
        if line.strip():
            seqs.add(json.loads(line)["seq"])
    return seqs


def main():
    seqs = sorted(p.name for p in DATASET_ROOT.iterdir() if p.name.startswith("SNGS"))
    done = already_done()
    print(f"{len(seqs)} validation sequences, {len(done)} already done", flush=True)

    model = load_model()
    with open(OUT_PATH, "a") as out_f:
        for i, seq in enumerate(seqs, 1):
            if seq in done:
                continue
            seq_dir = DATASET_ROOT / seq
            labels_path = seq_dir / "Labels-GameState.json"
            lines_by_frame = parse_pitch_lines(labels_path)
            sizes = parse_image_sizes(labels_path)
            player_records = parse_labels_file(labels_path)
            player_records_by_frame = {}
            for r in player_records:
                player_records_by_frame.setdefault(r.frame_id, []).append(r)

            frame_kp = predict_sequence_keypoints(model, str(seq_dir), DEVICE)
            filled, direct_only, n_corr = fit_with_n_corr(frame_kp, player_records_by_frame)

            rows = []
            for frame_id, h in filled.items():
                errors = gt_reprojection_errors_m(h, lines_by_frame.get(frame_id, {}), *sizes[frame_id])
                if not errors:
                    continue
                source = "none" if h is None else ("direct" if direct_only[frame_id] is not None else "interpolated")
                rows.append(dict(frame_id=frame_id, median_error_m=float(np.median(errors)),
                                  n_corr=n_corr.get(frame_id, 0), source=source))

            out_f.write(json.dumps({"seq": seq, "rows": rows}) + "\n")
            out_f.flush()
            print(f"[{i}/{len(seqs)}] {seq} done ({len(rows)} scored frames)", flush=True)

    print(f"\nAll sequences done. Results in {OUT_PATH}")


if __name__ == "__main__":
    main()
