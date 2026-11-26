"""Milestone 6: runs the full end-to-end GSR pipeline (detection -> tracking ->
team affiliation -> pitch calibration) over the complete validation split,
writes sn-trackeval-schema predictions for both calibration ablation arms
(GT line annotations vs the trained keypoint model), and prints the final
GS-HOTA / component-metric results table.
"""
import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

from gsr.calibration.apply import gt_frame_keypoints, resolve_pitch_calibration
from gsr.calibration.heatmap_model import KeypointHeatmapModel
from gsr.calibration.predict import predict_sequence_keypoints
from gsr.detection.yolo_detector import YoloDetector
from gsr.eval.progress import load_progress, save_progress
from gsr.eval.run_trackeval import run_gs_hota
from gsr.ingest.gamestate_parser import (
    parse_game_half, parse_image_sizes, parse_labels_file, parse_pitch_lines,
)
from gsr.reconstruct.pipeline import run_group_pre_calibration
from gsr.reconstruct.writer import write_predictions
from gsr.team.evaluate import team_accuracy_counts

DATASET_ROOT = ROOT / "SoccerNetData" / "SoccerNet" / "SN-GSR-2025"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

ESTIMATED_TRACKER = "gsr_estimated"
GT_CALIB_TRACKER = "gsr_gt_calib"
# Separate from ESTIMATED_TRACKER: that file is filtered to x_pitch-resolved records only
# (sn-trackeval's pitch loader asserts bbox_pitch is not None), so scoring the "tracking-only"
# image-space metric against it was silently calibration-filtered too -- a no-op today only
# because pitch coverage happens to be 100%, but not a real independence guarantee. This
# tracker's file is written unfiltered (bbox_pitch left None where unresolved); sn-trackeval's
# image eval_space never reads bbox_pitch (confirmed in soccernet_gs.py), so it's safe.
IMAGE_TRACKER = "gsr_estimated_image"

# Published reference point: the GSR-Baseline paper (arXiv 2404.11335) reports
# 22.26% GS-HOTA on the TEST split. This project evaluates on the VALID split
# (the project's own locked scope decision), so this is a directional
# reference, not a strict same-split comparison.
PUBLISHED_BASELINE_TEST_GS_HOTA = 0.2226


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=str(ROOT / "outputs" / "calibration" / "keypoint_model_full.pt"))
    parser.add_argument("--out-root", default=str(ROOT / "outputs" / "full_eval"))
    parser.add_argument("--split", default="valid", choices=["valid", "test"],
                         help="which SN-GSR-2025 split to evaluate")
    parser.add_argument("--max-new-groups", type=int, default=None,
                         help="process at most this many not-yet-completed (game, half) "
                              "groups this run, then stop; omit to run all remaining groups")
    args = parser.parse_args()
    checkpoint = Path(args.checkpoint)
    out_root = Path(args.out_root)
    split = args.split

    seqs = sorted(p.name for p in (DATASET_ROOT / split).iterdir() if p.name.startswith("SNGS"))
    print(f"{len(seqs)} {split} sequences", flush=True)

    # Sequences sharing a (game, half) share the same two kits and fixed camera framing --
    # team affiliation reconciles its ambiguous left/right naming once per group instead of
    # independently per clip (see gsr.team.group_reconcile). Grouping preserves `seqs`'
    # sorted order within each group so logging below stays in a readable sequence.
    groups = defaultdict(list)
    for seq in seqs:
        groups[parse_game_half(str(DATASET_ROOT / split / seq / "Labels-GameState.json"))].append(seq)
    print(f"{len(groups)} (game, half) groups", flush=True)

    detector = YoloDetector()
    model = KeypointHeatmapModel(pretrained=False)
    model.load_state_dict(torch.load(checkpoint, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()

    est_dir = out_root / f"SoccerNetGS-{split}" / ESTIMATED_TRACKER / "data"
    image_dir = out_root / f"SoccerNetGS-{split}" / IMAGE_TRACKER / "data"
    gt_dir = out_root / f"SoccerNetGS-{split}" / GT_CALIB_TRACKER / "data"
    est_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    # progress.json persists which (game, half) groups are already done, so a run killed
    # partway through (e.g. by a host memory-pressure reaper) resumes at the next
    # unfinished group on the next invocation instead of redoing the whole split.
    progress_path = out_root / "progress.json"
    progress = load_progress(progress_path)
    completed = {tuple(g) for g in progress["completed_groups"]}
    team_correct, team_total = progress["team_correct"], progress["team_total"]
    if completed:
        print(f"Resuming: {len(completed)}/{len(groups)} groups already completed in a prior run.", flush=True)
    t_start = time.time()

    i = sum(len(group_seqs) for group_key, group_seqs in groups.items() if group_key in completed)
    new_groups_done = 0
    for group_key, group_seqs in sorted(groups.items()):
        if group_key in completed:
            continue
        if args.max_new_groups is not None and new_groups_done >= args.max_new_groups:
            print(f"Reached --max-new-groups {args.max_new_groups}; stopping for this run.", flush=True)
            break

        group_dirs = [str(DATASET_ROOT / split / seq) for seq in group_seqs]
        group_records_pre = run_group_pre_calibration(group_dirs, detector)

        group_correct, group_total = 0, 0
        for seq, records_pre in zip(group_seqs, group_records_pre):
            i += 1
            seq_dir = DATASET_ROOT / split / seq
            labels_path = str(seq_dir / "Labels-GameState.json")
            t0 = time.time()

            gt_records = parse_labels_file(labels_path)

            # sn-trackeval's pitch-space loader rejects a submitted detection with no
            # resolved bbox_pitch (assert bbox_pitch is not None) -- a detection
            # calibration couldn't place on the pitch must be left out of the
            # submission entirely, which correctly scores it as a miss, not written
            # as a null placeholder. The unfiltered copy (image_dir) feeds only the
            # image-space metric below, which never reads bbox_pitch.
            frame_keypoints_est = predict_sequence_keypoints(model, str(seq_dir), DEVICE)
            resolved_est = resolve_pitch_calibration(records_pre, frame_keypoints_est)
            write_predictions([r for r in resolved_est if r.x_pitch is not None], est_dir / f"{seq}.json")
            write_predictions(resolved_est, image_dir / f"{seq}.json")

            frame_keypoints_gt = gt_frame_keypoints(
                parse_pitch_lines(labels_path), parse_image_sizes(labels_path)
            )
            resolved_gt = resolve_pitch_calibration(records_pre, frame_keypoints_gt)
            write_predictions([r for r in resolved_gt if r.x_pitch is not None], gt_dir / f"{seq}.json")

            correct, total = team_accuracy_counts(gt_records, records_pre)
            group_correct += correct
            group_total += total

            print(f"[{i}/{len(seqs)}] {seq} (group {group_key}) done in {time.time() - t0:.1f}s "
                  f"(elapsed {time.time() - t_start:.0f}s)", flush=True)

        team_correct += group_correct
        team_total += group_total
        completed.add(group_key)
        new_groups_done += 1
        save_progress(progress_path, completed, team_correct, team_total)

    if len(completed) < len(groups):
        print(f"\n{len(completed)}/{len(groups)} groups complete so far. "
              f"Rerun with the same --out-root to continue; final scoring runs once all groups are done.",
              flush=True)
        return

    print(f"\n=== Full {split} split processed. Scoring... ===\n", flush=True)

    acc = team_correct / team_total if team_total else float("nan")
    print(f"Team accuracy (full {split} split): {acc * 100:.1f}% over {team_total} matched detections")

    image_hota = run_gs_hota(
        gt_folder=str(DATASET_ROOT), trackers_folder=str(out_root), tracker_name=IMAGE_TRACKER,
        split=split, seqs=seqs, eval_space="image", use_roles=False, use_teams=False,
    )
    print(f"Tracking-only image-space HOTA (full {split} split): {np.mean(image_hota['HOTA']):.4f}")

    gs_hota_est = run_gs_hota(
        gt_folder=str(DATASET_ROOT), trackers_folder=str(out_root), tracker_name=ESTIMATED_TRACKER,
        split=split, seqs=seqs, eval_space="pitch",
    )
    print(f"GS-HOTA, estimated calibration (full {split} split): {np.mean(gs_hota_est['HOTA']):.4f}")

    gs_hota_gt = run_gs_hota(
        gt_folder=str(DATASET_ROOT), trackers_folder=str(out_root), tracker_name=GT_CALIB_TRACKER,
        split=split, seqs=seqs, eval_space="pitch",
    )
    print(f"GS-HOTA, GT calibration ablation (full {split} split): {np.mean(gs_hota_gt['HOTA']):.4f}")

    print(f"\nPublished GSR-Baseline (test split, from the paper): "
          f"{PUBLISHED_BASELINE_TEST_GS_HOTA * 100:.2f}% GS-HOTA")


if __name__ == "__main__":
    main()
