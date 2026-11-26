"""Standalone detection-stage quality measurement: recall/precision for YoloDetector
against GT boxes across the full valid split, split by person (player/goalkeeper/
referee) vs ball. Never measured end-to-end before -- match_recall_precision() existed
only as a unit-tested function with no script running it against real data.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gsr.detection.evaluate import match_recall_precision
from gsr.detection.yolo_detector import YoloDetector
from gsr.ingest.gamestate_parser import list_sequence_frames, parse_labels_file

DATASET_ROOT = ROOT / "SoccerNetData" / "SoccerNet" / "SN-GSR-2025"
# Per-sequence totals persisted here so a kill partway through only costs the in-flight
# sequence -- a fresh invocation skips any seq already recorded and sums from the rest.
PROGRESS_PATH = ROOT / "outputs" / "detection_quality_progress.jsonl"


def gt_boxes_by_frame_and_class(seq_dir):
    person_by_frame, ball_by_frame = {}, {}
    for r in parse_labels_file(str(seq_dir / "Labels-GameState.json")):
        box = (r.x_img - r.w_img / 2, r.y_img - r.h_img, r.x_img + r.w_img / 2, r.y_img)
        target = ball_by_frame if r.role == "ball" else person_by_frame
        target.setdefault(r.frame_id, []).append(box)
    return person_by_frame, ball_by_frame


def accumulate(totals, cls, gt_boxes, pred_boxes):
    n_gt, n_pred = len(gt_boxes), len(pred_boxes)
    recall, precision = match_recall_precision(gt_boxes, pred_boxes)
    totals[cls]["gt"] += n_gt
    totals[cls]["matched_gt"] += round(recall * n_gt)
    totals[cls]["pred"] += n_pred
    totals[cls]["matched_pred"] += round(precision * n_pred)


def already_done():
    if not PROGRESS_PATH.exists():
        return {}
    return {json.loads(line)["seq"]: json.loads(line)["totals"]
            for line in PROGRESS_PATH.read_text().splitlines() if line.strip()}


def main():
    seqs = sorted(p.name for p in (DATASET_ROOT / "valid").iterdir() if p.name.startswith("SNGS"))
    done = already_done()
    print(f"{len(seqs)} validation sequences, {len(done)} already done", flush=True)

    totals = {"person": dict(gt=0, matched_gt=0, pred=0, matched_pred=0),
              "ball": dict(gt=0, matched_gt=0, pred=0, matched_pred=0)}
    for seq_totals in done.values():
        for cls in totals:
            for k in totals[cls]:
                totals[cls][k] += seq_totals[cls][k]

    detector = YoloDetector()
    t_start = time.time()
    with open(PROGRESS_PATH, "a") as progress_f:
        for i, seq in enumerate(seqs, 1):
            if seq in done:
                continue
            seq_dir = DATASET_ROOT / "valid" / seq
            person_gt, ball_gt = gt_boxes_by_frame_and_class(seq_dir)
            seq_totals = {"person": dict(gt=0, matched_gt=0, pred=0, matched_pred=0),
                          "ball": dict(gt=0, matched_gt=0, pred=0, matched_pred=0)}
            t0 = time.time()
            for frame_id, image_path in list_sequence_frames(str(seq_dir)):
                dets = detector.detect(image_path, frame_id)
                pred_person = [(d.x1, d.y1, d.x2, d.y2) for d in dets if d.role == "person"]
                pred_ball = [(d.x1, d.y1, d.x2, d.y2) for d in dets if d.role == "ball"]
                accumulate(seq_totals, "person", person_gt.get(frame_id, []), pred_person)
                accumulate(seq_totals, "ball", ball_gt.get(frame_id, []), pred_ball)
            for cls in totals:
                for k in totals[cls]:
                    totals[cls][k] += seq_totals[cls][k]
            progress_f.write(json.dumps({"seq": seq, "totals": seq_totals}) + "\n")
            progress_f.flush()
            print(f"[{i}/{len(seqs)}] {seq} done in {time.time() - t0:.1f}s "
                  f"(elapsed {time.time() - t_start:.0f}s)", flush=True)

    print("\n=== Detection quality, full valid split ===")
    for cls, t in totals.items():
        recall = t["matched_gt"] / t["gt"] if t["gt"] else float("nan")
        precision = t["matched_pred"] / t["pred"] if t["pred"] else float("nan")
        print(f"{cls}: recall={recall * 100:.1f}% ({t['matched_gt']}/{t['gt']} GT boxes matched), "
              f"precision={precision * 100:.1f}% ({t['matched_pred']}/{t['pred']} predictions matched)")


if __name__ == "__main__":
    main()
