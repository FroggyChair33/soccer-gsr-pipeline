"""Per-sequence and per-role breakdown of team-affiliation accuracy, reusing the
predictions already written by the last full-eval run (outputs/full_eval/SoccerNetGS-valid/
gsr_estimated/data/*.json) -- no pipeline rerun needed, since those files already carry
predicted team/role/bbox_image per detection. The full-eval script only ever printed one
aggregate 66.4% number; this answers "accurate for whom" (player vs goalkeeper, which
sequences drag the average down).
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gsr.ingest.gamestate_parser import parse_labels_file
from gsr.team.evaluate import team_accuracy_counts

DATASET_ROOT = ROOT / "SoccerNetData" / "SoccerNet" / "SN-GSR-2025"
PRED_DIR = ROOT / "outputs" / "full_eval" / "SoccerNetGS-valid" / "gsr_estimated" / "data"


def load_pred_records(path):
    data = json.load(open(path))
    records = []
    for p in data["predictions"]:
        bi = p["bbox_image"]
        records.append(SimpleNamespace(
            frame_id=p["image_id"], team=p["attributes"]["team"], role=p["attributes"]["role"],
            x_img=bi["x"] + bi["w"] / 2, y_img=bi["y"] + bi["h"], w_img=bi["w"], h_img=bi["h"],
        ))
    return records


def main():
    seq_files = sorted(PRED_DIR.glob("SNGS-*.json"))
    print(f"{len(seq_files)} sequences with written predictions", flush=True)

    role_totals = {"player": [0, 0], "goalkeeper": [0, 0]}
    per_seq_rows = []

    for pred_path in seq_files:
        seq = pred_path.stem
        gt_records = parse_labels_file(str(DATASET_ROOT / "valid" / seq / "Labels-GameState.json"))
        pred_records = load_pred_records(pred_path)

        correct, total = team_accuracy_counts(gt_records, pred_records)
        acc = correct / total if total else float("nan")
        per_seq_rows.append((seq, acc, correct, total))

        for role in role_totals:
            gt_role = [r for r in gt_records if r.role == role]
            c, t = team_accuracy_counts(gt_role, pred_records)
            role_totals[role][0] += c
            role_totals[role][1] += t

    print("\n=== Per-sequence team accuracy (full valid split) ===")
    for seq, acc, correct, total in sorted(per_seq_rows, key=lambda row: row[1]):
        print(f"{seq}: {acc * 100:.1f}% ({correct}/{total})")

    print("\n=== Per-role team accuracy (full valid split) ===")
    for role, (correct, total) in role_totals.items():
        acc = correct / total if total else float("nan")
        print(f"{role}: {acc * 100:.1f}% ({correct}/{total})")


if __name__ == "__main__":
    main()
