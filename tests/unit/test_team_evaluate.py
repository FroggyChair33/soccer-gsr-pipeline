from gsr.schema import FrameRecord
from gsr.team.evaluate import team_accuracy, team_accuracy_counts


def _record(frame_id, team, x_img, y_img=100.0, w_img=20.0, h_img=50.0):
    return FrameRecord(frame_id=frame_id, track_id=1, role="player", team=team,
                        jersey=None, x_img=x_img, y_img=y_img, w_img=w_img, h_img=h_img,
                        x_pitch=None, y_pitch=None)


def test_perfect_match_scores_full_accuracy():
    gt = [_record("f1", "left", 100.0), _record("f1", "right", 300.0)]
    pred = [_record("f1", "left", 100.0), _record("f1", "right", 300.0)]

    accuracy, n = team_accuracy(gt, pred)

    assert accuracy == 1.0
    assert n == 2


def test_a_wrong_team_label_lowers_accuracy():
    gt = [_record("f1", "left", 100.0), _record("f1", "right", 300.0)]
    pred = [_record("f1", "right", 100.0), _record("f1", "right", 300.0)]

    accuracy, n = team_accuracy(gt, pred)

    assert accuracy == 0.5
    assert n == 2


def test_an_unmatched_ground_truth_detection_counts_against_accuracy():
    gt = [_record("f1", "left", 100.0), _record("f1", "right", 300.0)]
    pred = [_record("f1", "left", 100.0)]  # no prediction anywhere near x=300

    accuracy, n = team_accuracy(gt, pred)

    assert accuracy == 0.5
    assert n == 2


def test_ground_truth_detections_without_a_team_label_are_ignored():
    gt = [_record("f1", "left", 100.0), _record("f1", None, 300.0)]  # referee/ball
    pred = [_record("f1", "left", 100.0), _record("f1", None, 300.0)]

    accuracy, n = team_accuracy(gt, pred)

    assert accuracy == 1.0
    assert n == 1


def test_counts_from_two_sequences_combine_to_the_same_result_as_one_call():
    gt_a = [_record("f1", "left", 100.0), _record("f1", "right", 300.0)]
    pred_a = [_record("f1", "right", 100.0), _record("f1", "right", 300.0)]  # 1/2 correct
    gt_b = [_record("f2", "left", 100.0)]
    pred_b = [_record("f2", "left", 100.0)]  # 1/1 correct

    correct_a, total_a = team_accuracy_counts(gt_a, pred_a)
    correct_b, total_b = team_accuracy_counts(gt_b, pred_b)

    assert (correct_a + correct_b) / (total_a + total_b) == 2 / 3
    assert total_a + total_b == 3
