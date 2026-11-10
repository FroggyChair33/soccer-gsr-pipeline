import numpy as np

from gsr.schema import FrameRecord
from gsr.team.group_reconcile import reconcile_group_team_labels


def _record(track_id, team, role="player"):
    return FrameRecord(frame_id="f1", track_id=track_id, role=role, team=team, jersey=None,
                        x_img=0.0, y_img=0.0, w_img=1.0, h_img=1.0, x_pitch=None, y_pitch=None)


RED = np.array([1.0, 0.0, 0.5])
BLUE = np.array([0.0, 1.0, 0.5])


def test_a_sequence_disagreeing_with_the_group_majority_gets_flipped():
    # 3 sequences sharing the same two kit colors (RED, BLUE). Two agree RED=left,
    # BLUE=right; one disagrees (its own noisy per-clip naming called RED "right").
    agreeing_a = (
        [_record(1, "left"), _record(2, "right")],
        {1: RED, 2: BLUE},
    )
    agreeing_b = (
        [_record(1, "left"), _record(2, "right")],
        {1: RED, 2: BLUE},
    )
    disagreeing = (
        [_record(1, "right"), _record(2, "left")],  # same colors, swapped naming
        {1: RED, 2: BLUE},
    )

    records = [agreeing_a[0], agreeing_b[0], disagreeing[0]]
    features = [agreeing_a[1], agreeing_b[1], disagreeing[1]]

    result = reconcile_group_team_labels(records, features)

    assert {r.track_id: r.team for r in result[0]} == {1: "left", 2: "right"}
    assert {r.track_id: r.team for r in result[1]} == {1: "left", 2: "right"}
    assert {r.track_id: r.team for r in result[2]} == {1: "left", 2: "right"}  # corrected


def test_a_group_already_in_agreement_is_left_untouched():
    a = ([_record(1, "left"), _record(2, "right")], {1: RED, 2: BLUE})
    b = ([_record(1, "left"), _record(2, "right")], {1: RED, 2: BLUE})

    result = reconcile_group_team_labels([a[0], b[0]], [a[1], b[1]])

    assert {r.track_id: r.team for r in result[0]} == {1: "left", 2: "right"}
    assert {r.track_id: r.team for r in result[1]} == {1: "left", 2: "right"}


def test_referee_and_ball_records_are_unaffected_by_a_flip():
    disagreeing = (
        [_record(1, "right"), _record(2, "left"), _record(3, None, role="referee"),
         _record(4, None, role="ball")],
        {1: RED, 2: BLUE},
    )
    agreeing = ([_record(1, "left"), _record(2, "right")], {1: RED, 2: BLUE})

    result = reconcile_group_team_labels([agreeing[0], disagreeing[0]], [agreeing[1], disagreeing[1]])

    by_id = {r.track_id: r for r in result[1]}
    assert by_id[1].team == "left" and by_id[2].team == "right"
    assert by_id[3].team is None and by_id[3].role == "referee"
    assert by_id[4].team is None and by_id[4].role == "ball"


def test_a_sequence_with_only_one_team_present_is_left_untouched():
    only_left = ([_record(1, "left")], {1: RED})
    normal = ([_record(1, "left"), _record(2, "right")], {1: RED, 2: BLUE})

    result = reconcile_group_team_labels([normal[0], only_left[0]], [normal[1], only_left[1]])

    assert {r.track_id: r.team for r in result[1]} == {1: "left"}
