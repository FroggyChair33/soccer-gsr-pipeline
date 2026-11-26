from gsr.calibration.predict import aggregate_keypoints_over_window


def test_fills_a_missing_keypoint_from_the_nearest_frame_that_has_it():
    frame_keypoints = {
        "f1": {0: (10.0, 10.0)},
        "f2": {},
        "f3": {0: (30.0, 30.0), 1: (5.0, 5.0)},
    }

    result = aggregate_keypoints_over_window(frame_keypoints, window=5)

    # id 0 is equidistant from f1 and f3 -- ties favor the earlier frame.
    assert result["f2"] == {0: (10.0, 10.0), 1: (5.0, 5.0)}


def test_prefers_a_frames_own_detection_over_a_borrowed_one():
    frame_keypoints = {"f1": {0: (1.0, 1.0)}, "f2": {0: (99.0, 99.0)}, "f3": {0: (2.0, 2.0)}}

    result = aggregate_keypoints_over_window(frame_keypoints, window=5)

    assert result["f2"] == {0: (99.0, 99.0)}


def test_does_not_borrow_from_outside_the_window():
    frame_keypoints = {"f1": {0: (1.0, 1.0)}, "f2": {}, "f3": {}}

    result = aggregate_keypoints_over_window(frame_keypoints, window=0)

    assert result["f2"] == {}
