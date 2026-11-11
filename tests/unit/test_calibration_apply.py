import pytest

from gsr.calibration.apply import resolve_pitch_calibration
from gsr.calibration.keypoints import CANONICAL_KEYPOINTS
from gsr.schema import FrameRecord


def _record(frame_id, x_img, y_img):
    return FrameRecord(
        frame_id=frame_id, track_id=1, role="player", team="left", jersey=None,
        x_img=x_img, y_img=y_img, w_img=20.0, h_img=50.0, x_pitch=None, y_pitch=None,
    )


def _scale_to_image(kp_id, scale=10.0):
    world_x, world_y = CANONICAL_KEYPOINTS[kp_id][2]
    return world_x * scale, world_y * scale


# image = world * 10, using the four real pitch-corner keypoints' own world
# coords so this test doesn't hardcode an origin convention of its own, and
# spans the whole pitch (passing the wide-enough-support check below).
GOOD_FRAME_KEYPOINTS = {kp_id: _scale_to_image(kp_id) for kp_id in (0, 2, 23, 25)}


def test_projects_detections_using_the_frame_homography():
    records = [_record("f1", 210.0, 69.2)]
    frame_keypoints = {"f1": GOOD_FRAME_KEYPOINTS}

    resolved = resolve_pitch_calibration(records, frame_keypoints)

    assert resolved[0].x_pitch == pytest.approx(21.0, abs=1e-2)
    assert resolved[0].y_pitch == pytest.approx(6.92, abs=1e-2)


def test_falls_back_to_the_previous_frames_homography_when_too_few_keypoints():
    records = [_record("f1", 210.0, 69.2), _record("f2", 100.0, 50.0)]
    frame_keypoints = {"f1": GOOD_FRAME_KEYPOINTS, "f2": {0: (0.0, 0.0)}}

    resolved = resolve_pitch_calibration(records, frame_keypoints)

    f2 = next(r for r in resolved if r.frame_id == "f2")
    assert f2.x_pitch == pytest.approx(10.0, abs=1e-2)
    assert f2.y_pitch == pytest.approx(5.0, abs=1e-2)


def test_falls_back_when_keypoints_cover_too_narrow_a_region_of_the_pitch():
    # ids 5, 6, 9, 10 all sit within a ~16x11m patch of the pitch -- a real,
    # internally-consistent homography, but too localized to trust for players
    # anywhere else on the pitch (this pattern caused ~60m errors on real data
    # before this guard existed). Offset its image points so that, if this
    # narrow fit were (wrongly) trusted, it would disagree with f1's fallback.
    narrow_keypoints = {
        kp_id: (x + 1000.0, y + 1000.0)
        for kp_id, (x, y) in ((kp_id, _scale_to_image(kp_id)) for kp_id in (5, 6, 9, 10))
    }
    records = [_record("f1", 210.0, 69.2), _record("f2", 100.0, 50.0)]
    frame_keypoints = {"f1": GOOD_FRAME_KEYPOINTS, "f2": narrow_keypoints}

    resolved = resolve_pitch_calibration(records, frame_keypoints)

    f2 = next(r for r in resolved if r.frame_id == "f2")
    assert f2.x_pitch == pytest.approx(10.0, abs=1e-2)
    assert f2.y_pitch == pytest.approx(5.0, abs=1e-2)


def test_rejects_a_fresh_homography_that_disagrees_wildly_with_the_previous_frame():
    # f2's keypoints are a valid, wide-spanning fit on their own (same ids/world
    # coords as GOOD_FRAME_KEYPOINTS, so they pass the span guard) but shifted by
    # a large constant image-space offset -- simulating a RANSAC fit poisoned by
    # a self-consistent cluster of phantom keypoints: individually plausible,
    # but implying a camera jump no real broadcast feed would make in one frame.
    shifted_keypoints = {
        kp_id: (x + 1000.0, y + 1000.0)
        for kp_id, (x, y) in GOOD_FRAME_KEYPOINTS.items()
    }
    records = [_record("f1", 210.0, 69.2), _record("f2", 100.0, 50.0)]
    frame_keypoints = {"f1": GOOD_FRAME_KEYPOINTS, "f2": shifted_keypoints}

    resolved = resolve_pitch_calibration(records, frame_keypoints)

    f2 = next(r for r in resolved if r.frame_id == "f2")
    assert f2.x_pitch == pytest.approx(10.0, abs=1e-2)
    assert f2.y_pitch == pytest.approx(5.0, abs=1e-2)


def test_leaves_pitch_coords_unset_when_no_homography_is_available_yet():
    records = [_record("f1", 100.0, 50.0)]
    frame_keypoints = {"f1": {0: (0.0, 0.0)}}

    resolved = resolve_pitch_calibration(records, frame_keypoints)

    assert resolved[0].x_pitch is None
    assert resolved[0].y_pitch is None
