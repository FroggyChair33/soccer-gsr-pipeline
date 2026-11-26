import pytest

from gsr.calibration.apply import resolve_pitch_calibration
from gsr.calibration.homography import fit_homography, project_point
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


def test_accepts_a_narrow_fit_when_there_is_no_reason_yet_to_distrust_it():
    # ids 5, 6, 9, 10 all sit within a ~16x11m patch of the pitch -- real,
    # internally-consistent, but too localized to generalize well to players
    # elsewhere on the pitch. A dedicated span-width requirement used to reject
    # this outright, but on real data that meant any sequence that NEVER shows
    # a wide-enough view of the pitch stayed permanently uncalibrated for its
    # entire length (confirmed: 24/58 real validation sequences never clear a
    # 40x25m span even with perfect GT keypoints) -- a worse outcome for the
    # scored metric than a locally-accurate-but-imperfect fit. With nothing
    # established yet to compare it against (no prior frame), this fit is now
    # trusted; the jump-guard (tested separately below) is what catches an
    # actually-wrong narrow fit once a trustworthy reference exists.
    narrow_keypoints = {
        kp_id: _scale_to_image(kp_id) for kp_id in (5, 6, 9, 10)
    }
    records = [_record("f1", *_scale_to_image(5))]
    frame_keypoints = {"f1": narrow_keypoints}

    resolved = resolve_pitch_calibration(records, frame_keypoints)

    expected_x, expected_y = CANONICAL_KEYPOINTS[5][2]
    assert resolved[0].x_pitch == pytest.approx(expected_x, abs=1e-2)
    assert resolved[0].y_pitch == pytest.approx(expected_y, abs=1e-2)


def test_rejects_a_fresh_homography_that_disagrees_wildly_with_the_previous_frame():
    # f2's keypoints are a valid, wide-spanning fit on their own (same ids/world
    # coords as GOOD_FRAME_KEYPOINTS, so they pass the span guard) but shifted by
    # a large constant image-space offset -- simulating a RANSAC fit poisoned by
    # a self-consistent cluster of phantom keypoints: individually plausible,
    # but implying a camera jump no real broadcast feed would make in one frame.
    # +5000 (not +1000): MAX_HOMOGRAPHY_JUMP_METERS was raised to 150 (see
    # apply.py), and +1000 only induced a ~141m jump -- just under that, so it
    # stopped being "wild" relative to the new threshold. +5000 induces a jump
    # far beyond any real threshold choice, keeping this test's intent (reject
    # an actually-implausible jump) independent of the exact tuned value.
    shifted_keypoints = {
        kp_id: (x + 5000.0, y + 5000.0)
        for kp_id, (x, y) in GOOD_FRAME_KEYPOINTS.items()
    }
    records = [_record("f1", 210.0, 69.2), _record("f2", 100.0, 50.0)]
    frame_keypoints = {"f1": GOOD_FRAME_KEYPOINTS, "f2": shifted_keypoints}

    resolved = resolve_pitch_calibration(records, frame_keypoints)

    f2 = next(r for r in resolved if r.frame_id == "f2")
    assert f2.x_pitch == pytest.approx(10.0, abs=1e-2)
    assert f2.y_pitch == pytest.approx(5.0, abs=1e-2)


def test_interpolates_the_homography_across_a_gap_between_two_good_frames():
    # f2 has too few keypoints to fit on its own, but there's a good frame on
    # BOTH sides -- a broadcast camera moves smoothly within a shot, so the
    # right answer for f2 is a blend between the two known-good fits
    # proportional to its position between them, not freezing whichever one
    # came first (that's still correct when there's no later good frame -- see
    # the fallback test above, which this must not break).
    shifted_keypoints = {
        kp_id: (x + 3.0, y) for kp_id, (x, y) in GOOD_FRAME_KEYPOINTS.items()
    }
    records = [
        _record("f1", 210.0, 69.2),
        _record("f2", 100.0, 50.0),
        _record("f3", 210.0, 69.2),
    ]
    frame_keypoints = {"f1": GOOD_FRAME_KEYPOINTS, "f2": {0: (0.0, 0.0)}, "f3": shifted_keypoints}

    resolved = resolve_pitch_calibration(records, frame_keypoints)

    world_pts = [CANONICAL_KEYPOINTS[k][2] for k in GOOD_FRAME_KEYPOINTS]
    h1 = fit_homography(list(GOOD_FRAME_KEYPOINTS.values()), world_pts)
    h3 = fit_homography(list(shifted_keypoints.values()), world_pts)
    x1, y1 = project_point(h1, 100.0, 50.0)
    x3, y3 = project_point(h3, 100.0, 50.0)

    f2 = next(r for r in resolved if r.frame_id == "f2")
    assert f2.x_pitch == pytest.approx((x1 + x3) / 2, abs=1e-2)
    assert f2.y_pitch == pytest.approx((y1 + y3) / 2, abs=1e-2)


def test_leaves_pitch_coords_unset_when_no_homography_is_available_yet():
    records = [_record("f1", 100.0, 50.0)]
    frame_keypoints = {"f1": {0: (0.0, 0.0)}}

    resolved = resolve_pitch_calibration(records, frame_keypoints)

    assert resolved[0].x_pitch is None
    assert resolved[0].y_pitch is None
