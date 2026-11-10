from gsr.calibration.dataset import (
    INPUT_H,
    INPUT_W,
    OUTPUT_H,
    OUTPUT_W,
    PitchKeypointDataset,
    list_frames_at_fps,
)
from gsr.calibration.heatmap_targets import NUM_KEYPOINTS

SEQ_DIR = "SoccerNetData/SoccerNet/SN-GSR-2025/valid/SNGS-033"


def test_subsamples_a_25fps_sequence_down_to_roughly_2fps():
    frames = list_frames_at_fps(SEQ_DIR, sample_fps=2.0)

    assert 55 <= len(frames) <= 65  # 750 frames @ 25fps -> ~60 frames @ 2fps


def test_dataset_yields_correctly_shaped_image_and_heatmap_tensors():
    dataset = PitchKeypointDataset([SEQ_DIR], sample_fps=2.0)

    image, heatmaps, mask = dataset[0]

    assert image.shape == (3, INPUT_H, INPUT_W)
    assert heatmaps.shape == (NUM_KEYPOINTS, OUTPUT_H, OUTPUT_W)
    assert mask.shape == (NUM_KEYPOINTS,)
    assert mask.sum() > 0  # the first frame of this real sequence has visible pitch lines
