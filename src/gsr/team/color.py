"""Jersey-color features for team-affiliation clustering."""
import cv2
import numpy as np


def torso_crop(image: np.ndarray, x_img: float, y_img: float, w_img: float, h_img: float) -> np.ndarray:
    """A narrow central strip over the chest/shirt area, avoiding head, arms, and shorts."""
    img_h, img_w = image.shape[:2]
    top = y_img - h_img
    y0 = min(img_h - 1, max(0, int(top + 0.15 * h_img)))
    y1 = min(img_h, max(y0 + 1, int(top + 0.55 * h_img)))
    x0 = min(img_w - 1, max(0, int(x_img - 0.25 * w_img)))
    x1 = min(img_w, max(x0 + 1, int(x_img + 0.25 * w_img)))
    return image[y0:y1, x0:x1]


# Measured from real broadcast frames: pitch grass sits tightly around hue 40 (of 180).
# A torso crop is never pixel-perfect, so some grass always bleeds in at its edges --
# excluding it matters more than any other preprocessing step here, since grass hue is
# wildly different from any real jersey and a mean is not robust to that contamination.
_GRASS_HUE_RANGE = (25, 55)


def hsv_feature(crops: list[np.ndarray]) -> np.ndarray:
    """Pools pixels from all given BGR crops into one circular-safe color feature.

    Hue is circular (red sits at both 0 and 179 in OpenCV's scale), so it's represented as
    [cos(hue), sin(hue)] rather than averaged directly -- a plain mean of hues straddling the
    wraparound point would land on the wrong color entirely (e.g. red+red averaging to green).

    Includes brightness (value) alongside hue/saturation: two kits can share hue and
    saturation almost exactly and still be visibly different (navy vs black) -- dropping
    that signal entirely left no way to tell them apart.
    """
    pixels = np.concatenate([c.reshape(-1, 3) for c in crops if c.size > 0], axis=0)
    hsv = cv2.cvtColor(pixels.reshape(1, -1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)

    is_grass = (hsv[:, 0] >= _GRASS_HUE_RANGE[0]) & (hsv[:, 0] <= _GRASS_HUE_RANGE[1])
    if not is_grass.all():
        hsv = hsv[~is_grass]

    hue_rad = hsv[:, 0].astype(float) / 180.0 * 2 * np.pi
    saturation = hsv[:, 1].astype(float) / 255.0
    value = hsv[:, 2].astype(float) / 255.0
    return np.array([
        np.mean(np.cos(hue_rad)), np.mean(np.sin(hue_rad)), np.mean(saturation), np.mean(value),
    ])
