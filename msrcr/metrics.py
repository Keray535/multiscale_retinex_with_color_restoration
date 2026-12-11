"""Numbers for comparing enhancement methods (notebook section 5, #56).

All of them are computed from an RGB image with NumPy only:
- mean brightness: mean of the luminance Y, 0-255
- RMS contrast: standard deviation of Y / 255, 0-0.5
- entropy: Shannon entropy of the 256-level histogram of Y, in bits, 0-8
- mean saturation: HSV saturation (max - min) / max, 0-1, over pixels that are not too dark

Y uses the ITU-R BT.601 weights, the same Y that baselines.py equalizes (OpenCV's YCrCb).

Owner: Bedirhan Kalkan
"""
import numpy as np

LUMA_WEIGHTS = (0.299, 0.587, 0.114)


def _check_rgb(image):
    img = np.asarray(image, dtype=np.float64)
    if img.ndim != 3 or img.shape[2] != 3 or img.size == 0:
        raise ValueError(f"Expected an (H, W, 3) RGB image, got shape {img.shape}")
    if not np.isfinite(img).all() or img.min() < 0 or img.max() > 255:
        raise ValueError("Image values must be finite and in [0, 255]")
    return img


def luminance(image):
    """Luminance Y = 0.299 R + 0.587 G + 0.114 B, float in [0, 255].

    image: (H, W, 3) RGB, float in [0, 255] (as from load_image) or uint8.
    """
    return _check_rgb(image) @ np.array(LUMA_WEIGHTS)


def mean_brightness(image):
    """Mean of Y, 0-255."""
    return float(luminance(image).mean())


def rms_contrast(image):
    """Standard deviation of Y / 255: 0 for a flat image, 0.5 for half black and half white."""
    return float((luminance(image) / 255.0).std())


def entropy(image):
    """Shannon entropy of the 256-level histogram of Y, in bits (0-8).

    It measures how many different brightness levels are used, and how evenly. A flat image
    gives 0; an image that uses all 256 levels equally often gives 8. A mapping that sends
    each level of Y to one level, such as global histogram equalization of Y, can merge
    levels but not split them, so it cannot raise the entropy of Y itself. Small changes can
    still come from rounding when the result is converted back to RGB.
    """
    levels = np.rint(luminance(image)).astype(np.int64)
    p = np.bincount(levels.ravel(), minlength=256) / levels.size
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum() + 0.0)  # + 0.0 turns -0.0 into 0.0


def mean_saturation(image, min_value=25):
    """Mean HSV saturation (max - min) / max over the pixels whose max(R, G, B) > min_value.

    Saturation is how strong a color is compared with gray: 0 for gray, 1 for a pure color.
    Very dark pixels are left out: there a difference of one or two levels caused by noise
    already gives a saturation near 1 (for example R, G, B = 3, 2, 0 gives 1).
    Returns NaN if no pixel is brighter than min_value.
    """
    img = _check_rgb(image)
    brightest, darkest = img.max(axis=2), img.min(axis=2)
    keep = brightest > min_value
    if not keep.any():
        return float("nan")
    return float(((brightest[keep] - darkest[keep]) / brightest[keep]).mean())


def summarize(image, min_value=25):
    """All four numbers of one image, as a dict."""
    return {
        "mean_brightness": mean_brightness(image),
        "rms_contrast": rms_contrast(image),
        "entropy": entropy(image),
        "mean_saturation": mean_saturation(image, min_value),
    }
