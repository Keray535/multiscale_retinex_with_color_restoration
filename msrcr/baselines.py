"""Comparison baselines: global histogram equalization and CLAHE.

These are NOT part of our method; library functions are allowed here only for comparison.

Why we work on luminance and not on R, G, B separately:
equalizing each channel on its own stretches the three histograms by different amounts,
so the R:G:B ratio of a pixel changes and the colors shift (a warm lamp-lit room, for
example, turns grey or gets a color cast). Instead we convert to YCrCb, change only the
brightness channel Y and keep the two color-difference channels Cr and Cb.

Side effect to expect: Cr and Cb stay fixed while Y goes up, so dark pixels that are
brightened move toward grey and look less saturated. This is how the baselines behave,
not a bug, and the mean-saturation metric in the comparison (#56) will show it.

Owner: Bedirhan Kalkan
"""
import cv2
import numpy as np


def _to_uint8_rgb(image):
    """Check that `image` is (H, W, 3) RGB and convert it to uint8, which OpenCV needs here."""
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected an (H, W, 3) RGB image, got shape {arr.shape}")
    if arr.dtype == np.uint8:
        return arr
    arr = np.nan_to_num(arr.astype(np.float64), nan=0.0, posinf=255.0, neginf=0.0)
    return np.rint(np.clip(arr, 0, 255)).astype(np.uint8)


def _on_luminance(image, transform):
    """Apply `transform` to the Y channel of an RGB image, keep Cr and Cb, return RGB uint8."""
    ycrcb = cv2.cvtColor(_to_uint8_rgb(image), cv2.COLOR_RGB2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    return cv2.cvtColor(cv2.merge([transform(y), cr, cb]), cv2.COLOR_YCrCb2RGB)


def histogram_equalization(image):
    """Global histogram equalization of the luminance (Y) channel; the colors are kept.

    One mapping for the whole image, built from the cumulative histogram of Y, spreads the
    brightness levels as evenly as possible over 0-255. It is a point operation: the same
    input value gets the same output everywhere, in shadow or in sun.

    image: (H, W, 3) RGB, float in [0, 255] (as from load_image) or uint8.
    Returns an (H, W, 3) RGB uint8 image.
    """
    return _on_luminance(image, cv2.equalizeHist)


def clahe(image, clip_limit=2.0, tile_grid_size=(8, 8)):
    """CLAHE (Contrast Limited Adaptive Histogram Equalization) of the luminance channel.

    The image is split into tile_grid_size = (columns, rows) tiles and each tile gets its
    own equalization mapping; the mappings are blended bilinearly between tile centres so
    that no block edges show. Unlike global HE this is a local operation.

    Before equalizing, each tile's histogram is clipped at clip_limit times the mean bin
    height and the excess is spread over all bins. This limits how much contrast, and
    noise, is amplified in flat or dark areas. clip_limit follows OpenCV's convention
    (typical values 1-4); scikit-image's clip_limit is on a different 0-1 scale.

    image: (H, W, 3) RGB, float in [0, 255] (as from load_image) or uint8.
    Returns an (H, W, 3) RGB uint8 image.
    """
    if clip_limit <= 0:
        raise ValueError(f"clip_limit must be positive, got {clip_limit}")
    tiles = tuple(int(t) for t in tile_grid_size)
    operator = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tiles)
    return _on_luminance(image, operator.apply)
