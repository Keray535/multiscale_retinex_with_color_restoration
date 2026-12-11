"""Tests for msrcr/metrics.py: images whose answers are known by hand."""
import cv2
import numpy as np
import pytest

from msrcr import metrics


def rgb(r, g, b, shape=(20, 30)):
    return np.broadcast_to(np.array([r, g, b], dtype=np.float64), shape + (3,)).copy()


def test_luminance_matches_opencv_y():
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, size=(40, 50, 3), dtype=np.uint8)
    opencv_y = cv2.cvtColor(image, cv2.COLOR_RGB2YCrCb)[..., 0]
    # OpenCV rounds Y to an integer, with fixed-point weights, so allow a bit over 0.5.
    assert np.abs(metrics.luminance(image) - opencv_y).max() <= 0.51


def test_flat_image():
    flat = rgb(100, 100, 100)
    assert metrics.mean_brightness(flat) == pytest.approx(100)
    assert metrics.rms_contrast(flat) == pytest.approx(0, abs=1e-12)
    assert metrics.entropy(flat) == 0
    assert metrics.mean_saturation(flat) == 0


def test_half_black_half_white():
    image = rgb(0, 0, 0)
    image[:, 15:] = 255
    assert metrics.mean_brightness(image) == pytest.approx(127.5)
    assert metrics.rms_contrast(image) == pytest.approx(0.5)
    assert metrics.entropy(image) == pytest.approx(1.0)  # two equally likely levels = 1 bit


def test_all_levels_equally_often_give_8_bits():
    gray = np.repeat(np.arange(256, dtype=np.float64), 4).reshape(32, 32)
    assert metrics.entropy(np.stack([gray] * 3, axis=-1)) == pytest.approx(8.0)


def test_saturation_of_pure_and_mixed_colors():
    assert metrics.mean_saturation(rgb(200, 0, 0)) == pytest.approx(1.0)
    assert metrics.mean_saturation(rgb(200, 100, 100)) == pytest.approx(0.5)


def test_saturation_leaves_out_dark_noise():
    image = rgb(200, 100, 100)  # saturation 0.5
    image[:10] = (3, 2, 0)  # near-black noise: saturation 1 if it were counted
    assert metrics.mean_saturation(image) == pytest.approx(0.5)
    assert metrics.mean_saturation(image, min_value=0) == pytest.approx(0.75)
    assert np.isnan(metrics.mean_saturation(rgb(3, 2, 0)))


def test_uint8_and_float_give_the_same_numbers():
    rng = np.random.default_rng(1)
    image = rng.integers(0, 256, size=(40, 50, 3), dtype=np.uint8)
    assert metrics.summarize(image) == pytest.approx(metrics.summarize(image.astype(np.float64)))


@pytest.mark.parametrize("bad", [np.zeros((4, 4)), np.full((4, 4, 3), 300.0), np.full((4, 4, 3), -1.0),
                                 np.full((4, 4, 3), np.nan)], ids=["gray_2d", "above_255", "negative", "nan"])
def test_rejects_bad_images(bad):
    with pytest.raises(ValueError):
        metrics.summarize(bad)
