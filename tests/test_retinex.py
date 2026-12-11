"""Tests for msrcr/retinex.py (SSR, Eq. 1, and MSR, Eq. 2).

The surround has its own tests (test_surround.py). Here `convolve_surround` is replaced with
a stand-in, a box blur (plain local average) of width c, so that these tests check our part
only: the logs, eps, per-channel handling and the weights. The properties tested hold for
any normalized local average, the Gaussian included. The last test uses the real surround.
"""
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import uniform_filter

import msrcr.retinex
from msrcr.retinex import PAPER_SCALES, msr, ssr
from msrcr.surround import convolve_surround
from msrcr.utils import load_image

IMAGES_DIR = Path(__file__).resolve().parent.parent / "images"
IMAGE_PATHS = sorted(p for p in IMAGES_DIR.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"})


@pytest.fixture(autouse=True)
def stand_in_surround(monkeypatch):
    """Replace convolve_surround with a box blur and record how it is called."""
    calls = []

    def box_blur(channel, c):
        calls.append((channel.shape, c))
        return uniform_filter(channel, size=int(c), mode="reflect")

    # retinex.py imported the name with "from .surround import ...", so patch it there.
    monkeypatch.setattr(msrcr.retinex, "convolve_surround", box_blur)
    return calls


def patterned_image(seed=0):
    """A small colored image with a random pattern, values in [20, 220] (no zeros)."""
    rng = np.random.default_rng(seed)
    return rng.uniform(20, 220, size=(40, 50, 3))


# --- SSR, Eq. (1)

def test_matches_equation_1():
    # The log is taken AFTER the surround average: log(F * I), not F * log(I).
    # The second is homomorphic filtering, which the paper says causes strong halos.
    image = patterned_image()
    red = image[..., 0]
    expected = np.log(red + 1.0) - np.log(uniform_filter(red, size=15, mode="reflect") + 1.0)
    np.testing.assert_allclose(ssr(image, 15)[..., 0], expected, atol=1e-12)


def test_uniform_image_gives_zero():
    flat = np.full((30, 40, 3), 90.0)
    np.testing.assert_allclose(ssr(flat, 15), 0.0, atol=1e-12)


def test_lighter_than_surround_is_positive_darker_is_negative():
    image = np.full((31, 31), 50.0)
    image[15, 15] = 200.0  # one bright pixel on a darker background
    out = ssr(image, 9)
    assert out[15, 15] > 0
    assert out[15, 14] < 0  # its neighbors are darker than their (brightened) surround


def test_brighter_light_cancels_out():
    # I = L * r: multiplying the whole image by L (more light) must not change the output.
    # With a tiny eps the cancellation is exact up to rounding.
    image = patterned_image()
    np.testing.assert_allclose(ssr(10 * image, 15, eps=1e-9), ssr(image, 15, eps=1e-9), atol=1e-6)


def test_colored_light_cancels_out():
    # An orange light scales R, G and B by different amounts. Each channel is divided by
    # its own surround, so the color of the light cancels too (color constancy).
    image = patterned_image()
    orange_light = np.array([2.0, 1.0, 0.5])
    np.testing.assert_allclose(ssr(image * orange_light, 15, eps=1e-9), ssr(image, 15, eps=1e-9), atol=1e-6)


def test_black_pixels_stay_finite():
    image = patterned_image()
    image[:10] = 0.0  # a fully black band: log(0) would be -inf without eps
    assert np.isfinite(ssr(image, 15)).all()


def test_each_channel_is_processed_on_its_own_with_c_unchanged(stand_in_surround):
    image = patterned_image()
    out = ssr(image, 15)
    assert out.shape == image.shape and out.dtype == np.float64
    assert stand_in_surround == [((40, 50), 15)] * 3  # three 2-D channels, c passed as is


def test_grayscale_and_uint8_input():
    gray = patterned_image()[..., 0]
    assert ssr(gray, 15).shape == gray.shape
    as_uint8 = np.rint(patterned_image()).astype(np.uint8)
    np.testing.assert_allclose(ssr(as_uint8, 15), ssr(as_uint8.astype(np.float64), 15))


@pytest.mark.parametrize("bad", [np.full((4, 4, 3), -1.0), np.full((4, 4, 3), np.nan), np.zeros((2, 2, 2, 2))],
                         ids=["negative", "nan", "4d"])
def test_ssr_rejects_bad_images(bad):
    with pytest.raises(ValueError):
        ssr(bad, 15)


def test_ssr_rejects_non_positive_eps():
    with pytest.raises(ValueError):
        ssr(patterned_image(), 15, eps=0)


# --- MSR, Eq. (2)

def test_msr_uniform_image_gives_zero():
    flat = np.full((30, 40, 3), 90.0)
    np.testing.assert_allclose(msr(flat), 0.0, atol=1e-12)


def test_msr_black_pixels_stay_finite():
    image = patterned_image()
    image[:10] = 0.0
    assert np.isfinite(msr(image)).all()


def test_msr_default_is_equal_weights_of_paper_scales():
    image = patterned_image()
    expected = sum(ssr(image, c) for c in PAPER_SCALES) / 3
    np.testing.assert_allclose(msr(image), expected, atol=1e-12)


def test_msr_custom_weights():
    image = patterned_image()
    expected = 0.25 * ssr(image, 15) + 0.75 * ssr(image, 80)
    np.testing.assert_allclose(msr(image, scales=(15, 80), weights=(0.25, 0.75)), expected, atol=1e-12)


@pytest.mark.parametrize("weights", [(0.5, 0.5, 0.5), (1.0, 0.0)], ids=["sum_not_1", "wrong_length"])
def test_msr_rejects_bad_weights(weights):
    with pytest.raises(ValueError):
        msr(patterned_image(), weights=weights)


def test_msr_rejects_empty_scales():
    with pytest.raises(ValueError):
        msr(patterned_image(), scales=())


@pytest.mark.parametrize("path", IMAGE_PATHS, ids=lambda p: p.name)
def test_msr_on_test_images_is_finite(path, monkeypatch):
    # The whole method together: undo the stand-in and use the real Gaussian surround.
    monkeypatch.setattr(msrcr.retinex, "convolve_surround", convolve_surround)
    image = load_image(path)
    out = msr(image)
    assert out.shape == image.shape
    assert np.isfinite(out).all()
