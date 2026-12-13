"""Tests for msrcr/color_restoration.py (Eq. 3, 4 and 5)."""
from pathlib import Path

import numpy as np
import pytest

from msrcr.color_restoration import (
    PAPER_ALPHA,
    PAPER_BETA,
    apply_color_restoration,
    chromaticity,
    color_restoration_function,
)
from msrcr.retinex import msr
from msrcr.utils import load_image

IMAGES_DIR = Path(__file__).resolve().parent.parent / "images"
IMAGE_PATHS = sorted(p for p in IMAGES_DIR.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"})


def random_image(seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(0, 255, size=(20, 30, 3))


# --- chromaticity, Eq. (3)

def test_channels_sum_to_one():
    np.testing.assert_allclose(chromaticity(random_image()).sum(axis=2), 1.0, atol=1e-12)


def test_matches_equation_3():
    image = random_image() + 10  # no zeros, tiny eps = plain Eq. 3
    expected = image / image.sum(axis=2, keepdims=True)
    np.testing.assert_allclose(chromaticity(image, eps=1e-12), expected, atol=1e-12)


def test_hand_computed_pixel():
    # (99, 49, 49) + eps 1 = (100, 50, 50), total 200
    pixel = np.array([[[99.0, 49.0, 49.0]]])
    np.testing.assert_allclose(chromaticity(pixel)[0, 0], [0.5, 0.25, 0.25])


def test_black_pixel_is_gray_not_nan():
    black = np.zeros((5, 5, 3))
    out = chromaticity(black)
    assert np.isfinite(out).all()
    np.testing.assert_allclose(out, 1 / 3)


def test_brighter_light_does_not_change_chromaticity():
    # 4x more light, same colors -> same shares
    image = random_image() + 1
    np.testing.assert_allclose(chromaticity(4 * image, eps=1e-12), chromaticity(image, eps=1e-12), atol=1e-12)


def test_uint8_and_float_give_the_same_result():
    image = np.rint(random_image()).astype(np.uint8)
    np.testing.assert_allclose(chromaticity(image), chromaticity(image.astype(np.float64)))


# --- CRF, Eq. (5)

def test_crf_matches_equation_5():
    image = random_image() + 10
    total = image.sum(axis=2, keepdims=True)
    # second form of Eq. 5: beta * (log(alpha * I_i) - log(sum I_j))
    expected = PAPER_BETA * (np.log(PAPER_ALPHA * image) - np.log(total))
    np.testing.assert_allclose(color_restoration_function(image, eps=1e-12), expected, atol=1e-9)


def test_gray_pixel_gets_the_same_crf_in_every_channel():
    gray = np.full((4, 4, 3), 80.0)
    crf = color_restoration_function(gray)
    np.testing.assert_allclose(crf, PAPER_BETA * np.log(PAPER_ALPHA / 3))  # about 171


def test_dominant_channel_gets_the_largest_crf():
    reddish = np.zeros((4, 4, 3))
    reddish[...] = [200.0, 60.0, 40.0]
    crf = color_restoration_function(reddish)[0, 0]
    assert crf[0] > crf[1] > crf[2]


def test_beta_scales_the_crf():
    image = random_image()
    np.testing.assert_allclose(color_restoration_function(image, beta=2 * PAPER_BETA),
                               2 * color_restoration_function(image))


# --- apply, Eq. (4)

def test_apply_is_crf_times_msr():
    image = random_image()
    msr_out = np.random.default_rng(1).normal(size=image.shape)
    np.testing.assert_allclose(apply_color_restoration(msr_out, image),
                               color_restoration_function(image) * msr_out)


def test_gray_image_keeps_its_gray():
    # same CRF in all channels -> channels stay equal
    gray = np.full((10, 10, 3), 120.0)
    gray[3:6, 3:6] = 30.0
    msr_out = np.repeat(np.random.default_rng(2).normal(size=(10, 10, 1)), 3, axis=2)
    out = apply_color_restoration(msr_out, gray)
    np.testing.assert_allclose(out[..., 0], out[..., 1])
    np.testing.assert_allclose(out[..., 1], out[..., 2])


def test_restoration_brings_back_the_dominant_channel():
    # MSR output is gray but the original is red, red should be the largest after Eq. 4
    red_image = np.full((5, 5, 3), [180.0, 50.0, 40.0])
    grayed_msr = np.full((5, 5, 3), 0.5)
    out = apply_color_restoration(grayed_msr, red_image)
    assert (out[..., 0] > out[..., 1]).all() and (out[..., 0] > out[..., 2]).all()


# --- bad inputs

@pytest.mark.parametrize("shape", [(10, 10), (10, 10, 1), (0, 0, 3)])
def test_wrong_shape_raises(shape):
    with pytest.raises(ValueError):
        chromaticity(np.ones(shape))


@pytest.mark.parametrize("bad", [-1.0, np.nan, np.inf])
def test_bad_values_raise(bad):
    image = random_image()
    image[0, 0, 0] = bad
    with pytest.raises(ValueError):
        chromaticity(image)


def test_bad_constants_raise():
    with pytest.raises(ValueError):
        chromaticity(random_image(), eps=0)
    with pytest.raises(ValueError):
        color_restoration_function(random_image(), alpha=0)


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        apply_color_restoration(np.zeros((5, 5, 3)), np.ones((6, 5, 3)))


# --- real images

@pytest.mark.parametrize("path", IMAGE_PATHS, ids=lambda p: p.stem)
def test_runs_on_all_test_images(path):
    image = load_image(path)
    out = apply_color_restoration(msr(image), image)
    assert out.shape == image.shape
    assert np.isfinite(out).all()
