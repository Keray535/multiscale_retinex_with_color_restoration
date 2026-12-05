"""Tests for msrcr/baselines.py (histogram equalization and CLAHE on luminance)."""
from pathlib import Path

import numpy as np
import pytest

from msrcr.baselines import clahe, histogram_equalization
from msrcr.utils import load_image

DIM_LIGHT_DIR = Path(__file__).resolve().parent.parent / "images" / "dim_light"
DIM_LIGHT_PATHS = sorted(p for p in DIM_LIGHT_DIR.glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
BASELINES = [histogram_equalization, clahe]


def dark_image(seed=0):
    """A small, dark, colored test image: float values in [0, 60]."""
    rng = np.random.default_rng(seed)
    return rng.uniform(0, 60, size=(64, 64, 3))


@pytest.mark.parametrize("method", BASELINES, ids=lambda f: f.__name__)
@pytest.mark.parametrize("path", DIM_LIGHT_PATHS, ids=lambda p: p.name)
def test_runs_on_dim_light_photos(method, path):
    image = load_image(path)
    out = method(image)
    assert out.dtype == np.uint8
    assert out.shape == image.shape


@pytest.mark.parametrize("method", BASELINES, ids=lambda f: f.__name__)
def test_dark_image_gets_brighter(method):
    image = dark_image()
    assert method(image).mean() > image.mean() + 10


@pytest.mark.parametrize("method", BASELINES, ids=lambda f: f.__name__)
def test_color_cast_is_kept(method):
    # A dark reddish image (R = 2k, G = k, B = k/2). Equalizing R, G and B separately would
    # stretch all three to the full range and turn it grey; on luminance it stays reddish.
    k = dark_image()[..., :1]
    reddish = np.concatenate([2 * k, k, k / 2], axis=2)
    out = method(reddish).astype(np.float64)
    r, g, b = out[..., 0].mean(), out[..., 1].mean(), out[..., 2].mean()
    assert r > g + 10 and g > b + 5


@pytest.mark.parametrize("method", BASELINES, ids=lambda f: f.__name__)
def test_grey_stays_grey(method):
    # Only Y changes; Cr = Cb = 128 means "no color", so R = G = B must survive.
    grey = np.repeat(dark_image()[..., :1], 3, axis=2)
    out = method(grey)
    np.testing.assert_array_equal(out[..., 0], out[..., 1])
    np.testing.assert_array_equal(out[..., 1], out[..., 2])


@pytest.mark.parametrize("method", BASELINES, ids=lambda f: f.__name__)
def test_float_and_uint8_input_give_same_result(method):
    as_uint8 = np.rint(dark_image()).astype(np.uint8)
    np.testing.assert_array_equal(method(as_uint8.astype(np.float64)), method(as_uint8))


@pytest.mark.parametrize("method", BASELINES, ids=lambda f: f.__name__)
def test_wrong_shape_raises(method):
    with pytest.raises(ValueError):
        method(np.zeros((8, 8)))


def test_clahe_rejects_non_positive_clip_limit():
    with pytest.raises(ValueError):
        clahe(dark_image(), clip_limit=0)
