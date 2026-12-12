import numpy as np

from msrcr import pipeline
from msrcr.color_restoration import apply_color_restoration
from msrcr.retinex import msr

SCALES = (2, 5, 9)


def _image():
    return np.random.default_rng(0).uniform(0, 255, (32, 40, 3))


def test_gain_offset_follows_eq6_and_clips():
    out = pipeline.gain_offset(np.array([0.0, 30.0, 30.5, 40.0]))
    assert out.dtype == np.uint8
    assert out.tolist() == [0, 0, 96, 255]


def test_clipped_share():
    assert pipeline.clipped_share(np.array([0.0, 30.5, 40.0, 50.0])) == (25.0, 50.0)


def test_msrcr_chains_the_three_steps():
    image = _image()
    restored = apply_color_restoration(msr(image, SCALES), image)
    out = pipeline.msrcr(image, SCALES, gain=0.6, offset=300)
    assert out.dtype == np.uint8 and out.shape == image.shape
    np.testing.assert_array_equal(out, pipeline.gain_offset(restored, 0.6, 300))


def test_msr_display_range_and_flat_image():
    out = pipeline.msr_display(_image(), SCALES)
    assert out.dtype == np.uint8 and out.min() == 0 and out.max() == 255
    flat = pipeline.msr_display(np.full((20, 20, 3), 100.0), SCALES)
    assert (flat == 128).all()
