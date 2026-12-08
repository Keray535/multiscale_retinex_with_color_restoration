"""Numerical and border checks for the paper's Gaussian surround."""
import numpy as np
import pytest
from scipy.signal import convolve2d

from msrcr.surround import convolve_surround, gaussian_surround


@pytest.mark.parametrize("c", [15, 80, 250])
def test_kernel_normalized_and_symmetric(c):
    kernel = gaussian_surround(c)
    assert kernel.shape == (6 * c + 1, 6 * c + 1)
    assert kernel.dtype == np.float64
    assert np.all(kernel >= 0)
    np.testing.assert_allclose(kernel.sum(), 1, atol=1e-14, rtol=0)
    np.testing.assert_array_equal(kernel, kernel[::-1, ::-1])


def test_kernel_matches_paper_equation():
    x, y = np.meshgrid(np.arange(-3, 4), np.arange(-3, 4))
    expected = np.exp(-(x*x + y*y) / 2.5**2)
    expected /= expected.sum()
    np.testing.assert_allclose(gaussian_surround(2.5, 7), expected)


@pytest.mark.parametrize("c", [15, 80, 250])
@pytest.mark.parametrize("shape", [(17, 23), (1, 9), (9, 1), (1, 1)])
def test_constant_preserved_including_edges(c, shape):
    channel = np.full(shape, 137, dtype=np.uint8)
    result = convolve_surround(channel, c)
    assert result.shape == shape
    assert result.dtype == np.float64
    np.testing.assert_allclose(result, 137, atol=1e-10, rtol=0)


@pytest.mark.parametrize("c", [0.3, 1, 2.5, 8])
def test_matches_direct_reflected_convolution(c):
    channel = np.random.default_rng(42).uniform(1, 255, (7, 9))
    before = channel.copy()
    radius = int(np.ceil(3 * c))
    expected = convolve2d(np.pad(channel, radius, mode="reflect"),
                          gaussian_surround(c), mode="valid")
    np.testing.assert_allclose(convolve_surround(channel, c), expected,
                               atol=1e-10, rtol=0)
    np.testing.assert_array_equal(channel, before)


@pytest.mark.parametrize("c", [0, -1, np.nan, np.inf, 1j, [15]])
def test_invalid_scale(c):
    with pytest.raises(ValueError):
        gaussian_surround(c)
    with pytest.raises(ValueError):
        convolve_surround(np.ones((2, 2)), c)


@pytest.mark.parametrize("size", [0, -1, 2, 3.5, True])
def test_invalid_size(size):
    with pytest.raises(ValueError):
        gaussian_surround(15, size)


@pytest.mark.parametrize("channel", [[], np.ones(3), np.ones((2, 2, 3)),
                                    np.empty((0, 2)), [[np.nan]], [[np.inf]], [[1j]]])
def test_invalid_channel(channel):
    with pytest.raises(ValueError):
        convolve_surround(channel, 15)
