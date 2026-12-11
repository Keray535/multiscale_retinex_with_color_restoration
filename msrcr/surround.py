"""Gaussian surround function F(x, y) and its convolution with an image.

Paper, Sec. III:  F(x, y) = K * exp(-(x^2 + y^2) / c^2),  with K chosen so that sum(F) = 1.

Owner: Sude Yolcubal
"""
import numpy as np
from scipy.signal import fftconvolve


def _gaussian_weights(c, size=None):
    """Build one normalized axis of the separable surround."""
    if not np.isscalar(c) or not np.isrealobj(c):
        raise ValueError("c must be a finite positive scalar")
    c = float(c)
    if not np.isfinite(c) or c <= 0:
        raise ValueError("c must be a finite positive scalar")
    if size is None:
        size = 2 * int(np.ceil(3 * c)) + 1
    if (isinstance(size, (bool, np.bool_))
            or not isinstance(size, (int, np.integer))
            or size <= 0 or size % 2 == 0):
        raise ValueError("size must be a positive odd integer")
    x = np.arange(size, dtype=np.float64) - size // 2
    with np.errstate(over="ignore"):
        weights = np.exp(-np.square(x / c))
    return weights / weights.sum()


def gaussian_surround(c, size=None):
    """Return the normalized 2-D surround kernel for scale constant `c`.

    `size` is the kernel width in pixels (odd). If None, choose it from `c`
    so that the kernel tails are negligible: radius = ceil(3*c), omitting
    less than 4.5e-5 of the continuous 2-D mass. Here sigma = c/sqrt(2),
    not c. The returned float64 kernel sums to 1 on its finite support.
    """
    weights = _gaussian_weights(c, size)
    return np.outer(weights, weights)


def convolve_surround(channel, c):
    """Convolve one image channel (2-D float array) with the surround of scale `c`.

    Uses two 1-D FFT convolutions with our own NumPy Gaussian weights.
    Each axis is reflect-padded (without repeating the edge pixel) by
    ceil(3*c); valid convolution then returns exactly the input shape.
    Even when the kernel is wider than the image, reflection preserves
    constants at the borders. Singleton axes extend their only value.

    Returns float64 without clipping or rescaling. Input must be a nonempty,
    finite, real 2-D array. FFT roundoff is typically at machine precision.
    """
    weights = _gaussian_weights(c)
    channel = np.asarray(channel)
    if channel.ndim != 2 or channel.size == 0 or not np.isrealobj(channel):
        raise ValueError("channel must be a nonempty real 2-D array")
    result = np.asarray(channel, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError("channel must contain only finite values")
    radius = weights.size // 2
    for axis in (0, 1):
        padding = [(0, 0), (0, 0)]
        padding[axis] = (radius, radius)
        padded = np.pad(result, padding, mode="reflect")
        kernel = weights[:, None] if axis == 0 else weights[None, :]
        result = fftconvolve(padded, kernel, mode="valid", axes=axis)
    return result
