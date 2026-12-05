"""Gaussian surround function F(x, y) and its convolution with an image.

Paper, Sec. III:  F(x, y) = K * exp(-(x^2 + y^2) / c^2),  with K chosen so that sum(F) = 1.

Owner: Sude Yolcubal
"""
import numpy as np


def gaussian_surround(c, size=None):
    """Return the normalized 2-D surround kernel for scale constant `c`.

    `size` is the kernel width in pixels (odd). If None, choose it from `c`
    so that the kernel tails are negligible. The kernel must sum to 1.
    """
    raise NotImplementedError


def convolve_surround(channel, c):
    """Convolve one image channel (2-D float array) with the surround of scale `c`.

    Must be fast enough for c = 250 (use FFT or a separable kernel).
    Borders must not darken the image edges (e.g. reflect padding).
    """
    raise NotImplementedError
