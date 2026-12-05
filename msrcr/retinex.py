"""Single-scale and multiscale Retinex.

Eq. (1):  R_i(x, y) = log I_i(x, y) - log[F(x, y) * I_i(x, y)]
Eq. (2):  R_MSR_i   = sum_n  w_n * R_n_i

Owner: Kadir Eray Güven
"""
import numpy as np

from .surround import convolve_surround

PAPER_SCALES = (15, 80, 250)


def ssr(image, c, eps=1.0):
    """Single-scale Retinex of an RGB float image for scale `c`, applied per channel.

    `eps` is added before the log to avoid log(0). Returns a float array (log domain).
    """
    raise NotImplementedError


def msr(image, scales=PAPER_SCALES, weights=None, eps=1.0):
    """Multiscale Retinex: weighted sum of SSR outputs.

    `weights` defaults to equal weights 1/N. Returns a float array (log domain).
    """
    raise NotImplementedError
