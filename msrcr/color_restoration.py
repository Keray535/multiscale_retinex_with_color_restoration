"""Color restoration for the multiscale Retinex.

Eq. (3):  I'_i = I_i / sum_j I_j                (chromaticity)
Eq. (5):  C_i  = beta * log(alpha * I'_i)       (color restoration function, CRF)
Eq. (4):  R_MSRCR_i = C_i * R_MSR_i

Owner: Bilal Kutluca
"""
import numpy as np

PAPER_ALPHA = 125.0
PAPER_BETA = 46.0


def chromaticity(image, eps=1.0):
    """Each channel's share of the total brightness, Eq. (3)."""
    raise NotImplementedError


def color_restoration_function(image, alpha=PAPER_ALPHA, beta=PAPER_BETA, eps=1.0):
    """Color restoration function C_i of Eq. (5), per channel."""
    raise NotImplementedError


def apply_color_restoration(msr_output, image, alpha=PAPER_ALPHA, beta=PAPER_BETA):
    """Multiply the MSR output by the CRF of the original image, Eq. (4). Log domain."""
    raise NotImplementedError
