"""Final gain/offset and the complete MSRCR pipeline.

Eq. (6):  R_MSRCR_i = G * (C_i * R_MSR_i + b)

Owner: Selcan Ayberk Aydoğdu
"""
import numpy as np

from .retinex import PAPER_SCALES, msr
from .color_restoration import PAPER_ALPHA, PAPER_BETA, apply_color_restoration

PAPER_GAIN = 192.0
PAPER_OFFSET = -30.0


def gain_offset(log_image, gain=PAPER_GAIN, offset=PAPER_OFFSET):
    """Map a log-domain result to the display range [0, 255] with Eq. (6), then clip."""
    raise NotImplementedError


def msrcr(image, scales=PAPER_SCALES, weights=None, alpha=PAPER_ALPHA, beta=PAPER_BETA,
          gain=PAPER_GAIN, offset=PAPER_OFFSET):
    """Full MSRCR: MSR -> color restoration -> gain/offset. Returns a uint8 RGB image."""
    raise NotImplementedError


def msr_display(image, scales=PAPER_SCALES, weights=None):
    """MSR without color restoration, mapped to [0, 255] for display (used in Fig. 2/4 comparisons)."""
    raise NotImplementedError
