"""Final gain/offset and the complete MSRCR pipeline.

Eq. (6):  R_MSRCR_i = G * (C_i * R_MSR_i + b)

Owner: Selcan Ayberk Aydoğdu
"""
import numpy as np

from .retinex import PAPER_SCALES, msr
from .color_restoration import PAPER_ALPHA, PAPER_BETA, apply_color_restoration

PAPER_GAIN = 192.0
PAPER_OFFSET = -30.0

def _to_uint8(values):
    """Clip to [0, 255], round and convert to uint8."""
    return np.rint(np.clip(values, 0, 255)).astype(np.uint8)

def gain_offset(log_image, gain=PAPER_GAIN, offset=PAPER_OFFSET):
    """Map a log-domain result to the display range [0, 255] with Eq. (6), then clip."""
    log_image = np.asarray(log_image, dtype=np.float64)
    if not np.isfinite(log_image).all():
        raise ValueError("log_image must be finite")
    return _to_uint8(gain * (log_image + offset))

def clipped_share(log_image, gain=PAPER_GAIN, offset=PAPER_OFFSET):
    """Percent of values (pixel x channel) at or beyond 0 and 255 after Eq. (6).

    Returns (percent_at_0, percent_at_255).
    """
    values = gain * (np.asarray(log_image, dtype=np.float64) + offset)
    return float(100 * (values <= 0).mean()), float(100 * (values >= 255).mean())


def msrcr(image, scales=PAPER_SCALES, weights=None, alpha=PAPER_ALPHA, beta=PAPER_BETA,
          gain=PAPER_GAIN, offset=PAPER_OFFSET):
    """Full MSRCR: MSR -> color restoration -> gain/offset. Returns a uint8 RGB image."""
    restored = apply_color_restoration(msr(image, scales, weights), image, alpha, beta)
    return gain_offset(restored, gain, offset)


def msr_display(image, scales=PAPER_SCALES, weights=None):
    """MSR without color restoration, mapped to [0, 255] for display (used in Fig. 2/4 comparisons).

    Eq. (6) constants are meant for C_i * R_MSR, not for R_MSR alone, so we stretch the
    1st-99th percentile (one mapping for all channels) instead. This is our choice.
    """
    output = msr(image, scales, weights)
    low, high = np.percentile(output, (1, 99))
    if high - low < 1e-8:  # flat image: nothing to stretch
        return np.full(output.shape, 128, dtype=np.uint8)
    return _to_uint8(255 * (output - low) / (high - low))
