"""Comparison baselines: global histogram equalization and CLAHE.

These are NOT part of our method; library functions are allowed here only for comparison.

Owner: Bedirhan Kalkan
"""
import numpy as np


def histogram_equalization(image):
    """Equalize the luminance channel of an RGB image (e.g. in YCrCb or Lab), keep the colors."""
    raise NotImplementedError


def clahe(image, clip_limit=2.0, tile_grid_size=(8, 8)):
    """CLAHE on the luminance channel of an RGB image."""
    raise NotImplementedError
