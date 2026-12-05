"""Image loading, saving and display helpers.

Owner: Bedirhan Kalkan
"""
import numpy as np


def load_image(path):
    """Read an image from disk as an RGB float64 array with values in [0, 255].

    Returns an array of shape (H, W, 3). Grayscale images are stacked to 3 channels.
    """
    raise NotImplementedError


def save_image(path, image):
    """Clip `image` to [0, 255], convert to uint8 and write it to `path` (RGB input)."""
    raise NotImplementedError


def show_images(images, titles=None, cols=3, figsize_per_image=4):
    """Show a list of RGB images side by side in a Matplotlib grid."""
    raise NotImplementedError
