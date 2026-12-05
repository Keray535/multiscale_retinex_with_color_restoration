"""Image loading, saving and display helpers.

Owner: Bedirhan Kalkan
"""
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np


def load_image(path):
    """Read an image from disk as an RGB float64 array with values in [0, 255].

    Returns an array of shape (H, W, 3). Grayscale images are stacked to 3 channels,
    an alpha channel is dropped and 16-bit (uint16) images are scaled down to [0, 255].
    Floating-point images (e.g. EXR, float TIFF) are not supported and raise ValueError.
    Non-ASCII paths are supported (the file is decoded from memory).

    Note: the image is decoded with IMREAD_UNCHANGED (needed for alpha and 16-bit data),
    so EXIF orientation is NOT applied. The test images are stored upright.
    """
    path = os.fspath(path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Image not found: {path}")
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        raise ValueError(f"Could not decode image (empty file): {path}")
    try:
        img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    except cv2.error as exc:
        raise ValueError(f"Could not decode image: {path} ({exc})") from exc
    if img is None:
        raise ValueError(f"Could not decode image: {path}")
    src_dtype = img.dtype
    if src_dtype not in (np.uint8, np.uint16):
        raise ValueError(f"Unsupported image dtype {src_dtype} (only 8/16-bit integer images): {path}")

    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    elif img.shape[2] == 1:
        img = np.repeat(img, 3, axis=2)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    img = img.astype(np.float64)
    if src_dtype == np.uint16:
        img = img / 257.0
    return img


def save_image(path, image):
    """Clip `image` to [0, 255], convert to uint8 and write it to `path` (RGB input).

    `image` may be (H, W) grayscale or (H, W, 3) RGB. Parent folders are created and
    the format is chosen from the file extension.
    """
    path = os.fspath(path)
    arr = np.asarray(image, dtype=np.float64)
    arr = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)
    arr = np.rint(np.clip(arr, 0, 255)).astype(np.uint8)
    if arr.ndim == 3 and arr.shape[2] == 3:
        try:
            arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        except cv2.error as exc:
            raise ValueError(f"Could not convert image of shape {arr.shape}: {exc}") from exc
    elif arr.ndim != 2:
        raise ValueError(f"Expected (H, W) or (H, W, 3) image, got shape {arr.shape}")

    ext = os.path.splitext(path)[1]
    if not ext:
        raise ValueError(f"Path has no file extension: {path}")
    try:
        ok, buf = cv2.imencode(ext, arr)
    except cv2.error as exc:
        raise ValueError(f"Could not encode image as '{ext}': {exc}") from exc
    if not ok:
        raise ValueError(f"Could not encode image as '{ext}'")
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    buf.tofile(path)


def show_images(images, titles=None, cols=3, figsize_per_image=4):
    """Show a list of RGB (or grayscale) images side by side in a Matplotlib grid.

    Float arrays are assumed to be in [0, 255]; uint8 arrays are shown as they are.
    Returns the Matplotlib figure.
    """
    n = len(images)
    cols = max(1, min(cols, n)) if n else 1
    rows = max(1, -(-n // cols))
    fig, axes = plt.subplots(rows, cols,
                             figsize=(figsize_per_image * cols, figsize_per_image * rows),
                             squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for i, img in enumerate(images):
        img = np.asarray(img)
        if img.ndim == 3 and img.shape[2] == 1:
            img = img[..., 0]
        ax = axes[i // cols][i % cols]
        if img.dtype != np.uint8:
            img = np.clip(img.astype(np.float64) / 255.0, 0, 1)
        if img.ndim == 2:
            ax.imshow(img, cmap="gray", vmin=0, vmax=1 if img.dtype != np.uint8 else 255)
        else:
            ax.imshow(img)
        if titles is not None and i < len(titles):
            ax.set_title(titles[i], fontsize=10)
    fig.tight_layout()
    return fig
