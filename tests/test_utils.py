"""Tests for msrcr/utils.py (image I/O and display helpers)."""
from pathlib import Path

import cv2
import numpy as np
import pytest
from matplotlib.figure import Figure
from PIL import Image

from msrcr.utils import load_image, save_image, show_images

IMAGES_DIR = Path(__file__).resolve().parent.parent / "images"
IMAGE_PATHS = sorted(p for p in IMAGES_DIR.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"})


def test_test_images_exist():
    assert IMAGE_PATHS, f"no images found under {IMAGES_DIR}"


@pytest.mark.parametrize("path", IMAGE_PATHS, ids=lambda p: p.name)
def test_load_test_images(path):
    img = load_image(path)
    assert img.dtype == np.float64
    assert img.ndim == 3 and img.shape[2] == 3
    assert img.min() >= 0 and img.max() <= 255

    # Same pixels as Pillow's RGB, so channels are not swapped to BGR.
    # JPEG decoders may differ by a level or two, hence the small tolerance.
    with Image.open(path) as pil:
        expected = np.asarray(pil.convert("RGB"), dtype=np.float64)
    assert img.shape == expected.shape
    assert np.abs(img - expected).max() <= 3


def test_png_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    original = rng.integers(0, 256, size=(8, 10, 3)).astype(np.float64)
    out = tmp_path / "sub" / "round_trip.png"  # parent folder is created by save_image
    save_image(out, original)
    np.testing.assert_array_equal(load_image(out), original)


def test_channel_order_is_rgb(tmp_path):
    red = np.zeros((4, 4, 3))
    red[..., 0] = 255
    out = tmp_path / "red.png"
    save_image(out, red)
    np.testing.assert_array_equal(load_image(out), red)
    assert cv2.imread(str(out))[0, 0].tolist() == [0, 0, 255]  # OpenCV sees BGR


def test_grayscale_is_stacked_to_three_channels(tmp_path):
    gray = np.arange(12, dtype=np.float64).reshape(3, 4) * 20
    out = tmp_path / "gray.png"
    save_image(out, gray)
    img = load_image(out)
    assert img.shape == (3, 4, 3)
    for c in range(3):
        np.testing.assert_array_equal(img[..., c], gray)


def test_save_handles_nan_inf_and_out_of_range(tmp_path):
    arr = np.full((2, 2, 3), 100.0)
    arr[0, 0] = np.nan
    arr[0, 1] = np.inf
    arr[1, 0] = -np.inf
    arr[1, 1] = 300.0
    out = tmp_path / "weird.png"
    save_image(out, arr)
    img = load_image(out)
    assert np.isfinite(img).all()
    np.testing.assert_array_equal(img[0, 0], [0, 0, 0])
    np.testing.assert_array_equal(img[0, 1], [255, 255, 255])
    np.testing.assert_array_equal(img[1, 0], [0, 0, 0])
    np.testing.assert_array_equal(img[1, 1], [255, 255, 255])


def test_uint16_is_scaled_to_0_255(tmp_path):
    data = np.array([[0, 257, 65535]], dtype=np.uint16)
    out = tmp_path / "deep.png"
    ok, buf = cv2.imencode(".png", data)
    assert ok
    buf.tofile(str(out))
    img = load_image(out)
    assert img.shape == (1, 3, 3)
    np.testing.assert_allclose(img[0, :, 0], [0, 1, 255])


def test_zero_byte_file_raises_value_error(tmp_path):
    empty = tmp_path / "empty.png"
    empty.write_bytes(b"")
    with pytest.raises(ValueError):
        load_image(empty)


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_image(tmp_path / "nope.png")


def test_unsupported_extension_raises_value_error(tmp_path):
    with pytest.raises(ValueError):
        save_image(tmp_path / "image.xyz", np.zeros((2, 2, 3)))


def test_show_images_returns_figure():
    import matplotlib.pyplot as plt

    images = [np.zeros((4, 4, 3)), np.full((4, 4), 128.0), np.zeros((4, 4, 3), dtype=np.uint8)]
    fig = show_images(images, titles=["a", "b", "c"], cols=2)
    try:
        assert isinstance(fig, Figure)
    finally:
        plt.close(fig)
