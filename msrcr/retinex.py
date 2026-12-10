"""Single-scale and multiscale Retinex.

Eq. (1):  R_i(x, y) = log I_i(x, y) - log[F(x, y) * I_i(x, y)]
Eq. (2):  R_MSR_i   = sum_n  w_n * R_n_i

F * I_i is the Gaussian surround of each pixel (msrcr/surround.py), an estimate of the
illumination around it. Subtracting its log divides the illumination out, so the output
says how much lighter or darker a pixel is than its surroundings.

We use the natural log. The paper does not name a base; another base only multiplies every
output by the same constant, which the final gain G of Eq. (6) absorbs.

Owner: Bedirhan Kalkan
"""
import numpy as np

from .surround import convolve_surround

PAPER_SCALES = (15, 80, 250)


def _check_image(image):
    """Return `image` as float64 after checking that it is a finite, non-negative image."""
    img = np.asarray(image, dtype=np.float64)
    if img.ndim not in (2, 3) or img.size == 0:
        raise ValueError(f"Expected an (H, W) or (H, W, C) image, got shape {img.shape}")
    if not np.isfinite(img).all() or (img < 0).any():
        raise ValueError("Image values must be finite and non-negative")
    return img


def _ssr_channel(channel, c, eps):
    """Eq. (1) for one 2-D channel."""
    return np.log(channel + eps) - np.log(convolve_surround(channel, c) + eps)


def ssr(image, c, eps=1.0):
    """Single-scale Retinex, Eq. (1), applied to each color channel separately.

    image: (H, W, C) or (H, W) array with values in [0, 255], float (as from load_image)
           or uint8.
    c:     surround scale in pixels (paper: 15, 80 or 250), passed unchanged to
           convolve_surround.
    eps:   added inside both logs, so that a black pixel (value 0) does not give
           log(0) = -inf. The paper does not say how it handles 0; eps = 1 is our choice
           for 0-255 data.

    Returns a float64 array of the same shape, in the log domain: positive where a pixel
    is lighter than its surround, negative where it is darker, about 0 on a uniform area.
    """
    img = _check_image(image)
    if eps <= 0:
        raise ValueError(f"eps must be positive, got {eps}")
    if img.ndim == 2:
        return _ssr_channel(img, c, eps)
    channels = [_ssr_channel(img[..., i], c, eps) for i in range(img.shape[2])]
    return np.stack(channels, axis=-1)


def msr(image, scales=PAPER_SCALES, weights=None, eps=1.0):
    """Multiscale Retinex: weighted sum of SSR outputs.

    `weights` defaults to equal weights 1/N. Returns a float array (log domain).
    """
    raise NotImplementedError
