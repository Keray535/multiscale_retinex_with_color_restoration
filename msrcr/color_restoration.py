"""Color restoration for the multiscale Retinex.

Eq. (3):  I'_i = I_i / sum_j I_j                (chromaticity)
Eq. (5):  C_i  = beta * log(alpha * I'_i)       (color restoration function, CRF)
Eq. (4):  R_MSRCR_i = C_i * R_MSR_i

MSR works on each channel separately, so if one color dominates the scene the channels
end up at similar levels and the image looks gray (Sec. IV, Fig. 4). The CRF uses all
channels of a pixel together: the channel with the bigger share gets a bigger C_i.

Owner: Bilal Kutluca
"""
import numpy as np

PAPER_ALPHA = 125.0
PAPER_BETA = 46.0


def _check_color_image(image):
    img = np.asarray(image, dtype=np.float64)
    if img.ndim != 3 or img.shape[2] < 2 or img.size == 0:
        raise ValueError(f"Expected an (H, W, C) color image, got shape {img.shape}")
    if not np.isfinite(img).all() or (img < 0).any():
        raise ValueError("Image values must be finite and non-negative")
    return img


def chromaticity(image, eps=1.0):
    """Each channel's share of the total brightness, Eq. (3).

    image: (H, W, 3) RGB, values in [0, 255] (float or uint8).
    eps:   added to every channel so a black pixel does not give 0/0. Black then gets
           1/3 in each channel (no color). Same eps = 1 as in retinex.py.

    Returns a float64 array of the same shape, channels sum to 1 at each pixel.
    """
    img = _check_color_image(image)
    if eps <= 0:
        raise ValueError(f"eps must be positive, got {eps}")
    img = img + eps
    return img / img.sum(axis=2, keepdims=True)


def color_restoration_function(image, alpha=PAPER_ALPHA, beta=PAPER_BETA, eps=1.0):
    """Color restoration function C_i of Eq. (5), per channel (natural log).

    For a gray pixel all shares are 1/3, so C_i is the same in every channel
    (46 * ln(125/3) = 171 with the paper's values) and the pixel stays gray.
    If a share is below 1/alpha (0.8%), the log is negative and so is C_i.
    """
    if alpha <= 0:
        raise ValueError(f"alpha must be positive, got {alpha}")
    return beta * np.log(alpha * chromaticity(image, eps))


def apply_color_restoration(msr_output, image, alpha=PAPER_ALPHA, beta=PAPER_BETA, eps=1.0):
    """Multiply the MSR output by the CRF, Eq. (4). Result is still in the log domain.

    image must be the original image, not the MSR output (MSR already removed the colors).
    """
    msr_output = np.asarray(msr_output, dtype=np.float64)
    crf = color_restoration_function(image, alpha, beta, eps)
    if msr_output.shape != crf.shape:
        raise ValueError(f"msr_output has shape {msr_output.shape}, image has shape {crf.shape}")
    return crf * msr_output
