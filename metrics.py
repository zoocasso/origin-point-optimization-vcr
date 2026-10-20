"""Image-quality metrics for comparing a reconstruction with a reference image.

compare                -- PSNR, SSIM and MSE, all three on the same pixels. The two
                          images must have the same shape; nothing is resized.
compare_itc_cscc_2025  -- the evaluation of the research script used for the
                          ITC-CSCC 2025 tables, kept so that those numbers can be
                          traced. It mixes colour and grayscale and resizes; see its
                          docstring.
"""

import cv2
import numpy as np
from skimage.metrics import mean_squared_error, peak_signal_noise_ratio, structural_similarity


def to_uint8(image, truncate=False):
    """Clip a float reconstruction to 0..255 and convert it to uint8.

    Values are rounded half up. ``truncate=True`` drops the fraction instead,
    which is what ``np.uint8(...)`` did in the research scripts.
    """
    clipped = np.clip(np.asarray(image, dtype=np.float64), 0, 255)
    return np.floor(clipped if truncate else clipped + 0.5).astype(np.uint8)


def crop_black_border(image, tol=0):
    """Crop the black margin around a reconstruction (use only on black backgrounds)."""
    mask = image > tol
    if image.ndim == 3:
        mask = mask.all(axis=2)
    cols, rows = mask.any(axis=0), mask.any(axis=1)
    if not cols.any():
        return image
    c0, c1 = cols.argmax(), len(cols) - cols[::-1].argmax()
    r0, r1 = rows.argmax(), len(rows) - rows[::-1].argmax()
    return image[r0:r1, c0:c1]


def center_crop(image, size):
    """Center crop to a (height, width) region."""
    h, w = image.shape[:2]
    ch, cw = size
    if ch > h or cw > w:
        raise ValueError(f"crop {size} is larger than the image {(h, w)}")
    top, left = (h - ch) // 2, (w - cw) // 2
    return image[top:top + ch, left:left + cw]


def compare(reference, image, gray=False):
    """PSNR, SSIM and MSE of ``image`` against ``reference``, all on the same pixels.

    Both are 8-bit images of the same shape, BGR (H, W, 3) or grayscale (H, W).
    ``gray=True`` converts BGR inputs to grayscale first. Because the three
    metrics see the same pixels, PSNR = 10 log10(255^2 / MSE).
    """
    if reference.shape != image.shape:
        raise ValueError(f"shape mismatch: reference {reference.shape}, image {image.shape}")
    if gray and reference.ndim == 3:
        reference = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    channel_axis = -1 if reference.ndim == 3 else None
    mse = float(mean_squared_error(reference, image))
    return {
        "psnr": float(peak_signal_noise_ratio(reference, image, data_range=255)) if mse else float("inf"),
        "ssim": float(structural_similarity(reference, image, data_range=255, channel_axis=channel_axis)),
        "mse": mse,
    }


def compare_itc_cscc_2025(reference, reconstruction):
    """ITC-CSCC 2025 evaluation, as the research script computed it.

    ``reconstruction`` is the 8-bit reconstruction, converted by truncation
    (``to_uint8(..., truncate=True)``) as in the research code. Its black margin
    is cropped, the crop is resized to the reference size with ``cv2.resize``
    (bilinear), and then PSNR is computed on the BGR colour images while SSIM and
    MSE are computed on grayscale. So PSNR and MSE do not describe the same
    pixels, and the resize rescales the image unless the crop already has the
    reference size. Use ``compare`` for new measurements.
    """
    image = crop_black_border(reconstruction)
    image = cv2.resize(image, (reference.shape[1], reference.shape[0]))
    ref_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    img_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    identical = np.array_equal(reference, image)
    return {
        "psnr": float("inf") if identical else float(peak_signal_noise_ratio(reference, image, data_range=255)),
        "ssim": float(structural_similarity(ref_gray, img_gray, data_range=255)),
        "mse": float(mean_squared_error(ref_gray, img_gray)),
    }
