"""Checks of the metrics and of the evaluation script."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate import METHODS, evaluate  # noqa: E402
from metrics import center_crop, compare, compare_itc_cscc_2025, crop_black_border, to_uint8  # noqa: E402


def test_to_uint8_rounds_or_truncates():
    values = np.array([-3.0, 0.4, 0.5, 127.6, 254.5, 300.0])
    assert to_uint8(values).tolist() == [0, 0, 1, 128, 255, 255]
    assert to_uint8(values, truncate=True).tolist() == [0, 0, 0, 127, 254, 255]


def test_compare_uses_the_same_pixels_for_every_metric():
    rng = np.random.default_rng(0)
    reference = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
    image = np.clip(reference.astype(int) + rng.integers(-20, 21, reference.shape), 0, 255).astype(np.uint8)
    for gray in (False, True):
        m = compare(reference, image, gray=gray)
        assert math.isclose(m["psnr"], 10 * math.log10(255 ** 2 / m["mse"]))
        assert 0 < m["ssim"] < 1
    assert compare(reference, reference)["mse"] == 0


def test_compare_refuses_different_shapes():
    with pytest.raises(ValueError):
        compare(np.zeros((8, 8, 3), np.uint8), np.zeros((8, 9, 3), np.uint8))


def test_crops():
    image = np.zeros((10, 12, 3), np.uint8)
    image[2:7, 3:9] = 50
    assert crop_black_border(image).shape == (5, 6, 3)
    assert crop_black_border(np.zeros((4, 4), np.uint8)).shape == (4, 4)
    assert center_crop(np.arange(36).reshape(6, 6), (2, 2)).tolist() == [[14, 15], [20, 21]]
    with pytest.raises(ValueError):
        center_crop(image, (11, 4))


def test_compare_itc_cscc_2025_crops_and_resizes():
    rng = np.random.default_rng(1)
    reference = rng.integers(1, 256, (16, 16, 3), dtype=np.uint8)
    framed = np.zeros((24, 24, 3), np.uint8)
    framed[4:20, 4:20] = reference  # same image inside a black margin
    m = compare_itc_cscc_2025(reference, framed)
    assert m["mse"] == 0 and m["ssim"] == pytest.approx(1)


def scene(shift, n_images=5, size=24, seed=0):
    """uint8 elemental images of a random plane with an integer parallax of ``shift`` px."""
    rng = np.random.default_rng(seed)
    plane = rng.integers(0, 256, (size + shift * n_images, size + shift * n_images, 3), dtype=np.uint8)
    return np.array([[plane[y * shift:y * shift + size, x * shift:x * shift + size]
                      for x in range(n_images)] for y in range(n_images)])


def test_evaluate_aligned_is_exact_for_integer_parallax():
    images = scene(3)
    results = evaluate(images, 3.0, 3.0)
    assert set(results) == set(METHODS)
    for m in results.values():  # with an integer shift every method aligns the images exactly
        assert m["mse"] == 0
    cropped = evaluate(images, 3.0, 3.0, crop=12, gray=True)
    assert all(m["mse"] == 0 for m in cropped.values())


def test_evaluate_protocols_run():
    images = scene(3, seed=2)
    for protocol in ("aligned", "itc-cscc-2025"):
        results = evaluate(images, 3.3, 3.3, reference=(0, 0), protocol=protocol)
        assert all(np.isfinite(m["ssim"]) for m in results.values())
    with pytest.raises(ValueError):
        evaluate(images, 3.0, 3.0, protocol="bogus")
    with pytest.raises(ValueError):
        evaluate(images, 3.0, 3.0, protocol="itc-cscc-2025", crop=12)
