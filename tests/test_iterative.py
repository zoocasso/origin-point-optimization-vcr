"""Accelerated vs. iterative origin search on a synthetic scene with exact sub-pixel parallax.

The iterative search scores each candidate origin the way benchmark.py does:
PSNR against the central elemental image, on the pixels where that image was
placed in the reconstruction.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark import reference_psnr_score  # noqa: E402
from origin import accelerated_origin, best_origins, iterative_origin, quantization_errors  # noqa: E402
from vcr import method_shifts, reconstruct  # noqa: E402


def plane_scene(n_images, size, shift, seed=0):
    """Elemental images of a textured plane whose parallax is exactly ``shift`` px per camera.

    The texture is a sum of random 2-D cosines evaluated in closed form, so the
    sub-pixel shifts need no interpolation. Image (y, x) sees the plane moved by
    (y * shift, x * shift) pixels, the parallax VCR undoes at the plane's depth.
    Returns a float array (n, n, size, size, 1) with values in 0..255.
    """
    rng = np.random.default_rng(seed)
    k = 12
    fu, fv = rng.uniform(0.05, 0.6, k), rng.uniform(0.05, 0.6, k)
    phase, amp = rng.uniform(0, 2 * np.pi, k), rng.uniform(0.5, 1, k)
    i = np.arange(size, dtype=np.float64)
    images = np.empty((n_images, n_images, size, size, 1))
    for y in range(n_images):
        for x in range(n_images):
            u, v = i[None, :] + x * shift, i[:, None] + y * shift
            texture = sum(a * np.cos(p * u + q * v + f) for a, p, q, f in zip(amp, fu, fv, phase, strict=True))
            images[y, x, :, :, 0] = 127.5 + 127.5 * texture / amp.sum()
    return images


def central_score(images):
    centre = images.shape[0] // 2
    return reference_psnr_score(np, images[centre, centre], centre, centre)


def iterative(images, shift):
    return iterative_origin(images, shift, shift, central_score(images))


def score_at(images, shift, origin):
    """The iterative search's score for one candidate origin (Px, Py)."""
    n = images.shape[0]
    sx, sy = method_shifts(n, n, shift, shift, "relocated", origin)
    return central_score(images)(reconstruct(images, sx, sy), sx, sy)


def test_same_origin_when_the_minimum_is_the_central_image():
    shift = 5.7056  # E(P) has a single minimum, at the central image P = 4
    assert best_origins(9, shift) == [4]
    images = plane_scene(9, 48, shift)
    assert iterative(images, shift)[0] == (4, 4)
    assert accelerated_origin(9, shift)[0] == 4


def test_tie_case_at_the_paper_setting():
    # S of the 2026 simulation (1000 px, 30 mm pitch, f = 50 mm, 36 mm sensor, 4 m):
    # E(3) = E(5) is the minimum and the accelerated method returns 3, but the
    # image-based search against the central image picks the central origin,
    # whose E(P) is higher, and both tied origins score far lower. E(P) measures
    # misalignment relative to the origin image; this score rewards alignment to
    # the central image.
    shift = 10.416666666666666
    assert best_origins(9, shift) == [3, 5]
    assert accelerated_origin(9, shift)[0] == 3
    errors = quantization_errors(9, shift)
    assert errors[4] > errors[3]
    for seed in range(3):
        images = plane_scene(9, 48, shift, seed)
        origin, best = iterative(images, shift)
        assert origin == (4, 4)
        for tied in (3, 5):
            assert score_at(images, shift, (tied, tied)) < best - 10  # dB
