"""Origin point optimization for nonuniform VCR.

accelerated_origin  -- ITC-CSCC 2026: pick the origin from camera parameters
                       only, by minimizing the total quantization error (Eq. (4)-(5)).
iterative_origin    -- the earlier image-based search: reconstruct for every
                       candidate origin and keep the best image-quality score.

E(P) is symmetric, E(P) = E(L-1-P): moving the origin from P to L-1-P negates
every relative position (k - P) * S, and |x - round(x)| keeps its value. So
unless the minimum is at the middle image, it is shared by the pair P and
L-1-P, and the two give different integer placements.
"""

import math
from decimal import Decimal, getcontext

import numpy as np

from vcr import method_shifts, reconstruct

getcontext().prec = 28


def quantization_errors(n_images, shift):
    """Total quantization error E(P) for every candidate origin P = 0 .. n-1.

    E(P) = sum_k | (k - P) * S - round((k - P) * S) |
    Decimal arithmetic keeps exact .5 cases from flipping because of float error.
    """
    s = Decimal(str(shift))
    half = Decimal("0.5")
    errors = []
    for p in range(n_images):
        total = Decimal(0)
        for k in range(n_images):
            ideal = (k - p) * s
            total += abs(ideal - math.floor(ideal + half))
        errors.append(total)
    return errors


def best_origins(n_images, shift):
    """Every origin index that reaches the minimum of E(P), in increasing order."""
    errors = quantization_errors(n_images, shift)
    smallest = min(errors)
    return [p for p, e in enumerate(errors) if e == smallest]


def accelerated_origin(n_images, shift):
    """Origin index with the smallest quantization error (image-independent).

    Returns (best_origin, errors). When several origins tie, the smallest index
    is returned (best_origins lists all of them). Because E(P) = E(L-1-P), the
    returned index is never past the middle image, and it is 0 -- the placement
    of plain nonuniform VCR -- whenever P = 0 is among the minimizers.
    """
    errors = quantization_errors(n_images, shift)
    best = min(range(n_images), key=lambda p: errors[p])
    return best, errors


def iterative_origin(images, shift_x, shift_y, score):
    """Image-based search over every (Px, Py): Lx * Ly full reconstructions.

    ``score(image, shifts_x, shifts_y)`` maps a reconstruction and the integer
    offsets it was made with to a number where larger is better, for example
    PSNR against a reference elemental image on the pixels where that image was
    placed (vcr.footprint). Origins are visited row by row and the first one
    with the best score is kept. Returns ((Px, Py), best_score).
    """
    ly, lx = np.asarray(images).shape[:2]
    best_origin, best_score = None, -np.inf
    for py in range(ly):
        for px in range(lx):
            sx, sy = method_shifts(lx, ly, shift_x, shift_y, "relocated", (px, py))
            value = score(reconstruct(images, sx, sy), sx, sy)
            if value > best_score:
                best_origin, best_score = (px, py), value
    return best_origin, best_score
