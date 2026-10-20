"""Timing of the iterative and the accelerated origin search (Tables III-IV, ITC-CSCC 2026).

The iterative method needs one full reconstruction per candidate origin
(Lx * Ly reconstructions) and scores each one; the accelerated method evaluates
E(P) from the camera parameters only and then reconstructs once.

By default the iterative time is an estimate, Lx * Ly x one reconstruction, the
way the paper reports it (no scoring included). --iterative also runs the full
iterative search and times it: every candidate origin is reconstructed and
scored by PSNR against the central elemental image, on the pixels where that
image was placed.

Runs on random elemental images, so no dataset is needed. The defaults are the
simulation setting of the paper (9 x 9 images of 1000 x 1000 px, f = 50 mm,
36 mm sensor, 30 mm pitch, 4 m depth):
    python benchmark.py
    python benchmark.py --iterative  # also measure the full iterative search
    python benchmark.py --gpu        # CuPy, needs a CUDA GPU
"""

import argparse
import time

import numpy as np

from origin import accelerated_origin, iterative_origin
from vcr import footprint, ideal_shift, reconstruct, shifts_relocated


def reconstruct_gpu(cp, images, sx, sy):
    """CuPy version of vcr.reconstruct (float32 on the GPU)."""
    ly, lx, ny, nx, ch = images.shape
    canvas = cp.zeros((ny + int(sy.max()), nx + int(sx.max()), ch), dtype=cp.float32)
    count = cp.zeros(canvas.shape[:2], dtype=cp.float32)
    for y in range(ly):
        for x in range(lx):
            y0, x0 = int(sy[y]), int(sx[x])
            canvas[y0:y0 + ny, x0:x0 + nx] += images[y, x]
            count[y0:y0 + ny, x0:x0 + nx] += 1
    return canvas / cp.maximum(count, 1)[..., None]


def psnr(xp, reference, image):
    """PSNR in dB for 0..255 images; ``xp`` is numpy or cupy."""
    mse = float(xp.mean((reference - image) ** 2))
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def reference_psnr_score(xp, reference, column, row):
    """Score for the iterative search: PSNR against elemental image (row, column) = ``reference``.

    Each reconstruction is cut at that image's own offsets (vcr.footprint), so the
    comparison is pixel-aligned for every candidate origin.
    """
    size = reference.shape[:2]
    return lambda image, sx, sy: psnr(xp, reference, footprint(image, sx, sy, column, row, size))


def iterative_gpu(cp, images, shift_x, shift_y, score):
    """origin.iterative_origin with the reconstruction on the GPU."""
    ly, lx = images.shape[:2]
    best_origin, best_score = None, -np.inf
    for py in range(ly):
        for px in range(lx):
            sx, sy = shifts_relocated(lx, shift_x, px), shifts_relocated(ly, shift_y, py)
            value = score(reconstruct_gpu(cp, images, sx, sy), sx, sy)
            if value > best_score:
                best_origin, best_score = (px, py), value
    return best_origin


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lx", type=int, default=9)
    parser.add_argument("--ly", type=int, default=9)
    parser.add_argument("--size", type=int, default=1000, help="elemental image width and height in pixels")
    parser.add_argument("--focal-length", type=float, default=50.0, help="mm")
    parser.add_argument("--sensor-size", type=float, default=36.0, help="mm")
    parser.add_argument("--pitch", type=float, default=30.0, help="mm")
    parser.add_argument("--depth", type=float, default=4000.0, help="mm")
    parser.add_argument("--repeat", type=int, default=3, help="timed reconstructions; the fastest is reported")
    parser.add_argument("--iterative", action="store_true", help="also run and time the full iterative search")
    parser.add_argument("--gpu", action="store_true", help="time the reconstruction with CuPy")
    args = parser.parse_args()

    shift = ideal_shift(args.size, args.pitch, args.focal_length, args.sensor_size, args.depth)
    rng = np.random.default_rng(0)
    images = rng.integers(0, 256, (args.ly, args.lx, args.size, args.size, 3), dtype=np.uint8)

    accelerated_origin(args.lx, shift)  # warm-up: the first call pays one-off setup costs
    t0 = time.perf_counter()
    px, _ = accelerated_origin(args.lx, shift)
    py, _ = accelerated_origin(args.ly, shift)
    t_opt = time.perf_counter() - t0
    sx, sy = shifts_relocated(args.lx, shift, px), shifts_relocated(args.ly, shift, py)

    column, row = args.lx // 2, args.ly // 2  # the central elemental image is the reference
    if args.gpu:
        import cupy as cp

        images = cp.asarray(images, dtype=cp.float32)
        sync = cp.cuda.Stream.null.synchronize
        score = reference_psnr_score(cp, images[row, column], column, row)

        def run():
            reconstruct_gpu(cp, images, sx, sy)

        def run_iterative():
            return iterative_gpu(cp, images, shift, shift, score)

        run()  # warm-up: kernel compilation
    else:
        score = reference_psnr_score(np, images[row, column].astype(np.float64), column, row)

        def sync():
            pass

        def run():
            reconstruct(images, sx, sy)

        def run_iterative():
            return iterative_origin(images, shift, shift, score)[0]

    times = []
    for _ in range(args.repeat):
        sync()
        t = time.perf_counter()
        run()
        sync()
        times.append(time.perf_counter() - t)
    t_rec = min(times)

    n = args.lx * args.ly
    print(f"S = {shift:.4f} px, accelerated origin (Px, Py) = ({px}, {py})")
    print(f"one reconstruction ({'GPU' if args.gpu else 'CPU'}): {t_rec:.4f} s (fastest of {args.repeat})")
    print(f"accelerated, measured: {t_opt:.4f} s + {t_rec:.4f} s = {t_opt + t_rec:.4f} s")
    print(f"iterative, estimated : {n} x {t_rec:.4f} s = {n * t_rec:.4f} s (reconstructions only, as in the paper)")
    if args.iterative:
        sync()
        t = time.perf_counter()
        origin = run_iterative()
        sync()
        t_it = time.perf_counter() - t
        print(f"iterative, measured  : {t_it:.4f} s ({n} reconstructions and PSNR scores, best origin {origin})")


if __name__ == "__main__":
    main()
