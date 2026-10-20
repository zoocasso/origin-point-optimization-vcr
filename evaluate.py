"""PSNR / SSIM / MSE of fixed, nonuniform and proposed VCR against one elemental image.

Protocols:
    aligned        (default) each reconstruction is cut at the reference image's
                   own footprint -- the rows and columns where that elemental image
                   was placed -- rounded to 8 bit, and compared on the same pixels
                   (metrics.compare). Nothing is resized.
    itc-cscc-2025  the research script behind the ITC-CSCC 2025 tables: truncate to
                   8 bit, crop the black margin, resize to the reference, PSNR in
                   colour and SSIM / MSE in grayscale (metrics.compare_itc_cscc_2025).

Example (the 9 x 9 simulation setting of ITC-CSCC 2026, lengths in mm, images
named DSC_0001.tif .. DSC_0081.tif row by row; the reference defaults to the
central elemental image):
    python evaluate.py --input data/usaf_9x9 --lx 9 --ly 9 \
        --focal-length 50 --sensor-width 36 --sensor-height 36 \
        --pitch 30 --depth 4000
"""

import argparse

from io_utils import load_elemental_images
from metrics import center_crop, compare, compare_itc_cscc_2025, to_uint8
from origin import accelerated_origin
from vcr import footprint, ideal_shift, method_shifts, reconstruct

METHODS = ("fixed", "nonuniform", "proposed")
PROTOCOLS = ("aligned", "itc-cscc-2025")


def method_offsets(lx, ly, shift_x, shift_y, method):
    """Offsets (sx, sy) of fixed, nonuniform or proposed (accelerated origin) VCR."""
    if method == "proposed":
        origin = (accelerated_origin(lx, shift_x)[0], accelerated_origin(ly, shift_y)[0])
        return method_shifts(lx, ly, shift_x, shift_y, "relocated", origin)
    return method_shifts(lx, ly, shift_x, shift_y, method)


def evaluate(images, shift_x, shift_y, reference=None, protocol="aligned", crop=None, gray=False):
    """Metrics of each method in METHODS against one elemental image.

    images    : uint8 array (Ly, Lx, Ny, Nx, 3)
    reference : (column, row) of the reference elemental image; default the central one
    protocol  : "aligned" or "itc-cscc-2025" (see the module docstring)
    crop      : with "aligned", keep only the central (crop, crop) pixels of both images
    gray      : with "aligned", compare grayscale instead of colour
    Returns {method: {"psnr": ..., "ssim": ..., "mse": ...}}.
    """
    if protocol not in PROTOCOLS:
        raise ValueError(f"unknown protocol: {protocol}")
    if protocol != "aligned" and (crop or gray):
        raise ValueError("crop and gray only apply to the aligned protocol")
    ly, lx, ny, nx = images.shape[:4]
    rx, ry = reference if reference is not None else (lx // 2, ly // 2)
    ref = images[ry, rx]
    results = {}
    for method in METHODS:
        sx, sy = method_offsets(lx, ly, shift_x, shift_y, method)
        recon = reconstruct(images, sx, sy)
        if protocol == "itc-cscc-2025":
            results[method] = compare_itc_cscc_2025(ref, to_uint8(recon, truncate=True))
            continue
        image, target = to_uint8(footprint(recon, sx, sy, rx, ry, (ny, nx))), ref
        if crop:
            image, target = center_crop(image, (crop, crop)), center_crop(target, (crop, crop))
        results[method] = compare(target, image, gray=gray)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="folder with the elemental images")
    parser.add_argument("--pattern", default="DSC_{index:04d}.tif", help="file name pattern with an {index} field")
    parser.add_argument("--start", type=int, default=1, help="index of the first image")
    parser.add_argument("--lx", type=int, required=True, help="number of elemental images per row")
    parser.add_argument("--ly", type=int, required=True, help="number of elemental images per column")
    parser.add_argument("--focal-length", type=float, required=True)
    parser.add_argument("--sensor-width", type=float, required=True, help="same unit as the focal length")
    parser.add_argument("--sensor-height", type=float, required=True, help="same unit as the focal length")
    parser.add_argument("--pitch", type=float, required=True, help="camera pitch, same unit as the depth")
    parser.add_argument("--depth", type=float, required=True, help="reconstruction depth")
    parser.add_argument("--reference", type=int, nargs=2, metavar=("COLUMN", "ROW"),
                        help="0-based position of the reference elemental image (default: the central one)")
    parser.add_argument("--protocol", choices=PROTOCOLS, default="aligned")
    parser.add_argument("--crop", type=int, help="aligned protocol: evaluate only the central CROP x CROP pixels")
    parser.add_argument("--gray", action="store_true", help="aligned protocol: compare grayscale images")
    args = parser.parse_args()
    if args.protocol != "aligned" and (args.crop or args.gray):
        parser.error("--crop and --gray only apply to --protocol aligned")

    images = load_elemental_images(args.input, args.lx, args.ly, args.pattern, args.start)
    ny, nx = images.shape[2:4]
    shift_x = ideal_shift(nx, args.pitch, args.focal_length, args.sensor_width, args.depth)
    shift_y = ideal_shift(ny, args.pitch, args.focal_length, args.sensor_height, args.depth)
    results = evaluate(images, shift_x, shift_y, args.reference, args.protocol, args.crop, args.gray)

    print(f"S = ({shift_x:.4f}, {shift_y:.4f}) px, protocol {args.protocol}")
    print(f"{'method':<12}{'PSNR':>10}{'SSIM':>10}{'MSE':>12}")
    for method, m in results.items():
        print(f"{method:<12}{m['psnr']:>10.4f}{m['ssim']:>10.4f}{m['mse']:>12.4f}")


if __name__ == "__main__":
    main()
