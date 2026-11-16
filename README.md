# Origin Point Optimization for Volumetric Computational Reconstruction

[![tests](https://github.com/zoocasso/origin-point-optimization-vcr/actions/workflows/ci.yml/badge.svg)](https://github.com/zoocasso/origin-point-optimization-vcr/actions/workflows/ci.yml)

Code for two of my first-author papers: the origin image that reduces the quantization error of volumetric computational reconstruction (VCR) is computed from the camera parameters, so 81 reconstructions become 1.

**Write-up:** [English](https://zoocasso.github.io/en/research/origin-point/) · [한국어](https://zoocasso.github.io/research/origin-point/)

<img src="docs/origin-figure.png" alt="Left: total rounding error E(P) for each of 9 origin images, lowest at origins 3 and 5. Right: 25.45 s (estimate) for the iterative search against 0.31 s for the accelerated method" width="820">

<sub>Left: E(P) for 9 elemental images at the 2026 simulation setting (shift S = 10.4167 px), computed with `origin.quantization_errors(9, 10.4167)`; origins 3 and 5 tie (see [Notes](#notes)). Right: CPU times reported in the ITC-CSCC 2026 paper; the iterative total is 81 × one reconstruction, not a measurement.</sub>

```mermaid
flowchart LR
    ei["Elemental images<br/>9 × 9 grid"]:::ext
    cam["Camera parameters<br/>pitch, focal length,<br/>sensor size, depth"]:::ext
    it["2025 · iterative search<br/>81 full reconstructions,<br/>the best one kept"]:::rs
    acc["2026 · accelerated search<br/>argmin E(P) per axis<br/>from the parameters"]:::rs
    vcr["VCR with the chosen origin<br/>one reconstruction"]:::rs
    out["Depth plane<br/>PSNR · SSIM · MSE"]:::ext
    ei --> it
    cam --> acc
    it -->|"origin"| vcr
    acc -->|"origin"| vcr
    ei --> vcr
    vcr --> out
    classDef rs fill:#F3EEFE,stroke:#6338D6,stroke-width:2px,color:#0B0D12
    classDef ext fill:#FFFFFF,stroke:#CBD1DA,stroke-width:1px,color:#3F4654
```

<sub>Violet: my research and this code · white: inputs and outputs.</sub>

## At a glance

| | |
| :--- | :--- |
| **What** | Python implementation of my two first-author conference papers on the quantization error of VCR in integral imaging |
| **My part** | First author of both papers; author of this code |
| **Others** | Co-authors of the papers: Gilsu Yeo (2025), Myungjin Cho and Min-Chul Lee (my supervisor) |
| **Numbers** | Origin search: 81 reconstructions → 1 (paper: 0.31 s against an estimated 25.45 s on CPU, 0.0057 s on GPU) |
| **Stack** | Python, NumPy, OpenCV, scikit-image, CuPy (optional), pytest, ruff |
| **Run · tests** | [Usage](#usage) · 21 tests, run with ruff on GitHub Actions |

The papers:

- *Image Enhancement of Volumetric Computational Reconstruction Using Origin Point Optimization* — ITC-CSCC 2025 (Seoul)
- *Accelerated Origin Point Optimization for Volumetric Computational Reconstruction* — ITC-CSCC 2026 (Bangkok)

## Key points

- **The error is known before reconstructing.** The rounding error $E(P)$ of every candidate origin depends only on the camera parameters, so the origin is chosen per axis without touching the images: one reconstruction instead of 81 (paper: 0.31 s against an estimated 25.45 s on CPU).
- **Moving the origin improves the image.** In the 2025 simulation the optimized origin gives about 40 % lower MSE than nonuniform VCR (5.5078 → 3.3410).
- **Where the two searches can differ is documented.** They optimize different quantities: the paper's experiments found the same origin, and a synthetic test here shows a case where they do not. $E(P)$ has mirror ties, and the function returns the smallest tied index.
- **The paper's evaluation can be rerun.** `metrics.compare_itc_cscc_2025` and `evaluate.py --protocol itc-cscc-2025` reproduce the 2025 evaluation, and `benchmark.py --iterative` times the full iterative search instead of estimating it.

## Idea

VCR reconstructs a depth plane by shifting each elemental image and averaging the overlaps. The ideal shift between neighbouring images is a real number

$$S = \frac{N \cdot p \cdot f}{c \cdot z}$$

($N$ pixels per elemental image, $p$ camera pitch, $f$ focal length, $c$ sensor size, $z$ reconstruction depth), but images can only be placed on integer pixels, so every position is rounded.

| Method | Integer offset of image $k$ |
|---|---|
| Fixed VCR | $k \cdot \mathrm{round}(S)$ — the rounding error grows with $k$ |
| Nonuniform VCR | $\mathrm{round}(k S)$ — measured from the first image |
| Origin point VCR | $\mathrm{round}((k - P) S)$ — measured from an origin image $P$ |

The total quantization error depends on which image is the origin:

$$E(P) = \sum_{k=0}^{L-1} \left| (k-P)S - \mathrm{round}\big((k-P)S\big) \right|, \qquad P^{*} = \arg\min_{P \in \{0,\dots,L-1\}} E(P)$$

- **2025 (iterative):** reconstruct with every candidate origin and keep the best image, which takes $L_x \times L_y$ full reconstructions.
- **2026 (accelerated):** $E(P)$ needs only the camera parameters, so $P^{*}$ is found per axis without touching the images. In the paper's experiments it found the same origin as the iterative search, with one reconstruction. The two searches optimize different quantities, so this is not guaranteed in general; see [Notes](#notes).

## Results reported in the papers

ITC-CSCC 2025 measured image quality; ITC-CSCC 2026 measured speed.

### ITC-CSCC 2025 — moving the origin improves image quality

The paper compares each reconstruction with the central elemental image; how the metrics were computed is described under [Notes](#notes) (PSNR in colour, SSIM and MSE in grayscale). In the simulation, the optimized origin gives about 40 % lower MSE than nonuniform VCR (5.5078 → 3.3410).

Simulation with a 1951 USAF chart rendered in Unity: 9 × 9 elemental images of 3000 × 3000 px, object at 3,100 mm.

| Method | PSNR | SSIM | MSE |
|---|---:|---:|---:|
| Fixed VCR | 34.2666 | 0.9736 | 23.4585 |
| Nonuniform VCR | 40.5041 | 0.9884 | 5.5078 |
| Optimized origin point VCR | 42.6161 | 0.9908 | 3.3410 |

Real object captured with a camera: 9 × 9 elemental images of 4178 × 2752 px, object at 420 mm.

| Method | PSNR | SSIM | MSE |
|---|---:|---:|---:|
| Fixed VCR | 28.3032 | 0.8962 | 92.8568 |
| Nonuniform VCR | 33.1142 | 0.9692 | 28.1018 |
| Optimized origin point VCR | 34.6421 | 0.9763 | 19.1821 |

### ITC-CSCC 2026 — the same origin with one reconstruction instead of 81

In the paper's experiments, the accelerated method found the same origin as the iterative search, so the reconstruction was identical: the same PSNR, SSIM and MSE (USAF chart simulation) and the same YOLOv8n IoU and mAP (real toy-car scene). The gain is in time.

Time for 9 × 9 elemental images of 1000 × 1000 px, as reported in the paper (Tables III–IV):

| Method | One reconstruction | Origin search | Total |
|---|---:|---:|---:|
| Iterative, CPU | 0.3142 s | 81 reconstructions | 25.4502 s (estimate) |
| Accelerated, CPU | 0.3142 s | 0.0002 s | 0.3144 s |
| Iterative, GPU (CuPy, RTX 3090) | 0.0055 s | 81 reconstructions | 0.4455 s (estimate) |
| Accelerated, GPU (CuPy, RTX 3090) | 0.0055 s | 0.0002 s | 0.0057 s |

The iterative totals were not measured: the paper computes them as 81 × the single-reconstruction time (25.4502 = 81 × 0.3142, 0.4455 = 81 × 0.0055), which leaves out scoring each candidate against the reference. `python benchmark.py --iterative` runs and times the full search, scoring included. In one run of it on an Apple M1 CPU (timings vary between runs), one reconstruction took 0.599 s, so the estimate was 81 × 0.599 = 48.5 s, while the measured full search, with a PSNR score for each candidate, took 57.3 s.

## Files

| File | Contents |
|---|---|
| `vcr.py` | ideal shift, integer offsets for fixed / nonuniform / origin-relocated VCR, reconstruction |
| `origin.py` | `quantization_errors`, `best_origins` and `accelerated_origin` (2026), `iterative_origin` (2025) |
| `metrics.py` | PSNR / SSIM / MSE on the same pixels (`compare`), the 2025 research evaluation (`compare_itc_cscc_2025`), cropping, 8-bit conversion |
| `io_utils.py` | loads an Lx × Ly grid of elemental images |
| `reconstruct.py` | command-line reconstruction |
| `evaluate.py` | PSNR / SSIM / MSE of fixed, nonuniform and proposed VCR against one elemental image |
| `benchmark.py` | iterative vs. accelerated timing on random images (CPU or CuPy); `--iterative` measures the full iterative search |
| `tests/` | the research formulas (re-implemented in the tests), the examples in the papers, both origin searches on a synthetic scene, the metrics |

## Usage

```bash
pip install -r requirements.txt
python -m pytest -q
python benchmark.py               # paper setting on random images; add --gpu for CuPy
python benchmark.py --iterative   # also run and time the full iterative search
```

To reconstruct your own elemental images, name them `DSC_0001.tif` … row by row (or pass `--pattern`). Lengths are in mm; the examples use the 2026 simulation setting (1000 × 1000 px images, 30 mm pitch, 4 m).

```bash
python reconstruct.py --input data/usaf_9x9 --lx 9 --ly 9 \
    --focal-length 50 --sensor-width 36 --sensor-height 36 \
    --pitch 30 --depth 4000 --method proposed --output proposed.png
python evaluate.py --input data/usaf_9x9 --lx 9 --ly 9 \
    --focal-length 50 --sensor-width 36 --sensor-height 36 \
    --pitch 30 --depth 4000          # --crop 180 / --gray, or --protocol itc-cscc-2025
```

From Python:

```python
from io_utils import load_elemental_images
from origin import accelerated_origin
from vcr import ideal_shift, reconstruct_method

images = load_elemental_images("data/usaf_9x9", lx=9, ly=9)   # (Ly, Lx, Ny, Nx, 3)
s = ideal_shift(images.shape[3], pitch=30, focal_length=50, sensor_size=36, depth=4000)
px, _ = accelerated_origin(9, s)
py, _ = accelerated_origin(9, s)
result = reconstruct_method(images, s, s, "relocated", origin=(px, py))
```

## Notes

- Rounding is half-up, `floor(x + 0.5)`, as in the papers. $E(P)$ is evaluated with `Decimal`, so exact .5 cases do not flip because of floating-point error.
- **Ties.** $E(P) = E(L-1-P)$ for every $P$: moving the origin to the mirror image negates every relative position $(k-P)S$, and the rounding error keeps its size. So unless the minimum is at the middle image, it is shared by two origins, and they place the images differently. At the 2026 simulation setting ($S$ = 10.4167 px, 9 images) $E(3) = E(5)$ is the minimum; image 4 lands on pixel 41 with origin 3 and on pixel 42 with origin 5. `accelerated_origin` returns the smallest tied index (`best_origins` lists all of them), so it never returns an origin past the middle image, and it returns 0, the placement of plain nonuniform VCR, whenever 0 is among the minimizers: for 9 images and $S$ = 1.00, 1.01, …, 40.00 px, in 1,483 of 3,901 cases (38 %).
- **Accelerated vs. iterative on a synthetic scene** (`tests/test_iterative.py`). The scene is a textured plane with exact sub-pixel parallax, and the iterative search scores each candidate by PSNR against the central elemental image, on the pixels where that image was placed. When the minimum of $E(P)$ is the central image ($S$ = 5.7056 px), both searches pick origin (4, 4). At the 2026 tie setting ($S$ = 10.4167 px) the iterative search picks (4, 4), whose $E(P)$ is higher, and the two tied origins (3, 3) and (5, 5) score more than 10 dB lower. $E(P)$ measures misalignment relative to the origin image; a score against the central image rewards alignment to the central image. The two searches therefore need not agree; the agreement reported above is what the paper's experiments found.
- **Metrics.** `metrics.compare` computes PSNR, SSIM and MSE on the same pixels and refuses images of different sizes, and `to_uint8` rounds. The paper tables were computed differently. The ITC-CSCC 2025 research script truncated the reconstruction to 8 bit, cropped its black margin, resized the crop to the reference with `cv2.resize`, and computed PSNR on the colour images but SSIM and MSE on grayscale; `metrics.compare_itc_cscc_2025` and `evaluate.py --protocol itc-cscc-2025` reproduce it. Because PSNR and MSE see different pixels, every row of the tables above has a PSNR 0.1–0.7 dB below $10 \log_{10}(255^2/\mathrm{MSE})$. The 2026 paper evaluated a 180 × 180 px centre crop of each reconstruction (its Fig. 5); that evaluation is not in this repository.
- The elemental image datasets (simulation and lab captures) and the YOLO detection pipeline are not included, so the tables above cannot be recomputed from this repository alone.

## Tested

macOS 26 on an Apple M1, Python 3.12, numpy 2.5.4, opencv-python 5.0.0, scikit-image 0.26.0, pytest 9.1.1: `pytest` passes 21 tests, and GitHub Actions runs them with ruff on Ubuntu with Python 3.12. Among them, `test_errors_match_prefix_sum_random` checks that every $E(P)$ equals the prefix-sum formula of the first research script (re-implemented in the test) in 10,000 seeded random cases.

## License

MIT © Hyeongju Lee
