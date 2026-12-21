# SCEL-HSI

[![CI](https://github.com/llwwx/SCEL-HSI/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/llwwx/SCEL-HSI/actions/workflows/ci.yml)

[中文说明](README.zh-CN.md) · [Synthetic example](examples/verify_identity.py)

A lightweight, training-free CLI & Python tool for **hyperspectral dataset deduplication, label-mismatch detection, and scene provenance auditing**.

Hyperspectral benchmarks (e.g., ABU, GT-HAD, DMS2F-HAD, HyperFree) frequently redistribute the same underlying sensor cube under different filenames, numeric dtypes, band subsets, crops, or even **different ground-truth anomaly masks**. `scel-hsi` audits local `.mat`, `.npy`, or band-PNG directories in read-only mode without modifying your data.

## Features

- **Exact numerical identity (`exact_identity`)**: Computes container- and dtype-independent SHA-256 digests (handles `uint16`/`float32`/`float64` re-encoding, `-0.0/+0.0` normalization, and lossless `int64 > 2^53` guards).
- **Same-cube label mismatch (`same_cube_diff_mask`)**: Flags pairs where the hyperspectral cube is numerically identical, yet the ground-truth mask differs (e.g., `Cri.mat` vs `Stone.mat`, 534 differing pixels).
- **Transformed variant linking (`candidate`)**: Detects cropped, rotated, resampled, band-permuted/subsampled, or radiometrically scaled exports via dual-view SIFT+RANSAC alignment and linear spectral CKA (raw + local-detail).
- **Order-invariant & fast**: Deduplicates identical cubes in $O(N)$ before pairwise matching and canonicalizes pair ordering so audit results are invariant to input file order.

## Installation

```bash
pip install -e .
```

Dependencies: `numpy`, `scipy`, `opencv-python-headless`.

## Quick Start (CLI)

### 1. Audit files or directories

```bash
# Audit multiple files or folders and flag mask differences
scel-hsi audit ./ABU ./Stone.mat ./Cri.mat --check-masks

# Export the full pairwise report to CSV with a custom threshold
scel-hsi audit ./datasets/hsi/ --check-masks -t 0.75 -o audit_report.csv
```

Example output:
```text
[SAME_CUBE_DIFF_MASK] scel=1.000 overlap=1.00 spectral=1.000 mask=diff:534 | Stone.mat <-> Cri.mat
Summary: 15 cubes, 105 pairs in 1.12s | exact=0, diff_mask=1, candidate=0
```

### 2. Compute dtype-independent cube hashes

```bash
scel-hsi hash ./Stone.mat ./Cri.mat
```

## Python API

```python
from scel_hsi import audit_paths, compare, cube_digest, load_cube, prepare

cube_a = load_cube("Cri.mat")
cube_b = load_cube("Stone.mat")

print("Exact same values:", cube_digest(cube_a) == cube_digest(cube_b))

metrics, affine_matrix = compare(prepare(cube_a), prepare(cube_b))
print(metrics)

rows = audit_paths(["Cri.mat", "Stone.mat"], threshold=0.75, check_masks=True)
```

## Known Limitations

- **Reflections (mirror flips)** are not matched by `cv2.estimateAffinePartial2D` ($\det > 0$ only).
- **Small spatial overlaps (<33% of the smaller frame)** or textureless crops are intentionally rejected by the geometric support check; use sensor metadata / ENVI headers for low-overlap flight-line audits.
- **Scale**: Designed for small-to-medium benchmark collections (tens to hundreds of cubes).

## Testing

```bash
pytest tests/ -v
```

## License

MIT
