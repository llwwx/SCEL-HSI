# SCEL-HSI

**Find duplicate hyperspectral scenes before they compromise your dataset split.**

[![CI](https://github.com/llwwx/SCEL-HSI/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/llwwx/SCEL-HSI/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-238636)](LICENSE)
[![Runtime](https://img.shields.io/badge/Runtime-CPU-0A7E8C)](pyproject.toml)

**English** · [简体中文](README.zh-CN.md)

A training-free, read-only auditor for 3D hyperspectral cubes. Detect exact numerical duplicates despite names or storage dtype changes, conflicting binary anomaly masks on identical cubes, and potentially transformed scene copies. No model weights or GPU needed.

| Evidence | Interpretation |
|---|---|
| `exact_identity` | Exact numerical digest matches |
| `same_cube_diff_mask` | Same cube, positive-pixel anomaly support differs |
| `candidate` | Geometry + spectral witness suggests a transformed copy |
| `not_linked` | No established match; not proof of independence |

## Install and try it

Use Python 3.9+ in a virtual environment (NumPy, SciPy, OpenCV).
~~~bash
git clone https://github.com/llwwx/SCEL-HSI.git
cd SCEL-HSI
python -m pip install .
~~~

Run the included [synthetic example](examples/verify_identity.py), without downloading a dataset:

~~~bash
python examples/verify_identity.py
~~~

Actual output:
~~~text
Shape: (24, 32, 16)
uint16 digest:  836f3ad135b0cf05061af068dff271460251d18872a93bed0668c2f97be498af
float64 digest: 836f3ad135b0cf05061af068dff271460251d18872a93bed0668c2f97be498af
Exact numerical identity: True
~~~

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


## How it works

Exact digests first group identical cubes, then dual-view SIFT + RANSAC and linear spectral centered kernel alignment (CKA) evaluate distinct pairs. Candidate decisions combine spatial and spectral evidence; number of distinct groups controls pairwise cost.

Supported inputs: H × W × B `.npy` / `.mat` and PNG bands sorted by numeric suffix, with duplicate indices rejected. Use `--key VARIABLE` for ambiguous MAT variables. `--check-masks` compares positive-pixel support in common MAT mask fields. The CSV preserves pair paths, digests, decision, transform and evidence scores.


## Scope & troubleshooting

Reflections are not matched; textureless or small-overlap crops (< roughly one third of the smaller image) may fail. The auditor is designed for tens to hundreds of scenes. It rejects unsupported numeric types such as complex arrays rather than silently truncating them. Candidate links require source-provenance confirmation; use `hash` separately when geometric evidence is unavailable.

## Contributing

Provide a synthetic cube pair with expected and actual outcomes, not confidential imagery. Run `python -m pip install ".[dev]"` and `python -m pytest tests/ -v`.

[Report an issue](https://github.com/llwwx/SCEL-HSI/issues) · [MIT License](LICENSE)
