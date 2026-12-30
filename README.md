<div align="center">

<img src="assets/banner.svg" width="960" alt="SCEL-HSI · Find reused scenes across file formats.">

**Trace duplicate hyperspectral cubes and conflicting labels before splitting a dataset.**

<img src="assets/badges.svg" height="22" alt="SCEL-HSI 0.1.0 · Python · NumPy · SciPy · OpenCV · Ruff">

**English** · [简体中文](README.zh-CN.md) · [CI](https://github.com/llwwx/SCEL-HSI/actions/workflows/ci.yml) · [License](LICENSE)

[Why SCEL-HSI?](#why-scel-hsi) · [Quick start](#quick-start) · [Reading the result](#reading-the-result) · [Input, output and exit codes](#input-output-and-exit-codes) · [Release checks](#release-checks)

</div>

**One-minute label check** · Two MAT exports can agree on every foreground pixel and still train different classes. From a checkout with Python 3.9+, run the [synthetic example](examples/verify_labels.py).

```bash
python -m pip install .
python examples/verify_labels.py
```

```text
Positive support differences: 0
Class differences: 2
First change: row=2 col=3 left=1 right=4
Bounds: [2, 3, 6, 8]
```

Only equal cube digests permit a pixelwise comparison. Coordinates start at zero. The bounding box includes rows 2–5 and columns 3–7. Verify that both datasets use the same class dictionary before treating a mismatch as an annotation error.

## Why SCEL-HSI?

Different names can hide identical values, storage conversions can change file bytes, and two masks can disagree on a single cube. SCEL-HSI groups exact numerical copies first. Crop and transform matches require separate review.

<p align="center">
  <img src="assets/concept.svg" width="960" alt="A dtype change alone need not separate two scenes">
</p>

## Quick start

Use Python 3.9+ in a virtual environment (NumPy, SciPy, OpenCV).
```bash
git clone https://github.com/llwwx/SCEL-HSI.git
cd SCEL-HSI
python -m pip install .
```

Run the included [synthetic example](examples/verify_identity.py), without downloading a dataset:

```bash
python examples/verify_identity.py
```

Actual output:
```text
Shape: (24, 32, 16)
uint16 digest:  836f3ad135b0cf05061af068dff271460251d18872a93bed0668c2f97be498af
float64 digest: 836f3ad135b0cf05061af068dff271460251d18872a93bed0668c2f97be498af
Exact numerical identity: True
```

<p align="center">
  <img src="assets/demo.svg" width="960" alt="Exact identity · synthetic data">
</p>

## Reading the result

The example converts small integers exactly to float64. A changed band order or a changed pixel is a different input. For `candidate` links, inspect the original scenes and acquisition records before excluding a split.

```python
import numpy as np
from scel_hsi import cube_digest

cube = np.arange(24 * 32 * 16, dtype=np.uint16).reshape(24, 32, 16)
assert cube_digest(cube) == cube_digest(cube.astype(np.float64))
assert cube_digest(cube) != cube_digest(cube[:, :, ::-1])
```

After installing the package, this command can gate a CI job.

```bash
python examples/verify_identity.py
```

## Input, output and exit codes

| Item | Contract |
| --- | --- |
| `hash` / `audit` | 3D real arrays in H × W × bands order. Use `--key` to select a MAT variable. |
| `--threshold` | Finite score in [0, 1] for candidate links, default 0.75. |
| `labels LEFT.mat RIGHT.mat` | Require identical cubes. Emit a JSON class comparison, including the first change and the affected bounds. |
| `audit --check-labels` | Require class maps in all inputs. Add a `label_details` JSON cell only for exact copies, leaving it blank on other pairs. |
| `--check-masks` | Compare positive support when both identical MAT scenes include a mask. |
| `-o report.csv` | One row per pair. `not_linked` leaves independence unproven. |

`0` completed, including `audit` findings · `1` class disagreement in `labels`, no usable inputs or too few cubes · `2` invalid arguments or unreadable file. Gate data splits on the CSV decision column.

Selected fields of the Python row in the [mask regression test](tests/test_properties.py), displayed as JSON. The CLI writes CSV.

```json
{"decision":"same_cube_diff_mask","mask_status":"diff:25","scel":1.0}
```

## Compare two annotations

```bash
scel-hsi labels left.mat right.mat --key data --label-key gt
scel-hsi audit left.mat right.mat --check-labels -o pairs.csv
```

Use `labels` to gate a single pair, including small or textureless scenes. A different cube digest exits `2` without reporting a label match. The ordinary `audit` retains registration requirements and returns `0` after writing its findings. Exact copies with conflicting class IDs get `same_cube_diff_mask` and `mask_status=labels:diff:N`. The original `--check-masks` only compares values greater than zero and cannot be combined with class mode.

- Both commands accept `--label-key` (implies class mode). Otherwise exactly one 2D variable among `map`, `gt`, `groundtruth`, `mask` and `label` must be present per MAT file.
- Maps must match the cube grid and contain finite integer IDs in signed 64-bit range. Zero and negative codes participate. No class remapping, mask resampling or ignore convention is assumed.
- Python callers can use `compare_label_files(left, right, label_key="gt")`, `audit_paths(files, check_labels=True)` or `compare_labels(a, b)` on already aligned arrays. `bounds` is `[row_start, col_start, row_stop, col_stop]` with exclusive stops. Identical maps have null bounds and first difference.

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

## Release checks

Run from a fresh checkout in an isolated environment. See the [workflow](.github/workflows/ci.yml) for the full platform matrix.

```bash
python -m pip install ".[dev]" build "ruff==0.17.8"
ruff check .
ruff format --check .
python -m pytest -v
python -m build
python tools/check_release.py dist
```

## License

[MIT](LICENSE)
