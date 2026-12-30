<h1 align="center">SCEL-HSI</h1>

<p align="center"><strong>Find reused hyperspectral scenes and check whether their labels agree.</strong></p>

<div align="center">

**English** · [简体中文](README.zh-CN.md) · [CI](https://github.com/llwwx/SCEL-HSI/actions/workflows/ci.yml) · [License](LICENSE)

</div>

<p align="center"><img src="assets/banner.svg" alt="Four bands of a synthetic cube, annotated with class changes from 1 to 4 and 1 to 2." width="960"></p>

**One-minute label check** · Two MAT exports can agree on all 768 foreground pixels yet disagree on class IDs. From a checkout with Python 3.9+, run the [synthetic example](examples/verify_labels.py).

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

<p align="center"><img src="assets/badges.svg" width="767" alt="SCEL-HSI 0.1.0 · Python · NumPy · SciPy · OpenCV · Ruff"></p>

[Why SCEL-HSI?](#why-scel-hsi) · [Quick start](#quick-start) · [Reading the result](#reading-the-result) · [Input, output and exit codes](#input-output-and-exit-codes) · [Release checks](#release-checks)

## Why SCEL-HSI?

Different names can hide identical values, storage conversions can change file bytes, and two masks can disagree on a single cube. SCEL-HSI groups exact numerical copies first. Crop and transform matches require separate review.

<p align="center">
  <img src="assets/concept.svg" width="960" alt="A cropped label grid shows row 2 column 3 and row 5 column 7 inside the same foreground.">
</p>

## Quick start

Use Python 3.9+ in a virtual environment (NumPy, SciPy, headless OpenCV).

```bash
git clone https://github.com/llwwx/SCEL-HSI.git
cd SCEL-HSI
python -m pip install .
```

Run the included [synthetic example](examples/verify_identity.py), without downloading a dataset:

```bash
python examples/verify_identity.py
```

The synthetic example prints the following output.

```text
Shape: (24, 32, 16)
uint16 digest:  836f3ad135b0cf05061af068dff271460251d18872a93bed0668c2f97be498af
float64 digest: 836f3ad135b0cf05061af068dff271460251d18872a93bed0668c2f97be498af
Exact numerical identity: True
```

<p align="center">
  <img src="assets/demo.svg" width="960" alt="The four-band MAT pair differs in two labels. A separate sixteen-band pair retains its digest after conversion.">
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

## Audit files or directories

### Create four local inputs

Run this Python block once from the checkout. It creates a new `example-scenes` directory and stops if it already exists. All four files contain the same cube. Only the MAT files have a class map. In the second map one foreground pixel becomes background and another changes class.

```python
from pathlib import Path
import numpy as np
from scipy.io import savemat

root = Path("example-scenes")
root.mkdir()
cube = np.arange(24 * 32 * 16, dtype=np.uint16).reshape(24, 32, 16)
gt = np.ones((24, 32), dtype=np.uint8)
savemat(root / "left.mat", {"data": cube, "gt": gt})
gt[0, 1], gt[2, 3] = 0, 4
savemat(root / "right.mat", {"data": cube.astype(np.float64), "gt": gt})
np.save(root / "a.npy", cube)
np.save(root / "b.npy", cube.astype(np.float64))
```

### Check masks, inspect every pair and compare hashes

```bash
scel-hsi audit example-scenes/left.mat example-scenes/right.mat --check-masks
scel-hsi audit example-scenes --check-masks -t 0.75 -o example-scenes/pairs.csv
scel-hsi audit example-scenes/a.npy example-scenes/b.npy --all
```

The first command prints this finding before the timing summary.

```text
[SAME_CUBE_DIFF_MASK] scel=1.000 overlap=1.00 spectral=1.000 mask=diff:1 | left.mat <-> right.mat
```

The directory scan writes all six pairs to `pairs.csv` under `example-scenes`. Its summary includes `exact=5, diff_mask=1, candidate=0`. Only the MAT pair has two masks to compare. The NPY example uses `--all` to show even unlinked pairs when present. Use a fresh CSV path because `-o` can replace an existing report.

```bash
scel-hsi hash example-scenes/left.mat example-scenes/right.mat
```

Both lines start with `64d9afc5187b02f183efef1c161cc831205d7d40216ff59bfad20a442bad6749`. The hash covers cube shape and values, so the label changes do not affect it.

## Compare two annotations

```bash
scel-hsi labels example-scenes/left.mat example-scenes/right.mat --key data --label-key gt
```

This exits `1` by design. The JSON reports `different_pixels=2` and `support_differences=1`. Run the audit separately to export the class comparison.

```bash
scel-hsi audit example-scenes/left.mat example-scenes/right.mat --check-labels -o example-scenes/classes.csv
```

The CSV includes `mask_status=labels:diff:2` and a JSON `label_details` cell. Pass just the two MAT files here because the NPY inputs have no class maps.

Use `labels` to gate a single pair, including small or textureless scenes. A different cube digest exits `2` without reporting a label match. The ordinary `audit` retains registration requirements and returns `0` after writing its findings. Exact copies with conflicting class IDs get `same_cube_diff_mask` and `mask_status=labels:diff:N`. The original `--check-masks` only compares values greater than zero and cannot be combined with class mode.

- Both commands accept `--label-key` (implies class mode). Otherwise exactly one 2D variable among `map`, `gt`, `groundtruth`, `mask` and `label` must be present per MAT file.
- Maps must match the cube grid and contain finite integer IDs in signed 64-bit range. Zero and negative codes participate. No class remapping, mask resampling or ignore convention is assumed.
- Python callers can use `compare_label_files(left, right, label_key="gt")`, `audit_paths(files, check_labels=True)` or `compare_labels(a, b)` on already aligned arrays. `bounds` is `[row_start, col_start, row_stop, col_stop]` with exclusive stops. Identical maps have `null` bounds and first difference.

## Python API

Reuse the files above. `compare` returns the evidence scores and an affine transform, which can be `None` if no transform qualifies. `audit_paths` also checks exact identity and the requested masks.

```python
from scel_hsi import audit_paths, compare, compare_label_files, cube_digest, load_cube, prepare

files = ["example-scenes/left.mat", "example-scenes/right.mat"]
a, b = map(load_cube, files)
print("Equal digests:", cube_digest(a) == cube_digest(b))
metrics, affine_matrix = compare(prepare(a), prepare(b))
print(f"SCEL score: {metrics['scel']:.3f}")
row = audit_paths(files, threshold=0.75, check_masks=True)[0]
print(row["decision"], row["mask_status"])
labels = compare_label_files(*files, label_key="gt")
print("Changed labels:", labels["different_pixels"], labels["bounds"])
```

```text
Equal digests: True
SCEL score: 1.000
same_cube_diff_mask diff:1
Changed labels: 2 [0, 1, 3, 4]
```

## How it works

SCEL-HSI groups identical cubes by digest. For distinct groups it combines dual-view SIFT and RANSAC registration, local detail and linear spectral centered kernel alignment (CKA). The number of group comparisons grows quadratically.

Use H × W × B `.npy` / `.mat` files or PNG bands with numeric suffixes. Bands are sorted numerically and duplicate indices are rejected. Use `--key VARIABLE` for ambiguous MAT variables. `--check-masks` compares positive support in common MAT mask fields. The CSV preserves pair paths, digests, decision, transform and evidence scores.

## Scope & troubleshooting

- `audit` and `prepare` require finite cubes at least 24 × 24 pixels with at least three bands and variation in at least two sampled bands. For small or flat scenes, use `hash` or `labels`. Complex arrays and floats wider than 64 bits are unsupported.
- Reflections are unsupported. Low texture or overlap below roughly one third of the smaller image may prevent registration. Review the provenance of each candidate before excluding a scene. The auditor is intended for tens to hundreds of scenes.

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
