"""Class-aware comparison on an already aligned pixel grid."""

from __future__ import annotations

import numpy as np


def validated_labels(values, *, name: str) -> np.ndarray:
    """Return a signed 64-bit integer map without rounding or wrapping class IDs."""
    a = np.asarray(values)
    if a.ndim != 2 or not a.size:
        raise ValueError(f"{name} must be a nonempty 2D class map")
    if a.dtype.kind not in "biuf":
        raise ValueError(f"{name} needs numeric class IDs")
    if a.dtype.kind == "f" and (not np.isfinite(a).all() or not np.equal(a, np.trunc(a)).all()):
        raise ValueError(f"{name} needs finite integer class IDs")
    limits = np.iinfo(np.int64)
    if int(a.min()) < limits.min or int(a.max()) > limits.max:
        raise ValueError(f"{name} class IDs exceed signed 64-bit range")
    return a.astype(np.int64, copy=False)


def compare_labels(left, right) -> dict:
    """Count changed IDs and changed positive support, including zero and negative codes.

    Pixel coordinates are zero-based. Bounds are [row_start, col_start, row_stop,
    col_stop], with the two stop values excluded, as in NumPy slicing.
    """
    a = validated_labels(left, name="left")
    b = validated_labels(right, name="right")
    if a.shape != b.shape:
        raise ValueError(f"Class maps have different shapes: {a.shape} and {b.shape}")
    changed = a != b
    count = int(np.count_nonzero(changed))
    first = bounds = None
    if count:
        # Reduce by axis instead of materializing a coordinate array per changed pixel.
        rows = np.flatnonzero(changed.any(axis=1))
        cols = np.flatnonzero(changed.any(axis=0))
        row = int(rows[0])
        col = int(changed[row].argmax())
        first = {"row": row, "col": col, "left": int(a[row, col]), "right": int(b[row, col])}
        bounds = [row, int(cols[0]), int(rows[-1]) + 1, int(cols[-1]) + 1]
    return {
        "different_pixels": count,
        "support_differences": int(np.count_nonzero((a > 0) != (b > 0))),
        "first_difference": first,
        "bounds": bounds,
    }
