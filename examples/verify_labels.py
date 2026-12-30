"""Build two MAT scenes with identical foreground and two changed class IDs."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import savemat

from scel_hsi import compare_label_files


def main():
    cube = np.arange(24 * 32 * 4, dtype=np.uint16).reshape(24, 32, 4)
    left = np.ones(cube.shape[:2], dtype=np.int16)
    right = left.copy()
    right[2, 3] = 4
    right[5, 7] = 2
    with TemporaryDirectory() as tmp:
        a, b = Path(tmp) / "a.mat", Path(tmp) / "b.mat"
        savemat(a, {"data": cube, "gt": left})
        savemat(b, {"data": cube.astype(np.float64), "gt": right})
        result = compare_label_files(a, b)
    assert (result["support_differences"], result["different_pixels"]) == (0, 2)
    print("Positive support differences:", result["support_differences"])
    print("Class differences:", result["different_pixels"])
    print("First change: row={row} col={col} left={left} right={right}".format(**result["first_difference"]))
    print("Bounds:", result["bounds"])


if __name__ == "__main__":
    main()
