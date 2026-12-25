"""Show dtype-independent SCEL-HSI identity on synthetic cubes."""

import tempfile
from pathlib import Path

import numpy as np

from scel_hsi import cube_digest, load_cube


def main() -> None:
    rng = np.random.default_rng(42)
    cube = rng.integers(0, 10000, size=(24, 32, 16), dtype=np.uint16)
    with tempfile.TemporaryDirectory() as tmp:
        a, b = Path(tmp) / "a.npy", Path(tmp) / "b.npy"
        np.save(a, cube)
        np.save(b, cube.astype(np.float64))
        digest_a = cube_digest(load_cube(a))
        digest_b = cube_digest(load_cube(b))
        assert digest_a == digest_b
        print("Shape:", cube.shape)
        print("uint16 digest: ", digest_a)
        print("float64 digest:", digest_b)
        print("Exact numerical identity:", digest_a == digest_b)


if __name__ == "__main__":
    main()
