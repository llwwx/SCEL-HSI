"""Property-based & invariant tests for scel_hsi."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pytest
from scipy.io import savemat

from scel_hsi import cli, core


@pytest.mark.parametrize("seed", range(20))
def test_property_cube_digest_dtype_and_zero_invariance(seed):
    rng = np.random.default_rng(seed)
    shape = (int(rng.integers(4, 16)), int(rng.integers(4, 16)), int(rng.integers(3, 8)))
    u16 = rng.integers(0, 60000, size=shape, dtype=np.uint16)
    d = core.cube_digest(u16)
    assert core.cube_digest(u16.astype(np.int32)) == d
    assert core.cube_digest(u16.astype(np.float32)) == d
    assert core.cube_digest(u16.astype(np.float64)) == d
    neg0 = u16.astype(np.float64)
    neg0[0, 0, 0] = -0.0
    pos0 = u16.astype(np.float64)
    pos0[0, 0, 0] = 0.0
    assert core.cube_digest(neg0) == core.cube_digest(pos0)


@pytest.mark.parametrize("offset", [0, 1, 7, 1024, (1 << 60)])
def test_property_cube_digest_no_int64_precision_collision(offset):
    base = (1 << 53) + offset
    assert core.cube_digest(np.full((4, 4, 3), base, dtype=np.int64)) != core.cube_digest(np.full((4, 4, 3), base + 1, dtype=np.int64))
    assert core.cube_digest(np.full((4, 4, 3), base, dtype=np.uint64)) != core.cube_digest(np.full((4, 4, 3), base + 1, dtype=np.uint64))


def test_property_cube_digest_canonical_nan():
    assert core.cube_digest(np.full((4, 4, 3), np.nan)) == core.cube_digest(np.full((4, 4, 3), -np.nan))


@pytest.mark.parametrize("shape", [(24, 1000, 5), (24, 5000, 4), (1000, 24, 6), (24, 24, 3)])
def test_property_prepare_extreme_aspect_ratios(shape):
    cube = np.random.default_rng(123).normal(size=shape).astype(np.float32)
    scene = core.prepare(cube)
    assert min(scene.luminance.shape) >= 16
    assert core.compare(scene, scene)[0]["scel"] == pytest.approx(1.0, abs=1e-6)


def test_property_spatial_witness_det_guards():
    s = core.prepare(np.random.default_rng(7).normal(size=(48, 48, 6)).astype(np.float32))
    assert core.spatial_witness(s, s, (np.array([[0.0, 0.0, 10.0], [0.0, 0.0, 10.0]]), 18, 1.0)) is None
    w = s.luminance.shape[1]
    chk = core.spatial_witness(s, s, (np.array([[-1.0, 0.0, w - 1.0], [0.0, 1.0, 0.0]]), 18, 1.0))
    if chk is not None:
        assert 0.0 <= chk[4] <= 1.0


def test_property_fit_transform_nonfinite_and_small():
    pts = np.zeros((10, 2), dtype=np.float32)
    desc = np.ones((10, 128), dtype=np.float32)
    desc[0, 0] = np.nan
    assert core.fit_transform((pts, desc), (pts, np.ones_like(desc))) is None
    assert core.fit_transform((pts[:3], np.ones((3, 128), np.float32)), (pts[:3], np.ones((3, 128), np.float32))) is None
    assert core.fit_transform((pts, None), (pts, np.ones((10, 128), np.float32))) is None


@pytest.mark.parametrize("seed", range(25))
def test_property_cka_invariants(seed):
    rng = np.random.default_rng(seed)
    n, d = int(rng.integers(20, 200)), int(rng.integers(2, 20))
    A, B = rng.normal(size=(n, d)), rng.normal(size=(n, d))
    ab, ba = core.cka(A, B), core.cka(B, A)
    assert 0.0 <= ab <= 1.0
    assert ab == pytest.approx(ba, abs=1e-12)
    perm = rng.permutation(d)
    scale = rng.choice([-1.0, 1.0], size=(1, d)) * rng.uniform(0.1, 10.0, size=(1, d))
    shift = rng.normal(size=(1, d)) * 50.0
    assert core.cka(A, A[:, perm] * scale + shift) == pytest.approx(1.0, abs=1e-11)


def test_property_cka_constant_and_zero_matrices():
    rng = np.random.default_rng(0)
    z, c, x = np.zeros((50, 6)), np.full((50, 6), 42.0), rng.normal(size=(50, 6))
    assert core.cka(z, x) == 0.0
    assert core.cka(c, x) == 0.0
    assert core.cka(c, c) == 0.0
    assert core.cka(z[:, :0], x) == 0.0


def test_counterexample_cka_not_orthogonally_invariant():
    rng = np.random.default_rng(42)
    A = rng.normal(size=(300, 10)) * np.linspace(1.0, 10.0, 10)
    Q, _ = np.linalg.qr(rng.normal(size=(10, 10)))
    assert core.cka(A, A @ Q) < 0.9999


def test_property_audit_permutation_invariance_and_diff_mask(tmp_path):
    rng = np.random.default_rng(99)
    base = rng.normal(size=(64, 64, 8)).astype(np.float32)
    m1 = np.zeros((64, 64), dtype=np.uint8)
    m1[10:15, 10:15] = 1
    m2 = m1.copy()
    m2[20:25, 20:25] = 1
    p1, p2, p3, p4 = (tmp_path / f"c{i}.mat" for i in range(4))
    savemat(p1, {"data": base, "map": m1})
    savemat(p2, {"data": base.astype(np.float64), "map": m2})
    savemat(p3, {"data": base[4:56, 6:58, :6]})
    savemat(p4, {"data": rng.normal(size=(64, 64, 8)).astype(np.float32)})
    files = [p1, p2, p3, p4]
    ref = core.audit_paths(files, threshold=0.75, check_masks=True)
    ref_map = {frozenset((r["left"], r["right"])): (r["decision"], r["mask_status"], r["scel"]) for r in ref}
    assert ref_map[frozenset((str(p1), str(p2)))][:2] == ("same_cube_diff_mask", "diff:25")
    for _ in range(5):
        got = core.audit_paths(list(rng.permutation(files)), threshold=0.75, check_masks=True)
        got_map = {frozenset((r["left"], r["right"])): (r["decision"], r["mask_status"], r["scel"]) for r in got}
        assert got_map == ref_map


def test_cli_audit_and_hash(tmp_path, capsys):
    rng = np.random.default_rng(5)
    cube = rng.normal(size=(48, 48, 6)).astype(np.float32)
    p1, p2 = tmp_path / "a.npy", tmp_path / "b.npy"
    np.save(p1, cube)
    np.save(p2, cube.astype(np.float64))
    out_csv = tmp_path / "report.csv"
    cli.main(["hash", str(p1), str(p2)])
    assert len(capsys.readouterr().out.strip().splitlines()) == 2
    cli.main(["audit", str(p1), str(p2), "-o", str(out_csv)])
    out = capsys.readouterr().out
    assert "EXACT_IDENTITY" in out
    assert out_csv.exists()


def test_counterexample_reflection_not_linked():
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:96, 0:96].astype(np.float32)
    base = np.stack([np.sin(xx / (3 + k)) * np.cos(yy / (4 + k)) + 0.3 * rng.normal(size=(96, 96))
                     for k in range(6)], axis=-1).astype(np.float32)
    assert core.compare(core.prepare(base), core.prepare(base[:, ::-1, :].copy()))[0]["scel"] < 0.5


@pytest.mark.parametrize("dtype", [">i8", ">u8"])
def test_big_endian_integer_digest_is_lossless(dtype):
    a = np.full((2, 2, 3), (1 << 53) + 2, dtype=dtype)
    b = np.full((2, 2, 3), (1 << 53) + 3, dtype=dtype)
    assert core.cube_digest(a) != core.cube_digest(b)
    assert core.cube_digest(a) == core.cube_digest(a.astype(a.dtype.newbyteorder("=")))


def test_digest_rejects_non_real_dtype():
    # Complex -> float silently discarded imaginary components in earlier versions.
    with pytest.raises(ValueError, match="Unsupported cube dtype"):
        core.cube_digest(np.ones((2, 2, 3), dtype=np.complex64))


def test_load_band_png_uses_numeric_order(tmp_path):
    import cv2
    for band in (1, 2, 10):
        assert cv2.imwrite(str(tmp_path / f"band_{band}.png"), np.full((2, 3), band, np.uint8))
    assert core.load_cube(tmp_path)[0, 0, :].tolist() == [1, 2, 10]
    assert cv2.imwrite(str(tmp_path / "duplicate_02.png"), np.ones((2, 3), np.uint8))
    with pytest.raises(ValueError, match="Duplicate band"):
        core.load_cube(tmp_path)
