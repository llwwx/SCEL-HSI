"""Public CLI and pairwise audit boundary checks."""

import csv

import numpy as np
import pytest

from scel_hsi import __version__, audit_paths, cli


@pytest.mark.parametrize(
    "threshold", [True, False, np.bool_(True), -1, 1.001, float("inf"), float("nan"), "0.5"]
)
def test_invalid_threshold_precedes_any_file_access(threshold):
    with pytest.raises(ValueError, match="threshold"):
        audit_paths([], threshold=threshold)


@pytest.mark.parametrize("threshold", [0.0, 1.0])
def test_exact_copy_does_not_depend_on_link_threshold(tmp_path, threshold, capsys):
    cube = np.random.default_rng(42).integers(0, 10000, size=(24, 32, 16), dtype=np.uint16)
    a, b = tmp_path / "a.npy", tmp_path / "b.npy"
    np.save(a, cube)
    np.save(b, cube.astype(np.float64))
    report = tmp_path / "audit.csv"
    cli.main(["audit", str(a), str(b), "-t", str(threshold), "-o", str(report)])
    assert "EXACT_IDENTITY" in capsys.readouterr().out
    with report.open(encoding="utf-8", newline="") as stream:
        (row,) = csv.DictReader(stream)
    assert row["decision"] == "exact_identity"
    assert row["left_sha256"] == row["right_sha256"]
    before = a.read_bytes()
    with pytest.raises(SystemExit) as exc:
        cli.main(["audit", str(a), str(b), "-o", str(a)])
    assert exc.value.code == 2
    assert a.read_bytes() == before


def test_version_and_missing_file_do_not_dump_tracebacks(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out
    with pytest.raises(SystemExit) as exc:
        cli.main(["hash", str(tmp_path / "missing.npy")])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "missing.npy" in err and "Traceback" not in err
