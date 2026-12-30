"""Identity first, then class labels. Positive support remains an independent check."""

import csv
import json

import numpy as np
import pytest
from scipy.io import savemat

from scel_hsi import audit_paths, cli, compare_label_files, compare_labels, load_cube


@pytest.fixture
def scenes(tmp_path):
    cube = np.random.default_rng(31).integers(0, 100, size=(24, 32, 5), dtype=np.uint16)
    labels = np.ones((24, 32), dtype=np.uint16)
    altered = labels.copy()
    altered[1, 12] = 4
    altered[9, 2] = 2
    a, b = tmp_path / "a.mat", tmp_path / "b.mat"
    savemat(a, {"data": cube, "gt": labels})
    savemat(b, {"data": cube.astype(np.float64), "map": altered.astype(np.float32)})
    return a, b


def test_id_swaps_keep_positive_support_and_legacy_contract(scenes):
    (binary,) = audit_paths(scenes, check_masks=True)
    assert binary["mask_status"] == "identical"
    assert "label_details" not in binary
    (full,) = audit_paths(scenes, check_labels=True)
    assert full["decision"] == "same_cube_diff_mask"
    assert full["mask_status"] == "labels:diff:2"
    label = json.loads(full["label_details"])
    assert label["bounds"] == [1, 2, 10, 13]
    assert label["first_difference"] == {"row": 1, "col": 12, "left": 1, "right": 4}
    assert label["support_differences"] == 0
    assert compare_label_files(*scenes) == {"cube_sha256": full["left_sha256"], **label}
    reverse = compare_label_files(*reversed(scenes))
    assert reverse["first_difference"]["left"] == 4
    assert reverse["bounds"] == label["bounds"]


def test_json_exit_and_csv_evidence(scenes, capsys, tmp_path):
    a, b = map(str, scenes)
    with pytest.raises(SystemExit) as error:
        cli.main(["labels", a, b])
    assert error.value.code == 1
    assert json.loads(capsys.readouterr().out)["different_pixels"] == 2
    cli.main(["labels", a, a])
    unchanged = json.loads(capsys.readouterr().out)
    assert unchanged["different_pixels"] == 0
    assert unchanged["bounds"] is unchanged["first_difference"] is None
    csv_path = tmp_path / "details.csv"
    cli.main(["audit", a, b, "--check-labels", "-o", str(csv_path)])
    with csv_path.open(encoding="utf-8", newline="") as f:
        (row,) = csv.DictReader(f)
    assert json.loads(row["label_details"])["different_pixels"] == 2


def test_different_cube_refused_even_when_label_arrays_are_equal(tmp_path, capsys):
    a, b = tmp_path / "a.mat", tmp_path / "b.mat"
    gt = np.zeros((2, 4), np.int8)
    for file, value in [(a, 0), (b, 1)]:
        savemat(file, {"X": np.full((2, 4, 3), value), "mask": gt})
    assert compare_label_files(a, a)["different_pixels"] == 0
    with pytest.raises(SystemExit) as error:
        cli.main(["labels", str(a), str(b)])
    assert error.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Cube values differ" in captured.err


def test_unambiguous_map_and_explicit_overrides(tmp_path):
    file = tmp_path / "sample.mat"
    data = np.ones((3, 5, 4))
    savemat(file, {"img": data, "gt": data[:, :, 0], "mask": data[:, :, 0] + 1, "custom": data[:, :, 0] + 2})
    with pytest.raises(ValueError, match="label-key"):
        load_cube(file, load_labels=True)
    _, labels = load_cube(file, label_key="custom")
    assert np.all(labels == 3)
    with pytest.raises(ValueError, match="Missing label"):
        load_cube(file, label_key="bad")
    with pytest.raises(ValueError, match="positive masks"):
        audit_paths([file, file], check_labels=True, check_masks=True)
    with pytest.raises(ValueError, match="MAT file"):
        load_cube(tmp_path / "x.npy", load_labels=True)


@pytest.mark.parametrize("invalid", [np.nan, np.inf, 1.5, 2**63, np.complex128(2), "x"])
def test_never_coerce_invalid_ids(invalid):
    with pytest.raises(ValueError):
        compare_labels(np.array([[invalid]]), np.zeros((1, 1)))


def test_high_ids_zero_and_negative_codes_are_compared_exactly():
    a = np.array([[2**60, 0, -1]], dtype=np.int64)
    b = a.copy()
    b[0] += 1
    assert compare_labels(a, b) == {
        "different_pixels": 3,
        "support_differences": 1,
        "bounds": [0, 0, 1, 3],
        "first_difference": {"row": 0, "col": 0, "left": 2**60, "right": 2**60 + 1},
    }


def test_shape_validation_before_broadcast(tmp_path):
    with pytest.raises(ValueError, match="different shapes"):
        compare_labels([[2], [2]], [[2, 2]])
    file = tmp_path / "x.mat"
    savemat(file, {"cube": np.zeros((2, 3, 4)), "gt": np.zeros((3, 2))})
    with pytest.raises(ValueError, match="Label shape"):
        compare_label_files(file, file)


@pytest.mark.parametrize("payload", [b"", b"abc" * 30])
def test_damaged_mat_does_not_produce_partial_verdict(tmp_path, capsys, payload):
    path = tmp_path / "partial.mat"
    path.write_bytes(payload)
    with pytest.raises(SystemExit) as error:
        cli.main(["labels", str(path), str(path)])
    assert error.value.code == 2
    captured = capsys.readouterr()
    assert not captured.out and "Traceback" not in captured.err


def test_class_details_never_claim_alignment_on_candidate_links(scenes, tmp_path):
    a, b = scenes
    cube, labels = load_cube(a, load_labels=True)
    other = tmp_path / "other.mat"
    savemat(other, {"cube": cube + 1, "map": labels})
    (row,) = audit_paths([b, other], threshold=0, check_labels=True)
    assert row["decision"] == "candidate"
    assert not row["mask_status"] and not row["label_details"]
