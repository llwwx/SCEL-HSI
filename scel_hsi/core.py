"""SCEL-HSI core: lossless numerical digest, dual-view registration, and spectral CKA."""

import itertools
import json
import zlib
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
from scipy.io import loadmat
from scipy.io.matlab import MatReadError

from scel_hsi.labels import compare_labels, validated_labels

_SIFT = cv2.SIFT_create(nfeatures=340, contrastThreshold=0.012)
_BF = cv2.BFMatcher(cv2.NORM_L2)
_ERODE_KERNEL = np.ones((9, 9), np.uint8)
_IDENTITY = np.eye(2, 3, dtype=np.float64)
_ID_MATRIX_JSON = json.dumps(_IDENTITY.tolist())
_MAX_EXACT_F64_INT = 1 << 53
_DEFAULT_DATA_KEYS = ("data", "cube", "img", "image", "HSI", "X")
_DEFAULT_MASK_KEYS = ("map", "gt", "groundtruth", "mask", "label")


@dataclass(frozen=True)
class Scene:
    bands: np.ndarray
    detail: np.ndarray
    luminance: np.ndarray
    structure: np.ndarray
    global_hash: np.ndarray
    features: tuple


def load_cube(path, data_key=None, load_mask=False, *, load_labels=False, label_key=None):
    """Load an H x W x B cube, optionally returning positive support or class IDs.

    load_mask retains the original optional binary-mask mode. load_labels or
    label_key requires a co-registered integer-valued label map inside a MAT file.
    """
    path = Path(path)
    mask = None
    load_labels = load_labels or label_key is not None
    if load_labels and load_mask:
        raise ValueError("Choose class labels or positive masks, not both")
    if load_labels and (path.is_dir() or path.suffix.lower() != ".mat"):
        raise ValueError(f"Class labels require a MAT file: {path}")
    if path.is_dir():
        numbered = [
            (int(p.stem.rsplit("_", 1)[-1]), p)
            for p in path.rglob("*.png")
            if p.stem.rsplit("_", 1)[-1].isdigit()
        ]
        if len({number for number, _ in numbered}) != len(numbered):
            raise ValueError(f"Duplicate band numbers in {path}")
        files = [p for _, p in sorted(numbered)]
        if len(files) < 3:
            raise IOError(f"Expected >=3 numbered band PNGs in {path}, got {len(files)}")
        bands = []
        for f in files:
            img = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
            if img is None:
                raise IOError(f"Unreadable band image: {f}")
            if img.ndim == 3:
                img = img[..., 0]
            bands.append(img)
        cube = np.stack(bands, axis=-1)
    elif path.suffix.lower() == ".npy":
        cube = np.load(path)
    elif path.suffix.lower() == ".mat":
        # Truncated MAT headers can surface as IndexError in some SciPy versions.
        try:
            mat = loadmat(path)
        except (MatReadError, IndexError, ValueError, TypeError, zlib.error) as exc:
            raise ValueError(f"Cannot read MAT file {path}: {exc}") from exc
        keys = [k for k in mat if not k.startswith("__")]
        key = data_key
        if key is None:
            key = next((k for k in _DEFAULT_DATA_KEYS if k in mat and np.asarray(mat[k]).ndim == 3), None)
            if key is None:
                key = next((k for k in keys if np.asarray(mat[k]).ndim == 3), None)
        if key is None or key not in mat:
            raise ValueError(f"No 3D cube variable found in {path} (available: {keys})")
        cube = np.asarray(mat[key])
        if load_labels:
            if label_key is None:
                choices = [k for k in _DEFAULT_MASK_KEYS if k in mat and np.asarray(mat[k]).ndim == 2]
                if len(choices) != 1:
                    raise ValueError(
                        f"Expected one label map in {path}, found {choices}. Select --label-key."
                    )
                label_key = choices[0]
            if label_key not in keys:
                raise ValueError(f"Missing label variable {label_key!r} in {path} (available: {keys})")
            mask = validated_labels(mat[label_key], name=f"{path}:{label_key}")
            if mask.shape != cube.shape[:2]:
                raise ValueError(f"Label shape {mask.shape} does not match cube {cube.shape} in {path}")
        if load_mask:
            mkey = next((k for k in _DEFAULT_MASK_KEYS if k in mat and np.asarray(mat[k]).ndim == 2), None)
            if mkey is not None:
                mask = np.asarray(mat[mkey]) > 0
    else:
        raise ValueError(f"Unsupported input format: {path}")
    if cube.ndim != 3 or not cube.size:
        raise ValueError(f"Expected nonempty 3D cube in {path}, got shape {cube.shape}")
    return (cube, mask) if load_mask or load_labels else cube


def compare_label_files(left, right, *, data_key=None, label_key=None):
    """Compare two MAT label maps only after confirming identical cube digests."""

    def read(path):
        cube, labels = load_cube(path, data_key=data_key, load_labels=True, label_key=label_key)
        return cube_digest(cube), labels

    left_hash, a = read(left)
    right_hash, b = read(right)
    if left_hash != right_hash:
        raise ValueError("Cube values differ. Label comparison requires exact numerical identity.")
    return {"cube_sha256": left_hash, **compare_labels(a, b)}


def cube_digest(cube):
    """Exact numerical identity independent of container and lossless numeric dtype."""
    arr = np.asarray(cube)
    if arr.dtype.kind not in "biuf" or (arr.dtype.kind == "f" and arr.dtype.itemsize > 8):
        raise ValueError(f"Unsupported cube dtype for exact numerical digest: {arr.dtype}")
    digest = sha256(np.asarray(arr.shape, dtype="<i8").tobytes())
    if (
        arr.dtype.kind == "i"
        and arr.dtype.itemsize == 8
        and arr.size
        and (int(arr.max()) > _MAX_EXACT_F64_INT or int(arr.min()) < -_MAX_EXACT_F64_INT)
    ):
        digest.update(b"i64")
        digest.update(memoryview(np.ascontiguousarray(arr, dtype="<i8")).cast("B"))
        return digest.hexdigest()
    if arr.dtype.kind == "u" and arr.dtype.itemsize == 8 and arr.size and int(arr.max()) > _MAX_EXACT_F64_INT:
        digest.update(b"u64")
        digest.update(memoryview(np.ascontiguousarray(arr, dtype="<u8")).cast("B"))
        return digest.hexdigest()
    f64 = np.ascontiguousarray(arr, dtype="<f8")
    if np.issubdtype(arr.dtype, np.floating):
        has_neg0 = np.any((f64 == 0.0) & np.signbit(f64))
        has_nan = np.any(np.isnan(f64))
        if has_neg0 or has_nan:
            f64 = f64.copy()
            if has_neg0:
                f64[f64 == 0.0] = 0.0
            if has_nan:
                f64[np.isnan(f64)] = np.nan
    digest.update(memoryview(f64).cast("B"))
    return digest.hexdigest()


def _gray8(x):
    low, high = np.quantile(x, (0.02, 0.98))
    return np.rint(np.clip((x - low) / max(float(high - low), 1e-10), 0.0, 1.0) * 255).astype(np.uint8)


def _phash(x):
    low = cv2.dct(cv2.resize(x, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32))[:8, :8].ravel()[
        1:
    ]
    return low > np.median(low)


def _keypoints(image):
    pts, desc = _SIFT.detectAndCompute(image, None)
    return np.array([p.pt for p in pts], dtype=np.float32), desc


def spatial_operation(cube, operation):
    """Apply an OpenCV low-channel kernel across arbitrary band counts."""
    parts = [operation(cube[..., i : i + 4]) for i in range(0, cube.shape[-1], 4)]
    return np.concatenate([p if p.ndim == 3 else p[..., None] for p in parts], axis=-1)


def prepare(cube):
    """Normalize spectral bands and extract dual-view registration features."""
    h, w, count = cube.shape
    if min(h, w) < 24 or count < 3 or not np.isfinite(cube).all():
        raise ValueError("Expected a finite image of at least 24 x 24 pixels with >=3 bands")
    band_index = np.unique(np.rint(np.linspace(0, count - 1, min(count, 24))).astype(int))
    scale = min(272 / max(h, w), max(1.0, 154 / min(h, w)))
    tw, th = max(16, round(w * scale)), max(16, round(h * scale))
    spatial = spatial_operation(
        cube[..., band_index].astype(np.float32),
        lambda p: cv2.resize(p, (tw, th), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC),
    )
    low, high = np.quantile(spatial.reshape(-1, spatial.shape[-1]), (0.02, 0.98), axis=0)
    span = high - low
    valid = span > float(span.max()) * 1e-8
    if np.count_nonzero(valid) < 2:
        raise ValueError("No discriminative multispectral structure")
    spatial = np.clip((spatial[..., valid] - low[valid]) / span[valid], -0.2, 1.2).astype(np.float32)
    lum = _gray8(np.median(spatial, axis=-1))
    gx = cv2.Sobel(spatial, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(spatial, cv2.CV_32F, 0, 1, ksize=3)
    struct = _gray8(np.quantile(np.hypot(gx, gy), 0.65, axis=-1))
    detail = (spatial - cv2.GaussianBlur(spatial, (0, 0), 2.0)).astype(np.float32)
    return Scene(spatial, detail, lum, struct, _phash(lum), (_keypoints(lum), _keypoints(struct)))


def fit_transform(left, right):
    lp, ld = left
    rp, rd = right
    if ld is None or rd is None or min(len(ld), len(rd)) < 6:
        return None
    if not (np.isfinite(ld).all() and np.isfinite(rd).all()):
        return None
    fwd = _BF.knnMatch(ld, rd, k=2)
    rev = _BF.knnMatch(rd, ld, k=2)
    rec = {a.queryIdx: a.trainIdx for a, b in rev if a.distance < 0.8 * b.distance}
    pairs = [a for a, b in fwd if a.distance < 0.8 * b.distance and rec.get(a.trainIdx) == a.queryIdx]
    if len(pairs) < 5:
        return None
    x = lp[[m.queryIdx for m in pairs]]
    y = rp[[m.trainIdx for m in pairs]]
    transform, mask = cv2.estimateAffinePartial2D(
        x, y, method=cv2.RANSAC, ransacReprojThreshold=2.5, maxIters=3000, confidence=0.995, refineIters=20
    )
    if transform is None:
        return None
    inliers = mask.ravel() > 0
    size = float(np.linalg.norm(transform[:, 0]))
    if inliers.sum() < 5 or not 0.3 <= size <= 3.0 or float(np.std(y[inliers], axis=0).min()) < 5:
        return None
    return transform, int(inliers.sum()), float(inliers.mean())


def _corr(a, b):
    left = a.astype(np.float64) - a.mean()
    right = b.astype(np.float64) - b.mean()
    return float(left @ right / max(np.linalg.norm(left) * np.linalg.norm(right), 1e-10))


def _normalized_matrix(x):
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean(axis=0)
    scale = np.linalg.norm(x, axis=0)
    if not scale.size:
        return x[:, :0]
    present = scale > max(float(scale.max()) * 1e-3, 1e-8)
    return x[:, present] / scale[present]


def cka(left, right):
    """Linear CKA over column-normalized spectral matrices without n x n Gram matrices."""
    a, b = _normalized_matrix(left), _normalized_matrix(right)
    if a.shape[1] == 0 or b.shape[1] == 0:
        return 0.0
    num = float(np.linalg.norm(a.T @ b, ord="fro") ** 2)
    den = float(np.linalg.norm(a.T @ a, ord="fro") * np.linalg.norm(b.T @ b, ord="fro"))
    return float(np.clip(num / max(den, 1e-12), 0.0, 1.0))


def spatial_witness(a, b, proposal):
    transform, count, fraction = proposal
    det = abs(float(np.linalg.det(transform[:, :2])))
    if det <= 1e-12:
        return None
    h, w = b.luminance.shape
    is_id = np.array_equal(transform, _IDENTITY) and a.luminance.shape == b.luminance.shape
    if is_id:
        overlap = np.ones((h, w), dtype=bool)
        lum, struct = a.luminance, a.structure
    else:
        ov = cv2.warpAffine(np.ones(a.luminance.shape, dtype=np.float32), transform, (w, h)) > 0.999
        overlap = cv2.erode(ov.astype(np.uint8), _ERODE_KERNEL) != 0
        lum = cv2.warpAffine(a.luminance, transform, (w, h))
        struct = cv2.warpAffine(a.structure, transform, (w, h))
    ov_sum = int(overlap.sum())
    coverage = min(1.0, ov_sum / max(1.0, min(b.luminance.size, a.luminance.size * det)))
    if coverage < 0.33 or ov_sum < 256:
        return None
    ix = np.flatnonzero(overlap)
    ix = ix[:: max(1, len(ix) // 4096)]
    spatial = max(
        0.0,
        _corr(lum.ravel()[ix], b.luminance.ravel()[ix]),
        _corr(struct.ravel()[ix], b.structure.ravel()[ix]),
    )
    geometry = fraction * min(1.0, count / 18.0) * coverage**0.5
    return (transform, geometry, spatial, ix, coverage, count)


def spectral_witness(a, b, hypothesis):
    transform, _, _, ix, _, _ = hypothesis
    h, w = b.luminance.shape
    if np.array_equal(transform, _IDENTITY) and a.luminance.shape == b.luminance.shape:
        l_raw = a.bands.reshape(-1, a.bands.shape[-1])[ix]
        l_det = a.detail.reshape(-1, a.detail.shape[-1])[ix]
    else:
        left = spatial_operation(
            a.bands, lambda x: cv2.warpAffine(x, transform, (w, h), flags=cv2.INTER_LINEAR)
        )
        l_raw = left.reshape(-1, left.shape[-1])[ix]
        l_det = (left - cv2.GaussianBlur(left, (0, 0), 2.0)).reshape(-1, left.shape[-1])[ix]
    r_raw = b.bands.reshape(-1, b.bands.shape[-1])[ix]
    r_det = b.detail.reshape(-1, b.detail.shape[-1])[ix]
    return (cka(l_raw, r_raw) + cka(l_det, r_det)) / 2.0


def compare(a, b):
    """Score equivalence by geometry, spatial agreement, and spectral CKA."""
    proposals = [(_IDENTITY, 18, 1.0)] if a.luminance.shape == b.luminance.shape else []
    lum = fit_transform(a.features[0], b.features[0])
    grad = fit_transform(a.features[1], b.features[1])
    proposals.extend(p for p in (lum, grad) if p is not None)
    checks = []
    baseline = 0.0
    for p in proposals:
        chk = spatial_witness(a, b, p)
        if chk is None:
            continue
        if p is lum:
            baseline = chk[1] * chk[2]
        checks.append((chk[1] ** 0.5 * chk[2], chk))
    best = dict(
        phash=float(1 - np.mean(a.global_hash != b.global_hash)),
        sift=baseline,
        spatial=max((s for s, _ in checks), default=0.0),
        scel=0.0,
        spectral=0.0,
        overlap=0.0,
        inliers=0,
    )
    best_transform = None
    for spatial_score, chk in sorted(checks, key=lambda item: item[0], reverse=True):
        if chk[2] < 0.3 or spatial_score <= best["scel"]:
            continue
        spectral = spectral_witness(a, b, chk)
        evidence = spatial_score * spectral
        if evidence > best["scel"]:
            best.update(scel=evidence, spectral=spectral, overlap=chk[4], inliers=chk[5])
            best_transform = chk[0]
    return best, best_transform


def audit_paths(
    paths, threshold=0.75, data_key=None, check_masks=False, *, check_labels=False, label_key=None
):
    """Audit a collection of hyperspectral cubes with order-invariant pairwise linking."""
    if (
        isinstance(threshold, (bool, np.bool_))
        or not isinstance(threshold, (int, float, np.integer, np.floating))
        or not 0 <= threshold <= 1
    ):
        raise ValueError("threshold must be a finite number in [0, 1]")
    check_labels = check_labels or label_key is not None
    if check_masks and check_labels:
        raise ValueError("Choose class labels or positive masks, not both")
    entries, scene_cache = [], {}
    for p in paths:
        cube, mask = (
            load_cube(
                p, data_key=data_key, load_mask=check_masks, load_labels=check_labels, label_key=label_key
            )
            if check_masks or check_labels
            else (load_cube(p, data_key=data_key), None)
        )
        digest = cube_digest(cube)
        if digest not in scene_cache:
            scene_cache[digest] = prepare(cube)
        entries.append((Path(p), digest, scene_cache[digest], mask))

    rows, pair_cache = [], {}
    for (lp, lh, x, lm), (rp, rh, y, rm) in itertools.combinations(entries, 2):
        mask_status = ""
        extra = {"label_details": ""} if check_labels else {}
        if lh == rh:
            metrics = dict(phash=1.0, sift=1.0, spatial=1.0, scel=1.0, spectral=1.0, overlap=1.0, inliers=18)
            mat = _ID_MATRIX_JSON
            decision = "exact_identity"
            if check_labels:
                details = compare_labels(lm, rm)
                extra["label_details"] = json.dumps(details, separators=(",", ":"))
                if details["different_pixels"]:
                    mask_status = f"labels:diff:{details['different_pixels']}"
                    decision = "same_cube_diff_mask"
                else:
                    mask_status = "labels:identical"
            elif check_masks and lm is not None and rm is not None:
                if lm.shape == rm.shape and np.array_equal(lm, rm):
                    mask_status = "identical"
                else:
                    diff = int(np.sum(lm != rm)) if lm.shape == rm.shape else -1
                    mask_status = f"diff:{diff}"
                    decision = "same_cube_diff_mask"
        else:
            key = (lh, rh) if lh < rh else (rh, lh)
            if key not in pair_cache:
                pair_cache[key] = compare(x, y) if lh < rh else compare(y, x)
            metrics, transform = pair_cache[key]
            if transform is None:
                mat = ""
            else:
                m = cv2.invertAffineTransform(transform) if lh < rh else transform
                mat = json.dumps(m.tolist())
            decision = "candidate" if metrics["scel"] >= threshold else "not_linked"
        rows.append(
            dict(
                left=str(lp),
                right=str(rp),
                left_sha256=lh,
                right_sha256=rh,
                decision=decision,
                mask_status=mask_status,
                matrix_b_to_a=mat,
                **metrics,
                **extra,
            )
        )
    return rows
