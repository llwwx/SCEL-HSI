"""Command-line interface for SCEL-HSI."""

import argparse
import csv
import json
import sys
from pathlib import Path
from time import perf_counter

import cv2

from scel_hsi import __version__
from scel_hsi.core import audit_paths, compare_label_files, cube_digest, load_cube


def _expand_inputs(raw_paths):
    out = []
    for raw in raw_paths:
        p = Path(raw)
        if p.is_dir():
            # Treat as a band-PNG scene directory if it directly contains numbered PNGs; otherwise scan .mat/.npy.
            pngs = [f for f in p.glob("*.png") if f.stem.rsplit("_", 1)[-1].isdigit()]
            if len(pngs) >= 3:
                out.append(p)
            else:
                out.extend(sorted(f for f in p.rglob("*") if f.suffix.lower() in {".mat", ".npy"}))
        else:
            out.append(p)
    return out


def _cmd_hash(args):
    files = _expand_inputs(args.inputs)
    if not files:
        sys.exit("No hyperspectral files found.")
    for f in files:
        cube = load_cube(f, data_key=args.key)
        print(f"{cube_digest(cube)}  {tuple(cube.shape)}  {f}")


def _cmd_labels(args):
    report = compare_label_files(args.left, args.right, data_key=args.key, label_key=args.label_key)
    print(json.dumps(report, indent=2, allow_nan=False))
    if report["different_pixels"]:
        raise SystemExit(1)


def _cmd_audit(args):
    cv2.setNumThreads(2)
    cv2.setRNGSeed(0)
    files = _expand_inputs(args.inputs)
    if len(files) < 2:
        sys.exit(f"Need at least 2 hyperspectral cubes to audit, found {len(files)}.")
    if args.output and args.output.exists():
        for source in files:
            paths = source.rglob("*.png") if source.is_dir() else (source,)
            if any(args.output.samefile(p) for p in paths):
                raise ValueError("CSV output would overwrite a source file")
    t0 = perf_counter()
    rows = audit_paths(
        files,
        threshold=args.threshold,
        data_key=args.key,
        check_masks=args.check_masks,
        check_labels=args.check_labels,
        label_key=args.label_key,
    )
    dt = perf_counter() - t0
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    hits = [r for r in rows if r["decision"] != "not_linked"]
    to_show = rows if args.all else hits
    if to_show:
        for r in to_show:
            tag = r["decision"].upper()
            extra = f" mask={r['mask_status']}" if r["mask_status"] else ""
            print(
                f"[{tag:19s}] scel={r['scel']:.3f} overlap={r['overlap']:.2f} spectral={r['spectral']:.3f}{extra} | {Path(r['left']).name} <-> {Path(r['right']).name}"
            )
    else:
        print("No duplicate or linked scenes detected.")
    counts = {
        k: sum(r["decision"] == k for r in rows)
        for k in ("exact_identity", "same_cube_diff_mask", "candidate")
    }
    print(
        f"Summary: {len(files)} cubes, {len(rows)} pairs in {dt:.2f}s | exact={counts['exact_identity']}, diff_mask={counts['same_cube_diff_mask']}, candidate={counts['candidate']}"
    )


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="scel-hsi", description="Hyperspectral dataset deduplication & provenance auditing tool."
    )
    p.add_argument("--version", action="version", version="%(prog)s " + __version__)
    sub = p.add_subparsers(dest="command", required=True)

    pa = sub.add_parser(
        "audit",
        help="Audit cubes/directories for exact duplicates, label mismatches, and cropped/transformed variants.",
    )
    pa.add_argument("inputs", nargs="+", help="Files (.mat/.npy), band-PNG folders, or directories to scan.")
    pa.add_argument("-o", "--output", type=Path, help="Optional CSV path to write full pairwise report.")
    pa.add_argument(
        "-t",
        "--threshold",
        type=float,
        default=0.75,
        help="SCEL score threshold for candidate links (default: 0.75).",
    )
    pa.add_argument("--key", help="Explicit MAT variable name for the 3D cube (auto-detected by default).")
    pa.add_argument(
        "--check-masks",
        action="store_true",
        help="Compare ground-truth masks when two .mat cubes are numerically identical.",
    )
    pa.add_argument(
        "--check-labels",
        action="store_true",
        help="Compare integer class IDs for identical cubes. Each MAT file must contain a label map.",
    )
    pa.add_argument("--label-key", help="Select a MAT label variable (implies --check-labels).")
    pa.add_argument("--all", action="store_true", help="Print all pairs instead of only detected links.")
    pa.set_defaults(func=_cmd_audit)

    labels = sub.add_parser("labels", help="Compare class IDs on identical MAT cubes, with JSON output.")
    labels.add_argument("left", type=Path)
    labels.add_argument("right", type=Path)
    labels.add_argument("--key", help="Name of the 3D cube in both MAT files.")
    labels.add_argument("--label-key", help="Name of the 2D class map in both MAT files.")
    labels.set_defaults(func=_cmd_labels)

    ph = sub.add_parser(
        "hash", help="Compute container/dtype-independent SHA-256 digests for hyperspectral cubes."
    )
    ph.add_argument("inputs", nargs="+", help="Files (.mat/.npy) or directories.")
    ph.add_argument("--key", help="Explicit MAT variable name for the 3D cube.")
    ph.set_defaults(func=_cmd_hash)

    args = p.parse_args(argv)
    try:
        args.func(args)
    except (ValueError, OSError, EOFError, NotImplementedError, cv2.error) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
