#!/usr/bin/env python3
"""
Calibrate an endoscope with OpenCV's fisheye model.

Shoot a checkerboard through the same scope, at the same resolution as the
OR video. This script writes:

  <output_dir>/intrinsics.txt    3x3 camera matrix K
  <output_dir>/distortion.txt    4 fisheye coefficients (k1, k2, k3, k4)

Default board is 10 x 8 inner corners (the corner count, not the number of
squares). Corner-detection previews are written under <output_dir>/calib_debug/.

Example:
  python preprocess/calibrate_fisheye.py \
    --image_dir /path/to/checkerboard_frames \
    --output_dir /path/to/data/case
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2 as cv
import numpy as np


IMG_EXTS = {".jpg", ".jpeg", ".png"}


def filter_diverse_images(objpoints, imgpoints, max_images: int):
    """Keep the views whose corners are spread out the most."""
    if len(objpoints) <= max_images:
        return objpoints, imgpoints

    diversities = [float(np.var(corners)) for corners in imgpoints]
    indices = np.argsort(diversities)[::-1][:max_images]
    return [objpoints[i] for i in indices], [imgpoints[i] for i in indices]


def list_images(image_dir: Path) -> list[Path]:
    return sorted(
        p for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMG_EXTS
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image_dir", required=True, type=Path,
                    help="Directory of checkerboard images (jpg or png).")
    ap.add_argument("--output_dir", required=True, type=Path,
                    help="Where to write intrinsics.txt and distortion.txt.")
    ap.add_argument("--corners_x", type=int, default=10,
                    help="Inner corners along the board width (default: 10).")
    ap.add_argument("--corners_y", type=int, default=8,
                    help="Inner corners along the board height (default: 8).")
    ap.add_argument("--subsample", type=int, default=1,
                    help="Use every Nth image (default: 1, all images).")
    ap.add_argument("--max_images", type=int, default=30,
                    help="Cap the calibration set at this many diverse views (default: 30).")
    args = ap.parse_args()

    image_dir = args.image_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if not image_dir.is_dir():
        print(f"ERROR: image directory does not exist: {image_dir}", file=sys.stderr)
        return 1
    if args.corners_x < 2 or args.corners_y < 2:
        print("ERROR: corner counts must be at least 2.", file=sys.stderr)
        return 1
    if args.subsample < 1:
        print("ERROR: --subsample must be >= 1.", file=sys.stderr)
        return 1

    images = list_images(image_dir)
    if not images:
        print(f"ERROR: no jpg/png images in {image_dir}", file=sys.stderr)
        return 1

    pattern = (args.corners_x, args.corners_y)
    n_corners = args.corners_x * args.corners_y
    objp = np.zeros((1, n_corners, 3), np.float32)
    objp[0, :, :2] = np.mgrid[0:args.corners_x, 0:args.corners_y].T.reshape(-1, 2)

    criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    flags = (
        cv.CALIB_CB_ADAPTIVE_THRESH
        + cv.CALIB_CB_FILTER_QUADS
        + cv.CALIB_CB_NORMALIZE_IMAGE
        + cv.CALIB_CB_FAST_CHECK
    )

    debug_dir = output_dir / "calib_debug"
    debug_dir.mkdir(parents=True, exist_ok=True)

    objpoints = []
    imgpoints = []
    image_size = None
    found = 0
    selected = images[::args.subsample]
    print(f"Searching {len(selected)} of {len(images)} images for a {pattern[0]}x{pattern[1]} board...")

    for path in selected:
        img = cv.imread(str(path))
        if img is None:
            print(f"  unreadable: {path.name}")
            continue
        gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
        image_size = gray.shape[::-1]
        ok, corners = cv.findChessboardCorners(gray, pattern, None, flags=flags)
        preview = img.copy()
        if not ok:
            cv.imwrite(str(debug_dir / f"failed_{path.name}"), preview)
            continue

        corners2 = cv.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        if corners2 is None or len(corners2) != n_corners:
            print(f"  skipping {path.name}: expected {n_corners} corners")
            cv.imwrite(str(debug_dir / f"failed_{path.name}"), preview)
            continue

        objpoints.append(objp)
        imgpoints.append(corners2.astype(np.float32))
        found += 1
        cv.drawChessboardCorners(preview, pattern, corners2, True)
        cv.imwrite(str(debug_dir / f"detected_{path.name}"), preview)

    print(f"Checkerboard found in {found} / {len(selected)} images.")
    print(f"Previews: {debug_dir}")
    if found < 3:
        print("ERROR: need at least 3 successful views to calibrate.", file=sys.stderr)
        return 1

    objpoints, imgpoints = filter_diverse_images(objpoints, imgpoints, args.max_images)
    print(f"Using {len(objpoints)} views for fisheye.calibrate.")

    n = len(objpoints)
    K = np.zeros((3, 3))
    D = np.zeros((4, 1))
    rvecs = [np.zeros((1, 1, 3), dtype=np.float64) for _ in range(n)]
    tvecs = [np.zeros((1, 1, 3), dtype=np.float64) for _ in range(n)]
    calib_flags = cv.fisheye.CALIB_RECOMPUTE_EXTRINSIC + cv.fisheye.CALIB_FIX_SKEW

    _rms, K, D, _rvecs, _tvecs = cv.fisheye.calibrate(
        objpoints,
        imgpoints,
        image_size,
        K,
        D,
        rvecs,
        tvecs,
        calib_flags,
        (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 1e-6),
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    intr_path = output_dir / "intrinsics.txt"
    dist_path = output_dir / "distortion.txt"
    np.savetxt(intr_path, K)
    np.savetxt(dist_path, D.reshape(-1))

    print("K:")
    print(K)
    print("D:")
    print(D.reshape(-1))
    print(f"Wrote {intr_path}")
    print(f"Wrote {dist_path}")
    print(f"Calibrated at image size {image_size[0]}x{image_size[1]} (width x height).")
    print("These files are valid only for frames at that resolution.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
