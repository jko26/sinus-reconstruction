#!/usr/bin/env python3
"""
Undistort all images under a "day" folder using intrinsics.txt and distortion.txt
stored at that day root.

- DOES NOT overwrite originals.
- Creates ONE sibling output directory next to day_root:
      <day_root>_undistorted/
  and mirrors the entire subdirectory structure beneath it.
- File names are preserved exactly.
- Skips the output tree itself on subsequent runs (no recursive undistortion).

Example:
  python preprocess/undistort_all.py \
    --day_root /path/to/data/case \
    --workers 8

  Input  : /path/to/data/case/clip_a/00000.jpg
  Output : /path/to/data/case_undistorted/clip_a/00000.jpg

Notes:
- Assumes OpenCV fisheye model (cv.fisheye.*) and that K, D were calibrated
  for the image resolution you are undistorting.
- Output images keep the same resolution as input.
- intrinsics.txt and distortion.txt at the day root are also copied into the
  undistorted tree root so downstream tools (mask generation, COLMAP) can find
  them in either location.
"""

import argparse
import shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2 as cv
import numpy as np


IMG_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
OUTPUT_SUFFIX = "_undistorted"


def load_KD(day_root: Path) -> tuple[np.ndarray, np.ndarray]:
    intrinsics_path = day_root / "intrinsics.txt"
    distortion_path = day_root / "distortion.txt"
    if not intrinsics_path.exists():
        raise FileNotFoundError(f"Missing intrinsics.txt at {intrinsics_path}")
    if not distortion_path.exists():
        raise FileNotFoundError(f"Missing distortion.txt at {distortion_path}")

    K = np.loadtxt(intrinsics_path).astype(np.float64)
    D = np.loadtxt(distortion_path).astype(np.float64).reshape(4, 1)
    return K, D


def is_image(p: Path) -> bool:
    return p.is_file() and p.suffix.lower() in IMG_EXTS


def find_image_dirs(day_root: Path, out_root: Path) -> list[Path]:
    """
    Return directories under day_root that contain at least one image file.
    Excludes anything under the output tree so reruns don't recurse.
    """
    out_root_resolved = out_root.resolve()
    dirs = set()
    for p in day_root.rglob("*"):
        if not is_image(p):
            continue
        # Skip any image that lives inside the output tree (in case the user
        # placed it under day_root somehow).
        try:
            p_resolved = p.resolve()
            p_resolved.relative_to(out_root_resolved)
            continue  # inside output tree -> skip
        except ValueError:
            pass  # not under output tree -> keep
        dirs.add(p.parent)
    return sorted(dirs)


def build_maps_for_size(K: np.ndarray, D: np.ndarray, w: int, h: int, use_new_K: bool, balance: float):
    R = np.eye(3)
    if use_new_K:
        Kout = cv.fisheye.estimateNewCameraMatrixForUndistortRectify(K, D, (w, h), R, balance=balance)
    else:
        Kout = K
    map1, map2 = cv.fisheye.initUndistortRectifyMap(K, D, R, Kout, (w, h), cv.CV_16SC2)
    return map1, map2, Kout


def undistort_one_image(in_path: Path, out_path: Path, map1, map2) -> bool:
    img = cv.imread(str(in_path))
    if img is None:
        return False
    und = cv.remap(
        img, map1, map2,
        interpolation=cv.INTER_LINEAR,
        borderMode=cv.BORDER_CONSTANT,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv.imwrite(str(out_path), und)
    return bool(ok)


def undistort_dir(
    img_dir: Path,
    day_root: Path,
    out_root: Path,
    K: np.ndarray,
    D: np.ndarray,
    *,
    use_new_K: bool,
    balance: float,
    overwrite: bool,
) -> tuple[Path, int, int, int]:
    """
    Undistort all images in img_dir into the mirrored location under out_root.

    Returns:
      (output_dir, num_ok, num_skipped, num_total)
    """
    rel = img_dir.resolve().relative_to(day_root.resolve())
    out_dir = out_root / rel

    imgs = sorted(p for p in img_dir.iterdir() if is_image(p))
    if not imgs:
        return out_dir, 0, 0, 0

    first = cv.imread(str(imgs[0]))
    if first is None:
        return out_dir, 0, 0, len(imgs)
    h, w = first.shape[:2]
    map1, map2, _Kout = build_maps_for_size(K, D, w, h, use_new_K, balance)

    num_ok = 0
    num_skip = 0
    for p in imgs:
        out_path = out_dir / p.name
        if out_path.exists() and not overwrite:
            num_skip += 1
            continue
        if undistort_one_image(p, out_path, map1, map2):
            num_ok += 1

    return out_dir, num_ok, num_skip, len(imgs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--day_root", required=True,
                    help="Case folder containing intrinsics.txt, distortion.txt, and raw frames.")
    ap.add_argument("--out_root", default=None,
                    help="Optional explicit output root. Default: <day_root>_undistorted next to day_root.")
    ap.add_argument("--workers", type=int, default=4,
                    help="Parallel workers over directories (default: 4)")
    ap.add_argument("--overwrite", action="store_true",
                    help="Overwrite existing files in the output tree (default: skip them)")
    ap.add_argument("--use-new-K", action="store_true",
                    help="Use estimateNewCameraMatrixForUndistortRectify (can reduce black border / control crop)")
    ap.add_argument("--balance", type=float, default=0.0,
                    help="Only if --use-new-K. 0=crop more, 1=keep more FOV. (default: 0.0)")
    args = ap.parse_args()

    day_root = Path(args.day_root).resolve()
    if not day_root.exists():
        raise FileNotFoundError(day_root)
    if not day_root.is_dir():
        raise NotADirectoryError(day_root)

    if args.out_root is None:
        out_root = day_root.parent / f"{day_root.name}{OUTPUT_SUFFIX}"
    else:
        out_root = Path(args.out_root).resolve()

    if out_root == day_root:
        raise ValueError("Output root must differ from day_root.")

    K, D = load_KD(day_root)
    out_root.mkdir(parents=True, exist_ok=True)

    # Copy intrinsics + distortion into the mirrored root for downstream tools.
    # With Kout=K (default), the same K is valid as the PINHOLE K for the undistorted images.
    # When --use-new-K is set, we save the new Kout instead so downstream tools that look
    # for intrinsics.txt at the undistorted root pick up the correct one.
    if args.use_new_K:
        # We need a representative image size to compute Kout. Pick the first found image.
        first_imgs = sorted(p for p in day_root.rglob("*") if is_image(p))
        if first_imgs:
            sample = cv.imread(str(first_imgs[0]))
            if sample is not None:
                h, w = sample.shape[:2]
                _, _, Kout = build_maps_for_size(K, D, w, h, True, args.balance)
                np.savetxt(out_root / "intrinsics.txt", Kout)
            else:
                shutil.copy2(day_root / "intrinsics.txt", out_root / "intrinsics.txt")
        else:
            shutil.copy2(day_root / "intrinsics.txt", out_root / "intrinsics.txt")
    else:
        shutil.copy2(day_root / "intrinsics.txt", out_root / "intrinsics.txt")

    shutil.copy2(day_root / "distortion.txt", out_root / "distortion.txt")

    img_dirs = find_image_dirs(day_root, out_root)
    if not img_dirs:
        raise RuntimeError(f"No image directories found under {day_root}")

    print("Day root   :", day_root)
    print("Output root:", out_root)
    print("Image dirs :", len(img_dirs))
    print("Workers    :", args.workers)
    print("use_new_K  :", args.use_new_K, "balance:", args.balance)
    print("overwrite  :", args.overwrite)
    print()

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(
                undistort_dir, d, day_root, out_root, K, D,
                use_new_K=args.use_new_K, balance=args.balance, overwrite=args.overwrite,
            ): d
            for d in img_dirs
        }
        for fut in as_completed(futs):
            d = futs[fut]
            try:
                out_dir, ok, skipped, total = fut.result()
                results.append((d, out_dir, ok, skipped, total))
                rel = d.relative_to(day_root)
                print(f"[ok {ok:4d} | skip {skipped:4d} | total {total:4d}]  {rel}")
            except Exception as e:
                print(f"[FAIL] {d}: {e}")

    total_ok = sum(r[2] for r in results)
    total_skip = sum(r[3] for r in results)
    total_imgs = sum(r[4] for r in results)
    print()
    print(f"Done. Undistorted {total_ok}/{total_imgs} images. Skipped {total_skip} existing files.")

    if total_imgs > 0 and total_ok == 0 and total_skip == 0:
        print("WARNING: 0 images written. Check that cv.imread can read your image formats and paths.")


if __name__ == "__main__":
    main()