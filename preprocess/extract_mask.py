#!/usr/bin/env python3
"""
Make ONE global undistorted_mask.bmp per case_root, analytically from K, D.

Why this is robust:
  - The mask is a *geometric* property of (K, D, output_size, fisheye_vignette).
    It does not depend on which frame you look at, on lighting, on tissue,
    on instruments, or on thresholds.
  - We detect the fisheye vignette ONCE per case from the raw distorted
    frames (where Hough actually works well), agree on (cx, cy, r), then
    push that valid region through the inverse-undistortion map to get
    the undistorted mask analytically.

Outputs:
  case_root/undistorted_mask.bmp           (binary mask)
  case_root/fisheye_vignette.txt           (cx cy r in original fisheye coords)
  ./debug/<case_root_name>/...             (optional)

Usage:
  python preprocess/extract_mask.py \
    --case_root /path/to/data/case \
    --target_image /path/to/data/case/clip_a/00000.jpg

Optional:
  --num_probe_frames 25      How many raw frames to use when detecting the vignette
  --vignette_cx 320 --vignette_cy 240 --vignette_r 350
                             Skip Hough; use these vignette params directly
  --erode 4                  Safety erosion in undistorted-image pixels
  --image_size WxH           Output mask size (default: same as input frame)
"""

import argparse
from pathlib import Path
import re

import cv2 as cv
import numpy as np


IMG_EXTS = {".jpg", ".jpeg", ".png"}
_num_re = re.compile(r"(.*?)(\d+)(\.[^.]+)$")


# -------------------------
# Path helpers
# -------------------------
def load_KD(case_root: Path):
    K = np.loadtxt(case_root / "intrinsics.txt").astype(np.float64)
    D = np.loadtxt(case_root / "distortion.txt").astype(np.float64).reshape(4, 1)
    return K, D


# -------------------------
# Frame sampling
# -------------------------
def parse_numbered_filename(p: Path):
    m = _num_re.match(p.name)
    if not m:
        return None
    return m.group(1), int(m.group(2)), len(m.group(2)), m.group(3)


def sample_probe_frames(target: Path, n: int) -> list[Path]:
    """Return up to n image paths spread across the same folder as target."""
    d = target.parent
    all_imgs = sorted([p for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS])
    if not all_imgs:
        return []
    if len(all_imgs) <= n:
        return all_imgs
    # evenly-spaced indices including the target if findable
    idxs = np.linspace(0, len(all_imgs) - 1, n).astype(int).tolist()
    sampled = [all_imgs[i] for i in idxs]
    # also push target to the front if it's a real file in this folder
    if target in all_imgs and target not in sampled:
        sampled.insert(0, target)
    return sampled


# -------------------------
# Vignette detection on raw fisheye frames
# -------------------------
def detect_vignette_on_frame(img_bgr: np.ndarray, min_r: int, max_r: int):
    """Try Hough on one raw fisheye frame. Returns (cx, cy, r) or None."""
    gray = cv.cvtColor(img_bgr, cv.COLOR_BGR2GRAY)
    gray = cv.GaussianBlur(gray, (5, 5), 0)

    h, w = gray.shape
    minDist = max(20, min(w, h) // 4)

    circles = cv.HoughCircles(
        gray,
        cv.HOUGH_GRADIENT,
        dp=1,
        minDist=minDist,
        param1=80,
        param2=40,
        minRadius=min_r,
        maxRadius=max_r,
    )
    if circles is None:
        return None

    circles = circles[0]  # (N, 3) of (cx, cy, r)
    # Prefer larger circles whose center is near the image center.
    img_cx, img_cy = w / 2.0, h / 2.0

    def score(c):
        cx, cy, r = c
        center_dist = np.hypot(cx - img_cx, cy - img_cy)
        # Bigger radius good, center-far bad. Normalize roughly.
        return r - 0.5 * center_dist

    best = max(circles, key=score)
    return float(best[0]), float(best[1]), float(best[2])


def detect_vignette_robust(frame_paths: list[Path]) -> tuple[float, float, float]:
    """Run Hough on many frames, median the results."""
    if not frame_paths:
        raise RuntimeError("No probe frames available.")

    first = cv.imread(str(frame_paths[0]))
    if first is None:
        raise RuntimeError(f"Could not read {frame_paths[0]}")
    h, w = first.shape[:2]
    min_r = int(0.30 * min(w, h))
    max_r = int(0.60 * min(w, h))

    cxs, cys, rs = [], [], []
    for p in frame_paths:
        img = cv.imread(str(p))
        if img is None:
            continue
        if img.shape[:2] != (h, w):
            continue
        result = detect_vignette_on_frame(img, min_r=min_r, max_r=max_r)
        if result is None:
            continue
        cxs.append(result[0])
        cys.append(result[1])
        rs.append(result[2])

    if len(cxs) < 3:
        raise RuntimeError(
            f"Vignette detection succeeded on only {len(cxs)} frames. "
            "Try increasing --num_probe_frames or specify --vignette_cx/cy/r manually."
        )

    cx = float(np.median(cxs))
    cy = float(np.median(cys))
    r = float(np.median(rs))

    # Report stability
    print(f"Vignette detection: {len(cxs)}/{len(frame_paths)} frames succeeded")
    print(f"  cx: median={cx:.1f} std={np.std(cxs):.2f}")
    print(f"  cy: median={cy:.1f} std={np.std(cys):.2f}")
    print(f"  r : median={r:.1f}  std={np.std(rs):.2f}")
    return cx, cy, r


def build_undistorted_mask(
    K: np.ndarray,
    D: np.ndarray,
    fisheye_size: tuple[int, int],
    undist_size: tuple[int, int],
    vignette: tuple[float, float, float],
    *,
    erode_px: int,
    K_out: np.ndarray | None = None,
) -> np.ndarray:
    """
    For each destination pixel of the undistorted image, find the source pixel
    in the original fisheye image (via initUndistortRectifyMap) and check
    whether it lies inside the fisheye sensor rectangle AND inside the
    circular vignette. The mask is the destination pixels that pass.
    """
    fw, fh = fisheye_size
    uw, uh = undist_size
    if K_out is None:
        K_out = K

    # fisheye.initUndistortRectifyMap only accepts CV_16SC2 or CV_32FC1.
    # Use CV_32FC1 so we get fractional x in map1 and fractional y in map2.
    map_x, map_y = cv.fisheye.initUndistortRectifyMap(
        K, D, np.eye(3), K_out, (uw, uh), cv.CV_32FC1
    )

    in_rect = (map_x >= 0) & (map_x < fw) & (map_y >= 0) & (map_y < fh)

    vcx, vcy, vr = vignette
    in_circle = (map_x - vcx) ** 2 + (map_y - vcy) ** 2 <= vr ** 2

    valid = (in_rect & in_circle).astype(np.uint8) * 255

    if erode_px > 0:
        k = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
        valid = cv.erode(valid, k)

    return valid

# -------------------------
# Driver
# -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case_root", required=True, type=Path,
                    help="Folder that contains intrinsics.txt and distortion.txt. The mask is written here.")
    ap.add_argument("--target_image", required=True,
                    help="One raw fisheye frame from this case. Used for image size and vignette detection.")
    ap.add_argument("--num_probe_frames", type=int, default=25,
                    help="How many raw frames to probe for vignette detection (default: 25)")
    ap.add_argument("--vignette_cx", type=float, default=None,
                    help="Override: vignette center x in fisheye coordinates")
    ap.add_argument("--vignette_cy", type=float, default=None,
                    help="Override: vignette center y in fisheye coordinates")
    ap.add_argument("--vignette_r", type=float, default=None,
                    help="Override: vignette radius in fisheye coordinates")
    ap.add_argument("--erode", type=int, default=4,
                    help="Erode pixels in undistorted output (default: 4)")
    ap.add_argument("--image_size", type=str, default=None,
                    help="Undistorted output size as WxH. Defaults to target frame size.")
    ap.add_argument("--no_debug", action="store_true")
    args = ap.parse_args()

    target = Path(args.target_image).resolve()
    if not target.exists():
        raise FileNotFoundError(target)

    case_root = Path(args.case_root).resolve()
    if not case_root.is_dir():
        raise NotADirectoryError(case_root)
    K, D = load_KD(case_root)

    # Determine fisheye source size from target
    sample = cv.imread(str(target))
    if sample is None:
        raise RuntimeError(f"Could not read target image: {target}")
    fh, fw = sample.shape[:2]

    # Output undistorted size
    if args.image_size is None:
        uw, uh = fw, fh
    else:
        m = re.match(r"(\d+)x(\d+)$", args.image_size)
        if not m:
            raise ValueError(f"--image_size must be WxH, got: {args.image_size}")
        uw, uh = int(m.group(1)), int(m.group(2))

    # Vignette: explicit or detected
    if (args.vignette_cx is not None and args.vignette_cy is not None
            and args.vignette_r is not None):
        vignette = (args.vignette_cx, args.vignette_cy, args.vignette_r)
        print(f"Using user-specified vignette: cx={vignette[0]:.1f} "
              f"cy={vignette[1]:.1f} r={vignette[2]:.1f}")
    else:
        probe = sample_probe_frames(target, args.num_probe_frames)
        if not probe:
            raise RuntimeError("No probe frames found for vignette detection.")
        vignette = detect_vignette_robust(probe)

    print(f"Case root      : {case_root}")
    print(f"Fisheye size   : {fw}x{fh}")
    print(f"Undistort size : {uw}x{uh}")
    print(f"Vignette       : cx={vignette[0]:.1f} cy={vignette[1]:.1f} r={vignette[2]:.1f}")

    mask = build_undistorted_mask(
        K, D,
        fisheye_size=(fw, fh),
        undist_size=(uw, uh),
        vignette=vignette,
        erode_px=args.erode,
    )

    mask_path = case_root / "undistorted_mask.bmp"
    cv.imwrite(str(mask_path), mask)

    vig_path = case_root / "fisheye_vignette.txt"
    np.savetxt(str(vig_path), np.array(vignette).reshape(1, 3),
               header="cx cy r (in original fisheye image coordinates)")

    print(f"Saved mask     : {mask_path}")
    print(f"Saved vignette : {vig_path}")
    print(f"Mask coverage  : {(mask > 0).mean() * 100:.1f}% of {uw*uh} pixels")

    if not args.no_debug:
        debug_dir = Path.cwd() / "debug" / case_root.name
        debug_dir.mkdir(parents=True, exist_ok=True)

        # Show what the mask looks like on top of an actual undistorted frame
        und = cv.remap(
            sample,
            *cv.fisheye.initUndistortRectifyMap(
                K, D, np.eye(3), K, (uw, uh), cv.CV_16SC2
            ),
            interpolation=cv.INTER_LINEAR,
            borderMode=cv.BORDER_CONSTANT,
        )
        overlay = und.copy()
        overlay[mask == 0] = (0, 0, 255)

        cv.imwrite(str(debug_dir / "undistorted_sample.png"), und)
        cv.imwrite(str(debug_dir / "undistorted_mask.png"), mask)
        cv.imwrite(str(debug_dir / "undistorted_overlay.png"), overlay)
        print(f"Debug          : {debug_dir}")


if __name__ == "__main__":
    main()