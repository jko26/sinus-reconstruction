"""Per-frame endoscope keep-masks: FOV AND NOT tool.

COLMAP ImageReader.mask_path expects files named ``{image.jpg}.png`` (e.g.
``00050.jpg.png``). White = extract / track; black = ignore.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2 as cv
import numpy as np

COLMAP_MASK_SUFFIX = ".png"


def colmap_mask_name(image_name: str) -> str:
    return f"{image_name}{COLMAP_MASK_SUFFIX}"


def find_tool_masks_dir(*roots: Path | None) -> Path | None:
    for root in roots:
        if root is None:
            continue
        root = Path(root)
        for cand in (root / "tool_masks", root):
            if cand.is_dir() and any(cand.glob("*.png")):
                # A folder of images that happens to contain pngs is only a
                # mask dir if at least one file looks like image.jpg.png
                if any(p.name.endswith(".jpg.png") or p.name.endswith(".jpeg.png") for p in cand.glob("*.png")):
                    return cand
                if cand.name == "tool_masks":
                    return cand
    return None


def load_keep_mask(mask_dir: Path | None, image_name: str) -> np.ndarray | None:
    if mask_dir is None:
        return None
    path = Path(mask_dir) / colmap_mask_name(image_name)
    if not path.exists():
        # also accept stem.png
        alt = Path(mask_dir) / f"{Path(image_name).stem}.png"
        path = alt if alt.exists() else path
    if not path.exists():
        return None
    im = cv.imread(str(path), cv.IMREAD_GRAYSCALE)
    return im


def load_fov_mask(path: Path | None) -> np.ndarray | None:
    if path is None or not Path(path).exists():
        return None
    im = cv.imread(str(path), cv.IMREAD_GRAYSCALE)
    return im


def combine_keep(fov: np.ndarray | None, tool_bin: np.ndarray | None) -> np.ndarray:
    """Return uint8 keep mask (255 = use). tool_bin True = instrument."""
    if fov is None and tool_bin is None:
        raise ValueError("Need FOV and/or tool mask")
    if fov is None:
        keep = np.ones_like(tool_bin, dtype=np.uint8) * 255
        keep[tool_bin.astype(bool)] = 0
        return keep
    keep = (fov > 0).astype(np.uint8) * 255
    if tool_bin is None:
        return keep
    if tool_bin.shape != keep.shape:
        tool_bin = cv.resize(
            tool_bin.astype(np.uint8),
            (keep.shape[1], keep.shape[0]),
            interpolation=cv.INTER_NEAREST,
        )
    keep[(tool_bin > 0)] = 0
    return keep


def crop_keep_like_fov(full_keep: np.ndarray, mask_params: dict) -> np.ndarray:
    """Apply the same downsample/crop as SinusImageData.downsample_and_crop_mask."""
    ds = float(mask_params["downsampling"])
    down = cv.resize(
        full_keep,
        (0, 0),
        fx=1.0 / ds,
        fy=1.0 / ds,
        interpolation=cv.INTER_NEAREST,
    )
    kernel = np.ones((5, 5), np.uint8)
    down = cv.erode(down, kernel, iterations=1)
    return down[
        int(mask_params["start_h"]) : int(mask_params["end_h"]),
        int(mask_params["start_w"]) : int(mask_params["end_w"]),
    ]


def write_keep_png(out_dir: Path, image_name: str, keep: np.ndarray) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / colmap_mask_name(image_name)
    cv.imwrite(str(dest), keep)
    return dest


def load_clicks(path: Path) -> dict:
    with open(path) as f:
        data = json.load(f)
    if "frames" not in data:
        raise ValueError(f"{path} has no 'frames' map")
    return data


def save_clicks(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Wrote clicks: {path}")


def overlay_tool_debug(
    bgr: np.ndarray,
    tool_bin: np.ndarray | None,
    *,
    caption: str = "",
    seeded: bool = False,
) -> np.ndarray:
    """RGB with red tool fill + yellow contour. Used for debug video / viewer."""
    out = bgr.copy()
    if tool_bin is not None:
        if tool_bin.shape[:2] != out.shape[:2]:
            tool_bin = cv.resize(
                tool_bin.astype(np.uint8),
                (out.shape[1], out.shape[0]),
                interpolation=cv.INTER_NEAREST,
            )
        hit = tool_bin > 0
        if hit.any():
            tint = out.copy()
            tint[hit] = (0, 0, 220)
            out = cv.addWeighted(tint, 0.4, out, 0.6, 0)
            cnts, _ = cv.findContours(
                hit.astype(np.uint8), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
            )
            cv.drawContours(out, cnts, -1, (0, 255, 255), 2, cv.LINE_AA)
            frac = float(hit.mean())
            cv.putText(
                out,
                f"tool {frac:.1%} px",
                (16, 64),
                cv.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
                cv.LINE_AA,
            )
        else:
            cv.putText(
                out,
                "no tool",
                (16, 64),
                cv.FONT_HERSHEY_SIMPLEX,
                0.7,
                (180, 180, 180),
                2,
                cv.LINE_AA,
            )
    if caption:
        cv.putText(
            out,
            caption,
            (16, 32),
            cv.FONT_HERSHEY_SIMPLEX,
            0.8,
            (230, 230, 230),
            2,
            cv.LINE_AA,
        )
    if seeded:
        cv.putText(
            out,
            "SEED",
            (out.shape[1] - 140, 32),
            cv.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 220, 0),
            2,
            cv.LINE_AA,
        )
    return out


def clicks_seed_count(data: dict) -> tuple[int, int]:
    n_frames = 0
    n_pos = 0
    for rec in data.get("frames", {}).values():
        pos = rec.get("positive") or []
        if pos:
            n_frames += 1
            n_pos += len(pos)
    return n_frames, n_pos
