"""Consistent image discovery and ordering across COLMAP, CoTracker, and reconstruction."""

from __future__ import annotations

import re
from pathlib import Path

from src.utils.pipeline_config import IMAGE_EXTS

# Frame files are ``00000.jpg`` (digits-only stem). Skip previews, overlays,
# and COLMAP keep-masks named ``00000.jpg.png`` (stem ``00000.jpg``).
_FRAME_STEM = re.compile(r"^\d+$")


def is_frame_image(p: Path) -> bool:
    return p.is_file() and p.suffix.lower() in IMAGE_EXTS and _FRAME_STEM.fullmatch(p.stem) is not None


def numeric_sort_key(p: Path):
    m = re.search(r"(\d+)", p.stem)
    return (int(m.group(1)), p.stem) if m else (10**18, p.stem)


def list_images_in_dir(img_root: Path) -> list[Path]:
    """Return image paths under *img_root* sorted by embedded frame number."""
    img_root = Path(img_root)
    if not img_root.is_dir():
        return []
    paths = [p for p in img_root.iterdir() if is_frame_image(p)]
    return sorted(paths, key=numeric_sort_key)


def load_sequence_images(img_dir: Path) -> tuple[list[Path], list[str]]:
    """Return (sorted paths, basenames) for a sequence image directory."""
    paths = list_images_in_dir(img_dir)
    names = [p.name for p in paths]
    return paths, names
