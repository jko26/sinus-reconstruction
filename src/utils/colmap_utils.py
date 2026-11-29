"""Helpers for COLMAP sparse-model discovery and SQLite DB inspection."""

from __future__ import annotations

import sqlite3
from pathlib import Path


def db_num_images(db_path: Path) -> int:
    if not db_path.exists():
        return 0
    con = sqlite3.connect(str(db_path))
    cur = con.cursor()
    n = cur.execute("select count(*) from images;").fetchone()[0]
    con.close()
    return int(n)


def db_has_features(db_path: Path) -> bool:
    if not db_path.exists():
        return False
    try:
        con = sqlite3.connect(str(db_path))
        cur = con.cursor()
        n_images = cur.execute("select count(*) from images;").fetchone()[0]
        n_kp = cur.execute("select count(*) from keypoints;").fetchone()[0]
        con.close()
        return (n_images > 0) and (n_kp > 0)
    except Exception:
        return False


def db_has_matches(db_path: Path) -> bool:
    if not db_path.exists():
        return False
    try:
        con = sqlite3.connect(str(db_path))
        cur = con.cursor()
        n = cur.execute("select count(*) from matches;").fetchone()[0]
        con.close()
        return int(n) > 0
    except Exception:
        return False


def count_largest_reconstruction(out_path: Path) -> tuple[int, Path | None, int, int]:
    """
    Walk every colmap reconstruction under out_path/<N>/ and return:
      (largest_localized, best_dir, num_reconstructions, total_localized)
    """
    from src.utils.clinical_dataset import COLMAPData

    if not out_path.exists():
        return 0, None, 0, 0

    recon_dirs = sorted(
        [d for d in out_path.iterdir() if d.is_dir() and d.name.isdigit()],
        key=lambda d: int(d.name),
    )

    largest = 0
    best_dir: Path | None = None
    total = 0

    for d in recon_dirs:
        req = [d / "cameras.bin", d / "images.bin", d / "points3D.bin"]
        if not all(f.exists() for f in req):
            continue
        try:
            colmap_data = COLMAPData(d, seq_dir=d.parent.parent)
            n = len(colmap_data.cam_extrinsics)
        except Exception as e:
            print(f"[WARN] Could not load COLMAPData from {d}: {e}")
            continue
        total += n
        if n > largest:
            largest = n
            best_dir = d

    return largest, best_dir, len(recon_dirs), total


def get_best_colmap_dir(seq_processed_dir: Path) -> Path | None:
    """Return the sparse model directory with the most registered images."""
    colmap_root = Path(seq_processed_dir) / "colmap"
    _, best_dir, _, _ = count_largest_reconstruction(colmap_root)
    return best_dir
