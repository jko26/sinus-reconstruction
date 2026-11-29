"""Shared constants for CoTracker + COLMAP reconstruction pipeline."""

import math
from pathlib import Path

WINDOW = 13
OVERLAP = 5
SUBSAMPLE = 5
PIXEL_THRESHOLD = 5
COVERAGE_THRESHOLD = 0.25
VISIBILITY_FRAC = 0.75  # min fraction of window frames a track must be visible in

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

# Default CoTracker checkpoint (override with COTRACKER_CHECKPOINT env var).
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_COTRACKER_CHECKPOINT = PROJECT_ROOT / "trained_models" / "scaled_offline.pth"


def window_step(window: int = WINDOW, overlap: int = OVERLAP) -> int:
    return window - overlap


def num_cotracker_windows(n_imgs: int, window: int = WINDOW, overlap: int = OVERLAP) -> int:
    step = window_step(window, overlap)
    if n_imgs < 2 or step <= 0:
        return 0
    return max(0, int(math.ceil((n_imgs - overlap) / step)))
