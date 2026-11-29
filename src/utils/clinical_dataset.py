"""
Clinical OR dataset loaders and COLMAP pose access.

Canonical module for the sinus COLMAP reconstruction pipeline.  Import from here
rather than duplicating logic in sinus_reconstruction/src/utils/dataset.py.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from src.utils import colmap_loader
from src.utils.sequence_images import load_sequence_images
from src.utils.tool_masks import crop_keep_like_fov, find_tool_masks_dir, load_keep_mask


def make_sequence_data(seq_dir: Path, date_dir: Path, colmap_data):
    intrinsics_file = date_dir / "intrinsics.txt"
    mask_file = date_dir / "undistorted_mask.bmp"

    if intrinsics_file.exists() and mask_file.exists():
        print(f"[info] Using SinusImageData for {seq_dir.name}")
        return SinusImageData(seq_dir, date_dir)
    print(f"[info] Using COLMAP fallback data for {seq_dir.name}")
    return SinusCOLMAPFallbackData(seq_dir, colmap_data, auto_mask=True)


def load_intrinsics_from_list(intr_list):
    intrinsics = np.eye(3)
    intrinsics[0, 0] = intr_list[0]
    intrinsics[1, 1] = intr_list[1]
    intrinsics[0, 2] = intr_list[2]
    intrinsics[1, 2] = intr_list[3]
    return intrinsics


def invert_pose(pose):
    inverted = copy.deepcopy(pose)
    inverted[:3, :3] = np.transpose(pose[:3, :3])
    inverted[:3, 3] = np.matmul(-np.transpose(pose[:3, :3]), pose[:3, 3])
    return inverted


def _adjust_camera_intrinsic_matrix(
    intrinsic_matrix: np.ndarray,
    start_h: int = 0,
    start_w: int = 0,
    downsampling_factor: float = 1,
) -> np.ndarray:
    intrinsic_matrix_modified = np.copy(intrinsic_matrix)
    intrinsic_matrix_modified[0, 0] = intrinsic_matrix[0, 0] / downsampling_factor
    intrinsic_matrix_modified[1, 1] = intrinsic_matrix[1, 1] / downsampling_factor
    intrinsic_matrix_modified[0, 2] = (
        intrinsic_matrix[0, 2] / downsampling_factor - start_w
    )
    intrinsic_matrix_modified[1, 2] = (
        intrinsic_matrix[1, 2] / downsampling_factor - start_h
    )
    return intrinsic_matrix_modified


def _downsample_and_crop_mask_from_array(
    mask: np.ndarray,
    intrinsics: np.ndarray,
    *,
    downsampling_factor: float = 4.0,
    divide: int = 1,
) -> tuple:
    downsampled_mask = cv.resize(
        mask,
        (0, 0),
        fx=1.0 / downsampling_factor,
        fy=1.0 / downsampling_factor,
        interpolation=cv.INTER_NEAREST,
    )

    indexes = np.where(downsampled_mask >= 1)
    if len(indexes[0]) == 0 or len(indexes[1]) == 0:
        h, w = downsampled_mask.shape
        start_h, end_h, start_w, end_w = 0, h, 0, w
    else:
        h = indexes[0].max() - indexes[0].min()
        w = indexes[1].max() - indexes[1].min()

        remainder_h = h % divide
        remainder_w = w % divide
        increment_h = 0 if remainder_h == 0 else divide - remainder_h
        increment_w = 0 if remainder_w == 0 else divide - remainder_w

        target_h = h + increment_h
        target_w = w + increment_w

        start_h = max(indexes[0].min() - increment_h // 2, 0)
        end_h = min(start_h + target_h, downsampled_mask.shape[0])
        start_w = max(indexes[1].min() - increment_w // 2, 0)
        end_w = min(start_w + target_w, downsampled_mask.shape[1])

    new_intrinsics = _adjust_camera_intrinsic_matrix(
        intrinsics, start_h, start_w, downsampling_factor
    )

    kernel = np.ones((5, 5), np.uint8)
    downsampled_mask_erode = cv.erode(downsampled_mask, kernel, iterations=1)
    cropped_mask = downsampled_mask_erode[start_h:end_h, start_w:end_w]

    return cropped_mask, {
        "start_h": int(start_h),
        "end_h": int(end_h),
        "start_w": int(start_w),
        "end_w": int(end_w),
        "downsampling": downsampling_factor,
        "intrinsics": new_intrinsics,
    }


class SinusCOLMAPFallbackData:
    def __init__(self, dataset_path: Path, colmap_data, auto_mask: bool = True):
        self.dataset_path = Path(dataset_path)
        self.seq = self.dataset_path.name
        self.img_dir = self.dataset_path

        self.intrinsics = np.array(colmap_data.intrinsics, dtype=float)
        self.mask = None
        self.orig_h = int(colmap_data.orig_h)
        self.orig_w = int(colmap_data.orig_w)

        self.image_paths, self.image_names = load_sequence_images(self.img_dir)
        if not self.image_paths:
            raise FileNotFoundError(f"No images found in: {self.img_dir}")
        self.load_mask(auto_mask=auto_mask)

    def load_mask(self, auto_mask: bool = True):
        if auto_mask:
            img = cv.imread(str(self.image_paths[0]), cv.IMREAD_GRAYSCALE)
            if img is None:
                raise ValueError(
                    f"Failed to read image for auto-mask: {self.image_paths[0]}"
                )
            mask = (img > 5).astype(np.uint8) * 255
            kernel = np.ones((7, 7), np.uint8)
            mask = cv.morphologyEx(mask, cv.MORPH_OPEN, kernel)
            mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel)
            if np.count_nonzero(mask) < 0.05 * mask.size:
                mask = np.ones((self.orig_h, self.orig_w), dtype=np.uint8) * 255
        else:
            mask = np.ones((self.orig_h, self.orig_w), dtype=np.uint8) * 255
        self.mask = mask

    def downsample_and_crop_mask(self, downsampling_factor: float = 4.0, divide: int = 1):
        return _downsample_and_crop_mask_from_array(
            self.mask, self.intrinsics,
            downsampling_factor=downsampling_factor, divide=divide,
        )

    def downsample_and_crop_image(self, img, params):
        downsampled_img = cv.resize(
            img,
            (0, 0),
            fx=1.0 / params["downsampling"],
            fy=1.0 / params["downsampling"],
        )
        return downsampled_img[
            params["start_h"]:params["end_h"],
            params["start_w"]:params["end_w"],
            :,
        ]


class SinusImageData:
    def __init__(self, dataset_path: Path, date_path: Path):
        self.dataset_path = Path(dataset_path)
        self.date_path = Path(date_path)
        self.seq = self.dataset_path.name
        self.img_dir = self.dataset_path
        self.mask_path = self.date_path / "undistorted_mask.bmp"
        self.intrinsics_path = self.date_path / "intrinsics.txt"

        self.image_paths, self.image_names = load_sequence_images(self.img_dir)
        if not self.image_paths:
            raise FileNotFoundError(f"Image directory not found or empty: {self.img_dir}")

        self.intrinsics = None
        self.mask = None
        self.tool_masks_dir = find_tool_masks_dir(self.img_dir, self.dataset_path)
        self.load_intrinsics()
        self.load_mask()
        if self.tool_masks_dir is not None:
            print(f"[info] per-frame keep masks: {self.tool_masks_dir}")

    def load_intrinsics(self):
        if self.intrinsics_path.exists():
            self.intrinsics = np.loadtxt(self.intrinsics_path, dtype=float)
        else:
            raise FileNotFoundError(f"Intrinsics file not found: {self.intrinsics_path}")

    def load_mask(self):
        if self.mask_path.exists():
            self.mask = cv.imread(str(self.mask_path), cv.IMREAD_GRAYSCALE)
            if self.mask is None:
                raise ValueError(f"Failed to read mask image: {self.mask_path}")
        else:
            raise FileNotFoundError(f"Mask file not found: {self.mask_path}")

    def downsample_and_crop_mask(self, downsampling_factor: float = 4.0, divide: int = 1):
        return _downsample_and_crop_mask_from_array(
            self.mask, self.intrinsics,
            downsampling_factor=downsampling_factor, divide=divide,
        )

    def keep_mask_full(self, image_name: str) -> np.ndarray:
        """Full-res keep mask (FOV ∧ ¬tool). Falls back to FOV only."""
        per = load_keep_mask(self.tool_masks_dir, image_name)
        if per is None:
            return self.mask
        if per.shape != self.mask.shape:
            per = cv.resize(
                per,
                (self.mask.shape[1], self.mask.shape[0]),
                interpolation=cv.INTER_NEAREST,
            )
        return per

    def cropped_keep_mask(self, image_name: str, mask_params: dict) -> np.ndarray:
        return crop_keep_like_fov(self.keep_mask_full(image_name), mask_params)

    def downsample_and_crop_image(self, img, params):
        downsampled_img = cv.resize(
            img,
            (0, 0),
            fx=1.0 / params["downsampling"],
            fy=1.0 / params["downsampling"],
        )
        return downsampled_img[
            params["start_h"]:params["end_h"],
            params["start_w"]:params["end_w"],
            :,
        ]


class COLMAPData:
    def __init__(self, colmap_dir: Path, seq_dir: Path | None = None):
        self.colmap_dir = Path(colmap_dir)
        seq_dir = Path(seq_dir) if seq_dir is not None else self.colmap_dir.parent.parent

        self.cam_extrinsics = colmap_loader.read_extrinsics_binary(
            str(self.colmap_dir / "images.bin")
        )

        cam_intrinsics = colmap_loader.read_intrinsics_binary(
            str(self.colmap_dir / "cameras.bin")
        )
        first_cam_id = sorted(cam_intrinsics.keys())[0]
        first_cam = cam_intrinsics[first_cam_id]
        self.intrinsics = load_intrinsics_from_list(first_cam.params[:4])
        self.orig_w = first_cam.width
        self.orig_h = first_cam.height

        points3d_file = self.colmap_dir / "points3D.bin"
        self.xyz, self.rgb, self.xyz_visibility, self.errs = (
            colmap_loader.read_points3D_binary(str(points3d_file))
        )

        self.subsample_map: dict[str, str] = {}
        map_path = seq_dir / "subsample_map.json"
        if map_path.exists():
            with open(map_path, encoding="utf-8") as f:
                self.subsample_map = json.load(f)
        self._orig_to_colmap = {orig: colmap for colmap, orig in self.subsample_map.items()}

    def get_image_extrinsic(self, image_name: str):
        """Resolve pose by original filename or subsample-map alias."""
        if image_name in self.cam_extrinsics:
            return self.cam_extrinsics[image_name]
        colmap_name = self._orig_to_colmap.get(image_name)
        if colmap_name and colmap_name in self.cam_extrinsics:
            return self.cam_extrinsics[colmap_name]
        return None
