import sys
from pathlib import Path
from tqdm import tqdm

import copy
import json
import math
import numpy as np
import cv2 as cv
import open3d as o3d

sys.path.append(str(Path(__file__).parent.parent))
from src.depth import dlt_triangulation, compute_valid_depth_map
from src.utils.clinical_dataset import COLMAPData, make_sequence_data
from src.utils.colmap_utils import get_best_colmap_dir
from src.utils.tool_masks import find_tool_masks_dir
from src.utils.pipeline_config import (
    COVERAGE_THRESHOLD,
    OVERLAP,
    PIXEL_THRESHOLD,
    SUBSAMPLE,
    VISIBILITY_FRAC,
    WINDOW,
    window_step,
)
from src.utils.tsdf import get_vol_bnds, meshwrite, depth_fusion

# Re-export for callers that import constants from this module.
__all__ = [
    "WINDOW",
    "OVERLAP",
    "SUBSAMPLE",
    "COVERAGE_THRESHOLD",
    "reconstruct_sequence",
    "extract_dense_depth",
]


def reconstruct_sequence(
    seq_dir: Path,
    date_dir: Path,
    intermed_dir: Path,
    results_dir: Path,
    coverage_threshold: float = COVERAGE_THRESHOLD,
):
    seq_dir = Path(seq_dir)
    date_dir = Path(date_dir)
    intermed_dir = Path(intermed_dir)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    colmap_dir = get_best_colmap_dir(intermed_dir)
    if colmap_dir is None:
        raise FileNotFoundError(f"No valid COLMAP sparse model under: {intermed_dir / 'colmap'}")

    colmap_data = COLMAPData(colmap_dir, seq_dir=intermed_dir)
    print(f"Using COLMAP model: {colmap_dir} ({len(colmap_data.cam_extrinsics)} poses)")
    sinus_data = make_sequence_data(seq_dir, date_dir, colmap_data)
    found_masks = find_tool_masks_dir(intermed_dir, seq_dir)
    if found_masks is not None:
        sinus_data.tool_masks_dir = found_masks
        print(f"[info] per-frame keep masks: {found_masks}")

    cropped_mask, mask_params = sinus_data.downsample_and_crop_mask()

    depth_maps, cropped_images, valid_img_names = extract_dense_depth(
        sinus_data, mask_params, colmap_data, intermed_dir, cropped_mask=cropped_mask
    )

    if len(depth_maps) == 0 or len(valid_img_names) == 0:
        raise RuntimeError(f"No valid depth maps generated for sequence: {seq_dir}")

    per_frame = None
    if hasattr(sinus_data, "cropped_keep_mask"):
        per_frame = [
            sinus_data.cropped_keep_mask(name, mask_params) for name in valid_img_names
        ]
    depth_maps, cropped_images, valid_img_names = filter_by_coverage(
        depth_maps,
        cropped_images,
        valid_img_names,
        cropped_mask,
        coverage_threshold,
        cropped_masks=per_frame,
    )

    if len(depth_maps) == 0:
        raise RuntimeError(
            f"No depth maps passed the {coverage_threshold:.0%} coverage filter "
            f"for sequence: {seq_dir}"
        )

    poses = []
    for img in valid_img_names:
        ext = colmap_data.get_image_extrinsic(img)
        if ext is None:
            raise KeyError(f"No COLMAP pose for image: {img}")
        poses.append(ext.getSE3(invert=True))
    poses = np.array(poses)

    vol_bnds = get_vol_bnds(depth_maps, poses, mask_params["intrinsics"])

    tsdf_vol = depth_fusion(
        vol_bnds,
        cropped_images,
        depth_maps,
        poses,
        mask_params["intrinsics"],
    )

    print("Writing initial mesh model...")
    verts, faces, norms, colors, _ = tsdf_vol.get_mesh(only_visited=True)

    fused_model_path = intermed_dir / "fused_mesh.ply"
    meshwrite(str(fused_model_path), verts, faces, -norms, colors)
    print("Done.")

    final_mesh = o3d.io.read_triangle_mesh(str(fused_model_path))
    final_mesh = final_mesh.remove_non_manifold_edges()
    final_mesh.compute_vertex_normals()
    final_mesh = final_mesh.remove_duplicated_vertices()
    print("Removed duplicate vertices from mesh.")
    final_mesh = final_mesh.remove_unreferenced_vertices()
    print("Removed unreferenced vertices from mesh.")

    new_mesh_path = results_dir / f"{sinus_data.seq}_mesh.ply"
    o3d.io.write_triangle_mesh(str(new_mesh_path), final_mesh)
    print(f"Saved final mesh to: {new_mesh_path}")


def filter_by_coverage(
    depth_maps,
    cropped_images,
    valid_img_names,
    cropped_mask,
    threshold,
    cropped_masks=None,
):
    mask_bool = np.asarray(cropped_mask) > 0
    n_mask = int(mask_bool.sum())
    if n_mask == 0:
        raise RuntimeError("Cropped circle mask is empty; cannot compute coverage.")

    depth_maps = np.asarray(depth_maps)
    if depth_maps.shape[1:] != mask_bool.shape:
        raise ValueError(
            f"depth map shape {depth_maps.shape[1:]} != mask shape {mask_bool.shape}; "
            "they must be in the same cropped CoTracker space."
        )

    if cropped_masks is None:
        coverages = np.array(
            [(int(((dm > 0) & mask_bool).sum()) / n_mask) for dm in depth_maps]
        )
    else:
        coverages = []
        for dm, km in zip(depth_maps, cropped_masks):
            kb = np.asarray(km) > 0
            n_k = int(kb.sum())
            if n_k == 0:
                coverages.append(0.0)
            else:
                coverages.append(int(((dm > 0) & kb).sum()) / n_k)
        coverages = np.asarray(coverages, dtype=np.float64)
    keep = coverages > threshold

    kept = int(keep.sum())
    print(
        f"coverage filter: kept {kept}/{len(depth_maps)} depth maps "
        f"(> {threshold:.0%} of {n_mask} mask px)"
    )
    if len(depth_maps):
        print(
            f"  coverage range {coverages.min():.1%}-{coverages.max():.1%}, "
            f"median {np.median(coverages):.1%}"
        )

    depth_maps = depth_maps[keep]
    cropped_images = np.asarray(cropped_images)[keep]
    valid_img_names = [n for n, k in zip(valid_img_names, keep) if k]
    return depth_maps, cropped_images, valid_img_names


def _coverage_fraction(depth_map, mask_bool) -> float:
    n_mask = int(mask_bool.sum())
    if n_mask == 0:
        return 0.0
    return float(int(((depth_map > 0) & mask_bool).sum()) / n_mask)


def extract_dense_depth(
    sinus_data,
    mask_params,
    colmap_data,
    intermed_dir,
    *,
    cropped_mask=None,
    window=WINDOW,
    overlap=OVERLAP,
    subsample=SUBSAMPLE,
    pixel_threshold=PIXEL_THRESHOLD,
    visibility_frac=VISIBILITY_FRAC,
):
    tracks_path = intermed_dir / f"cotracker_win{window}_sub{subsample}.npy"
    if not tracks_path.exists():
        raise FileNotFoundError(f"Missing track file: {tracks_path}")

    track_info = np.load(tracks_path, allow_pickle=True).item()
    all_cot_tracks = track_info["all_tracks"]
    all_cot_visibility = track_info["all_visibility"]

    mask_bool = np.asarray(cropped_mask) > 0 if cropped_mask is not None else None
    step = window_step(window, overlap)
    n_imgs = len(sinus_data.image_paths)

    # frame_name -> (depth_map, cropped_image, coverage)
    depth_by_frame: dict[str, tuple] = {}

    window_keys = sorted(all_cot_tracks.keys())
    progress = tqdm(window_keys, desc="Triangulating Dense Depth")
    min_visible = max(2, int(math.ceil(visibility_frac * window)))

    for n in progress:
        if n not in all_cot_visibility:
            continue

        start_idx = n * step
        end_idx = min(start_idx + window, n_imgs)
        if end_idx - start_idx < 2:
            continue

        window_img_names = sinus_data.image_names[start_idx:end_idx]
        all_tracks = all_cot_tracks[n]
        all_visibility = all_cot_visibility[n]

        vis_arr = np.asarray(all_visibility) > 0.5
        visible_enough = np.sum(vis_arr, axis=0) >= min_visible
        all_tracks = all_tracks[:, visible_enough]
        all_visibility = all_visibility[:, visible_enough]

        if all_tracks.shape[1] == 0:
            continue

        cam_poses = []
        valid_window_idxs = []
        for idx, img_name in enumerate(window_img_names):
            ext = colmap_data.get_image_extrinsic(img_name)
            if ext is None:
                continue
            cam_poses.append(ext.getSE3())
            valid_window_idxs.append(idx)

        if len(valid_window_idxs) < 2:
            continue

        cam_poses = np.array(cam_poses)
        valid_tracks = all_tracks[valid_window_idxs]
        valid_visibility = all_visibility[valid_window_idxs]

        filtered_tracks, filtered_visibility, max_cam_dist = filter_low_disparity_tracks(
            cam_poses, valid_tracks, valid_visibility, pixel_threshold
        )

        if filtered_tracks.shape[1] == 0:
            continue

        pts_3d = dlt_triangulation(
            mask_params["intrinsics"], cam_poses, filtered_tracks, filtered_visibility
        )
        if len(pts_3d) == 0:
            continue

        focal_length = np.mean(
            [mask_params["intrinsics"][0, 0], mask_params["intrinsics"][1, 1]]
        )
        max_depth = (focal_length * max_cam_dist) / pixel_threshold

        true_idxs = list(range(start_idx, end_idx))
        for win_idx, frame_idx in enumerate(valid_window_idxs):
            tru_idx = true_idxs[frame_idx]
            img_name = sinus_data.image_paths[tru_idx].name

            img = cv.imread(str(sinus_data.image_paths[tru_idx]))
            cropped_img = sinus_data.downsample_and_crop_image(img, mask_params)
            cropped_img = cv.cvtColor(cropped_img, cv.COLOR_BGR2RGB)
            h, w, _ = cropped_img.shape

            depth_map = compute_valid_depth_map(
                pts_3d, cam_poses[win_idx], mask_params, h, w, max_depth
            )

            if hasattr(sinus_data, "cropped_keep_mask"):
                km = sinus_data.cropped_keep_mask(img_name, mask_params)
                cov = _coverage_fraction(depth_map, np.asarray(km) > 0)
            elif mask_bool is not None:
                cov = _coverage_fraction(depth_map, mask_bool)
            else:
                cov = float((depth_map > 0).mean())
            prev = depth_by_frame.get(img_name)
            if prev is not None and prev[2] >= cov:
                continue
            depth_by_frame[img_name] = (depth_map, cropped_img, cov)

    valid_img_names = list(depth_by_frame.keys())
    depth_maps = np.array([depth_by_frame[n][0] for n in valid_img_names])
    cropped_images = np.array([depth_by_frame[n][1] for n in valid_img_names])

    print(
        f"depth_maps={len(depth_maps)} (deduped), "
        f"cropped_images={len(cropped_images)}, valid_img_names={len(valid_img_names)}"
    )

    depth_metadata_json = intermed_dir / "depth_metadata.json"
    edited_mask_params = copy.deepcopy(mask_params)
    edited_mask_params["start_h"] = int(mask_params["start_h"])
    edited_mask_params["end_h"] = int(mask_params["end_h"])
    edited_mask_params["start_w"] = int(mask_params["start_w"])
    edited_mask_params["end_w"] = int(mask_params["end_w"])
    edited_mask_params["intrinsics"] = mask_params["intrinsics"].tolist()

    with open(str(depth_metadata_json), "w", encoding="utf-8") as f:
        json.dump(edited_mask_params, f, indent=2)

    intermed_depth_dir = intermed_dir / "depth_maps"
    intermed_depth_dir.mkdir(exist_ok=True)

    for img_name, depth in zip(valid_img_names, depth_maps):
        depth_path = intermed_depth_dir / f"{Path(img_name).stem}.npy"
        np.save(str(depth_path), depth, allow_pickle=True)

    return depth_maps, cropped_images, valid_img_names


def filter_low_disparity_tracks(cam_poses, all_tracks, all_visibility, pixel_threshold):
    cam_positions = np.array([-pose[:3, :3].T @ pose[:3, 3] for pose in cam_poses])

    max_dist = 0
    pose_idx_1 = None
    pose_idx_2 = None

    for i in range(len(cam_positions)):
        for j in range(len(cam_positions)):
            dist = np.linalg.norm(cam_positions[i] - cam_positions[j])
            if dist > max_dist:
                max_dist = dist
                pose_idx_1 = i
                pose_idx_2 = j

    pix_distances = np.linalg.norm(
        all_tracks[pose_idx_1] - all_tracks[pose_idx_2], axis=1
    )

    valid_disparity = pix_distances > pixel_threshold
    valid_tracks = all_tracks[:, valid_disparity]
    valid_visibility = all_visibility[:, valid_disparity]

    return valid_tracks, valid_visibility, max_dist
