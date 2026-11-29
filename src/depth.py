import numpy as np
import open3d as o3d
import cv2 as cv

from src.utils.image_utils import project_3d_to_2d, interpolate
from src.visualize import save_video, display_depth_map


def compute_valid_depth_map(pts_3d, cam_pose, mask_params, h, w, max_depth):
    pts_2d, depth = project_3d_to_2d(
        pts_3d,
        cam_pose,
        mask_params["intrinsics"],
        world_to_camera=False,
    )
    depth_map = np.zeros((h, w), dtype=np.float32)
    valid_depth = np.zeros_like(depth, dtype=bool)
    for pt_idx, (pt, d) in enumerate(zip(pts_2d, depth)):
        x, y = pt
        if 0 <= y < h and 0 <= x < w and 0 < d < max_depth:
            depth_map[int(y), int(x)] = d
            valid_depth[pt_idx] = True
    depth_map = interpolate(depth_map, kernel=(5, 5))
    depth_map = depth_map.astype(np.float32)  # ← Add this line

    return depth_map


def dlt_triangulation(
    camera_intrinsics: np.ndarray,
    camera_extrinsics: list,
    point_correspondences: list,
    point_visibility: list = None,
    cheirality: bool = True,
):
    """
    Compute 3D points from 2D correspondences and camera parameters

    Parameters:
        camera_intrinsics (np.ndarray): 3x3 intrinsic matrix
        camera_extrinsics (list): List of 4x4 np.arrays extrinsic matrices for each camera
        point_correspondences (list): List of nx2 arrays, where each contains 2D points observed
        point_visibility (list): List of nx1 arrays, contains visibility of each correspondence

    Returns:
        np.ndarray: Array of triangulated 3D points (nx3)
    """
    n_cameras = len(camera_extrinsics)
    n_points = point_correspondences[0].shape[0]

    triangulated_points = []
    for i in range(n_points):
        # linear system A X = 0
        A = []
        for cam_idx in range(n_cameras):
            if point_visibility is None or point_visibility[cam_idx][i] > 0.5:
                extrinsic = camera_extrinsics[cam_idx]
                P = camera_intrinsics @ extrinsic[:3]  # P = K[R|t]
                x, y = point_correspondences[cam_idx][i]

                A.append(x * P[2] - P[0])  # u * P3 - P1
                A.append(y * P[2] - P[1])  # v * P3 - P2
        A = np.array(A)

        # solve AX = 0 with SVD
        _, _, Vt = np.linalg.svd(A)
        X_homogeneous = Vt[-1]

        X_cartesian = X_homogeneous[:3] / X_homogeneous[3]
        triangulated_points.append(X_cartesian)
    pts_3d = np.array(triangulated_points)

    if cheirality:
        check = cheirality_check(pts_3d, camera_extrinsics)
        return pts_3d[check]
    else:
        return pts_3d


def cheirality_check(points_3d, camera_matrices):
    """
    Perform cheirality check for multiple 3D points and SE3 matrices.

    Args:
    points_3d: Array of 3D points in homogeneous coordinates (shape: (N, 4))
    camera_matrices: List of SE3 transformation matrices (each with shape (4, 4))

    Returns:
    valid_points: Boolean array indicating which points pass the cheirality check
    """
    num_points = points_3d.shape[0]
    num_cameras = len(camera_matrices)

    valid_points = np.ones(num_points, dtype=bool)

    for i, point in enumerate(points_3d):
        for SE3_matrix in camera_matrices:
            if len(point) == 3:
                point = np.concatenate([point, [1]])
            # Transform point to camera coordinates
            point_camera = SE3_matrix @ point

            # Check if point is in front of the camera (positive z)
            if point_camera[2] <= 0:
                valid_points[i] = False
                break

    return valid_points


def save_depth_video(cropped_images, depth_maps, intermed_dir):
    frames = []
    for cropped_img, depth_map in zip(cropped_images, depth_maps):
        img_disp = cv.cvtColor(cropped_img, cv.COLOR_RGB2BGR)
        depth_mask = np.zeros_like(depth_map)
        depth_mask[depth_map != 0] = 1
        depth_disp = display_depth_map(
            depth_map, max_value=np.max(depth_maps), mask=depth_mask
        )
        frame = cv.hconcat([img_disp, depth_disp.astype(np.uint8)])
        frames.append(frame)
    save_video(frames, str(intermed_dir / "dense_depth.mp4"))
    return True


def postprocess_pc():
    dense_pc = np.concatenate(dense_pc, axis=0)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(dense_pc)
    _, ind = pcd.remove_statistical_outlier(nb_neighbors=50, std_ratio=2.0)
    inliers = np.zeros(len(dense_pc), dtype=bool)
    inliers[ind] = True
