import copy
import numpy as np
import cv2 as cv
import open3d as o3d
import pytransform3d.transformations as pt
from tqdm import tqdm
import matplotlib.pyplot as plt
import pyvista as pv

from src.utils.image_utils import apply_mask


def display_depth_map(
    depth_map,
    min_value=None,
    max_value=None,
    colormode=cv.COLORMAP_PINK,
    scale=None,
    mask=None,
):
    if (min_value is None or max_value is None) and scale is None:
        if len(depth_map[depth_map > 0]) > 0:
            min_value = np.min(depth_map[depth_map > 0])
        else:
            min_value = 0.0

        if max_value is None:
            max_value = np.max(depth_map)
    elif scale is not None:
        min_value = 0.0
        max_value = scale
    else:
        pass

    depth_map_visualize = np.abs(
        (depth_map - min_value) / (max_value - min_value + 1.0e-8) * 255
    )
    depth_map_visualize[depth_map_visualize > 255] = 255
    depth_map_visualize[depth_map_visualize <= 0.0] = 0
    depth_map_visualize = cv.applyColorMap(
        depth_map_visualize.astype(np.uint8), colormode
    )

    if mask is not None:
        depth_map_visualize = apply_mask(depth_map_visualize, mask)

    return depth_map_visualize.astype(np.uint8)


def draw_keypoints(img, keypoints, visibility, n_pts=None):
    if n_pts is None:
        times = np.fromiter(range(len(keypoints)), dtype=float)
    else:
        times = np.fromiter(range(n_pts), dtype=float)
    norm = plt.Normalize()
    colors = plt.cm.hsv(norm(times))[np.newaxis, :, :3]
    u_col = np.round(colors[0] * 255).astype(int)

    for i, pt in enumerate(keypoints):
        if visibility[i]:
            (x1, y1) = pt
            color = tuple(map(int, u_col[i]))
            cv.circle(img, (int(x1), int(y1)), 1, color, -1)
    return img


def save_poses(poses, save_path):
    tm = []  # Temporal transformations
    transformation_matrices = np.empty((len(poses), 4, 4))
    points = []
    for j, cam_pose in enumerate(poses):
        rot = cam_pose[0:3, 0:3]
        transl = cam_pose[:3, 3]
        points.append(transl)
        tm.append(pt.transform_from(R=rot, p=transl))
    transformation_matrices = np.asarray(tm)
    trajectory = None
    for i, pose in enumerate(transformation_matrices):
        mesh_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=1)
        mesh_frame.transform(pose)
        if i == 0:
            trajectory = copy.deepcopy(mesh_frame)
        else:
            trajectory += copy.deepcopy(mesh_frame)

    lines = []
    for i in range(len(points) - 1):
        lines.append([i, i + 1])

    connection_color = [1, 0, 0]
    colors = [connection_color for i in range(len(lines))]

    line_set = o3d.geometry.LineSet()
    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(points)
    line_set.lines = o3d.utility.Vector2iVector(lines)
    line_set.colors = o3d.utility.Vector3dVector(colors)

    o3d.io.write_triangle_mesh(str(save_path), trajectory)


def save_video(img_list, save_path="video.mp4"):
    height, width, _ = img_list[0].shape

    output_vid = cv.VideoWriter(
        str(save_path),
        cv.VideoWriter_fourcc(*"mp4v"),
        15,
        (width, height),
        True,
    )

    for img in tqdm(img_list, desc="Writing video"):
        output_vid.write(img)
    output_vid.release()

    print(f"Saved video to: {save_path}")


def save_point_array(point_array, save_name, colors=None):
    pset = pv.PointSet(point_array)
    pdata = pset.cast_to_polydata()

    pdata.save(save_name, texture=colors)
