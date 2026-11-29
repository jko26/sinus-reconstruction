import numpy as np
import copy


def apply_mask(img, mask):
    """
    Apply mask to image

    Args:
        mask: grayscale or binary
        image: color or grayscale
    """
    # convert to binary if grayscale
    if mask.max() > 0:
        mask[mask > 0] = 1

    if img.shape != mask.shape:
        if len(img.shape) == 3:
            if len(mask.shape) == 2:
                mask = np.repeat(mask[:, :, np.newaxis], 3, axis=2)
            else:
                mask = np.repeat(mask, 3, axis=2)
        elif len(mask.shape) != 2:
            mask = mask[:, :, 0]
    masked_img = img * mask

    return masked_img


def interpolate(img, kernel=(1, 1)):
    h, w = img.shape
    imgResult = np.zeros((h, w), dtype=img.dtype)   # was np.uint8 -> truncated floats
    h_mask, w_mask = kernel
    threshold = 0.0
    for j in range(h):
        for i in range(w):
            if img[j, i] == threshold:
                ymin = (j - h_mask) if (j - h_mask) >= 0 else 0
                ymax = (j + h_mask) if (j + h_mask) < h else (h - 1)
                xmin = (i - w_mask) if (i - w_mask) >= 0 else 0   # was guarded by j
                xmax = (i + w_mask) if (i + w_mask) < w else (w - 1)  # was guarded by j, vs w
                vals = img[ymin:ymax, xmin:xmax].flatten()
                if vals[vals != 0].size == 0:
                    continue
                imgResult[j, i] = np.mean(vals[vals != 0])
            else:
                imgResult[j, i] = img[j, i]
    return imgResult


# * projections
def invert_pose(pose):
    inverted = copy.deepcopy(pose)
    inverted[:3, :3] = np.transpose(pose[:3, :3])
    inverted[:3, 3] = np.matmul(-np.transpose(pose[:3, :3]), pose[:3, 3])

    return inverted


def project_2d_to_3d(u, v, z, pose, intrinsics, world_to_camera=True):
    x = (u - intrinsics[0, 2]) * z / intrinsics[0, 0]
    y = (v - intrinsics[1, 2]) * z / intrinsics[1, 1]

    if world_to_camera:
        pt_3d = pose @ np.array([x, y, z, 1])
    else:
        pt_3d = invert_pose(pose) @ np.array([x, y, z, 1])
    return pt_3d[:3]


def project_depth_map(depth_map, mask, pose, intrinsics):
    """
    Projects a depth map to 3D points using the camera intrinsics and pose,
    only for pixels where mask is nonzero.
    """
    height, width = depth_map.shape

    # Generate a grid of (u, v) coordinates
    v, u = np.indices((height, width))  # v: rows (y), u: cols (x)

    # Flatten everything for vectorized processing
    u = u.flatten()
    v = v.flatten()
    d = depth_map.flatten()
    m = mask.flatten()

    # Only keep valid points (where mask is nonzero and depth is positive)
    valid = m != 0  # & (d > 0)
    u = u[valid]
    v = v[valid]
    d = d[valid]

    # Backproject to camera coordinates
    x = (u - intrinsics[0, 2]) * d / intrinsics[0, 0]
    y = (v - intrinsics[1, 2]) * d / intrinsics[1, 1]
    z = d

    pts_cam = np.stack([x, y, z, np.ones_like(z)], axis=1)  # (N, 4)

    # Transform to world coordinates
    pts_world = (pose @ pts_cam.T).T  # (N, 4)
    pts_world = pts_world[:, :3]  # Drop homogeneous coordinate

    return pts_world


def project_3d_to_2d(pts, pose, intrinsics, world_to_camera=True):
    if world_to_camera:
        new_pts = np.array([invert_pose(pose) @ np.hstack([pt, 1]) for pt in pts])
    else:
        new_pts = np.array([pose @ np.hstack([pt, 1]) for pt in pts])
    depth = new_pts[:, 2]
    new_pt = new_pts[:, :2] / np.repeat(depth[..., np.newaxis], 2, axis=-1)

    new_v = new_pt[:, 0] * intrinsics[0, 0] + intrinsics[0, 2]  # x -> v
    new_u = new_pt[:, 1] * intrinsics[1, 1] + intrinsics[1, 2]  # y -> u

    new_v = np.round(new_v).astype(int)
    new_u = np.round(new_u).astype(int)

    pts_2d = np.array([new_v, new_u])
    pts_2d = np.moveaxis(pts_2d, 0, 1)

    return pts_2d, depth
