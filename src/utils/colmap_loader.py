#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
import copy
import numpy as np
import collections
import struct

CameraModel = collections.namedtuple(
    "CameraModel", ["model_id", "model_name", "num_params"]
)
Camera = collections.namedtuple("Camera", ["id", "model", "width", "height", "params"])
BaseImage = collections.namedtuple(
    "Image", ["id", "qvec", "tvec", "camera_id", "name", "xys", "point3D_ids"]
)
Point3D = collections.namedtuple(
    "Point3D", ["id", "xyz", "rgb", "error", "image_ids", "point2D_idxs"]
)
CAMERA_MODELS = {
    CameraModel(model_id=0, model_name="SIMPLE_PINHOLE", num_params=3),
    CameraModel(model_id=1, model_name="PINHOLE", num_params=4),
    CameraModel(model_id=2, model_name="SIMPLE_RADIAL", num_params=4),
    CameraModel(model_id=3, model_name="RADIAL", num_params=5),
    CameraModel(model_id=4, model_name="OPENCV", num_params=8),
    CameraModel(model_id=5, model_name="OPENCV_FISHEYE", num_params=8),
    CameraModel(model_id=6, model_name="FULL_OPENCV", num_params=12),
    CameraModel(model_id=7, model_name="FOV", num_params=5),
    CameraModel(model_id=8, model_name="SIMPLE_RADIAL_FISHEYE", num_params=4),
    CameraModel(model_id=9, model_name="RADIAL_FISHEYE", num_params=5),
    CameraModel(model_id=10, model_name="THIN_PRISM_FISHEYE", num_params=12),
}
CAMERA_MODEL_IDS = dict(
    [(camera_model.model_id, camera_model) for camera_model in CAMERA_MODELS]
)
CAMERA_MODEL_NAMES = dict(
    [(camera_model.model_name, camera_model) for camera_model in CAMERA_MODELS]
)


def qvec2rotmat(qvec):
    return np.array(
        [
            [
                1 - 2 * qvec[2] ** 2 - 2 * qvec[3] ** 2,
                2 * qvec[1] * qvec[2] - 2 * qvec[0] * qvec[3],
                2 * qvec[3] * qvec[1] + 2 * qvec[0] * qvec[2],
            ],
            [
                2 * qvec[1] * qvec[2] + 2 * qvec[0] * qvec[3],
                1 - 2 * qvec[1] ** 2 - 2 * qvec[3] ** 2,
                2 * qvec[2] * qvec[3] - 2 * qvec[0] * qvec[1],
            ],
            [
                2 * qvec[3] * qvec[1] - 2 * qvec[0] * qvec[2],
                2 * qvec[2] * qvec[3] + 2 * qvec[0] * qvec[1],
                1 - 2 * qvec[1] ** 2 - 2 * qvec[2] ** 2,
            ],
        ]
    )


def rotmat2qvec(R):
    Rxx, Ryx, Rzx, Rxy, Ryy, Rzy, Rxz, Ryz, Rzz = R.flat
    K = (
        np.array(
            [
                [Rxx - Ryy - Rzz, 0, 0, 0],
                [Ryx + Rxy, Ryy - Rxx - Rzz, 0, 0],
                [Rzx + Rxz, Rzy + Ryz, Rzz - Rxx - Ryy, 0],
                [Ryz - Rzy, Rzx - Rxz, Rxy - Ryx, Rxx + Ryy + Rzz],
            ]
        )
        / 3.0
    )
    eigvals, eigvecs = np.linalg.eigh(K)
    qvec = eigvecs[[3, 0, 1, 2], np.argmax(eigvals)]
    if qvec[0] < 0:
        qvec *= -1
    return qvec


class Image(BaseImage):
    def qvec2rotmat(self):
        return qvec2rotmat(self.qvec)

    def getSE3(self, invert=False):
        pose = np.eye(4)
        pose[:3, :3] = self.qvec2rotmat()
        pose[:3, 3] = self.tvec
        if invert:
            inverted = copy.deepcopy(pose)
            inverted[:3, :3] = np.transpose(pose[:3, :3])
            inverted[:3, 3] = np.matmul(-np.transpose(pose[:3, :3]), pose[:3, 3])
            return inverted

        return pose


def read_next_bytes(fid, num_bytes, format_char_sequence, endian_character="<"):
    """Read and unpack the next bytes from a binary file.
    :param fid:
    :param num_bytes: Sum of combination of {2, 4, 8}, e.g. 2, 6, 16, 30, etc.
    :param format_char_sequence: List of {c, e, f, d, h, H, i, I, l, L, q, Q}.
    :param endian_character: Any of {@, =, <, >, !}
    :return: Tuple of read and unpacked values.
    """
    data = fid.read(num_bytes)
    return struct.unpack(endian_character + format_char_sequence, data)


def read_points3D_text(path):
    """
    see: src/base/reconstruction.cc
        void Reconstruction::ReadPoints3DText(const std::string& path)
        void Reconstruction::WritePoints3DText(const std::string& path)
    """
    xyzs = None
    rgbs = None
    errors = None
    num_points = 0
    with open(path, "r") as fid:
        while True:
            line = fid.readline()
            if not line:
                break
            line = line.strip()
            if len(line) > 0 and line[0] != "#":
                num_points += 1

    xyzs = np.empty((num_points, 3))
    rgbs = np.empty((num_points, 3))
    errors = np.empty((num_points, 1))
    count = 0
    with open(path, "r") as fid:
        while True:
            line = fid.readline()
            if not line:
                break
            line = line.strip()
            if len(line) > 0 and line[0] != "#":
                elems = line.split()
                xyz = np.array(tuple(map(float, elems[1:4])))
                rgb = np.array(tuple(map(int, elems[4:7])))
                error = np.array(float(elems[7]))
                xyzs[count] = xyz
                rgbs[count] = rgb
                errors[count] = error
                count += 1

    return xyzs, rgbs, errors


def read_points3D_binary(path_to_model_file):
    """
    see: src/base/reconstruction.cc
        void Reconstruction::ReadPoints3DBinary(const std::string& path)
        void Reconstruction::WritePoints3DBinary(const std::string& path)
    """

    with open(path_to_model_file, "rb") as fid:
        num_points = read_next_bytes(fid, 8, "Q")[0]

        # xyzs = np.empty((num_points, 3))
        # rgbs = np.empty((num_points, 3))
        # errors = np.empty((num_points, 1))
        xyzs = dict()
        rgbs = dict()
        errors = dict()
        visibility = dict()

        for _ in range(num_points):
            binary_point_line_properties = read_next_bytes(
                fid, num_bytes=43, format_char_sequence="QdddBBBd"
            )
            p_id = binary_point_line_properties[0]
            xyz = np.array(binary_point_line_properties[1:4])
            rgb = np.array(binary_point_line_properties[4:7])
            error = np.array(binary_point_line_properties[7])
            track_length = read_next_bytes(fid, num_bytes=8, format_char_sequence="Q")[
                0
            ]
            track_elems = read_next_bytes(
                fid,
                num_bytes=8 * track_length,
                format_char_sequence="ii" * track_length,
            )
            # visible_imgs = track_elems[::2]  # ! img ids are 1-indexed

            xyzs[p_id] = xyz
            rgbs[p_id] = rgb
            errors[p_id] = error
            visibility[p_id] = track_elems
    return xyzs, rgbs, errors, visibility


def read_intrinsics_text(path):
    """
    Taken from https://github.com/colmap/colmap/blob/dev/scripts/python/read_write_model.py
    """
    cameras = {}
    with open(path, "r") as fid:
        while True:
            line = fid.readline()
            if not line:
                break
            line = line.strip()
            if len(line) > 0 and line[0] != "#":
                elems = line.split()
                camera_id = int(elems[0])
                model = elems[1]
                assert (
                    model == "PINHOLE"
                ), "While the loader support other types, the rest of the code assumes PINHOLE"
                width = int(elems[2])
                height = int(elems[3])
                params = np.array(tuple(map(float, elems[4:])))
                cameras[camera_id] = Camera(
                    id=camera_id, model=model, width=width, height=height, params=params
                )
    return cameras


def read_extrinsics_binary(path_to_model_file):
    """
    see: src/base/reconstruction.cc
        void Reconstruction::ReadImagesBinary(const std::string& path)
        void Reconstruction::WriteImagesBinary(const std::string& path)
    """
    images = {}
    with open(path_to_model_file, "rb") as fid:
        num_reg_images = read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_reg_images):
            binary_image_properties = read_next_bytes(
                fid, num_bytes=64, format_char_sequence="idddddddi"
            )
            image_id = binary_image_properties[0]  # - 1  # * changed to zero-indexed
            qvec = np.array(binary_image_properties[1:5])  # sxyz
            tvec = np.array(binary_image_properties[5:8])
            camera_id = binary_image_properties[8]
            image_name = ""
            current_char = read_next_bytes(fid, 1, "c")[0]
            while current_char != b"\x00":  # look for the ASCII 0 entry
                image_name += current_char.decode("utf-8")
                current_char = read_next_bytes(fid, 1, "c")[0]
            num_points2D = read_next_bytes(fid, num_bytes=8, format_char_sequence="Q")[
                0
            ]
            x_y_id_s = read_next_bytes(
                fid,
                num_bytes=24 * num_points2D,
                format_char_sequence="ddq" * num_points2D,
            )
            xys = np.column_stack(
                [tuple(map(float, x_y_id_s[0::3])), tuple(map(float, x_y_id_s[1::3]))]
            )
            # * added filter for triangulated 3d pts only (not -1)
            point3D_ids = np.array(tuple(map(int, x_y_id_s[2::3])))
            # images[image_id] = Image(
            #     id=image_id,
            #     qvec=qvec,
            #     tvec=tvec,
            #     camera_id=camera_id,
            #     name=image_name,
            #     xys=xys,
            #     point3D_ids=point3D_ids,
            # )
            images[image_name] = Image(
                id=image_id,
                qvec=qvec,
                tvec=tvec,
                camera_id=camera_id,
                name=image_name,
                xys=xys,
                point3D_ids=point3D_ids,
            )
    return images


def read_intrinsics_binary(path_to_model_file):
    """
    see: src/base/reconstruction.cc
        void Reconstruction::WriteCamerasBinary(const std::string& path)
        void Reconstruction::ReadCamerasBinary(const std::string& path)
    """
    cameras = {}
    with open(path_to_model_file, "rb") as fid:
        num_cameras = read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_cameras):
            camera_properties = read_next_bytes(
                fid, num_bytes=24, format_char_sequence="iiQQ"
            )
            camera_id = camera_properties[0]
            model_id = camera_properties[1]
            model_name = CAMERA_MODEL_IDS[camera_properties[1]].model_name
            width = camera_properties[2]
            height = camera_properties[3]
            num_params = CAMERA_MODEL_IDS[model_id].num_params
            params = read_next_bytes(
                fid, num_bytes=8 * num_params, format_char_sequence="d" * num_params
            )
            cameras[camera_id] = Camera(
                id=camera_id,
                model=model_name,
                width=width,
                height=height,
                params=np.array(params),
            )
        assert len(cameras) == num_cameras
    return cameras


def read_extrinsics_text(path):
    """
    Taken from https://github.com/colmap/colmap/blob/dev/scripts/python/read_write_model.py
    """
    images = {}
    with open(path, "r") as fid:
        while True:
            line = fid.readline()
            if not line:
                break
            line = line.strip()
            if len(line) > 0 and line[0] != "#":
                elems = line.split()
                image_id = int(elems[0])
                qvec = np.array(tuple(map(float, elems[1:5])))
                tvec = np.array(tuple(map(float, elems[5:8])))
                camera_id = int(elems[8])
                image_name = elems[9]
                elems = fid.readline().split()
                xys = np.column_stack(
                    [tuple(map(float, elems[0::3])), tuple(map(float, elems[1::3]))]
                )
                point3D_ids = np.array(tuple(map(int, elems[2::3])))
                images[image_id] = Image(
                    id=image_id,
                    qvec=qvec,
                    tvec=tvec,
                    camera_id=camera_id,
                    name=image_name,
                    xys=xys,
                    point3D_ids=point3D_ids,
                )
    return images


def read_colmap_bin_array(path):
    """
    Taken from https://github.com/colmap/colmap/blob/dev/scripts/python/read_dense.py

    :param path: path to the colmap binary file.
    :return: nd array with the floating point values in the value
    """
    with open(path, "rb") as fid:
        width, height, channels = np.genfromtxt(
            fid, delimiter="&", max_rows=1, usecols=(0, 1, 2), dtype=int
        )
        fid.seek(0)
        num_delimiter = 0
        byte = fid.read(1)
        while True:
            if byte == b"&":
                num_delimiter += 1
                if num_delimiter >= 3:
                    break
            byte = fid.read(1)
        array = np.fromfile(fid, np.float32)
    array = array.reshape((width, height, channels), order="F")
    return np.transpose(array, (1, 0, 2)).squeeze()


# * added utils
def write_cameras_txt(cameras, path_to_cameras_txt):
    """
    Write COLMAP cameras.txt from a dict as returned by read_intrinsics_binary.

    cameras: dict[int, Camera]
        Camera has attributes: id, model, width, height, params (1D np.array).
    path_to_cameras_txt: str
        Output path for cameras.txt
    """
    with open(path_to_cameras_txt, "w") as f:
        # Header comments (COLMAP-style)
        f.write("# Camera list with one line of data per camera:\n")
        f.write("#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        f.write(f"# Number of cameras: {len(cameras)}\n")

        # One line per camera: ID MODEL WIDTH HEIGHT params...
        for cam_id in sorted(cameras.keys()):
            cam = cameras[cam_id]
            params_str = " ".join(f"{p:.17g}" for p in cam.params.ravel())
            line = f"{cam.id} {cam.model} {cam.width} {cam.height} {params_str}\n"
            f.write(line)
    return True


def write_images_text(images, path_to_images_txt):
    """
    Write COLMAP images.txt from a dict as returned by read_extrinsics_binary.

    images: dict[str, Image]
        keys are image_name, values are Image objects with:
        - id (int)
        - qvec (np.array, length 4: [qw, qx, qy, qz])
        - tvec (np.array, length 3: [tx, ty, tz])
        - camera_id (int)
        - name (str)
        - xys (N x 2 array of keypoint positions)
        - point3D_ids (N array of int64, -1 for no 3D point)
    path_to_images_txt: str
        Output path for images.txt
    """
    # Normalize to a list and sort by image id for deterministic ordering
    if isinstance(images, dict):
        imgs = list(images.values())
    else:
        imgs = list(images)
    imgs.sort(key=lambda im: im.id)

    with open(path_to_images_txt, "w") as f:
        # Header
        f.write("# Image list with two lines of data per image:\n")
        f.write("#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
        f.write("#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
        f.write(f"# Number of images: {len(imgs)}, mean observations per image: 0\n")

        for im in imgs:
            q = np.asarray(im.qvec, dtype=float).reshape(4)
            t = np.asarray(im.tvec, dtype=float).reshape(3)

            # First line: image pose and metadata
            line1 = (
                f"{im.id} "
                f"{q[0]:.17g} {q[1]:.17g} {q[2]:.17g} {q[3]:.17g} "
                f"{t[0]:.17g} {t[1]:.17g} {t[2]:.17g} "
                f"{im.camera_id} {im.name}\n"
            )
            f.write(line1)

            # Second line: POINTS2D[] as (X, Y, POINT3D_ID)
            xys = np.asarray(im.xys, dtype=float)
            pids = np.asarray(im.point3D_ids, dtype=int)
            assert xys.shape[0] == pids.shape[0]

            pts_strs = []
            for (x, y), pid in zip(xys, pids):
                pts_strs.append(f"{x:.17g} {y:.17g} {int(pid)}")

            line2 = " ".join(pts_strs) + "\n"
            f.write(line2)
    return True


def write_points3D_text(xyzs, rgbs, errors, visibility, path_to_points3D_txt):
    """
    Write COLMAP points3D.txt compatible with read_points3D_binary output.

    xyzs: dict[int, np.ndarray shape (3,)]
    rgbs: dict[int, np.ndarray shape (3,)]
    errors: dict[int, float]
    visibility: dict[int, Sequence[int]]
        For each point3D_id, a flat sequence [image_id_0, point2d_idx_0,
                                              image_id_1, point2d_idx_1, ...]
    """
    point_ids = sorted(xyzs.keys())
    num_points = len(point_ids)

    # Compute mean track length for header (optional)
    if num_points > 0:
        track_lengths = [len(visibility[pid]) // 2 for pid in point_ids]
        mean_track_len = sum(track_lengths) / float(num_points)
    else:
        mean_track_len = 0.0

    with open(path_to_points3D_txt, "w") as f:
        # Header
        f.write("# 3D point list with one line of data per point:\n")
        f.write(
            "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n"
        )
        f.write(
            f"# Number of points: {num_points}, mean track length: {mean_track_len:.6g}\n"
        )

        for pid in point_ids:
            xyz = np.asarray(xyzs[pid], dtype=float).reshape(3)
            rgb = np.asarray(rgbs[pid], dtype=float).reshape(3)
            err = float(errors[pid])
            track = visibility[
                pid
            ]  # flat [img_id0, pt2d_idx0, img_id1, pt2d_idx1, ...]

            # Base fields
            fields = [
                str(int(pid)),
                f"{xyz[0]:.17g}",
                f"{xyz[1]:.17g}",
                f"{xyz[2]:.17g}",
                str(int(rgb[0])),
                str(int(rgb[1])),
                str(int(rgb[2])),
                f"{err:.17g}",
            ]

            # Append track as IMAGE_ID POINT2D_IDX pairs
            # visibility[pid] already stores ints in that order from the binary file
            for i in range(0, len(track), 2):
                img_id = int(track[i])
                pt2d_idx = int(track[i + 1])
                fields.append(str(img_id))
                fields.append(str(pt2d_idx))

            line = " ".join(fields) + "\n"
            f.write(line)

    return True
