# Sinus reconstruction

Sparse COLMAP poses, then a dense mesh, for tool-free endoscopic clips. One scope calibration is shared by every clip shot with that scope at that resolution.

Clips of a few hundred frames are the normal input. Frames are used in full unless a clip has more than 1000 images. Fast camera motion is the thing that breaks a clip: sequential matching looks at 50 neighboring frames, and a quick sweep can fail to match or split into several models. Keep every frame. A slower pass over the same anatomy is more reliable than thinning a fast one.

## What you need installed

- Python packages in `requirements.txt`
- [COLMAP](https://colmap.github.io/) on `PATH` (`colmap feature_extractor` must run)
- [CoTracker](https://github.com/facebookresearch/cotracker), importable as `cotracker.predictor.CoTrackerPredictor`
- A CoTracker checkpoint on disk. It is not in this repo. The dense job reads it from `COTRACKER_CHECKPOINT`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Do not commit patient video, calibration photos, or the checkpoint.

## 1. Scope calibration: `intrinsics.txt` and `distortion.txt`

These two files describe the scope. They do not come from the patient video.

`intrinsics.txt` is a 3×3 camera matrix `K`. `distortion.txt` is four OpenCV fisheye coefficients. COLMAP never reads `distortion.txt`. It is used to undistort the frames and to build the mask. After that, reconstruction treats the images as pinhole and uses only `K`.

Shoot a checkerboard through the same scope, at the same pixel size as the OR video. The default board is **10 × 8 inner corners** (count the corners, not the squares). If your board is different, pass `--corners_x` and `--corners_y`.

```bash
python preprocess/calibrate_fisheye.py \
  --image_dir /path/to/checkerboard_frames \
  --output_dir /path/to/data/case
```

That writes:

```text
/path/to/data/case/intrinsics.txt
/path/to/data/case/distortion.txt
```

Corner previews land in `calib_debug/` inside that folder. You want several successful detections (the script stops if it finds fewer than 3). The printout includes the width and height it calibrated. Those files are valid only for frames of that size. A different resolution or a crop needs a new calibration.

If this scope was already calibrated at this resolution, copy the existing `intrinsics.txt` and `distortion.txt` into the case folder and skip this step. Then still undistort the OR frames with that pair.

## 2. Undistort the OR frames

Reconstruction consumes undistorted frames, not the raw fisheye frames. Put each clip in its own folder of images under the case folder, next to the two calibration files:

```text
/path/to/data/case/intrinsics.txt
/path/to/data/case/distortion.txt
/path/to/data/case/clip_a/00000.jpg
/path/to/data/case/clip_a/00001.jpg
/path/to/data/case/clip_b/...
```

Undistort with the original `K`. Do not pass `--use-new-K`. The default keeps the input resolution and the input `K`, so the copied `intrinsics.txt` is the pinhole matrix for the undistorted pixels.

```bash
python preprocess/undistort_all.py \
  --day_root /path/to/data/case \
  --workers 8
```

Originals are left in place. The output is a sibling folder:

```text
/path/to/data/case_undistorted/intrinsics.txt
/path/to/data/case_undistorted/distortion.txt
/path/to/data/case_undistorted/clip_a/00000.jpg
```

`--use-new-K` changes `K` and crops the field of view. Leave it off unless you also rebuild the mask at that new size. The script saves the replacement `K` only when that flag is set.

## 3. Field-of-view mask: `undistorted_mask.bmp`

One mask per scope, at the undistorted resolution. It is not a per-frame tool mask. White pixels are inside the circular endoscopic image. Black pixels are the vignette and the border. COLMAP uses it as a camera mask so features are not extracted on the black rim. The mesh stage uses the same mask to crop.

The circle is measured on the **raw** frames, where the round vignette is still visible, then mapped through the fisheye undistortion so it lines up with the undistorted images. Point `--target_image` at a raw frame. `--case_root` is the folder that holds `intrinsics.txt` and `distortion.txt`.

```bash
python preprocess/extract_mask.py \
  --case_root /path/to/data/case \
  --target_image /path/to/data/case/clip_a/00000.jpg
```

That writes `/path/to/data/case/undistorted_mask.bmp`. Copy it into the undistorted tree. That undistorted folder is what reconstruction reads.

```bash
cp /path/to/data/case/undistorted_mask.bmp \
   /path/to/data/case_undistorted/undistorted_mask.bmp
```

If Hough cannot see the circle, pass the center and radius in raw-image pixels: `--vignette_cx`, `--vignette_cy`, `--vignette_r`.

A mask built for a different resolution does not match these frames. Rebuild it.

## 4. Reconstruct

`--date_dir` is the undistorted case folder. It must contain `intrinsics.txt` and `undistorted_mask.bmp`. With `intrinsics.txt` present, COLMAP locks the camera to a pinhole model using `fx, fy, cx, cy` from that matrix. Without it, COLMAP estimates an OPENCV model, and the mesh stage keeps only those four numbers and drops distortion. Supply the calibrated `K`.

```text
/path/to/data/case_undistorted/intrinsics.txt
/path/to/data/case_undistorted/undistorted_mask.bmp
/path/to/data/case_undistorted/clip_a/*.jpg
/path/to/data/case_undistorted/clip_b/*.jpg
```

Sparse poses:

```bash
python sinus_reconstruction/run_sfm_vanilla.py \
  --data_dir /path/to/data/case_undistorted \
  --date_dir /path/to/data/case_undistorted \
  --save_dir /path/to/sfm_out/case_undistorted \
  --sequences clip_a \
  --sequences clip_b \
  --use_gpu
```

Each clip is written to `/path/to/sfm_out/case_undistorted/<clip>/colmap/<N>/`. Check `sfm_summary.csv` in the save directory. A clip that moved too fast often shows up as several small models instead of one.

Dense mesh. `--raw_root` is the parent of the undistorted case folder, and `--days` is that folder’s name, so images and the COLMAP model line up.

```bash
export COTRACKER_CHECKPOINT=/path/to/scaled_offline.pth

python sinus_reconstruction/run_reconstruction_colmap.py \
  --raw_root /path/to/data \
  --colmap_root /path/to/sfm_out \
  --days case_undistorted \
  --sequences clip_a \
  --sequences clip_b \
  --experiment recon_run
```

Meshes go to `results/recon_run/meshes/`. CoTracker needs a GPU. Tracks are cached next to the COLMAP model as `cotracker_win13_sub5.npy`.

On a cluster, edit the placeholders in `jobs/run_sfm.sbatch` and `jobs/run_dense.sbatch`, set the partition and any `module load` lines that machine needs, and submit from the repo root:

```bash
mkdir -p logs
sbatch jobs/run_sfm.sbatch
sbatch jobs/run_dense.sbatch
```

Submit the dense job after the sparse job has finished.

## If you have no checkerboard

Omit `intrinsics.txt` and `undistorted_mask.bmp` and pass the frames you have. COLMAP will estimate intrinsics. That path does not apply the fisheye model during meshing. A checkerboard calibration, undistorted frames, and the mask above are the setup this repo is written for.
