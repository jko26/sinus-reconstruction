#!/bin/bash
#SBATCH --job-name=recon_dense
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# CoTracker tracks, triangulated depth, and a TSDF mesh.
# Run this after jobs/run_sfm.sbatch has written a COLMAP model.
#
# The GPU is for CoTracker. Set COTRACKER_CHECKPOINT to a local
# CoTrackerPredictor weight file. The checkpoint is not in this repo.
#
# Edit the placeholders below. Change --partition, and uncomment the
# `module load` lines this cluster needs.
#
# Submit from the repository root:
#   sbatch jobs/run_dense.sbatch

CONDA_ENV=recon
RAW_ROOT=/path/to/data
COLMAP_ROOT=/path/to/sfm_out
# Folder name under RAW_ROOT and under COLMAP_ROOT.
DAY=case_undistorted
SEQUENCES="clip_a clip_b"
EXPERIMENT=recon_run
COTRACKER_CHECKPOINT=/path/to/scaled_offline.pth

source ~/.bashrc
conda activate "$CONDA_ENV"

# module load cuda

export COTRACKER_CHECKPOINT
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8

mkdir -p logs

SEQ_ARGS=()
for seq in $SEQUENCES; do
  SEQ_ARGS+=(--sequences "$seq")
done

python sinus_reconstruction/run_reconstruction_colmap.py \
  --raw_root "$RAW_ROOT" \
  --colmap_root "$COLMAP_ROOT" \
  --days "$DAY" \
  "${SEQ_ARGS[@]}" \
  --experiment "$EXPERIMENT"
