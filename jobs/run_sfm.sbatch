#!/bin/bash
#SBATCH --job-name=recon_sfm
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# COLMAP sparse reconstruction for one or more undistorted clips.
#
# Edit the placeholders below. Partition names and environment modules
# differ by cluster: change --partition above, and uncomment whatever
# `module load` lines this machine needs so `colmap` and CUDA are on PATH.
#
# Submit from the repository root:
#   mkdir -p logs
#   sbatch jobs/run_sfm.sbatch

CONDA_ENV=recon
DATA_DIR=/path/to/data/case_undistorted
DATE_DIR=/path/to/data/case_undistorted
SAVE_DIR=/path/to/sfm_out/case_undistorted
# Space-separated clip folder names inside DATA_DIR.
SEQUENCES="clip_a clip_b"

source ~/.bashrc
conda activate "$CONDA_ENV"

# module load cuda
# module load gcc

export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8

mkdir -p logs "$SAVE_DIR"

SEQ_ARGS=()
for seq in $SEQUENCES; do
  SEQ_ARGS+=(--sequences "$seq")
done

python sinus_reconstruction/run_sfm_vanilla.py \
  --data_dir "$DATA_DIR" \
  --date_dir "$DATE_DIR" \
  --save_dir "$SAVE_DIR" \
  "${SEQ_ARGS[@]}" \
  --use_gpu \
  --max_image_size 1200 \
  --sift_threads 8 \
  --match_threads 8 \
  --limit_threads_env 8 \
  --target_num_images 1000
