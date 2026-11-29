import os
import sys
from pathlib import Path
from tqdm import tqdm

import math
import torch
import numpy as np
import cv2 as cv
from PIL import Image

from cotracker.predictor import CoTrackerPredictor

DEFAULT_DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

import warnings

warnings.filterwarnings(
    "ignore", "You are using `torch.load` with `weights_only=False`*"
)

from src.visualize import save_video, draw_keypoints
from src.utils.pipeline_config import (
    DEFAULT_COTRACKER_CHECKPOINT,
    OVERLAP,
    window_step,
)

CHUNK = 30000


def _resolve_checkpoint(checkpoint: str | Path | None) -> str:
    if checkpoint is not None:
        return str(checkpoint)
    env = os.environ.get("COTRACKER_CHECKPOINT")
    if env:
        return env
    return str(DEFAULT_COTRACKER_CHECKPOINT)


def get_point_tracks(
    sinus_data,
    tracks_path,
    window,
    subsample,
    chunk=CHUNK,
    overlap=OVERLAP,
    checkpoint=None,
):
    ckpt = _resolve_checkpoint(checkpoint)
    cotracker = CoTrackerPredictor(checkpoint=ckpt).to(DEFAULT_DEVICE)
    print(f"CoTracker initialized (checkpoint: {ckpt}).")

    cropped_mask, mask_params = sinus_data.downsample_and_crop_mask()
    has_keep = hasattr(sinus_data, "cropped_keep_mask")

    all_cot_tracks = {}
    all_cot_visibility = {}
    n_imgs = len(sinus_data.image_paths)
    step = window_step(window, overlap)
    n_windows = math.ceil((n_imgs - overlap) / step) if step > 0 else 0

    progress = tqdm(range(n_windows), desc="Densification")
    for n in progress:
        start_idx = n * step
        end_idx = min(start_idx + window, n_imgs)
        query_idx = (end_idx - start_idx) // 2

        if end_idx - start_idx < 2:
            continue

        q_name = sinus_data.image_names[start_idx + query_idx]
        if has_keep:
            query_mask = sinus_data.cropped_keep_mask(q_name, mask_params)
        else:
            query_mask = cropped_mask
        mask_queries = np.argwhere(query_mask != 0)
        if len(mask_queries) == 0:
            print(f"[warn] no CoTracker seeds on {q_name} (keep-mask empty); skip window")
            continue

        all_tracks = []
        all_visibility = []
        progress.set_description("Dense CoTracker Inference")

        window_queries = np.stack(
            [
                query_idx * np.ones(len(mask_queries)),
                mask_queries[:, 1],
                mask_queries[:, 0],
            ],
            axis=1,
        )

        for i in range(len(window_queries) // chunk + 1):
            start = i * chunk
            end = (
                start + chunk
                if (start + chunk) < len(window_queries)
                else len(window_queries)
            )

            pred_tracks, pred_visibility = cotracker_inference(
                cotracker,
                sinus_data,
                np.array(sinus_data.image_paths[start_idx:end_idx]),
                cropped_mask,
                mask_params,
                queries=window_queries[start:end][::subsample],
            )
            all_tracks.append(pred_tracks)
            all_visibility.append(pred_visibility)

        all_tracks = np.concatenate(all_tracks, axis=1)
        all_visibility = np.concatenate(all_visibility, axis=1)

        all_cot_tracks[n] = all_tracks
        all_cot_visibility[n] = all_visibility

    cache_info = {
        "all_tracks": all_cot_tracks,
        "all_visibility": all_cot_visibility,
    }
    np.save(tracks_path, cache_info)


def cotracker_inference(
    model, sinus_data, image_paths, cropped_mask, mask_params, queries=None
):
    seq = [Image.open(str(img_path)) for img_path in image_paths]
    seq = np.stack(seq)
    seq = np.array(
        [sinus_data.downsample_and_crop_image(img, mask_params) for img in seq]
    )
    seq = torch.from_numpy(seq).permute(0, 3, 1, 2)[None].float()
    seq = seq.to(DEFAULT_DEVICE)

    segm_mask = torch.from_numpy(cropped_mask)[None, None]
    segm_mask = segm_mask.to(DEFAULT_DEVICE)

    if queries is not None:
        queries = torch.Tensor(np.array([queries]))
        queries = queries.to(DEFAULT_DEVICE)
        pred_tracks, pred_visibility = model(seq, queries=queries)
    else:
        pred_tracks, pred_visibility = model(seq)
    pred_tracks, pred_visibility = (
        pred_tracks.squeeze().detach().cpu().numpy(),
        pred_visibility.squeeze().detach().cpu().numpy(),
    )

    return pred_tracks, pred_visibility


def visualize_tracks(seq, pred_tracks, pred_visibility):
    all_visible = np.all(pred_visibility, axis=0)
    frames = []
    images = seq.squeeze().detach().cpu().numpy()
    for i, img in enumerate(images):
        img = np.moveaxis(img, 0, -1)
        img = cv.cvtColor(img, cv.COLOR_RGB2BGR)
        img = draw_keypoints(img, pred_tracks[i, all_visible])
        frames.append(img.astype(np.uint8))
    save_video(frames, "test_cotracker.mp4")
