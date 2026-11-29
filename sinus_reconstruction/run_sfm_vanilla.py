#!/usr/bin/env python3
"""
COLMAP vanilla SfM runner (feature_extractor -> sequential_matcher -> mapper)

Fixes vs. previous version:
- Failure CSV rows use the normalized seq_rel_path (no duplicate rows on rerun).
- Subsample directory is reused if intact, only rebuilt if missing/corrupt.
- Matcher flag compatibility is detected once at startup; unsupported flags
  are dropped with a warning rather than crashing the whole run.
- Counts the LARGEST reconstruction across all `colmap/<N>/` subdirectories,
  not just `0/`, so multi-component endoscope sequences get fair credit.
- mask_path uses None semantics consistently; no "__no_mask__" sentinel.
- subprocess failures capture and surface COLMAP's stderr so you actually
  see why a run failed instead of just a return code.
"""

import os
import sys
import time
import subprocess
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import click
import pandas as pd
import numpy as np

sys.path.append(str(Path(__file__).parent.parent))
from src.utils.clinical_dataset import SinusImageData, COLMAPData  # noqa: E402
from src.utils.tool_masks import find_tool_masks_dir  # noqa: E402
from src.utils.colmap_utils import (  # noqa: E402
    count_largest_reconstruction,
    db_has_features,
    db_has_matches,
    db_num_images,
)
from src.utils.sequence_images import list_images_in_dir, load_sequence_images  # noqa: E402

DF_HEADERS = ["seq", "num_images", "total_time_min", "localized"]


# -------------------------
# subprocess helpers
# -------------------------
def run_cmd(cmd: list[str], *, env: dict | None = None) -> None:
    """Run a command; on failure, surface stderr so the user can see what broke."""
    print("Running:", " ".join(map(str, cmd)))
    try:
        subprocess.run(cmd, check=True, env=env)
    except subprocess.CalledProcessError as e:
        # COLMAP writes its log to stderr by default; re-raise so the outer
        # handler picks it up, but make sure the user actually sees the output.
        print(f"[ERROR] Command failed with return code {e.returncode}:")
        print("  " + " ".join(map(str, cmd)))
        raise


def run_cmd_capture(cmd: list[str], *, env: dict | None = None,
                    timeout: float | None = None) -> subprocess.CompletedProcess:
    """Used for capability probing (--help calls). Never raises."""
    return subprocess.run(
        cmd, env=env, capture_output=True, text=True, timeout=timeout, check=False,
    )


# -------------------------
# COLMAP capability detection
# -------------------------
def detect_colmap_flags() -> dict[str, bool]:
    """
    Probe COLMAP help text to detect which of the flags we want to pass are
    actually supported. Lets the script work across COLMAP versions.
    """
    caps = {
        "guided_matching": False,
        "max_num_matches": False,
        "quadratic_overlap": False,
        "loop_detection": False,
        "image_mask_path": False,
        "image_reader_recursive": False,
    }
    res = run_cmd_capture(["colmap", "sequential_matcher", "--help"], timeout=15)
    help_text = (res.stdout or "") + (res.stderr or "")
    if "SiftMatching.guided_matching" in help_text:
        caps["guided_matching"] = True
    if "SiftMatching.max_num_matches" in help_text:
        caps["max_num_matches"] = True
    if "SequentialMatching.quadratic_overlap" in help_text:
        caps["quadratic_overlap"] = True
    if "SequentialMatching.loop_detection" in help_text:
        caps["loop_detection"] = True

    feat = run_cmd_capture(["colmap", "feature_extractor", "--help"], timeout=15)
    feat_help = (feat.stdout or "") + (feat.stderr or "")
    if "ImageReader.mask_path" in feat_help:
        caps["image_mask_path"] = True
    if "ImageReader.recursive" in feat_help:
        caps["image_reader_recursive"] = True

    print("COLMAP capability detection:")
    for k, v in caps.items():
        print(f"  {k:20s} = {'yes' if v else 'no'}")
    return caps


# -------------------------
# Sequence/path helpers
# -------------------------
def parse_sequences(sequences: tuple[str, ...]) -> list[str]:
    seqs: list[str] = []
    for s in sequences:
        seqs.extend([x for x in s.split() if x.strip()])
    seen = set()
    out = []
    for x in seqs:
        x = x.rstrip("/")
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def make_thread_limited_env(limit_threads_env: int | None) -> dict:
    env = os.environ.copy()
    if limit_threads_env is not None and limit_threads_env > 0:
        env["OMP_NUM_THREADS"] = str(limit_threads_env)
        env["OPENBLAS_NUM_THREADS"] = str(limit_threads_env)
        env["MKL_NUM_THREADS"] = str(limit_threads_env)
    return env


def find_top_level_sequence_dir(data_dir: Path, seq_rel_path: Path) -> Path:
    parts = seq_rel_path.parts
    if len(parts) == 0:
        raise ValueError("Empty sequence path")
    return (data_dir / parts[0]).resolve()


def resolve_sequence_and_image_dir(data_dir: Path, seq: str) -> tuple[Path, Path, Path]:
    seq_rel_path = Path(seq)
    input_path = (data_dir / seq_rel_path).resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Sequence path does not exist: {input_path}")
    if input_path.is_file():
        raise ValueError(f"Sequence path must be a directory, not a file: {input_path}")
    seq_root = find_top_level_sequence_dir(data_dir, seq_rel_path)
    if not seq_root.exists():
        raise FileNotFoundError(f"Top-level sequence directory does not exist: {seq_root}")
    return seq_root, input_path, seq_rel_path


# -------------------------
# Subsampling
# -------------------------
def _subsample_dir_is_intact(sub_dir: Path, expected_count: int) -> bool:
    """The subsample dir is reusable if it has exactly the expected number of
    valid symlinks. We don't validate the targets exhaustively — too slow on
    large dirs — but we do check that the count matches and that the first/last
    symlinks resolve."""
    if not sub_dir.exists() or not sub_dir.is_dir():
        return False
    entries = sorted(sub_dir.iterdir())
    if len(entries) != expected_count:
        return False
    # Spot-check a few links
    for probe in (entries[0], entries[len(entries) // 2], entries[-1]):
        try:
            if not probe.resolve(strict=True).exists():
                return False
        except (OSError, FileNotFoundError):
            return False
    return True


def _infer_subsample_map(sub_dir: Path) -> dict[str, str]:
    """Build colmap_name -> original_name map from symlink basenames."""
    mapping = {}
    for entry in sorted(sub_dir.iterdir()):
        if not entry.is_symlink() and not entry.is_file():
            continue
        name = entry.name
        if len(name) > 7 and name[:6].isdigit() and name[6] == "_":
            mapping[name] = name[7:]
        else:
            mapping[name] = name
    return mapping


def prepare_subsampled_image_dir(
    image_dir: Path,
    seq_save_dir: Path,
    *,
    target_num_images: int = 1000,
) -> tuple[Path, int, int, int]:
    """
    Returns: image_dir_for_colmap, num_selected_images, step, original_num_images
    """
    img_root = Path(image_dir)
    image_paths = list_images_in_dir(img_root)
    n = len(image_paths)
    if n == 0:
        raise RuntimeError(f"No images found in image directory: {img_root}")

    if n <= target_num_images:
        map_path = seq_save_dir / "subsample_map.json"
        identity = {p.name: p.name for p in image_paths}
        with open(map_path, "w", encoding="utf-8") as f:
            json.dump(identity, f, indent=2)
        return img_root, n, 1, n

    step = max(1, int(np.ceil(n / target_num_images)))
    selected = image_paths[::step]
    sub_dir = seq_save_dir / f"images_subsampled_x{step}"
    map_path = seq_save_dir / "subsample_map.json"

    if _subsample_dir_is_intact(sub_dir, len(selected)):
        if not map_path.exists():
            subsample_map = _infer_subsample_map(sub_dir)
            with open(map_path, "w", encoding="utf-8") as f:
                json.dump(subsample_map, f, indent=2)
        print(f"Reusing existing subsampled dir: {sub_dir} ({len(selected)} symlinks)")
        return sub_dir, len(selected), step, n

    if sub_dir.exists():
        print(f"Subsample dir exists but doesn't match (have {len(list(sub_dir.iterdir()))}, "
              f"want {len(selected)}); rebuilding.")
        shutil.rmtree(sub_dir)
    sub_dir.mkdir(parents=True, exist_ok=True)

    subsample_map = {}
    for src in selected:
        dst = sub_dir / src.name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        os.symlink(src.resolve(), dst)
        subsample_map[src.name] = src.name

    with open(map_path, "w", encoding="utf-8") as f:
        json.dump(subsample_map, f, indent=2)

    print(
        f"Subsampling sequence from {n} images to {len(selected)} images "
        f"(every {step}). Using image dir: {sub_dir}"
    )
    return sub_dir, len(selected), step, n


# -------------------------
# seq_data builder
# -------------------------
def build_seq_data(
    seq_root: Path,
    image_dir: Path,
    date_dir: Path,
    intrinsics_path: Path | None,
    mask_path: Path | None,
):
    intrinsics = None
    if intrinsics_path is not None and intrinsics_path.exists():
        intrinsics = np.loadtxt(intrinsics_path, dtype=float)

    if intrinsics is not None:
        try:
            seq_data = SinusImageData(seq_root, date_dir)
            seq_data.img_dir = image_dir
            seq_data.image_paths, seq_data.image_names = load_sequence_images(image_dir)
            seq_data.mask_path = mask_path
            seq_data.intrinsics_path = intrinsics_path
            seq_data.intrinsics = intrinsics
            return seq_data
        except Exception as e:
            print(f"[WARN] SinusImageData init failed, falling back to lightweight object: {e}")

    return SimpleNamespace(
        img_dir=image_dir,
        mask_path=mask_path,   # may be None
        intrinsics=intrinsics,
        intrinsics_path=intrinsics_path,
        seq_root=seq_root,
        date_dir=date_dir,
    )


# -------------------------
# COLMAP stages
# -------------------------
def colmap_feature_extractor(
    seq_data,
    image_dir: Path,
    seq_save_dir: Path,
    *,
    subsample_step: int,
    expected_num_images: int,
    use_gpu: bool,
    redo: bool,
    max_image_size: int,
    sift_threads: int,
    limit_threads_env: int | None,
    fallback_camera_model: str,
    disable_image_recursion: bool = True,
) -> Path:
    db_path = seq_save_dir / f"database_x{subsample_step}.db"

    if redo and db_path.exists():
        print(f"Redo requested: removing existing DB at {db_path}")
        db_path.unlink()

    if db_path.exists() and not db_has_features(db_path):
        print(f"DB exists but appears empty/bad (0 images/keypoints). Removing {db_path}")
        db_path.unlink()

    if db_path.exists():
        n_db = db_num_images(db_path)
        if n_db != expected_num_images:
            print(
                f"DB has {n_db} images but expected {expected_num_images}; "
                f"removing stale DB at {db_path}"
            )
            db_path.unlink()
        elif db_has_features(db_path):
            print(f"Feature database OK at: {db_path}")
            print(f"DB contains {n_db} images")
            return db_path

    cmd = [
        "colmap", "feature_extractor",
        "--image_path", str(image_dir),
        "--database_path", str(db_path),
        "--ImageReader.single_camera", "1",
        "--SiftExtraction.use_gpu", "1" if use_gpu else "0",
        "--SiftExtraction.num_threads", str(sift_threads),
        "--SiftExtraction.max_image_size", str(max_image_size),
        "--SiftExtraction.max_num_features", "20000",
        "--log_level", "2",
    ]
    if disable_image_recursion:
        cmd += ["--ImageReader.recursive", "0"]

    if getattr(seq_data, "intrinsics", None) is not None:
        K = seq_data.intrinsics
        intr_list = f"{K[0,0]},{K[1,1]},{K[0,2]},{K[1,2]}"
        cmd += [
            "--ImageReader.camera_model", "PINHOLE",
            "--ImageReader.camera_params", intr_list,
        ]
        print("Using fixed intrinsics from intrinsics.txt with camera model PINHOLE")
    else:
        cmd += ["--ImageReader.camera_model", fallback_camera_model]
        print(f"No intrinsics.txt found; letting COLMAP estimate intrinsics with {fallback_camera_model}")

    per_image = getattr(seq_data, "per_image_mask_dir", None)
    mask_path = getattr(seq_data, "mask_path", None)
    if per_image is not None and Path(per_image).is_dir():
        cmd += ["--ImageReader.mask_path", str(per_image)]
        print(f"Using per-image keep masks: {per_image}")
    elif mask_path is not None and Path(mask_path).exists():
        cmd += ["--ImageReader.camera_mask_path", str(mask_path)]
        print(f"Using mask: {mask_path}")
    else:
        print("No mask found; continuing without mask.")

    env = make_thread_limited_env(limit_threads_env)
    print("Extracting features...")
    run_cmd(cmd, env=env)

    if not db_has_features(db_path):
        raise RuntimeError(
            f"Feature extraction finished but DB still has 0 images/keypoints: {db_path}"
        )
    print(f"DB contains {db_num_images(db_path)} images")
    return db_path


def colmap_sequential_matcher(
    db_path: Path,
    *,
    use_gpu: bool,
    match_threads: int,
    limit_threads_env: int | None,
    overlap: int,
    loop_detection: bool,
    vocab_tree_path: Path | None,
    quadratic_overlap: bool,
    caps: dict[str, bool],
) -> None:
    cmd = [
        "colmap", "sequential_matcher",
        "--database_path", str(db_path),
        "--SiftMatching.use_gpu", "1" if use_gpu else "0",
        "--SiftMatching.num_threads", str(match_threads),
        "--SequentialMatching.overlap", str(overlap),
        "--log_level", "2",
    ]

    if caps["guided_matching"]:
        cmd += ["--SiftMatching.guided_matching", "1"]
    else:
        print("[note] SiftMatching.guided_matching not supported by this COLMAP; skipping.")

    if caps["max_num_matches"]:
        cmd += ["--SiftMatching.max_num_matches", "32768"]

    if caps["loop_detection"]:
        cmd += ["--SequentialMatching.loop_detection", "1" if loop_detection else "0"]
    elif loop_detection:
        print("[note] SequentialMatching.loop_detection not supported; loop detection disabled.")

    if caps["quadratic_overlap"]:
        cmd += ["--SequentialMatching.quadratic_overlap", "1" if quadratic_overlap else "0"]
    elif quadratic_overlap:
        print("[note] SequentialMatching.quadratic_overlap not supported; skipping.")

    if loop_detection and caps["loop_detection"]:
        if vocab_tree_path is None:
            raise ValueError(
                "loop_detection is enabled but vocab_tree_path is None. "
                "Pass --vocab_tree_path /path/to/vocab_tree_flickr100K_words32K.bin"
            )
        cmd += ["--VocabTreeMatching.vocab_tree_path", str(vocab_tree_path)]

    env = make_thread_limited_env(limit_threads_env)
    print("Matching features (sequential_matcher)...")
    run_cmd(cmd, env=env)


def colmap_mapper(image_dir: Path, seq_save_dir: Path, db_path: Path) -> Path:
    output_path = seq_save_dir / "colmap"
    output_path.mkdir(parents=True, exist_ok=True)
    cmd = [
        "colmap", "mapper",
        "--database_path", str(db_path),
        "--image_path", str(image_dir),
        "--output_path", str(output_path),
        "--log_level", "2",
    ]
    print("Mapping with COLMAP...")
    run_cmd(cmd)
    return output_path


# -------------------------
# CSV row helper
# -------------------------
def upsert_row(df: pd.DataFrame, row: dict) -> pd.DataFrame:
    key = row["seq"]
    if "seq" in df.columns and (df["seq"] == key).any():
        idx = df.index[df["seq"] == key][0]
        for k, v in row.items():
            df.loc[idx, k] = v
    else:
        df.loc[len(df)] = row
    return df


# -------------------------
# CLI
# -------------------------
@click.command()
@click.option("--data_dir", required=True, type=click.Path(path_type=Path),
              help="Base directory under which the relative sequence paths live.")
@click.option("--date_dir", required=True, type=click.Path(path_type=Path),
              help="Date directory that may contain intrinsics.txt and/or undistorted_mask.bmp.")
@click.option("--save_dir", required=True, type=click.Path(path_type=Path),
              help="Where to write outputs.")
@click.option("--sequences", multiple=True, required=True,
              help='Sequence relative paths. Supports: --sequences A --sequences B OR --sequences "A B".')
@click.option("--use_gpu", is_flag=True, default=False, help="Use GPU for SIFT extraction/matching.")
@click.option("--redo", is_flag=True, default=False, help="Rebuild database even if it exists.")
@click.option("--max_image_size", type=int, default=1600, show_default=True)
@click.option("--sift_threads", type=int, default=2, show_default=True)
@click.option("--match_threads", type=int, default=2, show_default=True)
@click.option("--limit_threads_env", type=int, default=2, show_default=True,
              help="Sets OMP/OPENBLAS/MKL threads for COLMAP. Set 0 to disable.")
@click.option("--overlap", type=int, default=50, show_default=True)
@click.option("--loop_detection/--no-loop_detection", default=False, show_default=True)
@click.option("--quadratic_overlap", is_flag=True, default=False, show_default=True)
@click.option("--vocab_tree_path", type=click.Path(path_type=Path), default=None,
              help="Path to vocab tree .bin (required if --loop_detection).")
@click.option("--target_num_images", type=int, default=1000, show_default=True)
@click.option("--fallback_camera_model",
              type=click.Choice(
                  ["SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL", "OPENCV", "OPENCV_FISHEYE"],
                  case_sensitive=False),
              default="OPENCV", show_default=True)
def main(
    data_dir, date_dir, save_dir, sequences,
    use_gpu, redo, max_image_size, sift_threads, match_threads, limit_threads_env,
    overlap, loop_detection, quadratic_overlap, vocab_tree_path,
    target_num_images, fallback_camera_model,
):
    seq_list = parse_sequences(sequences)
    save_dir.mkdir(parents=True, exist_ok=True)

    results_path = save_dir / "sfm_summary.csv"
    if results_path.exists():
        df = pd.read_csv(results_path)
    else:
        df = pd.DataFrame(columns=DF_HEADERS)
    # Ensure num_reconstructions and total_localized columns exist
    for col in ("num_reconstructions", "total_localized"):
        if col not in df.columns:
            df[col] = 0

    intrinsics_path = date_dir / "intrinsics.txt"
    intrinsics_path = intrinsics_path if intrinsics_path.exists() else None
    mask_path = date_dir / "undistorted_mask.bmp"
    mask_path = mask_path if mask_path.exists() else None

    print("intrinsics:", intrinsics_path if intrinsics_path else "(none; COLMAP will estimate)")
    print("mask      :", mask_path if mask_path else "(none)")

    caps = detect_colmap_flags()

    for seq in seq_list:
        # Normalize once, up front, so failure rows and success rows agree.
        try:
            seq_rel_path = Path(seq)
        except Exception:
            seq_rel_path = Path(str(seq))
        seq_key = str(seq_rel_path)

        print("\n" + "=" * 90)
        print(f"Initializing sequence: {seq_key}")
        print("=" * 90)

        start = time.time()
        selected_num_images = 0

        try:
            seq_root, override_image_dir, seq_rel_path = resolve_sequence_and_image_dir(data_dir, seq)
            seq_key = str(seq_rel_path)  # refresh after resolve

            seq_data = build_seq_data(
                seq_root=seq_root,
                image_dir=override_image_dir,
                date_dir=date_dir,
                intrinsics_path=intrinsics_path,
                mask_path=mask_path,
            )

            seq_save_dir = save_dir / seq_rel_path
            seq_save_dir.mkdir(parents=True, exist_ok=True)

            image_dir_for_colmap, selected_num_images, subsample_step, original_num_images = (
                prepare_subsampled_image_dir(
                    override_image_dir, seq_save_dir, target_num_images=target_num_images,
                )
            )

            print(f"Sequence root      : {seq_root}")
            print(f"Original image dir : {override_image_dir}")
            print(f"Output dir         : {seq_save_dir}")
            print(f"Original count     : {original_num_images}")
            print(f"COLMAP image dir   : {image_dir_for_colmap}")
            print(f"Selected count     : {selected_num_images}")
            print(f"Subsample step     : {subsample_step}")

            tool_dir = find_tool_masks_dir(
                seq_save_dir, image_dir_for_colmap, override_image_dir
            )
            if tool_dir is not None:
                seq_data.per_image_mask_dir = tool_dir
                if not caps.get("image_mask_path"):
                    raise RuntimeError(
                        f"Per-image tool masks at {tool_dir} but this COLMAP "
                        "has no --ImageReader.mask_path"
                    )
                print(f"Per-image keep masks: {tool_dir}")

            db_path = colmap_feature_extractor(
                seq_data, image_dir_for_colmap, seq_save_dir,
                subsample_step=subsample_step,
                expected_num_images=selected_num_images,
                use_gpu=use_gpu, redo=redo,
                max_image_size=max_image_size, sift_threads=sift_threads,
                limit_threads_env=(None if limit_threads_env <= 0 else limit_threads_env),
                fallback_camera_model=fallback_camera_model,
                disable_image_recursion=bool(caps.get("image_reader_recursive")),
            )

            out_path = seq_save_dir / "colmap"
            _, existing_best, _, _ = count_largest_reconstruction(out_path)

            if redo or not db_has_matches(db_path):
                colmap_sequential_matcher(
                    db_path, use_gpu=use_gpu, match_threads=match_threads,
                    limit_threads_env=(None if limit_threads_env <= 0 else limit_threads_env),
                    overlap=overlap, loop_detection=loop_detection,
                    vocab_tree_path=vocab_tree_path, quadratic_overlap=quadratic_overlap,
                    caps=caps,
                )
            else:
                print("Matches already in DB; skipping sequential_matcher (pass --redo to rebuild)")

            if redo or existing_best is None:
                out_path = colmap_mapper(image_dir_for_colmap, seq_save_dir, db_path)
            else:
                print(f"Using existing COLMAP reconstruction: {existing_best}")

            elapsed_min = (time.time() - start) / 60.0

            largest, best_dir, num_recons, total_loc = count_largest_reconstruction(out_path)
            if num_recons == 0:
                print("[WARN] COLMAP produced no numbered reconstruction directories.")

            row = {
                "seq": seq_key,
                "num_images": selected_num_images,
                "total_time_min": elapsed_min,
                "localized": largest,
                "num_reconstructions": num_recons,
                "total_localized": total_loc,
            }
            df = upsert_row(df, row)
            df.sort_values(by="seq", ascending=True, inplace=True)
            df.to_csv(results_path, index=False)

            mapped_pct = (100.0 * largest / selected_num_images) if selected_num_images > 0 else 0.0
            total_pct = (100.0 * total_loc / selected_num_images) if selected_num_images > 0 else 0.0

            print(f"\nDone: {seq_key}")
            print(f"Outputs              : {out_path}")
            print(f"Reconstructions      : {num_recons}")
            print(f"Largest model        : {largest}/{selected_num_images} ({mapped_pct:.2f}%)  -> {best_dir}")
            print(f"All models combined  : {total_loc}/{selected_num_images} ({total_pct:.2f}%)")
            print(f"Elapsed (min)        : {elapsed_min:.2f}")

        except subprocess.CalledProcessError as e:
            elapsed_min = (time.time() - start) / 60.0
            print(f"\n[FAIL] COLMAP command failed for {seq_key} (elapsed {elapsed_min:.2f} min).")
            print(f"Return code: {e.returncode}")
            df = upsert_row(df, {
                "seq": seq_key,
                "num_images": selected_num_images,
                "total_time_min": elapsed_min,
                "localized": 0,
                "num_reconstructions": 0,
                "total_localized": 0,
            })
            df.sort_values(by="seq", ascending=True, inplace=True)
            df.to_csv(results_path, index=False)
            continue

        except Exception as e:
            elapsed_min = (time.time() - start) / 60.0
            print(f"\n[FAIL] Unexpected error for {seq_key} (elapsed {elapsed_min:.2f} min): {e}")
            df = upsert_row(df, {
                "seq": seq_key,
                "num_images": selected_num_images,
                "total_time_min": elapsed_min,
                "localized": 0,
                "num_reconstructions": 0,
                "total_localized": 0,
            })
            df.sort_values(by="seq", ascending=True, inplace=True)
            df.to_csv(results_path, index=False)
            continue

    print("\n" + "=" * 90)
    print("All sequences processed.")
    print(f"Results saved to: {results_path}")
    print("=" * 90)


if __name__ == "__main__":
    main()