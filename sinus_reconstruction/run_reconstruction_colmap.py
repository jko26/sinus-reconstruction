import sys
import click
from pathlib import Path
import pandas as pd
import time
import json

sys.path.append(str(Path(__file__).parent.parent))

from src.reconstruction_colmap import reconstruct_sequence, WINDOW, SUBSAMPLE, OVERLAP
from src.utils.clinical_dataset import COLMAPData, make_sequence_data
from src.utils.colmap_utils import get_best_colmap_dir

df_headers = ["day", "seq", "tracks_generated", "total_time"]


def find_sequence_dirs(colmap_root, selected_days=None, selected_sequences=None):
    """
    Expected processed layout:
        colmap_root/
            <day_folder>/
                <sequence_name>/
                    colmap/<N>/{cameras.bin, images.bin, points3D.bin}
                    images_subsampled_x*/
                    database_x*.db
                    optionally cotracker_win13_sub5.npy
    """
    colmap_root = Path(colmap_root).expanduser()
    found = []

    for day_dir in sorted(colmap_root.iterdir()):
        if not day_dir.is_dir():
            continue

        day_name = day_dir.name
        if selected_days and day_name not in selected_days:
            continue

        for seq_dir in sorted(day_dir.iterdir()):
            if not seq_dir.is_dir():
                continue

            seq_name = seq_dir.name
            if selected_sequences and seq_name not in selected_sequences:
                continue

            sparse_dir = get_best_colmap_dir(seq_dir)
            if sparse_dir is None:
                print(f"[skip] No valid COLMAP sparse model under: {seq_dir / 'colmap'}")
                continue

            found.append((day_name, seq_name, seq_dir))

    return found


@click.command()
@click.option(
    "--raw_root",
    required=True,
    type=click.Path(path_type=Path),
    help="Root directory containing raw data organized as <raw_root>/<day>/<sequence>",
)
@click.option(
    "--colmap_root",
    required=True,
    type=click.Path(path_type=Path),
    help="Root directory containing processed/COLMAP outputs as <colmap_root>/<day>/<sequence>",
)
@click.option(
    "--days",
    multiple=True,
    help="Optional day folders to process, e.g. --days jan_03_2025 --days feb_28_2025",
)
@click.option(
    "--sequences",
    multiple=True,
    help="Optional sequence names to process, e.g. --sequences 20250803_120823",
)
@click.option(
    "--experiment",
    required=True,
    help="Experiment name for output folder under results/",
)
@click.option(
    "--overwrite",
    is_flag=True,
    help="Reprocess sequences already listed in reco_summary.csv",
)
@click.option(
    "--overwrite_tracks",
    is_flag=True,
    help="Regenerate CoTracker tracks even if cached file exists",
)
def sinus_reconstruction(
    raw_root,
    colmap_root,
    days,
    sequences,
    experiment,
    overwrite,
    overwrite_tracks,
):
    raw_root = raw_root.expanduser()
    colmap_root = colmap_root.expanduser()

    selected_days = set(days) if days else None
    selected_sequences = set(sequences) if sequences else None

    results_dir = Path("results") / experiment
    results_dir.mkdir(parents=True, exist_ok=True)

    traj_dir = results_dir / "trajectories"
    traj_dir.mkdir(parents=True, exist_ok=True)

    mesh_dir = results_dir / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)

    summary_path = results_dir / "reco_summary.csv"
    if summary_path.exists():
        df = pd.read_csv(summary_path)
    else:
        df = pd.DataFrame(columns=df_headers)

    sequence_items = find_sequence_dirs(
        colmap_root=colmap_root,
        selected_days=selected_days,
        selected_sequences=selected_sequences,
    )

    if not sequence_items:
        print("No valid sequences found.")
        return

    for day_name, seq_name, seq_processed_dir in sequence_items:
        print(f"\n========== Running {day_name} / {seq_name} ==========")
        date_dir = raw_root / day_name
        raw_seq_dir = raw_root / day_name / seq_name
        if not raw_seq_dir.exists():
            print(f"[skip] Raw sequence directory does not exist: {raw_seq_dir}")
            continue

        already_done = (
            ((df["day"] == day_name) & (df["seq"] == seq_name)).any()
            if len(df) > 0
            else False
        )

        if already_done and not overwrite:
            print(f"[skip] Already processed: {day_name}/{seq_name}")
            continue

        sparse_dir = get_best_colmap_dir(seq_processed_dir)
        if sparse_dir is None:
            print(f"[skip] No COLMAP model for {day_name}/{seq_name}")
            continue

        try:
            colmap_data = COLMAPData(sparse_dir, seq_dir=seq_processed_dir)
        except Exception as e:
            print(f"[skip] Failed loading COLMAPData from {sparse_dir}: {e}")
            continue

        traj = {}
        for cam in sorted(colmap_data.cam_extrinsics.keys()):
            T = colmap_data.cam_extrinsics[cam].getSE3(invert=True)
            traj[cam] = T.tolist()

        traj_out = traj_dir / f"{day_name}__{seq_name}_traj.json"
        with open(traj_out, "w", encoding="utf-8") as f:
            json.dump(traj, f, indent=2, ensure_ascii=False)

        tracks_path = seq_processed_dir / f"cotracker_win{WINDOW}_sub{SUBSAMPLE}.npy"
        tracks_generated = False

        if overwrite_tracks or not tracks_path.exists():
            from src.tap_inference import get_point_tracks
            print(f"[info] Generating CoTracker tracks: {tracks_path.name}")
            try:
                sinus_data = make_sequence_data(raw_seq_dir, date_dir, colmap_data)
                get_point_tracks(
                    sinus_data=sinus_data,
                    tracks_path=tracks_path,
                    window=WINDOW,
                    subsample=SUBSAMPLE,
                    overlap=OVERLAP,
                )
                tracks_generated = True
            except Exception as e:
                print(f"[error] Failed generating CoTracker tracks for {day_name}/{seq_name}: {e}")
                continue
        else:
            print(f"[info] Using existing CoTracker tracks: {tracks_path.name}")

        seq_mesh_dir = mesh_dir / day_name / seq_name
        seq_mesh_dir.mkdir(parents=True, exist_ok=True)

        start_time = time.time()
        try:
            reconstruct_sequence(raw_seq_dir, date_dir, seq_processed_dir, seq_mesh_dir)
        except Exception as e:
            print(f"[error] reconstruct_sequence failed for {day_name}/{seq_name}: {e}")
            continue
        end_time = time.time()

        elapsed_min = (end_time - start_time) / 60.0

        row = {
            "day": day_name,
            "seq": seq_name,
            "tracks_generated": tracks_generated,
            "total_time": elapsed_min,
        }

        if already_done:
            idx = df.index[(df["day"] == day_name) & (df["seq"] == seq_name)][0]
            df.loc[idx] = row
        else:
            df.loc[len(df)] = row

        df.sort_values(by=["day", "seq"], ascending=True, inplace=True)
        df.to_csv(summary_path, index=False)

        print(f"[done] {day_name}/{seq_name} in {elapsed_min:.2f} min")

    print(f"\nFinished. Summary saved to {summary_path}")


if __name__ == "__main__":
    sinus_reconstruction()
