import pandas as pd
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path.cwd()
TOTAL_FRAMES = 1825
VIDEO_FPS = 59.94088

MODELS = {
    "YOLOv5s": "yolo_v5_full_output",
    "YOLOv8s": "yolo_v8_full_output",
    "YOLO11s": "yolo_v11_full_output"
}

RESULTS = ROOT / "full_tracking_comparison"
RESULTS.mkdir(exist_ok=True)

summary = []

for model, folder in MODELS.items():

    print("\n" + "=" * 60)
    print("PROCESSING:", model)
    print("=" * 60)

    workspace = RESULTS / model

    src = workspace / "tracking/src"
    data = workspace / "tracking/data"
    outputs = workspace / "tracking/outputs"

    src.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)
    outputs.mkdir(parents=True, exist_ok=True)

    shutil.copytree(
        ROOT / "tracking/src",
        src,
        dirs_exist_ok=True
    )

    shutil.copy2(
        ROOT / folder / "detections.csv",
        data / "detections.csv"
    )

    # Ensure every video frame is processed.
    # Changes apply only to the experimental copy.
    tracker_path = src / "tracker.py"
    code = tracker_path.read_text(encoding="utf-8-sig")

    code = code.replace(
        'first_frame = int(detections_df["frame"].min())',
        'first_frame = 1'
    )

    code = code.replace(
        'last_frame = int(detections_df["frame"].max())',
        'last_frame = 1825'
    )

    tracker_path.write_text(code, encoding="utf-8")

    commands = [
        [
            "tracker.py",
            "--input",
            "tracking/data/detections.csv"
        ],
        ["trajectory.py"],
        ["movement.py"],
        ["zones.py", "--width", "1280", "--height", "720"],
        ["zone_counts.py"],
        ["zone_flow.py"],
        ["inflow_outflow.py"],
        ["crowd_flow_analysis.py"],
        ["spatiotemporal_dataset.py"]
    ]

    pipeline_start = time.perf_counter()
    tracking_time = 0

    for command in commands:

        print("\nRunning:", command[0])

        start = time.perf_counter()

        subprocess.run(
            [
                sys.executable,
                "tracking/src/" + command[0],
                *command[1:]
            ],
            cwd=workspace,
            check=True
        )

        if command[0] == "tracker.py":
            tracking_time = time.perf_counter() - start

    pipeline_time = time.perf_counter() - pipeline_start

    tracked = pd.read_csv(
        outputs / "tracked_detections.csv"
    )

    raw = pd.read_csv(data / "detections.csv")

    track_lengths = tracked.groupby(
        "track_id"
    )["frame"].nunique()

    frame_counts = tracked.groupby(
        "frame"
    )["track_id"].nunique().reindex(
        range(1, TOTAL_FRAMES + 1),
        fill_value=0
    )

    track_spans = tracked.groupby(
        "track_id"
    )["frame"].agg(["min", "max"])

    spans = track_spans["max"] - track_spans["min"] + 1

    continuity = track_lengths / spans

    metrics = {
        "model": model,
        "frames": TOTAL_FRAMES,
        "raw_detections": len(raw),
        "tracked_detections": len(tracked),
        "unique_track_ids": tracked["track_id"].nunique(),
        "average_tracked_people_per_frame": round(
            frame_counts.mean(), 2
        ),
        "maximum_tracked_people_per_frame": int(
            frame_counts.max()
        ),
        "average_track_length_frames": round(
            track_lengths.mean(), 2
        ),
        "average_observed_track_seconds": round(
            track_lengths.mean() / VIDEO_FPS, 2
        ),
        "short_tracks_under_30_frames": int(
            (track_lengths < 30).sum()
        ),
        "short_track_percentage": round(
            (track_lengths < 30).mean() * 100, 2
        ),
        "average_track_continuity_percent": round(
            continuity.mean() * 100, 2
        ),
        "detection_retention_percent": round(
            len(tracked) / len(raw) * 100, 2
        ),
        "tracking_time_seconds": round(
            tracking_time, 2
        ),
        "tracking_fps": round(
            TOTAL_FRAMES / tracking_time, 2
        ),
        "pipeline_time_seconds": round(
            pipeline_time, 2
        )
    }

    summary.append(metrics)

    pd.DataFrame([metrics]).to_csv(
        workspace / "tracking_summary.csv",
        index=False
    )

    pd.DataFrame(summary).to_csv(
        RESULTS / "tracking_comparison.csv",
        index=False
    )

    print("\nMODEL SUMMARY")

    for key, value in metrics.items():
        print(f"{key}: {value}")

print("\n" + "=" * 60)
print("ALL EXPERIMENTS COMPLETED")
print("=" * 60)

comparison = pd.DataFrame(summary)

print(comparison.to_string(index=False))

print("\nResults saved to:")
print(RESULTS.resolve())

