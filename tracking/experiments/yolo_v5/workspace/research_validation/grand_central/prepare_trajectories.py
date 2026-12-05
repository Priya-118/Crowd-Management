from pathlib import Path
import numpy as np
import pandas as pd
import cv2

ROOT = Path(__file__).resolve().parent

DATA = (
    ROOT / "data" /
    "cvpr2015_pedestrianWalkingPathDataset"
)

ANNOTATIONS = DATA / "Annotation"
FRAMES = DATA / "Frame"

RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

files = sorted(ANNOTATIONS.glob("*.txt"))
images = sorted(FRAMES.glob("*.jpg"))

print("Annotation files:", len(files))
print("Image files:", len(images))

if not files or not images:
    raise ValueError("Dataset files missing")

image = cv2.imread(str(images[0]))

if image is None:
    raise ValueError("Unable to read sample image")

height, width = image.shape[:2]

print("Image width:", width)
print("Image height:", height)
print("First image:", images[0].name)
print("Last image:", images[-1].name)

records = []
invalid_files = []

for path in files:

    try:

        values = np.loadtxt(path).reshape(-1)

        if len(values) % 3 != 0:
            raise ValueError("Invalid triplet format")

        points = values.reshape(-1, 3)

        if not np.isfinite(points).all():
            raise ValueError("Non-finite values")

        if not np.all(points[:, 2] == points[:, 2].astype(int)):
            raise ValueError("Non-integer frame numbers")

        if np.any(np.diff(points[:, 2]) <= 0):
            raise ValueError("Non-increasing frame numbers")

        track_id = int(path.stem.split()[0])

        for x, y, frame in points:

            records.append({
                "frame": int(frame),
                "track_id": track_id,
                "cx": float(x),
                "cy": float(y)
            })

    except Exception as error:

        invalid_files.append({
            "file": path.name,
            "error": str(error)
        })

df = pd.DataFrame(records)

if df.empty:
    raise ValueError("No valid trajectories")

df = df.sort_values(
    ["track_id", "frame"]
).reset_index(drop=True)

duplicates = df.duplicated(
    ["frame", "track_id"]
).sum()

outside = (
    (df["cx"] < 0) |
    (df["cx"] >= width) |
    (df["cy"] < 0) |
    (df["cy"] >= height)
)

print("\nDATA QUALITY REPORT")

print("Trajectory records:", len(df))
print("Unique pedestrian IDs:", df["track_id"].nunique())
print("Unique annotated frames:", df["frame"].nunique())
print("First annotated frame:", df["frame"].min())
print("Last annotated frame:", df["frame"].max())
print("Duplicate records:", duplicates)
print("Missing values:", df.isna().sum().sum())
print("Invalid annotation files:", len(invalid_files))
print("Coordinates outside image:", outside.sum())

print("\nCoordinate ranges:")

print(df[["cx", "cy"]].describe())

frame_gaps = df.groupby(
    "track_id"
)["frame"].diff().dropna()

print("\nMost common trajectory frame intervals:")

print(frame_gaps.value_counts().head(10))

df.to_csv(
    RESULTS / "grand_central_trajectories.csv",
    index=False
)

pd.DataFrame(
    invalid_files,
    columns=["file", "error"]
).to_csv(
    RESULTS / "invalid_annotations.csv",
    index=False
)

if len(invalid_files) or duplicates or outside.sum():

    print("\nWARNING: Inspect data quality before training.")

else:

    print("\nStructural data quality checks: PASSED")

print("\nGRAND CENTRAL TRAJECTORY EXTRACTION COMPLETED")


