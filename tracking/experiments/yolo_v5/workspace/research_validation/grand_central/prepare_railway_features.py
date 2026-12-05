from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

WIDTH = 1920
HEIGHT = 1080
FRAME_INTERVAL = 20
FPS = 25

ZONES = ["Zone_A", "Zone_B", "Zone_C", "Zone_D"]

df = pd.read_csv(
    RESULTS / "grand_central_trajectories.csv"
)

df = df.sort_values(
    ["track_id", "frame"]
).reset_index(drop=True)

assert not df.duplicated(
    ["frame", "track_id"]
).any()

# Four spatial quadrants.
df["zone"] = np.select(
    [
        (df["cx"] < WIDTH / 2) &
        (df["cy"] < HEIGHT / 2),

        (df["cx"] >= WIDTH / 2) &
        (df["cy"] < HEIGHT / 2),

        (df["cx"] < WIDTH / 2) &
        (df["cy"] >= HEIGHT / 2)
    ],
    ["Zone_A", "Zone_B", "Zone_C"],
    default="Zone_D"
)

# Pedestrian movement.
grouped = df.groupby("track_id")

df["previous_frame"] = grouped["frame"].shift()
df["previous_zone"] = grouped["zone"].shift()

df["dx"] = grouped["cx"].diff()
df["dy"] = grouped["cy"].diff()

df["frame_gap"] = (
    df["frame"] - df["previous_frame"]
)

df["valid_movement"] = (
    df["frame_gap"] == FRAME_INTERVAL
)

df["distance"] = np.sqrt(
    df["dx"] ** 2 + df["dy"] ** 2
)

df.loc[
    ~df["valid_movement"], "distance"
] = np.nan

# Experimental movement threshold:
# 3 image pixels per annotation interval.
MOVEMENT_THRESHOLD = 3.0

df["moving"] = (
    df["valid_movement"] &
    (df["distance"] > MOVEMENT_THRESHOLD)
).astype(int)

df["stationary"] = (
    df["valid_movement"] &
    (df["distance"] <= MOVEMENT_THRESHOLD)
).astype(int)

df["movement_known"] = (
    df["valid_movement"].astype(int)
)

# Aggregate occupancy and movement.
features = df.groupby(
    ["frame", "zone"]
).agg(
    occupancy=("track_id", "nunique"),
    moving_count=("moving", "sum"),
    stationary_count=("stationary", "sum"),
    known_movement_count=("movement_known", "sum"),
    mean_distance=("distance", "mean")
).reset_index()

# Internal zone transitions.
transitions = df[
    df["valid_movement"] &
    (df["zone"] != df["previous_zone"])
].copy()

inflow = transitions.groupby(
    ["frame", "zone"]
).size().reset_index(name="inflow")

outflow = transitions.groupby(
    ["frame", "previous_zone"]
).size().reset_index(name="outflow")

outflow = outflow.rename(
    columns={"previous_zone": "zone"}
)

# Complete image timeline.
image_dir = (
    ROOT / "data" /
    "cvpr2015_pedestrianWalkingPathDataset" /
    "Frame"
)

all_frames = sorted(
    int(p.stem)
    for p in image_dir.glob("*.jpg")
)

observed_frames = set(df["frame"].unique())

grid = pd.MultiIndex.from_product(
    [all_frames, ZONES],
    names=["frame", "zone"]
).to_frame(index=False)

grid["annotation_available"] = (
    grid["frame"].isin(observed_frames)
)

grid = grid.merge(
    features,
    on=["frame", "zone"],
    how="left"
)

grid = grid.merge(
    inflow,
    on=["frame", "zone"],
    how="left"
)

grid = grid.merge(
    outflow,
    on=["frame", "zone"],
    how="left"
)

numeric_columns = [
    "occupancy",
    "moving_count",
    "stationary_count",
    "known_movement_count",
    "mean_distance",
    "inflow",
    "outflow"
]

# Zero-fill empty zones only at observed timestamps.
available = grid["annotation_available"]

grid.loc[available, numeric_columns] = (
    grid.loc[available, numeric_columns].fillna(0)
)

denominator = grid["occupancy"].clip(lower=1)

grid["moving_ratio"] = (
    grid["moving_count"] / denominator
)

grid["stationary_ratio"] = (
    grid["stationary_count"] / denominator
)

grid["movement_coverage"] = (
    grid["known_movement_count"] / denominator
)

grid["net_flow"] = (
    grid["inflow"] - grid["outflow"]
)

grid["time_seconds"] = grid["frame"] / FPS

# Data consistency checks.
valid = grid[grid["annotation_available"]]

expected_counts = df.groupby(
    "frame"
)["track_id"].nunique()

generated_counts = valid.groupby(
    "frame"
)["occupancy"].sum()

pd.testing.assert_series_equal(
    expected_counts.astype(float),
    generated_counts.astype(float),
    check_names=False
)

assert (
    valid["moving_ratio"] +
    valid["stationary_ratio"] <= 1.000001
).all()

assert valid.groupby(
    "frame"
)["net_flow"].sum().eq(0).all()

grid.to_csv(
    RESULTS / "railway_zone_features.csv",
    index=False
)

df.to_csv(
    RESULTS / "railway_movement.csv",
    index=False
)

transitions[[
    "frame",
    "track_id",
    "previous_zone",
    "zone"
]].rename(
    columns={
        "previous_zone": "from_zone",
        "zone": "to_zone"
    }
).to_csv(
    RESULTS / "railway_zone_transitions.csv",
    index=False
)

print("\nRAILWAY FEATURE ENGINEERING COMPLETED")

print("Pedestrian observations:", len(df))
print("Unique pedestrians:", df["track_id"].nunique())
print("Total image timestamps:", len(all_frames))
print("Observed timestamps:", len(observed_frames))
print("Missing timestamps:",
      len(all_frames) - len(observed_frames))

print("Total zone-time records:", len(grid))
print("Valid zone-time records:", len(valid))

print("Valid movement observations:",
      df["valid_movement"].sum())

print("Internal zone transitions:", len(transitions))

print("\nZONE OCCUPANCY STATISTICS")

print(
    valid.groupby("zone")["occupancy"].agg(
        ["mean", "std", "min", "max"]
    )
)

print("\nFEATURE STATISTICS")

print(valid[[
    "occupancy",
    "moving_ratio",
    "stationary_ratio",
    "mean_distance",
    "inflow",
    "outflow",
    "movement_coverage"
]].describe())

print("\nTotal occupancy consistency: PASSED")
print("Movement ratio consistency: PASSED")
print("Internal flow conservation: PASSED")

print("\nAll railway feature files saved successfully.")

