from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent

SOURCE = Path(
    "full_tracking_comparison/YOLOv5s/tracking/outputs"
)

ZONES = ["Zone_A", "Zone_B", "Zone_C", "Zone_D"]

FEATURES = [
    "occupancy",
    "moving_ratio",
    "stationary_ratio",
    "mean_distance",
    "inflow",
    "outflow"
]

LOOKBACK = 60
HORIZON = 30

counts = pd.read_csv(SOURCE / "zone_counts.csv")
assignments = pd.read_csv(SOURCE / "zone_assignments.csv")
flows = pd.read_csv(SOURCE / "inflow_outflow.csv")

counts = counts.sort_values("frame").reset_index(drop=True)

frames = counts["frame"].to_numpy()

assert np.array_equal(
    frames, np.arange(1, len(frames) + 1)
), "Non-contiguous frames"

assert not assignments.duplicated(
    ["frame", "track_id"]
).any(), "Duplicate track-frame records"

assert assignments["zone"].isin(ZONES).all()

assert not flows.duplicated(
    ["frame", "zone"]
).any()

assert (
    counts[ZONES].sum(axis=1) == counts["total_people"]
).all()

assignments["direction"] = (
    assignments["direction"].str.upper().str.strip()
)

assignments["is_moving"] = (
    ~assignments["direction"].isin(
        ["START", "STATIONARY"]
    )
).astype(int)

assignments["is_stationary"] = (
    assignments["direction"] == "STATIONARY"
).astype(int)

# Exclude START from movement-distance averaging.
assignments["valid_distance"] = assignments["distance"].where(
    assignments["direction"] != "START"
)

grouped = assignments.groupby(
    ["frame", "zone"]
).agg(
    tracked_count=("track_id", "nunique"),
    moving_count=("is_moving", "sum"),
    stationary_count=("is_stationary", "sum"),
    mean_distance=("valid_distance", "mean")
).reset_index()

grid = pd.MultiIndex.from_product(
    [frames, ZONES],
    names=["frame", "zone"]
).to_frame(index=False)

grid = grid.merge(
    grouped,
    on=["frame", "zone"],
    how="left"
)

grid = grid.merge(
    flows[["frame", "zone", "inflow", "outflow"]],
    on=["frame", "zone"],
    how="left"
)

grid = grid.fillna(0)

occupancy = counts.melt(
    id_vars="frame",
    value_vars=ZONES,
    var_name="zone",
    value_name="occupancy"
)

grid = grid.merge(
    occupancy,
    on=["frame", "zone"],
    how="left"
)

assert (
    grid["tracked_count"] == grid["occupancy"]
).all(), "Occupancy mismatch"

denominator = grid["occupancy"].replace(0, 1)

grid["moving_ratio"] = (
    grid["moving_count"] / denominator
)

grid["stationary_ratio"] = (
    grid["stationary_count"] / denominator
)

grid["zone"] = pd.Categorical(
    grid["zone"],
    categories=ZONES,
    ordered=True
)

grid = grid.sort_values(
    ["frame", "zone"]
).reset_index(drop=True)

assert not grid[FEATURES].isna().any().any()

assert np.isfinite(
    grid[FEATURES].to_numpy()
).all()

assert (grid[FEATURES] >= 0).all().all()

assert grid["moving_ratio"].between(0, 1).all()
assert grid["stationary_ratio"].between(0, 1).all()

grid.to_csv(
    ROOT / "data/multivariate_zone_features.csv",
    index=False
)

# Shape: frames, zones, features
raw = grid[FEATURES].to_numpy(
    dtype=np.float32
).reshape(len(frames), 4, len(FEATURES))

targets = raw[:, :, 0].copy()

n = len(raw)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

# Fit feature scaling exclusively on training data.
scales = np.maximum(
    raw[:train_end].max(axis=(0, 1)),
    1.0
)

normalized = raw / scales

target_scale = float(scales[0])

def create_windows(start, end):

    X, y, target_frames = [], [], []

    for i in range(
        start,
        end - LOOKBACK - HORIZON + 1
    ):

        last_input = i + LOOKBACK - 1
        target_index = last_input + HORIZON

        X.append(
            normalized[i:i + LOOKBACK]
        )

        y.append(
            targets[target_index] / target_scale
        )

        target_frames.append(
            frames[target_index]
        )

    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(y, dtype=np.float32),
        np.asarray(target_frames)
    )

X_train, y_train, f_train = create_windows(
    0, train_end
)

X_val, y_val, f_val = create_windows(
    train_end, val_end
)

X_test, y_test, f_test = create_windows(
    val_end, n
)

# Verify alignment with original forecasting experiment.
original = np.load(
    "forecasting_experiment/data/forecasting_dataset.npz"
)

for split, X, y in [
    ("train", X_train, y_train),
    ("val", X_val, y_val),
    ("test", X_test, y_test)
]:

    np.testing.assert_allclose(
        X[:, :, :, 0],
        original[f"X_{split}"],
        atol=1e-6
    )

    np.testing.assert_allclose(
        y,
        original[f"y_{split}"],
        atol=1e-6
    )

np.savez_compressed(
    ROOT / "data/multivariate_dataset.npz",
    X_train=X_train,
    y_train=y_train,
    X_val=X_val,
    y_val=y_val,
    X_test=X_test,
    y_test=y_test,
    train_target_frames=f_train,
    val_target_frames=f_val,
    test_target_frames=f_test,
    feature_scales=scales,
    target_scale=target_scale,
    features=np.asarray(FEATURES),
    zones=np.asarray(ZONES),
    lookback=LOOKBACK,
    horizon=HORIZON
)

print("\nMULTIVARIATE DATASET PREPARATION COMPLETED")

print("\nTotal frames:", n)
print("Zones:", len(ZONES))
print("Features per zone:", len(FEATURES))
print("Features per frame:", len(ZONES) * len(FEATURES))
print("Total zone-frame records:", len(grid))

print("\nFeature scaling values:")

for feature, scale in zip(FEATURES, scales):
    print(feature, ":", float(scale))

print("\nChronological partitions:")
print("Training:", 1, "-", train_end)
print("Validation:", train_end + 1, "-", val_end)
print("Exploratory test:", val_end + 1, "-", n)

print("\nWindow shapes:")
print("Training:", X_train.shape, y_train.shape)
print("Validation:", X_val.shape, y_val.shape)
print("Test:", X_test.shape, y_test.shape)

print("\nTarget frame ranges:")
print("Train:", f_train.min(), "-", f_train.max())
print("Val:", f_val.min(), "-", f_val.max())
print("Test:", f_test.min(), "-", f_test.max())

print("\nFeature statistics:")
print(grid[FEATURES].describe().to_string())

print("\nSample zone-wise records:")
print(grid.head(8).to_string(index=False))

print("\nOriginal forecasting alignment: PASSED")
print("Missing values: PASSED")
print("Occupancy consistency: PASSED")
print("Training-only normalization: PASSED")
print("Chronological split: PASSED")

print("\nAll dataset files saved successfully.")

