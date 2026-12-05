from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
DATA = ROOT / "data"

ZONES = ["Zone_A", "Zone_B", "Zone_C", "Zone_D"]

FEATURES = [
    "occupancy",
    "moving_ratio",
    "stationary_ratio",
    "mean_distance",
    "inflow",
    "outflow"
]

LOOKBACK = 25
HORIZON = 5
FRAME_INTERVAL = 20

df = pd.read_csv(
    ROOT.parent.parent / "results" / "railway_zone_features.csv"
)

assert not df.duplicated(
    ["frame", "zone"]
).any()

df["zone"] = pd.Categorical(
    df["zone"],
    categories=ZONES,
    ordered=True
)

df = df.sort_values(
    ["frame", "zone"]
).reset_index(drop=True)

frames = np.sort(df["frame"].unique())

n = len(frames)

assert len(df) == n * 4

assert np.all(
    np.diff(frames) == FRAME_INTERVAL
)

raw = df[FEATURES].to_numpy(
    dtype=np.float32
).reshape(n, 4, 6)

available = df[
    "annotation_available"
].to_numpy().reshape(n, 4).all(axis=1)

assert np.isfinite(raw[available]).all()
assert (raw[available] >= 0).all()

train_end = int(n * 0.55)
val_end = int(n * 0.65)

# Calculate normalization using training data only.
train_raw = raw[:train_end][
    available[:train_end]
]

scales = np.maximum(
    train_raw.max(axis=(0, 1)),
    1.0
)

target_scale = float(scales[0])

normalized = raw / scales

# Historical reference occupancy by zone.
references = np.maximum(
    np.quantile(
        train_raw[:, :, 0],
        0.95,
        axis=0
    ),
    1.0
)

partitions = {
    "train": (0, train_end),
    "val": (train_end, val_end),
    "test": (val_end, int(n * 0.8))
}

dataset = {}
split_records = []

for split, (start, end) in partitions.items():

    X = []
    y = []

    target_frames = []
    current_frames = []

    skipped = 0

    for i in range(
        start,
        end - LOOKBACK - HORIZON + 1
    ):

        current_idx = i + LOOKBACK - 1
        target_idx = current_idx + HORIZON

        # Preserve temporal continuity.
        if not available[
            i:target_idx + 1
        ].all():

            skipped += 1
            continue

        X.append(
            normalized[i:i + LOOKBACK]
        )

        y.append(
            normalized[target_idx, :, 0]
        )

        current_frames.append(
            frames[current_idx]
        )

        target_frames.append(
            frames[target_idx]
        )

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)

    target_frames = np.asarray(target_frames)
    current_frames = np.asarray(current_frames)

    assert len(X) > 0, (
        f"No valid windows in {split}"
    )

    assert X.shape[1:] == (LOOKBACK, 4, 6)
    assert y.shape[1:] == (4,)

    assert np.isfinite(X).all()
    assert np.isfinite(y).all()

    assert np.all(
        target_frames - current_frames
        == HORIZON * FRAME_INTERVAL
    )

    dataset[f"X_{split}"] = X
    dataset[f"y_{split}"] = y

    dataset[f"{split}_target_frames"] = (
        target_frames
    )

    dataset[f"{split}_current_frames"] = (
        current_frames
    )

    actual = np.rint(y * target_scale)

    high = actual >= 0.8 * references

    split_records.append({
        "split": split,
        "partition_start_frame": frames[start],
        "partition_end_frame": frames[end - 1],
        "partition_timestamps": end - start,
        "available_timestamps":
            int(available[start:end].sum()),
        "missing_timestamps":
            int((~available[start:end]).sum()),
        "valid_windows": len(X),
        "excluded_windows": skipped,
        "first_target_frame": target_frames.min(),
        "last_target_frame": target_frames.max(),
        "high_risk_records": int(high.sum()),
        "total_zone_targets": int(high.size),
        "high_risk_percentage":
            float(high.mean() * 100)
    })

    print(f"\n{split.upper()} PARTITION")

    print("Input shape:", X.shape)
    print("Target shape:", y.shape)
    print("Excluded windows:", skipped)

    print(
        "Target frame range:",
        target_frames.min(),
        "-",
        target_frames.max()
    )

    print(
        "High occupancy targets:",
        int(high.sum()),
        "/",
        high.size
    )

# Store reproducible configuration.
dataset["feature_scales"] = scales
dataset["target_scale"] = target_scale
dataset["risk_references"] = references

dataset["features"] = np.asarray(FEATURES)
dataset["zones"] = np.asarray(ZONES)

dataset["lookback"] = LOOKBACK
dataset["horizon"] = HORIZON
dataset["frame_interval"] = FRAME_INTERVAL

np.savez_compressed(
    DATA / "railway_forecasting_dataset.npz",
    **dataset
)

split_summary = pd.DataFrame(split_records)

split_summary.to_csv(
    RESULTS / "railway_dataset_summary.csv",
    index=False
)

pd.DataFrame({
    "feature": FEATURES,
    "training_scale": scales
}).to_csv(
    RESULTS / "railway_feature_scales.csv",
    index=False
)

pd.DataFrame({
    "zone": ZONES,
    "historical_reference": references,
    "high_occupancy_threshold": 0.8 * references
}).to_csv(
    RESULTS / "railway_risk_references.csv",
    index=False
)

print("\nFEATURE NORMALIZATION")

for name, scale in zip(FEATURES, scales):
    print(name, ":", scale)

print("\nHISTORICAL OCCUPANCY REFERENCES")

for zone, ref in zip(ZONES, references):
    print(zone, ":", ref)

print("\nDATASET SUMMARY")

print(split_summary.to_string(index=False))

print("\nChronological partitioning: PASSED")
print("Training-only normalization: PASSED")
print("Missing timestamp exclusion: PASSED")
print("Input and target consistency: PASSED")
print("Forecast horizon consistency: PASSED")

print("\nRAILWAY FORECASTING DATASET COMPLETED")

