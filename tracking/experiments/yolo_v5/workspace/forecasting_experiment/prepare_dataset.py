import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent

ZONE_COLUMNS = ["Zone_A", "Zone_B", "Zone_C", "Zone_D"]

df = pd.read_csv(ROOT / "data/zone_counts.csv")
df = df.sort_values("frame").reset_index(drop=True)

assert not df["frame"].duplicated().any()
assert not df[ZONE_COLUMNS].isna().any().any()
assert np.array_equal(df["frame"].to_numpy(), np.arange(1, 1826))
assert (df[ZONE_COLUMNS] >= 0).all().all()
assert (df[ZONE_COLUMNS].sum(axis=1) == df["total_people"]).all()

values = df[ZONE_COLUMNS].to_numpy(dtype=np.float32)

n = len(values)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

train = values[:train_end]
val = values[train_end:val_end]
test = values[val_end:]

scale = max(float(train.max()), 1.0)

LOOKBACK = 60
HORIZON = 30

def create_sequences(data):
    X, y = [], []

    for i in range(len(data) - LOOKBACK - HORIZON + 1):
        X.append(data[i:i + LOOKBACK] / scale)
        y.append(data[i + LOOKBACK + HORIZON - 1] / scale)

    return (
        np.array(X, dtype=np.float32),
        np.array(y, dtype=np.float32)
    )

X_train, y_train = create_sequences(train)
X_val, y_val = create_sequences(val)
X_test, y_test = create_sequences(test)

np.savez(
    ROOT / "data/forecasting_dataset.npz",
    X_train=X_train,
    y_train=y_train,
    X_val=X_val,
    y_val=y_val,
    X_test=X_test,
    y_test=y_test,
    scale=scale,
    lookback=LOOKBACK,
    horizon=HORIZON
)

print("\nDATASET PREPARATION COMPLETED")

print("\nOriginal dataset:", values.shape)
print("Training frames:", len(train))
print("Validation frames:", len(val))
print("Testing frames:", len(test))

print("\nSEQUENCE SHAPES")
print("X_train:", X_train.shape)
print("y_train:", y_train.shape)
print("X_val:", X_val.shape)
print("y_val:", y_val.shape)
print("X_test:", X_test.shape)
print("y_test:", y_test.shape)

print("\nZone-wise statistics:")
print(df[ZONE_COLUMNS].describe().to_string())

print("\nNormalization scale:", scale)
print("Lookback:", LOOKBACK)
print("Forecast horizon:", HORIZON)

print("\nDataset saved successfully.")

