from pathlib import Path
import pandas as pd

root = Path("full_tracking_comparison/YOLOv5s/tracking/outputs")

print("=" * 65)
print("EXISTING DATASET INSPECTION")
print("=" * 65)

for file in sorted(root.glob("*.csv")):
    df = pd.read_csv(file)

    print("\nFILE:", file.name)
    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())
    print("Missing values:", df.isna().sum().sum())
    print("Duplicate rows:", df.duplicated().sum())

    if "frame" in df.columns:
        print("Unique frames:", df["frame"].nunique())
        print("Frame range:", df["frame"].min(), "-", df["frame"].max())

    print(df.head(2).to_string(index=False))

print("\nDATASET INSPECTION COMPLETED")
