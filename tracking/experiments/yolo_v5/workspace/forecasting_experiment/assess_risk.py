import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent

counts = pd.read_csv(
    ROOT / "data/zone_counts.csv"
).sort_values("frame")

predictions = pd.read_csv(
    ROOT / "results/ConvLSTM_predictions.csv"
)

ZONES = ["A", "B", "C", "D"]
HORIZON = 30
FPS = 59.94088

train_end = int(len(counts) * 0.70)
train = counts.iloc[:train_end]

# Training-only historical references
references = {}

for zone in ZONES:
    references[zone] = max(
        float(train[f"Zone_{zone}"].quantile(0.95)),
        1.0
    )

indexed_counts = counts.set_index("frame")

def classify_risk(score):

    if score < 0.50:
        return "LOW"

    elif score < 0.80:
        return "MODERATE"

    elif score < 1.00:
        return "HIGH"

    else:
        return "CRITICAL"

records = []

for _, row in predictions.iterrows():

    target_frame = int(row["target_frame"])
    current_frame = target_frame - HORIZON

    for zone in ZONES:

        current = float(
            indexed_counts.loc[
                current_frame, f"Zone_{zone}"
            ]
        )

        predicted = float(
            row[f"predicted_Zone_{zone}"]
        )

        actual = float(
            row[f"actual_Zone_{zone}"]
        )

        reference = references[zone]

        current_score = current / reference
        predicted_score = predicted / reference
        actual_score = actual / reference

        current_risk = classify_risk(current_score)
        predicted_risk = classify_risk(predicted_score)
        actual_risk = classify_risk(actual_score)

        change = predicted - current

        if change > 0.25:
            trend = "INCREASING"

        elif change < -0.25:
            trend = "DECREASING"

        else:
            trend = "STABLE"

        records.append({
            "current_frame": current_frame,
            "target_frame": target_frame,
            "current_time_seconds": (current_frame - 1) / FPS,
            "forecast_time_seconds": (target_frame - 1) / FPS,
            "zone": f"Zone_{zone}",
            "current_occupancy": current,
            "predicted_occupancy": predicted,
            "actual_occupancy": actual,
            "historical_reference": reference,
            "occupancy_change": change,
            "trend": trend,
            "current_risk_score": current_score,
            "predicted_risk_score": predicted_score,
            "actual_risk_score": actual_score,
            "current_risk": current_risk,
            "predicted_risk": predicted_risk,
            "actual_risk": actual_risk,
            "alert": predicted_risk in ["HIGH", "CRITICAL"]
        })

risk_df = pd.DataFrame(records)

risk_df.to_csv(
    ROOT / "results/congestion_risk_assessment.csv",
    index=False
)

summary = pd.crosstab(
    risk_df["zone"],
    risk_df["predicted_risk"]
).reindex(
    columns=["LOW", "MODERATE", "HIGH", "CRITICAL"],
    fill_value=0
)

summary.to_csv(
    ROOT / "results/congestion_risk_summary.csv"
)

alerts = risk_df[risk_df["alert"]]

alerts.to_csv(
    ROOT / "results/congestion_alerts.csv",
    index=False
)

agreement = (
    risk_df["predicted_risk"]
    == risk_df["actual_risk"]
).mean() * 100

confusion = pd.crosstab(
    risk_df["actual_risk"],
    risk_df["predicted_risk"]
).reindex(
    index=["LOW", "MODERATE", "HIGH", "CRITICAL"],
    columns=["LOW", "MODERATE", "HIGH", "CRITICAL"],
    fill_value=0
)

confusion.to_csv(
    ROOT / "results/risk_confusion_matrix.csv"
)

print("\nCONGESTION RISK ASSESSMENT COMPLETED")

print("\nHistorical occupancy references:")

for zone, value in references.items():
    print(f"Zone {zone}: {value:.2f}")

print("\nTotal zone assessments:", len(risk_df))

print("\nPredicted risk distribution:")
print(summary.to_string())

print("\nHigh/Critical alert records:", len(alerts))

print("\nRisk category agreement:", round(agreement, 2), "%")

print("\nRisk confusion matrix:")
print(confusion.to_string())

print("\nSample assessments:")
print(risk_df.head(8).to_string(index=False))

print("\nAll risk assessment files saved.")

