from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

ZONES = ["Zone_A", "Zone_B", "Zone_C", "Zone_D"]
SEEDS = [42, 123, 2026]
HORIZON = 100
RECENT_WINDOW = 25

features = pd.read_csv(
    Path("C:/Users/saksh/Crowd-Management/tracking/experiments/yolo_v5/workspace/research_validation/grand_central/results/railway_zone_features.csv")
)

features = features.sort_values(
    ["frame", "zone"]
)

counts = features.pivot(
    index="frame",
    columns="zone",
    values="occupancy"
)[ZONES]

dataset = np.load(ROOT / "data/railway_forecasting_dataset.npz")

references = dataset["risk_references"]

HORIZON = int(dataset["horizon"]) * int(dataset["frame_interval"])

RECENT_WINDOW = int(dataset["lookback"])

inflow = features.pivot(
    index="frame",
    columns="zone",
    values="inflow"
)[ZONES]

outflow = features.pivot(
    index="frame",
    columns="zone",
    values="outflow"
)[ZONES]

stationary = features.pivot(
    index="frame",
    columns="zone",
    values="stationary_ratio"
)[ZONES]

accumulation = (
    inflow - outflow
).rolling(
    RECENT_WINDOW,
    min_periods=RECENT_WINDOW
).sum().clip(lower=0)

stationary_recent = stationary.rolling(
    RECENT_WINDOW,
    min_periods=RECENT_WINDOW
).mean()

summary = pd.read_csv(
    RESULTS / "aggregated_model_comparison.csv"
)

validation = summary[
    (summary["split"] == "val") & (summary["model"] != "Persistence")
]

selected_model = validation.sort_values(
    "RMSE_mean"
).iloc[0]["model"]

print("Selected forecasting model:", selected_model)
print("Selection criterion: validation RMSE")
print("Occupancy references:", references)


def load_inputs(split):

    seeds = (
        [42] if selected_model == "Persistence"
        else SEEDS
    )

    predictions = []

    for seed in seeds:

        path = RESULTS / (
            f"{selected_model}_seed{seed}_"
            f"{split}_predictions.csv"
        )

        df = pd.read_csv(path)

        predictions.append(df)

    base = predictions[0]

    target_frames = base["target_frame"].to_numpy()

    for df in predictions:

        np.testing.assert_array_equal(
            df["target_frame"].to_numpy(),
            target_frames
        )

    actual = base[
        [f"actual_{z}" for z in ZONES]
    ].to_numpy()


    np.testing.assert_array_equal(
        target_frames,
        dataset[f"{split}_target_frames"]
    )

    current_frames = target_frames - HORIZON

    np.testing.assert_array_equal(
        current_frames,
        dataset[f"{split}_current_frames"]
    )

    expected_actual = np.rint(
        dataset[f"y_{split}"] *
        float(dataset["target_scale"])
    )

    np.testing.assert_allclose(
        actual,
        expected_actual,
        atol=1e-4
    )

    for prediction_df in predictions:

        np.testing.assert_allclose(
            prediction_df[
                [f"actual_{z}" for z in ZONES]
            ].to_numpy(),
            actual,
            atol=1e-4
        )


    current = counts.loc[
        current_frames
    ].to_numpy()


    for prediction_df in predictions:

        np.testing.assert_allclose(
            current,
            prediction_df[
                [f"current_{z}" for z in ZONES]
            ].to_numpy(),
            atol=1e-4
        )

    forecast = np.mean([
        df[
            [f"predicted_{z}" for z in ZONES]
        ].to_numpy()
        for df in predictions
    ], axis=0)

    accumulation_score = np.clip(
        accumulation.loc[
            current_frames
        ].to_numpy() / references,
        0, 1
    )

    stationary_score = stationary_recent.loc[
        current_frames
    ].to_numpy()


    for values in [
        current,
        forecast,
        accumulation_score,
        stationary_score,
        actual
    ]:
        assert np.isfinite(values).all(), (
            "Non-finite risk input detected"
        )

    return {
        "target_frames": target_frames,
        "current": current / references,
        "forecast": forecast / references,
        "accumulation": accumulation_score,
        "stationary": stationary_score,
        "actual": actual,
        "actual_high": actual >= 0.8 * references
    }


def evaluate(actual, predicted):

    tp = int((actual & predicted).sum())
    fp = int((~actual & predicted).sum())
    fn = int((actual & ~predicted).sum())
    tn = int((~actual & ~predicted).sum())

    precision = tp / (tp + fp) if tp + fp else 0

    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall /
        (precision + recall)
        if precision + recall else 0
    )

    f2 = (
        5 * precision * recall /
        (4 * precision + recall)
        if precision + recall else 0
    )

    specificity = tn / (tn + fp) if tn + fp else 0

    return {
        "precision": precision,
        "recall": recall,
        "F1": f1,
        "F2": f2,
        "specificity": specificity,
        "balanced_accuracy": (
            recall + specificity
        ) / 2,
        "false_positive_rate": 1 - specificity,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn
    }


def risk_score(data, weights):

    w1, w2, w3, w4 = weights

    return (
        w1 * data["current"] +
        w2 * data["forecast"] +
        w3 * data["accumulation"] +
        w4 * data["stationary"]
    )


val = load_inputs("val")

# Predefined experimental search space.
thresholds = np.round(np.arange(0.30, 1.01, 0.05), 2)

families = {

    "Persistence_Risk": [
        (1, 0, 0, 0)
    ],

    "Forecast_Only": [
        (0, 1, 0, 0)
    ],

    "Occupancy_Hybrid": [
        (w, 1-w, 0, 0)
        for w in [0.25, 0.50, 0.75]
    ],

    "Crowd_Dynamics_Hybrid": [
        tuple(w / 4 for w in weights)
        for weights in product(range(5), repeat=4)
        if sum(weights) == 4
        and weights[0] > 0
        and weights[1] > 0
        and (weights[2] + weights[3]) > 0
    ]
}

calibration = []
selected = []

# Calibrate on validation data only.
for name, candidates in families.items():

    family_records = []

    for weights in candidates:

        scores = risk_score(val, weights)

        for threshold in thresholds:

            metrics = evaluate(
                val["actual_high"],
                scores >= threshold
            )

            record = {
                "method": name,
                "w_current": weights[0],
                "w_forecast": weights[1],
                "w_accumulation": weights[2],
                "w_stationary": weights[3],
                "threshold": float(threshold),
                **metrics
            }

            family_records.append(record)

    calibration.extend(family_records)

    # Predefined false-positive constraint.
    feasible = [
        r for r in family_records
        if r["false_positive_rate"] <= 0.30
    ]

    if not feasible:

        print(
            name,
            "has no feasible calibration."
        )

        continue

    # F2 prioritizes recall over precision.
    best = max(
        feasible,
        key=lambda r: (
            r["F2"],
            r["F1"],
            -r["false_positive_rate"]
        )
    )

    selected.append(best)

pd.DataFrame(calibration).to_csv(
    RESULTS / "risk_calibration_search.csv",
    index=False
)

pd.DataFrame(selected).to_csv(
    RESULTS / "selected_risk_parameters.csv",
    index=False
)

print("\nSELECTED VALIDATION PARAMETERS")

print(
    pd.DataFrame(selected)[[
        "method",
        "w_current",
        "w_forecast",
        "w_accumulation",
        "w_stationary",
        "threshold",
        "precision",
        "recall",
        "F1",
        "F2",
        "false_positive_rate"
    ]].to_string(index=False)
)

# Freeze calibrated parameters before test evaluation.
test = load_inputs("test")

records = []

# Original fixed-threshold baselines.
for split, data in [("val", val), ("test", test)]:

    for name, weights in [
        ("Persistence_Fixed", (1, 0, 0, 0)),
        ("Forecast_Fixed", (0, 1, 0, 0))
    ]:

        metrics = evaluate(
            data["actual_high"],
            risk_score(data, weights) >= 0.8
        )

        records.append({
            "method": name,
            "split": split,
            "threshold": 0.8,
            **metrics
        })

for config in selected:

    weights = (
        config["w_current"],
        config["w_forecast"],
        config["w_accumulation"],
        config["w_stationary"]
    )

    threshold = config["threshold"]

    for split, data in [("val", val), ("test", test)]:

        scores = risk_score(data, weights)

        predicted = scores >= threshold

        metrics = evaluate(
            data["actual_high"],
            predicted
        )

        records.append({
            "method": config["method"],
            "split": split,
            "threshold": threshold,
            **metrics
        })

        details = []

        for i, frame in enumerate(
            data["target_frames"]
        ):

            for j, zone in enumerate(ZONES):

                details.append({
                    "current_frame": frame - HORIZON,
                    "target_frame": frame,
                    "zone": zone,
                    "actual_occupancy": data["actual"][i, j],
                    "risk_score": scores[i, j],
                    "actual_high": bool(
                        data["actual_high"][i, j]
                    ),
                    "predicted_high": bool(
                        predicted[i, j]
                    )
                })

        pd.DataFrame(details).to_csv(
            RESULTS / (
                f"{config['method']}_{split}_alerts.csv"
            ),
            index=False
        )


comparison = pd.DataFrame(records)

comparison["forecasting_model"] = selected_model

comparison["positive_support"] = (
    comparison["TP"] + comparison["FN"]
)

comparison["negative_support"] = (
    comparison["TN"] + comparison["FP"]
)

# Undefined metrics must not be reported as measured zeros.
no_positive = comparison["positive_support"] == 0

comparison.loc[
    no_positive,
    ["recall", "F1", "F2", "balanced_accuracy"]
] = np.nan

no_predicted_positive = (
    comparison["TP"] + comparison["FP"] == 0
)

comparison.loc[
    no_predicted_positive,
    "precision"
] = np.nan

no_negative = comparison["negative_support"] == 0

comparison.loc[
    no_negative,
    ["specificity", "false_positive_rate",
     "balanced_accuracy"]
] = np.nan

print("\nPrediction alignment checks: PASSED")
print("Risk input consistency checks: PASSED")


comparison.to_csv(
    RESULTS / "hybrid_risk_comparison.csv",
    index=False
)

columns = [
    "method",
    "precision",
    "recall",
    "F1",
    "F2",
    "false_positive_rate",
    "TP",
    "FP",
    "FN",
    "TN"
]

for split in ["val", "test"]:

    print("\n", split.upper(), "RISK COMPARISON")

    print(
        comparison[
            comparison["split"] == split
        ][columns].to_string(index=False)
    )

print("\nHYBRID RISK EVALUATION COMPLETED")

