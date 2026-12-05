import time
import copy
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent

DATA = ROOT / "data/multivariate_dataset.npz"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"

RESULTS.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

SEEDS = [42, 123, 2026]

EPOCHS = 30
PATIENCE = 5
BATCH_SIZE = 32
LR = 0.001
PEAK_WEIGHT = 2.0

torch.set_num_threads(4)

DEVICE = torch.device("cpu")

data = np.load(DATA)

SCALE = float(data["target_scale"])

ZONES = ["Zone_A", "Zone_B", "Zone_C", "Zone_D"]

counts = pd.read_csv(
    "full_tracking_comparison/YOLOv5s/tracking/outputs/zone_counts.csv"
).sort_values("frame")

train_end = int(len(counts) * 0.70)

references = np.maximum(
    counts.iloc[:train_end][ZONES].quantile(0.95).to_numpy(),
    1.0
)

peak_thresholds = torch.tensor(
    0.8 * references / SCALE,
    dtype=torch.float32
)

print("Device:", DEVICE)
print("Random seeds:", SEEDS)
print("Historical references:", references)
print("Peak thresholds:", peak_thresholds.numpy() * SCALE)


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_data(split, channels):

    X = data[f"X_{split}"][:, :, :, :channels]
    y = data[f"y_{split}"]

    return (
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32)
    )


# ==========================================================
# MODEL 1: PERSISTENCE
# ==========================================================

class Persistence(nn.Module):

    def forward(self, x):

        return x[:, -1, :, 0]


# ==========================================================
# MODEL 2: LSTM
# ==========================================================

class LSTMModel(nn.Module):

    def __init__(self, channels):

        super().__init__()

        self.lstm = nn.LSTM(
            input_size=4 * channels,
            hidden_size=32,
            num_layers=1,
            batch_first=True
        )

        self.output = nn.Linear(32, 4)

    def forward(self, x):

        batch, steps, zones, channels = x.shape

        x = x.reshape(
            batch, steps, zones * channels
        )

        output, _ = self.lstm(x)

        return self.output(output[:, -1])


# ==========================================================
# MODEL 3: CONVLSTM
# ==========================================================

class ConvLSTMCell(nn.Module):

    def __init__(self, input_channels, hidden_channels):

        super().__init__()

        self.hidden_channels = hidden_channels

        self.conv = nn.Conv2d(
            input_channels + hidden_channels,
            4 * hidden_channels,
            kernel_size=3,
            padding=1
        )

    def forward(self, x, h, c):

        combined = torch.cat([x, h], dim=1)

        gates = self.conv(combined)

        i, f, o, g = torch.chunk(
            gates, 4, dim=1
        )

        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        o = torch.sigmoid(o)
        g = torch.tanh(g)

        c = f * c + i * g

        h = o * torch.tanh(c)

        return h, c


class ConvLSTMModel(nn.Module):

    def __init__(self, channels, hidden_channels=8):

        super().__init__()

        self.channels = channels
        self.hidden_channels = hidden_channels

        self.cell = ConvLSTMCell(
            channels,
            hidden_channels
        )

        self.output = nn.Conv2d(
            hidden_channels,
            1,
            kernel_size=1
        )

    def forward(self, x):

        batch, steps, zones, channels = x.shape

        x = x.permute(
            0, 1, 3, 2
        ).contiguous()

        x = x.reshape(
            batch, steps, channels, 2, 2
        )

        h = x.new_zeros(
            batch, self.hidden_channels, 2, 2
        )

        c = torch.zeros_like(h)

        for t in range(steps):

            h, c = self.cell(
                x[:, t], h, c
            )

        return self.output(h).reshape(batch, 4)


# ==========================================================
# LOSS FUNCTIONS
# ==========================================================

def compute_loss(pred, target, peak_aware=False):

    squared_error = (pred - target) ** 2

    if not peak_aware:

        return squared_error.mean()

    weights = (
        1.0 +
        PEAK_WEIGHT *
        (target >= peak_thresholds).float()
    )

    return (
        weights * squared_error
    ).sum() / weights.sum()


# ==========================================================
# TRAINING
# ==========================================================

def train_model(
    name,
    model,
    channels,
    seed,
    peak_aware=False
):

    X_train, y_train = get_data(
        "train", channels
    )

    X_val, y_val = get_data(
        "val", channels
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LR
    )

    best_score = float("inf")
    best_state = None
    best_epoch = 0
    stale = 0
    history = []

    start = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):

        model.train()

        train_loss = 0.0

        for xb, yb in loader:

            optimizer.zero_grad()

            pred = model(xb)

            loss = compute_loss(
                pred,
                yb,
                peak_aware
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            )

            optimizer.step()

            train_loss += (
                loss.item() * len(xb)
            )

        train_loss /= len(X_train)

        model.eval()

        with torch.no_grad():

            val_pred = model(X_val).clamp_min(0)

            val_error = (
                val_pred - y_val
            ) * SCALE

            val_rmse = torch.sqrt(
                (val_error ** 2).mean()
            ).item()

            val_mae = val_error.abs().mean().item()

        history.append({
            "epoch": epoch,
            "training_objective": train_loss,
            "validation_MAE": val_mae,
            "validation_RMSE": val_rmse
        })

        print(
            f"{name} | seed={seed} | "
            f"epoch={epoch:02d} | "
            f"loss={train_loss:.6f} | "
            f"val_RMSE={val_rmse:.4f}",
            flush=True
        )

        # Same validation criterion for every model.
        if val_rmse < best_score - 1e-6:

            best_score = val_rmse

            best_state = copy.deepcopy(
                model.state_dict()
            )

            best_epoch = epoch
            stale = 0

        else:

            stale += 1

        if stale >= PATIENCE:

            print("Early stopping", flush=True)
            break

    model.load_state_dict(best_state)

    elapsed = time.perf_counter() - start

    torch.save(
        model.state_dict(),
        MODELS / f"{name}_seed{seed}.pt"
    )

    pd.DataFrame(history).to_csv(
        RESULTS / f"{name}_seed{seed}_history.csv",
        index=False
    )

    return model, elapsed, best_epoch


# ==========================================================
# FORECASTING AND RISK METRICS
# ==========================================================

def evaluate(
    name,
    model,
    channels,
    seed,
    split,
    training_time,
    best_epoch
):

    X, y = get_data(split, channels)

    model.eval()

    with torch.no_grad():

        pred = (
            model(X).numpy() * SCALE
        ).clip(min=0)

    actual = np.rint(
        y.numpy() * SCALE
    )

    error = pred - actual

    mae = np.abs(error).mean()
    mse = np.square(error).mean()
    rmse = np.sqrt(mse)

    # Fixed occupancy-risk definition.
    actual_high = (
        actual >= 0.8 * references
    )

    predicted_high = (
        pred >= 0.8 * references
    )

    tp = int(
        (actual_high & predicted_high).sum()
    )

    fp = int(
        (~actual_high & predicted_high).sum()
    )

    fn = int(
        (actual_high & ~predicted_high).sum()
    )

    tn = int(
        (~actual_high & ~predicted_high).sum()
    )

    precision = tp / (tp + fp) if tp + fp else 0.0

    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall /
        (precision + recall)
        if precision + recall else 0.0
    )

    def risk_category(values):

        scores = values / references

        return np.digitize(
            scores, [0.5, 0.8, 1.0]
        )

    actual_risk = risk_category(actual)
    predicted_risk = risk_category(pred)

    agreement = (
        actual_risk == predicted_risk
    ).mean()

    class_f1 = []

    for k in range(4):

        a = actual_risk == k
        p = predicted_risk == k

        ctp = (a & p).sum()
        cfp = (~a & p).sum()
        cfn = (a & ~p).sum()

        denominator = 2 * ctp + cfp + cfn

        class_f1.append(
            2 * ctp / denominator
            if denominator else 0.0
        )

    macro_f1 = np.mean(class_f1)

    # Single-sequence inference latency.
    with torch.no_grad():

        for _ in range(5):

            model(X[:1])

        start = time.perf_counter()

        for i in range(len(X)):

            model(X[i:i+1])

        latency = (
            (time.perf_counter() - start)
            / len(X) * 1000
        )

    record = {
        "model": name,
        "seed": seed,
        "split": split,
        "samples": len(X),
        "MAE": float(mae),
        "MSE": float(mse),
        "RMSE": float(rmse),
        "total_crowd_MAE": float(
            np.abs(
                pred.sum(axis=1) -
                actual.sum(axis=1)
            ).mean()
        ),
        "peak_MAE": float(
            np.abs(error[actual_high]).mean()
        ) if actual_high.any() else np.nan,
        "risk_agreement": float(agreement),
        "risk_macro_F1": float(macro_f1),
        "high_risk_precision": precision,
        "high_risk_recall": recall,
        "high_risk_F1": f1,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "parameters": sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        ),
        "training_seconds": training_time,
        "inference_latency_ms": latency,
        "best_epoch": best_epoch
    }

    predictions = pd.DataFrame({
        "target_frame": data[
            f"{split}_target_frames"
        ]
    })

    for j, zone in enumerate(ZONES):

        predictions[f"actual_{zone}"] = actual[:, j]

        predictions[f"predicted_{zone}"] = pred[:, j]

        predictions[f"current_{zone}"] = (
            X[:, -1, j, 0].numpy() * SCALE
        )

    predictions["actual_total"] = actual.sum(axis=1)
    predictions["predicted_total"] = pred.sum(axis=1)

    predictions.to_csv(
        RESULTS / f"{name}_seed{seed}_{split}_predictions.csv",
        index=False
    )

    zone_records = []

    for j, zone in enumerate(ZONES):

        zone_records.append({
            "model": name,
            "seed": seed,
            "split": split,
            "zone": zone,
            "MAE": float(
                np.abs(error[:, j]).mean()
            ),
            "RMSE": float(
                np.sqrt(
                    np.square(error[:, j]).mean()
                )
            )
        })

    return record, zone_records


# ==========================================================
# RUN ALL EXPERIMENTS
# ==========================================================

configurations = [

    ("Persistence", "persistence", 1, False),

    ("LSTM", "lstm", 1, False),

    ("ConvLSTM", "convlstm", 1, False),

    ("Multivariate_LSTM", "lstm", 6, False),

    ("Multivariate_ConvLSTM", "convlstm", 6, False),

    ("PeakAware_ConvLSTM", "convlstm", 6, True)
]

records = []
zone_records = []

overall_start = time.perf_counter()

for name, architecture, channels, peak_aware in configurations:

    run_seeds = (
        [42] if architecture == "persistence"
        else SEEDS
    )

    for seed in run_seeds:

        print("\n" + "=" * 65)

        print("MODEL:", name, "| SEED:", seed)

        print("=" * 65, flush=True)

        set_seed(seed)

        if architecture == "persistence":

            model = Persistence()

            training_time = 0.0
            best_epoch = 0

        else:

            if architecture == "lstm":

                model = LSTMModel(channels)

            else:

                model = ConvLSTMModel(channels)

            model, training_time, best_epoch = train_model(
                name,
                model,
                channels,
                seed,
                peak_aware
            )

        for split in ["val", "test"]:

            record, zones = evaluate(
                name,
                model,
                channels,
                seed,
                split,
                training_time,
                best_epoch
            )

            records.append(record)

            zone_records.extend(zones)

            print(
                f"{split.upper()} | "
                f"MAE={record['MAE']:.4f} | "
                f"RMSE={record['RMSE']:.4f} | "
                f"High-risk recall="
                f"{record['high_risk_recall']:.4f}",
                flush=True
            )

        pd.DataFrame(records).to_csv(
            RESULTS / "all_experiment_runs.csv",
            index=False
        )

        pd.DataFrame(zone_records).to_csv(
            RESULTS / "all_zone_metrics.csv",
            index=False
        )


# ==========================================================
# AGGREGATE RESULTS
# ==========================================================

df = pd.DataFrame(records)

metrics = [
    "MAE",
    "MSE",
    "RMSE",
    "total_crowd_MAE",
    "peak_MAE",
    "risk_agreement",
    "risk_macro_F1",
    "high_risk_precision",
    "high_risk_recall",
    "high_risk_F1",
    "training_seconds",
    "inference_latency_ms",
    "parameters"
]

summary = df.groupby(
    ["model", "split"]
)[metrics].agg(["mean", "std"])

summary.columns = [
    f"{a}_{b}" for a, b in summary.columns
]

summary = summary.reset_index()

summary.to_csv(
    RESULTS / "aggregated_model_comparison.csv",
    index=False
)

validation = summary[
    summary["split"] == "val"
].sort_values("RMSE_mean")

test = summary[
    summary["split"] == "test"
].sort_values("RMSE_mean")

columns = [
    "model",
    "MAE_mean",
    "RMSE_mean",
    "RMSE_std",
    "peak_MAE_mean",
    "high_risk_precision_mean",
    "high_risk_recall_mean",
    "high_risk_F1_mean"
]

print("\nVALIDATION COMPARISON")
print(
    validation[columns].to_string(index=False)
)

print("\nEXPLORATORY TEST COMPARISON")
print(
    test[columns].to_string(index=False)
)

print(
    "\nLowest validation RMSE:",
    validation.iloc[0]["model"]
)

print(
    "Total experiment time (seconds):",
    round(
        time.perf_counter() - overall_start, 2
    )
)

print("\nALL EXPERIMENTS COMPLETED")
print("Results saved in:", RESULTS)

