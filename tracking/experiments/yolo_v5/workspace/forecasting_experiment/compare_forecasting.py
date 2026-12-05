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

SEED = 42
EPOCHS = 30
BATCH_SIZE = 32
PATIENCE = 5
LR = 0.001

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(4)

device = torch.device("cpu")

data = np.load(ROOT / "data/forecasting_dataset.npz")

scale = float(data["scale"])

X_train = torch.tensor(data["X_train"])
y_train = torch.tensor(data["y_train"])

X_val = torch.tensor(data["X_val"])
y_val = torch.tensor(data["y_val"])

X_test = torch.tensor(data["X_test"])
y_test = torch.tensor(data["y_test"])

train_loader = DataLoader(
    TensorDataset(X_train, y_train),
    batch_size=BATCH_SIZE,
    shuffle=True,
    generator=torch.Generator().manual_seed(SEED)
)

# ----------------------------------------
# MODEL 1: PERSISTENCE
# ----------------------------------------

class Persistence(nn.Module):

    def forward(self, x):
        return x[:, -1, :]


# ----------------------------------------
# MODEL 2: LSTM
# ----------------------------------------

class LSTMModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=4,
            hidden_size=32,
            num_layers=1,
            batch_first=True
        )

        self.fc = nn.Linear(32, 4)

    def forward(self, x):

        out, _ = self.lstm(x)

        return self.fc(out[:, -1, :])


# ----------------------------------------
# MODEL 3: CONVLSTM
# ----------------------------------------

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

        i, f, o, g = torch.chunk(gates, 4, dim=1)

        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        o = torch.sigmoid(o)
        g = torch.tanh(g)

        c = f * c + i * g
        h = o * torch.tanh(c)

        return h, c


class ConvLSTMModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.hidden_channels = 8

        self.cell = ConvLSTMCell(
            input_channels=1,
            hidden_channels=self.hidden_channels
        )

        self.output = nn.Conv2d(
            self.hidden_channels,
            1,
            kernel_size=1
        )

    def forward(self, x):

        batch, steps, _ = x.shape

        x = x.reshape(batch, steps, 1, 2, 2)

        h = x.new_zeros(
            batch, self.hidden_channels, 2, 2
        )

        c = torch.zeros_like(h)

        for t in range(steps):
            h, c = self.cell(x[:, t], h, c)

        out = self.output(h)

        return out.reshape(batch, 4)


# ----------------------------------------
# TRAINING FUNCTION
# ----------------------------------------

def train_model(name, model):

    model = model.to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LR
    )

    criterion = nn.MSELoss()

    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    waiting = 0

    history = []

    start = time.perf_counter()

    print("\nTraining", name, flush=True)

    for epoch in range(1, EPOCHS + 1):

        model.train()

        running_loss = 0.0

        for xb, yb in train_loader:

            optimizer.zero_grad()

            pred = model(xb)

            loss = criterion(pred, yb)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            )

            optimizer.step()

            running_loss += loss.item() * len(xb)

        train_loss = running_loss / len(X_train)

        model.eval()

        with torch.no_grad():

            val_pred = model(X_val)

            val_loss = criterion(
                val_pred, y_val
            ).item()

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": val_loss
        })

        print(
            f"{name} | Epoch {epoch:02d}/{EPOCHS} "
            f"| Train: {train_loss:.6f} "
            f"| Val: {val_loss:.6f}",
            flush=True
        )

        if val_loss < best_loss:

            best_loss = val_loss

            best_state = copy.deepcopy(
                model.state_dict()
            )

            best_epoch = epoch

            waiting = 0

        else:

            waiting += 1

            if waiting >= PATIENCE:

                print("Early stopping activated.")
                break

    training_time = time.perf_counter() - start

    model.load_state_dict(best_state)

    torch.save(
        best_state,
        ROOT / "models" / f"{name}.pt"
    )

    pd.DataFrame(history).to_csv(
        ROOT / "results" / f"{name}_training_history.csv",
        index=False
    )

    return model, training_time, best_epoch


# ----------------------------------------
# EVALUATION FUNCTION
# ----------------------------------------

def evaluate(name, model, training_time, best_epoch):

    model.eval()

    actual = y_test.numpy() * scale

    with torch.inference_mode():

        # Warm-up
        for _ in range(5):
            model(X_test[:1])

        timings = []

        # Single-sequence CPU inference latency
        for i in range(len(X_test)):

            start = time.perf_counter()

            model(X_test[i:i+1])

            timings.append(
                time.perf_counter() - start
            )

        predictions = model(X_test).numpy() * scale

    predictions = np.maximum(predictions, 0)

    errors = predictions - actual

    mae = np.mean(np.abs(errors))
    mse = np.mean(errors ** 2)
    rmse = np.sqrt(mse)

    total_mae = np.mean(
        np.abs(
            predictions.sum(axis=1)
            - actual.sum(axis=1)
        )
    )

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    result = {
        "model": name,
        "test_samples": len(actual),
        "MAE": float(mae),
        "MSE": float(mse),
        "RMSE": float(rmse),
        "total_crowd_MAE": float(total_mae),
        "training_time_seconds": training_time,
        "inference_latency_ms": np.mean(timings) * 1000,
        "trainable_parameters": parameters,
        "best_epoch": best_epoch
    }

    prediction_df = pd.DataFrame({
        "target_frame": np.arange(1641, 1826)
    })

    zone_metrics = []

    for i, zone in enumerate(["A", "B", "C", "D"]):

        prediction_df[f"actual_Zone_{zone}"] = actual[:, i]

        prediction_df[f"predicted_Zone_{zone}"] = predictions[:, i]

        zone_metrics.append({
            "model": name,
            "zone": zone,
            "MAE": np.mean(np.abs(errors[:, i])),
            "RMSE": np.sqrt(np.mean(errors[:, i] ** 2))
        })

    prediction_df["actual_total"] = actual.sum(axis=1)

    prediction_df["predicted_total"] = predictions.sum(axis=1)

    prediction_df.to_csv(
        ROOT / "results" / f"{name}_predictions.csv",
        index=False
    )

    print("\n", name, "RESULTS")

    for key, value in result.items():
        print(key, ":", value)

    return result, zone_metrics


# ----------------------------------------
# RUN ALL EXPERIMENTS
# ----------------------------------------

results = []
all_zone_metrics = []

models = [
    ("Persistence", Persistence()),
    ("LSTM", LSTMModel()),
    ("ConvLSTM", ConvLSTMModel())
]

for name, model in models:

    if name == "Persistence":

        training_time = 0.0
        best_epoch = 0

    else:

        model, training_time, best_epoch = train_model(
            name, model
        )

    result, zone_metrics = evaluate(
        name,
        model,
        training_time,
        best_epoch
    )

    results.append(result)
    all_zone_metrics.extend(zone_metrics)

    pd.DataFrame(results).to_csv(
        ROOT / "results/forecasting_comparison.csv",
        index=False
    )

    pd.DataFrame(all_zone_metrics).to_csv(
        ROOT / "results/zone_wise_comparison.csv",
        index=False
    )

comparison = pd.DataFrame(results)

print("\n" + "=" * 70)

print("FORECASTING MODEL COMPARISON COMPLETED")

print("=" * 70)

print(comparison.to_string(index=False))

print("\nLowest test MAE:")

print(comparison.loc[
    comparison["MAE"].idxmin(), "model"
])

print("\nLowest test RMSE:")

print(comparison.loc[
    comparison["RMSE"].idxmin(), "model"
])

print("\nAll results saved successfully.")

