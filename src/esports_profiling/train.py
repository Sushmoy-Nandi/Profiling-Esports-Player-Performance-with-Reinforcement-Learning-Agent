"""Train the model and save its checkpoints."""

import tomllib
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import mse_loss

from .features import timing_targets
from .model import INPUTS, input_tensor, make_mlp


DATASET = Path("data/synthetic/players.npz")
CHECKPOINT = Path("artifacts/checkpoints/timing_mlps.pt")


def train_model(data, key, **settings):
    train = data["split"] == "train"
    validation = data["split"] == "validation"
    x = input_tensor(data, key, train)
    x_val = input_tensor(data, key, validation)
    y = torch.as_tensor(timing_targets(data, train), dtype=torch.float32)
    y_val = torch.as_tensor(timing_targets(data, validation), dtype=torch.float32)
    return fit_mlp(x, y, x_val, y_val, key, **settings)


def fit_mlp(x, y, x_val, y_val, key, *, seed, batch_size, learning_rate, epochs, patience):
    """Fit a two-output regressor using only training and validation tensors."""
    torch.manual_seed(seed)
    x_mean, x_scale = x.mean(0), x.std(0).clamp_min(1e-6)
    y_mean, y_scale = y.mean(0), y.std(0).clamp_min(1e-6)
    x = (x - x_mean) / x_scale
    y = (y - y_mean) / y_scale
    x_val = (x_val - x_mean) / x_scale
    y_val = (y_val - y_mean) / y_scale

    model = make_mlp(x.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    best_loss = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        for indices in torch.randperm(len(x)).split(batch_size):
            optimizer.zero_grad()
            loss = mse_loss(model(x[indices]), y[indices])
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = mse_loss(model(x_val), y_val).item()
        if not np.isfinite(val_loss):
            raise ValueError(f"Non-finite validation loss for {key} at epoch {epoch}")
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
        elif epoch - best_epoch >= patience:
            break

    print(f"{key}   best epoch {best_epoch}   standardized validation MSE {best_loss:.5f}")
    return {
        "state": best_state, "epoch": best_epoch, "validation_mse": best_loss,
        "x_mean": x_mean, "x_scale": x_scale, "y_mean": y_mean, "y_scale": y_scale,
    }


def main():
    torch.set_num_threads(1)
    settings = tomllib.loads(Path("configs/base.toml").read_text(encoding="utf-8"))["training"]
    with np.load(DATASET) as archive:
        data = dict(archive)
    if len(np.unique(data["player_id"])) != len(data["split"]):
        raise ValueError("Expected one row per player across the three splits.")
    models = {key: train_model(data, key, **settings) for key in INPUTS}
    checkpoint = {"models": models, "dataset_sha256": sha256(DATASET.read_bytes()).hexdigest()}
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    temporary = CHECKPOINT.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(CHECKPOINT)


if __name__ == "__main__":
    main()
