"""Evaluate parameter recovery on held-out simulated players."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .baseline import baseline_predictions, recovery_errors
from .features import timing_targets
from .model import INPUTS, input_tensor, make_mlp
from .train import CHECKPOINT, DATASET


@torch.inference_mode()
def predict(x, checkpoint):
    model = make_mlp(x.shape[1])
    model.load_state_dict(checkpoint["state"])
    model.eval()
    normalized = (x - checkpoint["x_mean"]) / checkpoint["x_scale"]
    outputs = model(normalized) * checkpoint["y_scale"] + checkpoint["y_mean"]
    return outputs.numpy()


def evaluate(root=Path(".")):
    """Score all models on the saved test split and return aligned plot data."""
    checkpoint = torch.load(root / CHECKPOINT, map_location="cpu", weights_only=True)
    dataset = root / DATASET
    if sha256(dataset.read_bytes()).hexdigest() != checkpoint["dataset_sha256"]:
        raise ValueError("The simulated data changed. Retrain before comparing models.")
    with np.load(dataset) as archive:
        data = dict(archive)
    scores, targets, predictions = score_models(data, checkpoint["models"])
    output = root / "artifacts/metrics/parameter_recovery.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(output, index=False)
    return scores, targets, predictions


def score_models(data, models):
    """Compare all estimators on the same held-out players."""
    test = data["split"] == "test"
    targets = timing_targets(data, test)
    baselines = baseline_predictions(data, test)
    predictions = {("none", "train_median"): baselines["train_median"]}
    for key in INPUTS:
        predictions[key, "baseline"] = baselines[key]
        predictions[key, "MLP"] = predict(input_tensor(data, key, test), models[key])

    scores = pd.DataFrame(
        [(key, method, len(targets), *recovery_errors(targets, estimates))
         for (key, method), estimates in predictions.items()],
        columns=["input", "method", "players", "bias_mae_ms", "variability_mae_ms",
                 "bias_rmse_ms", "variability_rmse_ms"],
    )
    return scores, targets, predictions


if __name__ == "__main__":
    scores, _, _ = evaluate()
    print(scores.round(2).to_string(index=False))
