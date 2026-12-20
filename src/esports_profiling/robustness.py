"""Compare trial budgets and scoring windows on the same synthetic players."""

import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .evaluate import score_models
from .features import timing_features
from .train import DATASET, train_model


TRIALS = (25, 50, 100)
WINDOWS_MS = (25, 50, 75)


def run_sweep(data, settings):
    if data["offsets_ms"].shape[1] < max(TRIALS):
        raise ValueError("Generate at least 100 trials per player before running the sweep.")
    if len(np.unique(data["player_id"])) != len(data["split"]):
        raise ValueError("Expected a single row per player across all splits.")

    results = []
    for trials in TRIALS:
        offsets = data["offsets_ms"][:, :trials]
        # The window only changes the scores. Every window sees identical signed taps.
        print(f"Training on {trials} trials per player")
        offset_model = train_model({**data, "offsets_ms": offsets}, "offsets_ms", **settings)
        for window in WINDOWS_MS:
            print(f"Hit window ±{window} ms")
            sample = {**data, **timing_features(offsets, window), "hit_window_ms": window}
            models = {
                "offsets_ms": offset_model,
                "hit_rate": train_model(sample, "hit_rate", **settings),
                "grouped_rates": train_model(sample, "grouped_rates", **settings),
            }
            scores, _, _ = score_models(sample, models)
            results.append(scores.assign(trials=trials, hit_window_ms=window))
    return pd.concat(results, ignore_index=True)


def main():
    torch.set_num_threads(1)
    settings = tomllib.loads(Path("configs/base.toml").read_text(encoding="utf-8"))["training"]
    with np.load(DATASET) as archive:
        results = run_sweep(dict(archive), settings)
    output = Path("artifacts/metrics/robustness.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output, index=False)
    print(f"Saved {len(results)} rows to {output}")


if __name__ == "__main__":
    main()
