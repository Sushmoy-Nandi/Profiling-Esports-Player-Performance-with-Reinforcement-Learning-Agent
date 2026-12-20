"""Estimate player timing parameters with statistical baselines."""

from statistics import NormalDist

import numpy as np

from .features import timing_targets
from .simulate import BIAS_RANGE_MS, SD_RANGE_MS


def gaussian_grid(hit_window_ms):
    """Return candidate (bias, SD) pairs and their hit, early, late probabilities."""
    biases = np.arange(BIAS_RANGE_MS[0], BIAS_RANGE_MS[1] + 1)
    deviations = np.arange(SD_RANGE_MS[0], SD_RANGE_MS[1] + 1)
    bias, sd = np.meshgrid(biases, deviations)
    bias, sd = bias.ravel(), sd.ravel()
    cdf = np.vectorize(NormalDist().cdf)
    early = cdf((-hit_window_ms - bias) / sd)
    late = cdf((bias - hit_window_ms) / sd)
    probabilities = np.column_stack((1 - (early + late), early, late))
    return np.column_stack((bias, sd)), probabilities


def fit_rates(rates, trials, grid, probabilities):
    """Use binomial likelihood for hit rate or multinomial likelihood for three rates."""
    hit_only = rates.shape[1] == 1
    if hit_only:
        hits = np.rint(rates * trials)
        counts = np.column_stack((hits, trials - hits))
        probabilities = np.column_stack((probabilities[:, 0], probabilities[:, 1:].sum(axis=1)))
    else:
        counts = np.rint(rates * trials)

    unique_counts, inverse = np.unique(counts, axis=0, return_inverse=True)
    log_prob = np.log(np.maximum(probabilities, np.finfo(float).tiny))
    scores = unique_counts @ log_prob.T
    if not hit_only:
        return grid[scores.argmax(axis=1)][inverse]

    # Mirrored biases give identical hit rates. Average over the uniform grid.
    scores -= scores.max(axis=1, keepdims=True)
    weights = np.exp(scores)
    estimates = (weights @ grid) / weights.sum(axis=1, keepdims=True)
    return estimates[inverse]


def fit_offsets(offsets_ms):
    """Estimate bias and within-player variability from all taps, including misses."""
    return np.column_stack((offsets_ms.mean(axis=1), offsets_ms.std(axis=1, ddof=1)))


def baseline_predictions(data, mask):
    """Fit the statistical estimators for a selected group of players."""
    train_targets = timing_targets(data, data["split"] == "train")
    offsets = data["offsets_ms"][mask]
    grid, probabilities = gaussian_grid(data["hit_window_ms"])
    predictions = {"train_median": np.median(train_targets, axis=0)}
    for key in ("hit_rate", "grouped_rates"):
        predictions[key] = fit_rates(data[key][mask], offsets.shape[1], grid, probabilities)
    predictions["offsets_ms"] = fit_offsets(offsets)
    return predictions


def recovery_errors(targets, estimates):
    errors = estimates - targets
    mae = np.abs(errors).mean(axis=0)
    rmse = np.sqrt((errors ** 2).mean(axis=0))
    return (*mae, *rmse)


def validation_results(data):
    """Measure per-parameter errors for the same validation players in each row."""
    validation = data["split"] == "validation"
    targets = timing_targets(data, validation)
    return [
        (name, len(targets), *recovery_errors(targets, estimates))
        for name, estimates in baseline_predictions(data, validation).items()
    ]
