"""Prepare telemetry features and split data by simulated player."""

import numpy as np


def timing_targets(data, mask):
    """Use the same output order for every estimator and metric."""
    return np.column_stack((data["bias_ms"][mask], data["variability_ms"][mask]))


def split_players(players, rng):
    """Assign whole rows of trials to train, validation and test (80/10/10)."""
    if players < 10:
        raise ValueError("Use at least 10 players for the 80/10/10 split.")
    order = rng.permutation(players)
    split = np.full(players, "train", dtype="U10")
    split[order[8 * players // 10 : 9 * players // 10]] = "validation"
    split[order[9 * players // 10 :]] = "test"
    return split


def timing_features(offsets_ms, hit_window_ms):
    """Return three aligned inputs. Both edges of the hit window count as hits."""
    if not np.isfinite(hit_window_ms) or hit_window_ms <= 0:
        raise ValueError("The hit window must be positive and finite.")
    early = (offsets_ms < -hit_window_ms).sum(axis=1)
    late = (offsets_ms > hit_window_ms).sum(axis=1)
    trials = offsets_ms.shape[1]
    hits = trials - early - late
    rates = np.column_stack((hits, early, late)) / trials
    return {"hit_rate": rates[:, :1], "grouped_rates": rates, "offsets_ms": offsets_ms}
