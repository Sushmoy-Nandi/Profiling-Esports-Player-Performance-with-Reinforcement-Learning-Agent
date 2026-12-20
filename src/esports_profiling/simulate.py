"""Generate rhythm-game trials with known player timing parameters."""

import numpy as np

from .features import split_players, timing_features

BIAS_RANGE_MS = (-90, 90)
SD_RANGE_MS = (15, 80)


def simulate(*, seed, players, trials, hit_window_ms):
    """Draw independent player parameters, then Gaussian tap offsets in ms."""
    if trials < 2:
        raise ValueError("At least two trials are needed for the sample standard deviation.")
    rng = np.random.default_rng(seed)
    bias = rng.uniform(*BIAS_RANGE_MS, size=players)
    variability = rng.uniform(*SD_RANGE_MS, size=players)
    split = split_players(players, rng)
    offsets = rng.normal(bias[:, None], variability[:, None], size=(players, trials))
    return {
        "player_id": np.arange(1, players + 1),
        "split": split,
        "bias_ms": bias,
        "variability_ms": variability,
        "hit_window_ms": hit_window_ms,
        **timing_features(offsets, hit_window_ms),
    }
