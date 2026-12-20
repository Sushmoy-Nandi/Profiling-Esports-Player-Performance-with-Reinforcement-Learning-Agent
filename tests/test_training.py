import unittest

import numpy as np
import torch

from esports_profiling.simulate import simulate
from esports_profiling.train import train_model


class TrainingTests(unittest.TestCase):
    def test_test_players_cannot_affect_training(self):
        data = simulate(seed=3, players=50, trials=10, hit_window_ms=50)
        settings = dict(seed=5, batch_size=16, learning_rate=0.003, epochs=3, patience=2)
        original = train_model(data, "offsets_ms", **settings)
        for key in ("offsets_ms", "bias_ms", "variability_ms"):
            data[key][data["split"] == "test"] = np.nan
        changed = train_model(data, "offsets_ms", **settings)
        torch.testing.assert_close(original, changed)
