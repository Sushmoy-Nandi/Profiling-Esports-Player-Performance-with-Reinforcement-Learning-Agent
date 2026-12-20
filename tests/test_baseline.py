import unittest

import numpy as np

from esports_profiling.baseline import fit_offsets, fit_rates, gaussian_grid
from esports_profiling.features import timing_features


class TimingTests(unittest.TestCase):
    def test_window_includes_edges_and_offsets_include_misses(self):
        offsets = np.array([[-60, -50, 0, 50, 60]])
        features = timing_features(offsets, 50)
        np.testing.assert_allclose(features["grouped_rates"], [[0.6, 0.2, 0.2]])
        np.testing.assert_allclose(features["hit_rate"], [[0.6]])
        np.testing.assert_allclose(fit_offsets(offsets), [[0, np.sqrt(3050)]])

    def test_mirrored_players_need_miss_direction(self):
        grid, probabilities = gaussian_grid(50)
        rates = np.array([[0.5, 0.49, 0.01], [0.5, 0.01, 0.49]])
        grouped = fit_rates(rates, 100, grid, probabilities)
        self.assertLess(grouped[0, 0], 0)
        np.testing.assert_equal(grouped[1], grouped[0] * [-1, 1])
        hit_only = fit_rates(rates[:, :1], 100, grid, probabilities)
        np.testing.assert_allclose(hit_only[:, 0], 0, atol=1e-10)
        np.testing.assert_equal(hit_only[0], hit_only[1])
