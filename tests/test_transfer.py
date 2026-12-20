import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from esports_profiling.rl.evaluate import comparison, forecast, forward, gains, score, summarize


CONDITIONS = {"standard": (120, 50), "preview": (300, 50), "wide": (120, 75)}


class TransferTests(unittest.TestCase):
    def test_simulated_gain_uses_own_baseline_in_percentage_points(self):
        np.testing.assert_allclose(gains([0.7, 0.85, 0.69]), [15, -1])
        np.testing.assert_allclose(forward(0.65, 12, CONDITIONS), [13.805, 2.666], atol=0.002)
        np.testing.assert_allclose(forward(0.88, 60, CONDITIONS), [2.927, 13.198], atol=0.002)

    def test_ties_and_regret_include_both_directions(self):
        actual = np.array([[10., 3], [1, 6], [5, 3], [3, 5], [4, 12]])
        predicted = np.array([[1., 8], [9, 4], [3, 5], [5 + 1e-14, 3], [2, 6]])
        best, pick, loss = comparison(predicted, actual, 2)
        np.testing.assert_equal(best, ["preview", "wide", "tie", "tie", "wide"])
        np.testing.assert_equal(pick, ["wide", "preview", "tie", "tie", "wide"])
        np.testing.assert_equal(loss, [7, 5, 1, 1, 0])

    def test_same_score_forecasts_only_use_baseline_telemetry(self):
        checkpoint = {"calibration": "timing", "models": {"100_hit": 1, "100_timing": 9}}
        taps = np.zeros((2, 100))
        wrong = np.zeros_like(taps, dtype=bool)
        wrong[0, :30] = True
        taps[1, :30] = 75

        def mock_mlp(x, columns):
            self.assertEqual(x.shape, (2, columns))
            return np.column_stack((np.full(2, 70), 20 + x[:, -1].numpy()))

        with patch("esports_profiling.evaluate.predict", side_effect=mock_mlp):
            result = forecast(taps, wrong, checkpoint, CONDITIONS, [4., 3.])
        self.assertEqual(result.hit_preview.nunique(), 1)
        self.assertEqual(result.timing_preview.nunique(), 2)
        self.assertTrue(result.baseline_pct.eq(70).all())

    def test_every_player_required_and_bootstrap_groups_repeats(self):
        forecasts = pd.DataFrame(dict(player="q", profile=[1, 1, 1, 2], seed=[1, 1, 1, 2],
                                      repeat=[0, 1, 2, 0], baseline_pct=70))
        for method in ("population", "hit", "timing"):
            forecasts[method + "_preview"] = 6.
            forecasts[method + "_wide"] = 3.
        actual = pd.DataFrame(dict(player="q", profile=[1, 2], seed=[1, 2], fresh_pct=69,
                                   actual_preview=[8., 0.], actual_wide=[3., 3.]))
        with self.assertRaises(ValueError):
            score(forecasts, actual.iloc[:1], 2)
        results = score(forecasts, actual, 2)
        summary = summarize(results, dict(seed=123, bootstrap_draws=500))
        mae = summary.query("method == 'timing' and metric == 'preview_mae_pp'").iloc[0]
        self.assertEqual(mae["mean"], 4)
        self.assertTrue(summary[summary.method == "timing_minus_hit"][["low", "high"]].eq(0).all().all())
