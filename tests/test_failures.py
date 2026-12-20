"""Checks for the offline decision-error analysis."""
import unittest

import pandas as pd

from esports_profiling.rl.failures import analyze


def example():
    # The first observed gap is exactly on the inclusive boundary after rounding.
    pairs = [(3.000000000001, 1, 5, 1, "tie", "preview", 0),
             (6, 1, 3, 1, "preview", "tie", 2.5),
             (1, 5, 4, 1, "wide", "preview", 4)]
    return pd.DataFrame([
        dict(player="q", profile=1, seed=i, repeat=0, method=method, baseline_pct=65,
             actual_preview=a, actual_wide=b, pred_preview=x, pred_wide=y,
             winner=w, choice=c, regret_pp=r)
        for method in ["timing", "hit"] for i, (a, b, x, y, w, c, r) in enumerate(pairs)
    ])


class FailureTests(unittest.TestCase):
    def test_relabels_both_axes_and_keeps_empty_classes(self):
        matrix, cases, sweep = analyze(example().sample(frac=1, random_state=3), 2)
        self.assertEqual(matrix.values.tolist(), [[0, 1, 0], [1, 0, 0], [1, 0, 0]])
        self.assertEqual(cases.failure.tolist(), ["opposite", "forecast_tie", "observed_tie"])
        timing = sweep[sweep.method == "timing"].set_index("tie_pp")
        self.assertEqual(timing.index.tolist(), [0, 1, 2, 3, 4])
        self.assertAlmostEqual(timing.loc[0, "agreement_pct"], 200 / 3)
        self.assertEqual(timing.loc[2, "agreement_pct"], 0)
        self.assertAlmostEqual(timing.loc[2, "mean_regret_pp"], 6.5 / 3)

    def test_rejects_misaligned_duplicate_or_inconsistent_runs(self):
        data = example()
        for bad in [data.iloc[1:], pd.concat([data, data]), data.assign(choice="tie"),
                    data.assign(actual_wide=float("nan"))]:
            with self.subTest(size=len(bad)), self.assertRaises(ValueError):
                analyze(bad, 2)
