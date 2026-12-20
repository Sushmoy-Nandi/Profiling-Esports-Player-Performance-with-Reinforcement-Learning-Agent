import unittest

import numpy as np

from esports_profiling.rl.infer import bootstrap_difference, events, features, neighbors, prepare, timing, uncertain
from esports_profiling.rl.rollouts import profiles


class RecoveryTests(unittest.TestCase):
    def test_disjoint_interior_profiles_and_no_policy_leakage(self):
        grid = list(profiles(7, 2027))
        self.assertEqual(len({(p, sd) for _, p, sd in grid}), 121)
        self.assertEqual(grid, list(profiles(7, 2027)))
        for split, n in [("train", 49), ("validation", 36), ("test", 36)]:
            self.assertEqual(sum(s == split for s, _, _ in grid), n)
        data = dict(profile=[0, 0, 1, 2], seed=[1, 2, 3, 4],
                    split=["train", "train", "validation", "test"],
                    cue_reliability=[0.6, 0.6, 0.7, 0.8], motor_sd_ms=[20, 20, 30, 40])
        data.update({k: np.zeros((4, 2, 100)) for k in ("wrong", "offset", "control")})
        rows, _ = prepare(data)
        self.assertEqual(rows.profile.tolist(), [0, 0, 0, 0, 1, 1, 2, 2])
        data["split"][1] = "test"
        with self.assertRaises(ValueError):
            prepare(data)

    def test_wrong_lane_overlaps_timing_and_omissions_use_all_attempts(self):
        taps = np.array([[-51, -50, 0, 50, 51, np.nan]])
        wrong = np.array([[True, False, True, False, False, False]])
        np.testing.assert_allclose(events(taps, wrong) * 6, [[2, 2, 1, 1, 1]])
        np.testing.assert_equal(timing(np.full((1, 25), np.nan)), np.zeros((1, 4)))

    def test_equal_budgets_and_no_control_leakage(self):
        taps = np.zeros((1, 100))
        wrong = np.zeros_like(taps, dtype=bool)
        control = np.zeros((1, 20))
        original = features(taps, wrong, control, 25)
        taps[:, 25:] = control[:, 5:] = 300
        for name, values in features(taps, wrong, control, 25).items():
            np.testing.assert_equal(values, original[name])
        taps[:, 20:25] = 100
        changed = features(taps, wrong, control, 25)
        np.testing.assert_equal(changed["mixed"], original["mixed"])
        self.assertEqual(changed["hit"][0, 0], 0.8)
        control[:, :5] = 30
        changed = features(taps, wrong, control, 25)
        self.assertEqual(changed["mixed"][0, -3], 30)
        self.assertEqual(changed["timing"][0, -3], 0)

    def test_abc_accepts_tied_runs_and_ignores_constant_columns(self):
        x = np.array([[0., 1], [0., 1], [1., 1]])
        y = np.array([[60, 15], [80, 50], [90, 55]])
        near, posterior = neighbors(x, y, np.array([[0, 100]]))
        np.testing.assert_equal(near[0], [70, 32.5])
        np.testing.assert_equal(posterior[0, [0, 2]], [[60, 15], [80, 50]])

    def test_bootstrap_weights_profiles_equally(self):
        y = np.zeros((4, 2))
        first = np.array([[1, 2], [1, 2], [1, 2], [5, 8]])
        delta = bootstrap_difference(y, first, y, np.array([1, 1, 1, 2]))
        np.testing.assert_equal(delta, [[3, 1, 5], [5, 2, 8]])

    def test_half_range_ambiguity_includes_rounded_grid_edges(self):
        lower = np.array([[0.55 * 100, 10], [60, 10], [60, 10]])
        upper = np.array([[75, 20], [70, 35], [70, 34]])
        np.testing.assert_equal(uncertain(lower, upper), [True, True, False])
