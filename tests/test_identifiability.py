"""Checks for the equal-budget calibration comparison."""
import unittest
from unittest.mock import patch

import numpy as np

from esports_profiling.rl.identifiability import designs, noisy_block, noisy_reliability
from esports_profiling.rl.infer import features, neighborhoods


class IdentifiabilityTests(unittest.TestCase):
    def test_budget_and_original_calibration_parity(self):
        offset = np.zeros((2, 100))
        wrong = np.zeros_like(offset, dtype=bool)
        control = np.full((2, 20), -2.0)
        noisy = np.full((2, 20), 3.0)
        errors = np.zeros_like(noisy, dtype=bool)
        before = designs(offset, wrong, control, noisy, errors)
        original = features(offset, wrong, control, 100)
        np.testing.assert_equal(before["gameplay"], original["timing"])
        np.testing.assert_equal(before["known"], original["mixed"])

        wrong[:, 80:] = True
        after = designs(offset, wrong, control, noisy, errors)
        for key in ("known", "noisy", "combined"):
            np.testing.assert_equal(before[key], after[key])
        wrong[:, 60:80] = True
        after = designs(offset, wrong, control, noisy, errors)
        np.testing.assert_equal(before["combined"], after["combined"])
        self.assertEqual(after["known"][0, 1], .25)
        self.assertEqual(after["noisy"][0, 1], .25)
        errors[0] = True
        after = designs(offset, wrong, control, noisy, errors)
        np.testing.assert_equal(after["noisy"][:, -9:], after["combined"][:, -9:])
        np.testing.assert_equal(after["combined"][:, -13:-9], before["known"][:, -4:])
        self.assertEqual(after["combined"][0, -8], 1)
        with self.assertRaises(ValueError):
            designs(offset, wrong, control, noisy[:, :-1], errors)

    def test_probe_reuses_frozen_actions_and_preserves_row_order(self):
        self.assertAlmostEqual(noisy_reliability(.5), .5)
        self.assertAlmostEqual(noisy_reliability(.75), .65)
        data = dict(profile=[7, 2], seed=[13, 10], offset=np.zeros((2, 3, 100)),
                    cue_reliability=[.75, .55], motor_sd_ms=[30, 20])
        press = {(120, sign, 50): "right" for sign in (-1, 1)}
        with patch("esports_profiling.rl.identifiability.policies",
                   return_value={(2, 10): {}, (7, 13): press}):
            taps, errors = noisy_block(data)
            again, _ = noisy_block(data)
        np.testing.assert_equal(taps, again)
        self.assertEqual(errors.shape, (6, 20))
        self.assertTrue(np.isfinite(taps[:3]).all())
        self.assertTrue(np.isnan(taps[3:]).all())

    def test_joint_abc_keeps_pairs_and_all_ties_at_cutoff(self):
        x = np.array([[0.], [0.], [1.]])
        y = np.array([[60., 50.], [90., 10.], [80., 40.]])
        _, accepted = next(neighborhoods(x, y, x[:1]))
        np.testing.assert_equal(accepted, y[:2])
