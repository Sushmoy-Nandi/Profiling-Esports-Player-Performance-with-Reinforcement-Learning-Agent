import unittest
from unittest.mock import Mock

import numpy as np

from esports_profiling.rl.env import Observation, RhythmEnv


def make_env(**changes):
    config = dict(seed=42, player_id="A", cue_reliability=0.65, motor_sd_ms=12,
                  preview_ms=120, window_ms=50)
    return RhythmEnv(**{**config, **changes})


class RhythmEnvTests(unittest.TestCase):
    def test_wait_accumulates_evidence_and_hides_simulator_state(self):
        env = make_env(seed=0)
        state = env.reset()
        self.assertEqual(state._fields, ("remaining_ms", "evidence", "window_ms"))
        self.assertEqual(state, Observation(120, -1, 50))
        self.assertEqual(env.step("wait"), (Observation(100, 0, 50), 0, False))
        self.assertEqual(env.step("wait"), (Observation(80, 1, 50), 0, False))
        self.assertIsNone(env.gameplay)
        self.assertIsNone(env.internals)
        self.assertEqual(env.step("right"), (None, 1, True))
        self.assertEqual(set(env.gameplay) & set(env.internals), {"player_id", "note_id"})
        self.assertAlmostEqual(env.gameplay["offset_ms"], env.internals["delay_ms"] - 80)
        env.reset()
        self.assertIsNone(env.gameplay)
        self.assertIsNone(env.internals)

    def test_inclusive_edges_and_wrong_lane(self):
        env = make_env(known_lane=True)
        env._motor = Mock()
        for delay, expected in [(69.9, 0), (70, 1), (170, 1), (170.1, 0)]:
            state = env.reset()
            key = "right" if state.evidence > 0 else "left"
            env._motor.lognormal.return_value = delay
            self.assertEqual(env.step(key), (None, expected, True))
            self.assertEqual(env.gameplay["offset_ms"], delay - 120)

        state = env.reset()
        wrong = "left" if state.evidence > 0 else "right"
        env._motor.lognormal.return_value = 115
        self.assertEqual(env.step(wrong), (None, 0, True))
        self.assertEqual(env.gameplay["key"], wrong)
        self.assertEqual(env.gameplay["offset_ms"], -5)
        self.assertFalse(env.gameplay["omission"])

    def test_expiry_is_an_omission_even_on_exact_deadline(self):
        for window in (40, 50):
            env = make_env(window_ms=window)
            env.reset()
            steps = (120 + window + 19) // 20
            for _ in range(steps - 1):
                self.assertEqual(env.step("wait")[1:], (0, False))
            self.assertEqual(env.step("wait"), (None, 0, True))
            self.assertTrue(env.gameplay["omission"])
            self.assertIsNone(env.gameplay["key"])
            self.assertIsNone(env.gameplay["offset_ms"])
            self.assertIsNone(env.internals["delay_ms"])
            with self.assertRaises(RuntimeError):
                env.step("left")

    def test_seed_reproduces_notes_and_waits_do_not_resample_targets(self):
        a, b, slower = make_env(), make_env(), make_env()
        for note in range(1, 31):
            self.assertEqual(a.reset(), b.reset())
            slower.reset()
            slower.step("wait")
            for env in (a, b, slower):
                env.step("left")
            self.assertEqual(a.gameplay["note_id"], note)
            self.assertEqual(a.gameplay, b.gameplay)
            self.assertEqual(a.internals, b.internals)
            self.assertEqual(a.gameplay["target"], slower.gameplay["target"])
            self.assertEqual(a.internals["delay_ms"], slower.internals["delay_ms"])

    def test_chance_cues_known_lane_and_motor_distribution(self):
        for known, p, expected in [(False, 0.5, 0.5), (False, 0.65, 0.65), (True, 0.5, 1)]:
            env = make_env(known_lane=known, cue_reliability=p, motor_sd_ms=60)
            correct = right = 0
            delays = []
            for _ in range(10000):
                state = env.reset()
                key = "right" if state.evidence > 0 else "left"
                env.step(key)
                correct += key == env.gameplay["target"]
                right += env.gameplay["target"] == "right"
                delays.append(env.internals["delay_ms"])
            self.assertAlmostEqual(correct / len(delays), expected, delta=0 if known else 0.02)
            self.assertAlmostEqual(right / len(delays), 0.5, delta=0.02)
            self.assertGreater(min(delays), 0)
            self.assertAlmostEqual(np.mean(delays), 100, delta=3)
            self.assertAlmostEqual(np.std(delays), 60, delta=4)

    def test_invalid_settings_and_actions(self):
        for changes in (dict(cue_reliability=1.1), dict(motor_sd_ms=float("nan")),
                        dict(preview_ms=0), dict(window_ms=-5), dict(known_lane="false")):
            with self.assertRaises(ValueError):
                make_env(**changes)
        env = make_env()
        with self.assertRaises(RuntimeError):
            env.step("wait")
        env.reset()
        with self.assertRaises(ValueError):
            env.step("both")
