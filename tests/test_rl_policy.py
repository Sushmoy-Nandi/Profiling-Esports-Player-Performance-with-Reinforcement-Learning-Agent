import unittest

from esports_profiling.rl.agent import greedy, rule, train
from esports_profiling.rl.env import Observation, RhythmEnv
from esports_profiling.rl.oracle import solve


class PolicyTests(unittest.TestCase):
    def test_oracle_reproduces_reference_and_bounds_rules(self):
        for p, sd, rates in [(0.65, 12, (71.46, 85.26, 74.12)),
                             (0.88, 60, (71.48, 74.41, 84.68))]:
            for (preview, window), rate in zip([(120, 50), (300, 50), (120, 75)], rates):
                args = (p, sd, preview, window)
                score, actions = solve(*args)
                self.assertAlmostEqual(score * 100, rate, places=2)
                self.assertEqual(score, solve(*args, actions.__getitem__)[0])
                self.assertLessEqual(solve(*args, rule)[0], score)

    def test_oracle_averages_both_first_cues(self):
        args = (0.95, 10, 100, 50)
        fixed_right = solve(*args, lambda state: "right")[0]
        self.assertAlmostEqual(fixed_right, 0.5, places=3)
        self.assertEqual(solve(*args, lambda state: "wait")[0], 0)
        self.assertLessEqual(solve(0.5, 10, 300, 50)[0], 0.5)

    def test_rule_and_deadline(self):
        self.assertEqual(rule(Observation(120, 1, 50)), "wait")
        self.assertEqual(rule(Observation(100, -1, 50)), "left")
        self.assertEqual(rule(Observation(100, 1, 50), 2, 80, 120), "wait")
        self.assertEqual(rule(Observation(80, 1, 50), 2, 80, 120), "right")

    def test_reward_learning_reproducible_and_frozen_at_evaluation(self):
        def fit():
            env = RhythmEnv(seed=2, player_id="test", cue_reliability=0.95,
                            motor_sd_ms=10, preview_ms=120, window_ms=50)
            return train([env], 3000, 7)

        table, counts, history = fit()
        self.assertEqual((table, counts, history), fit())
        self.assertEqual(history[-1][0], 3000)
        self.assertEqual(sum(sum(v) for s, v in counts.items() if s.remaining_ms == 120), 3000)
        before = {s: values.copy() for s, values in table.items()}
        score, _ = solve(0.95, 10, 120, 50, lambda s: greedy(table, s))
        self.assertGreater(score, 0.9)
        self.assertEqual(table, before)
