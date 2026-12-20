from copy import deepcopy
from pathlib import Path
import tomllib
import unittest

import numpy as np

from esports_profiling.rl.adapt import develop
from esports_profiling.rl.validate_adaptation import decide, freeze, readiness, validate


class GateTests(unittest.TestCase):
    def setUp(self):
        self.config = tomllib.loads(Path("configs/rl.toml").read_text())
        self.orders = list("AB"*15)
        self.y = np.tile([12., 6.], (30, 1))
        self.pred = dict(v1=self.y+3, active=self.y+2, hit_only=self.y+2, candidate=self.y+1)

    def gate(self):
        return decide(self.y, self.pred, self.orders, self.config)

    def test_wait_without_scoring(self):
        for orders in [self.orders[:-1], list("A"*21+"B"*9)]:
            verdict = decide(None, {}, orders, self.config)
            self.assertEqual(verdict["decision"], "WAIT")
            self.assertNotIn("metrics", verdict)
        self.config["promotion"]["powered_minimum"] = 31
        self.assertEqual(readiness(self.orders, self.config)["minimum"], 31)

    def test_pass_at_minimum_and_paired_interval(self):
        self.pred["candidate"][::2] = self.y[::2] + [0, 2]
        self.pred["candidate"][1::2] = self.y[1::2] + [2, 0]
        result = self.gate()
        self.assertEqual(result["decision"], "ACTIVATE")
        self.assertEqual(result["draws"], 2000)
        self.assertEqual(result["interval_pp"], [1., 1.])
        self.assertEqual(result["by_order"]["A"]["candidate"]["wide_mae_pp"], 2)
        self.assertTrue(all(result["checks"].values()))

    def test_uncertain_and_rmse(self):
        self.pred["active"] = self.y+10
        self.pred["candidate"][:15] = self.y[:15]
        self.pred["candidate"][15:] = self.y[15:]+16
        result = self.gate()
        self.assertTrue(result["checks"]["mae_improvement"])
        self.assertIn("positive_lower_bound", result["failed"])
        self.assertIn("rmse", result["failed"])
        self.assertEqual(result["decision"], "KEEP")

    def test_comparators_condition_and_order(self):
        self.pred["hit_only"] = self.pred["v1"] = self.y
        self.pred["candidate"] = self.y + [0, 3]
        self.assertTrue({"hit_only", "v1", "wide_mae_pp", "mae_improvement"} <= set(self.gate()["failed"]))
        self.pred["candidate"] = self.y + [3, 0]
        self.assertIn("preview_mae_pp", self.gate()["failed"])
        self.pred["candidate"][::2] = self.y[::2]+4
        self.assertIn("order_A", self.gate()["failed"])

    def test_tie_boundary_and_regret(self):
        self.pred["candidate"] = self.y+[-2, 2]
        verdict = self.gate()
        self.assertIn("agreement", verdict["failed"])
        self.assertIn("regret", verdict["failed"])
        self.assertEqual(verdict["metrics"]["candidate"]["regret_pp"], 3)

    def test_nonfinite_and_bad_shapes(self):
        for value in (np.nan, np.inf, 999., np.zeros((1, 2))):
            self.pred["candidate"] = np.full_like(self.y, value) if np.isscalar(value) else value
            with self.assertRaises(ValueError):
                self.gate()


class FrozenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = tomllib.loads(Path("configs/rl.toml").read_text())
        cls.train = ([str(i) for i in range(40)], np.arange(40)+30, np.tile([9., 5.], (40, 1)),
                     np.tile([12., 8.], (40, 1)), [True]*40, [0]*40)
        model, _ = develop(*cls.train[:5], cls.config, "base", "human")
        cls.bundle = freeze(model, cls.train, cls.config, "base")
        cls.test = ([str(i+40) for i in range(30)], np.arange(30)+30, np.tile([9., 5.], (30, 1)),
                    np.tile([12., 8.], (30, 1)), [True]*30, [0]*30)

    def check(self, **changes):
        args = dict(frozen=self.bundle, development_ids=self.train[0], evaluation=self.test,
                    orders=list("AB"*15), config=self.config, base_hash="base", tests_passed=True, source="human")
        return validate(**(args | changes))

    def test_new_players_and_frozen_controls(self):
        result = self.check()
        self.assertEqual(result["decision"], "ACTIVATE")
        self.assertAlmostEqual(result["metrics"]["hit_only"]["mae_pp"], 0)
        self.assertEqual(self.check(tests_passed=False)["decision"], "KEEP")
        active = deepcopy(self.bundle)
        active["active"] = active["candidate"]
        self.assertEqual(self.check(frozen=active)["decision"], "KEEP")
        dry = deepcopy(self.bundle)
        dry["candidate"]["source"] = "synthetic"
        self.assertEqual(self.check(frozen=dry, source="synthetic")["decision"], "DRY_RUN")

    def test_stale_consent_ids_weights_and_rules(self):
        overlap = deepcopy(self.test)
        overlap[0][0] = self.train[0][0]
        repeated = deepcopy(self.test)
        repeated[0][0] = repeated[0][1]
        for change in (dict(base_hash="different"), dict(source="synthetic"),
                       dict(development_ids=self.train[0][:-1]), dict(config={}),
                       dict(evaluation=overlap), dict(evaluation=repeated)):
            with self.assertRaises(ValueError):
                self.check(**change)
