import json
from pathlib import Path
import tomllib
import unittest

import numpy as np
import torch

from esports_profiling.rl.adapt import apply_candidate, develop, _fit, _folds, verify_version, version_id
from esports_profiling.rl.infer import CHECKPOINT
from esports_profiling.rl.pilot_report import score_session
from esports_profiling.rl.telemetry import timing_features
from scripts.train_adaptation import run
from test_pilot_report import synthetic_session, CONDITIONS


class AdaptationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = tomllib.loads(Path("configs/rl.toml").read_text())
        cls.model = torch.load(CHECKPOINT, weights_only=True, map_location="cpu")["models"]["100_timing"]
        cls.ids = [f"private-{i}" for i in range(40)]
        cls.hits = np.arange(40) + 35
        cls.v1 = np.full((40, 2), [10., 8.])
        cls.actual = cls.v1 + [4., -3.]
        cls.supported = np.ones(40, dtype=bool)
        cls.artifact, cls.summary = develop(cls.ids, cls.hits, cls.v1, cls.actual, cls.supported,
                                            cls.config, "hash", "synthetic")

    def test_residual_heads_clip_and_json(self):
        artifact = json.loads(json.dumps(self.artifact, allow_nan=False))
        self.assertNotIn("private-", json.dumps([artifact, self.summary]))
        np.testing.assert_allclose(apply_candidate(artifact, "hash", 65, [10, 8], True), [14, 5])
        np.testing.assert_allclose(apply_candidate(artifact, "hash", 99, [10, 8], True), [1, 1])
        np.testing.assert_allclose(apply_candidate(artifact, "hash", 1, [0, 0], True), [4, -1])
        self.assertEqual(set(self.summary["metrics"]), {"v1", "v2", "hit_only", "mean"})
        self.assertAlmostEqual(self.summary["metrics"]["v2"]["mae_pp"], 0)
        self.assertAlmostEqual(self.summary["metrics"]["v1"]["mae_pp"], 3.5)
        with self.assertRaises(ValueError):
            apply_candidate(artifact, "wrong-base", 65, [10, 8], True)
        artifact["features"].reverse()
        with self.assertRaises(ValueError):
            apply_candidate(artifact, "hash", 65, [10, 8], True)

    def test_serving_rejects_tampering_and_nonfinite_predictions(self):
        model = dict(self.artifact, source="human")
        model["model_id"] = version_id(model)
        settings = self.config["collection"]
        verify_version(model, model["model_id"], settings, "hash")
        for invalid in [None, dict(model, heads={}), dict(model, source="synthetic"),
                        dict(model, protocol_version="old")]:
            with self.assertRaises(ValueError):
                verify_version(invalid, model["model_id"], settings, "hash")
        head = json.loads(json.dumps(model))
        head["heads"]["wide"]["scale"][0] = 1e-320
        with self.assertRaises(ArithmeticError):
            apply_candidate(head, "hash", 60., [5., 1.], True)

    def test_fold_isolation_and_constant_feature(self):
        x = np.column_stack((self.v1[:, 0], self.hits))
        seen = []
        for train, valid in _folds(np.arange(40), 5, 12027):
            self.assertFalse(set(train) & set(valid))
            seen.extend(valid)
            head = _fit(x[train], self.actual[train, 0], 1)
            self.assertEqual(head["mean"][1], self.hits[train].mean())
            self.assertEqual(head["scale"][0], 1)
        self.assertEqual(sorted(seen), list(range(40)))

    def test_outside_support_is_in_metrics_but_not_in_fit(self):
        supported = self.supported.copy()
        supported[0] = False
        observed = self.actual.copy()
        observed[0] += 15
        model, summary = develop(self.ids, self.hits, self.v1, observed, supported, self.config, "hash", "synthetic")
        self.assertEqual(summary["fallback_count"], 1)
        self.assertAlmostEqual(summary["metrics"]["v2"]["mae_pp"], (19 + 12)/80)
        np.testing.assert_allclose(apply_candidate(model, "hash", 65, [10, 8], True), [14, 5])
        np.testing.assert_allclose(apply_candidate(model, "hash", 65, [10, 8], False), [10, 8])

    def test_no_outcome_order_or_retest_leakage(self):
        def score(session):
            return score_session(session, CONDITIONS, self.model, candidate=self.artifact, base_model_hash="hash")
        original = score(synthetic_session("A"))
        self.assertEqual(original["served_model_id"], self.artifact["model_id"])
        altered = synthetic_session("B")
        for row in altered["trials"]:
            if row.get("block") in ("preview", "wide", "retest"):
                row["key"] = row["key_ms"] = None
        changed = score(altered)
        baseline = score_session(altered, CONDITIONS, self.model)
        self.assertEqual(changed["effective_estimates_cue_pct_motor_ms"], baseline["effective_estimates_cue_pct_motor_ms"])
        for name in ("preview", "wide"):
            self.assertNotEqual(original["gains_pp"][name]["observed"], changed["gains_pp"][name]["observed"])
            self.assertEqual(original["gains_pp"][name]["predicted"], changed["gains_pp"][name]["predicted"])

    def test_minimum_duplicate_and_invalid_input(self):
        model, summary = run([], "human", self.config, Path("absent"))
        self.assertIsNone(model)
        self.assertEqual(summary["status"], "WAIT")
        for ids, y in [(["one"] * 40, self.actual), (self.ids, self.actual*np.nan), (self.ids, self.actual+100)]:
            with self.assertRaises(ValueError):
                develop(ids, self.hits, self.v1, y, self.supported, self.config, "hash", "human")
        with self.assertRaises(ValueError):
            timing_features(np.zeros((1, 99)), np.zeros((1, 99), dtype=bool))

    def test_nine_features_preserve_overlapping_errors(self):
        taps = np.zeros((1, 100))
        taps[0, :3] = [np.nan, -51, 60]
        wrong = np.zeros_like(taps, dtype=bool)
        wrong[0, 1] = True
        x = timing_features(taps, wrong)
        self.assertEqual(x.shape, (1, 9))
        np.testing.assert_allclose(x[0, :5], [.97, .01, .01, .01, .01])
        self.assertAlmostEqual(x[0, -1], np.nanstd(taps))
