import unittest

import torch

from esports_profiling.rl.infer import CHECKPOINT
from esports_profiling.rl.pilot_report import score_session


CONDITIONS = {"standard": (120, 50), "preview": (300, 50), "wide": (120, 75)}


def synthetic_session(order):
    middle = ["preview", "wide"] if order == "A" else ["wide", "preview"]
    trials = [{"valid": True, "block": "practice"}] * 6 + [{"valid": False}]
    for name in ["standard", *middle, "retest"]:
        t, w = CONDITIONS.get(name, CONDITIONS["standard"])
        for i in range(100):
            beat = len(trials) * 1250
            trials.append(dict(valid=True, block=name, note=i+1, target="right", displayed_lane="right",
                               preview_ms=t, window_ms=w, cue_ms=beat-t, beat_ms=beat, max_frame_ms=17,
                               key="right", key_ms=beat + (60 if i % 4 == 0 else 0)))
    return {"order": order, "frame_ms": 16.7, "trials": trials}


class PilotTests(unittest.TestCase):
    def test_baseline_only_and_counterbalanced_blocks(self):
        model = torch.load(CHECKPOINT, weights_only=True, map_location="cpu")["models"]["100_timing"]
        for order in ("A", "B"):
            session = synthetic_session(order)
            result = score_session(session, CONDITIONS, model)
            self.assertEqual(result["absolute_retest_difference_pp_ms"], [0, 0])
            self.assertEqual(result["gains_pp"]["wide"]["observed"], 25)
            self.assertEqual(result["rejected_trials"], 1)
            for trial in session["trials"]:
                if trial.get("block") == "wide":
                    trial["key"] = trial["key_ms"] = None
            changed = score_session(session, CONDITIONS, model)
            self.assertEqual(changed["gains_pp"]["wide"]["observed"], -75)
            self.assertEqual(result["gains_pp"]["wide"]["predicted"], changed["gains_pp"]["wide"]["predicted"])

    def test_invalid_or_incomplete_recordings(self):
        session = synthetic_session("A")
        session["trials"][7]["max_frame_ms"] = 80
        with self.assertRaisesRegex(ValueError, "frame timing"):
            score_session(session, CONDITIONS, None)
        session["trials"].pop()
        with self.assertRaisesRegex(ValueError, "complete blocks"):
            score_session(session, CONDITIONS, None)
