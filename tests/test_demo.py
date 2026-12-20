import unittest
from importlib.util import find_spec
from pathlib import Path


def table(app, field):
    return next(frame.value for frame in app.dataframe if field in frame.value.columns)


def html(app):
    return " ".join(x.proto.body for x in app.get("html"))


@unittest.skipUnless(find_spec("streamlit"), "Install requirements.txt to test the demo")
class DemoTests(unittest.TestCase):
    def test_matched_rl_profiles(self):
        from streamlit.testing.v1 import AppTest

        path = Path(__file__).resolve().parents[1] / "app" / "demo.py"
        app = AppTest.from_file(str(path), default_timeout=60).run()
        self.assertFalse(app.exception)
        self.assertEqual([tab.label for tab in app.tabs], [
            "Player profiles", "RL policy", "Failure analysis", "Calibration", "Timing simulator", "Methods"])
        self.assertEqual(app.selectbox[0].value, "69 hits · 100 & 106")
        bounds = table(app, "MLP estimate")
        self.assertEqual(bounds["Player"].tolist(), [100, 100, 106, 106])
        self.assertNotEqual(bounds.iloc[0]["MLP estimate"], bounds.iloc[2]["MLP estimate"])
        self.assertIn("0.54 pp apart", html(app))
        app.radio(key="profiler").set_value("Score only").run()
        estimates = table(app, "MLP estimate")["MLP estimate"]
        self.assertEqual(estimates.iloc[:2].tolist(), estimates.iloc[2:].tolist())
        app.radio(key="condition").set_value("Longer preview").run()
        app.selectbox[0].set_value(app.selectbox[0].options[0]).run()
        self.assertFalse(app.exception)
        self.assertEqual(table(app, "MLP estimate")["Player"].unique().tolist(), [94, 108])

    def test_threshold_and_error_filters(self):
        from streamlit.testing.v1 import AppTest

        path = Path(__file__).resolve().parents[1] / "app" / "demo.py"
        app = AppTest.from_file(str(path), default_timeout=60).run()
        self.assertIn("304 of 309 disagreements", html(app))
        app.selectbox(key="cases").set_value("Opposite choice").run()
        self.assertEqual(len(table(app, "Decision")), 5)
        app.radio(key="error_view").set_value("Cost by type").run()
        app.slider(key="threshold").set_value(0).run()
        self.assertIn("0 of 167 disagreements", html(app))
        app.radio(key="failure_input").set_value("Score only").run()
        app.radio(key="sensitivity").set_value("Mean regret").run()
        self.assertFalse(app.exception)
        self.assertIn("0 of 555 disagreements", html(app))

    def test_calibration_design_and_profile(self):
        from streamlit.testing.v1 import AppTest

        path = Path(__file__).resolve().parents[1] / "app" / "demo.py"
        app = AppTest.from_file(str(path), default_timeout=60).run()
        self.assertIn("41.25%", html(app))
        before = table(app, "Truth")
        app.radio(key="design").set_value("combined").run()
        app.radio(key="effect").set_value("Motor variability").run()
        self.assertIn("78.61%", html(app))
        self.assertTrue(before.Truth.equals(table(app, "Truth").Truth))
        self.assertFalse(before.MLP.equals(table(app, "Truth").MLP))
        app.selectbox(key="profile").set_value(85).run()
        app.slider(key="run").set_value(40).run()
        self.assertFalse(app.exception)
        self.assertFalse(before.Truth.equals(table(app, "Truth").Truth))
        self.assertTrue(any("Fixed example" in x.value and "113" in x.value for x in app.markdown))

    def test_same_score_and_directional_misses(self):
        from streamlit.testing.v1 import AppTest

        path = Path(__file__).resolve().parents[1] / "app" / "demo.py"
        app = AppTest.from_file(str(path), default_timeout=60).run()
        self.assertFalse(app.exception)
        self.assertEqual(sum("40% hit rate" in x.proto.body for x in app.get("html")), 2)

        app.radio(key="timing_input").set_value("Hit rate").run()
        estimates = table(app, "Simulated (ms)")[["Baseline (ms)", "MLP (ms)"]]
        self.assertEqual(estimates.iloc[:2].values.tolist(), estimates.iloc[2:].values.tolist())

        app.radio(key="timing_input").set_value("Hits and early / late misses").run()
        bias = table(app, "Simulated (ms)")["MLP (ms)"]
        self.assertLess(bias.iloc[0], 0)
        self.assertGreater(bias.iloc[2], 0)

        app.slider(key="bias_A").set_value(0).run()
        self.assertEqual(table(app, "Simulated (ms)")["Simulated (ms)"].iloc[0], 0)
        app.button(key="reset").click().run()
        self.assertEqual(app.slider(key="bias_A").value, -56)
