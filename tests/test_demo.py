import unittest
from importlib.util import find_spec
from pathlib import Path


@unittest.skipUnless(find_spec("streamlit"), "Install requirements.txt to test the demo")
class DemoTests(unittest.TestCase):
    def test_matched_rl_profiles(self):
        from streamlit.testing.v1 import AppTest

        path = Path(__file__).resolve().parents[1] / "app" / "demo.py"
        app = AppTest.from_file(str(path), default_timeout=60).run()
        self.assertFalse(app.exception)
        self.assertEqual([tab.label for tab in app.tabs], ["Timing simulator", "RL profiles"])
        self.assertEqual(app.selectbox[0].value, "69 hits · 100 & 106")
        bounds = app.dataframe[1].value
        self.assertEqual(bounds["Player"].tolist(), [100, 100, 106, 106])
        self.assertNotEqual(bounds.iloc[0]["MLP estimate"], bounds.iloc[2]["MLP estimate"])
        self.assertTrue(any("Observed **Tie**" in x.value for x in app.markdown))
        app.radio[1].set_value("Score only").run()
        estimates = app.dataframe[1].value["MLP estimate"]
        self.assertEqual(estimates.iloc[:2].tolist(), estimates.iloc[2:].tolist())
        app.radio[2].set_value("Longer preview").run()
        app.selectbox[0].set_value(app.selectbox[0].options[0]).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.dataframe[1].value["Player"].unique().tolist(), [94, 108])

    def test_same_score_and_directional_misses(self):
        from streamlit.testing.v1 import AppTest

        path = Path(__file__).resolve().parents[1] / "app" / "demo.py"
        app = AppTest.from_file(str(path), default_timeout=60).run()
        self.assertFalse(app.exception)
        self.assertEqual(sum("40% hit rate" in x.proto.body for x in app.get("html")), 2)

        app.radio[0].set_value("Hit rate").run()
        estimates = app.dataframe[0].value[["Baseline (ms)", "MLP (ms)"]]
        self.assertEqual(estimates.iloc[:2].values.tolist(), estimates.iloc[2:].values.tolist())

        app.radio[0].set_value("Hits and early / late misses").run()
        bias = app.dataframe[0].value["MLP (ms)"]
        self.assertLess(bias.iloc[0], 0)
        self.assertGreater(bias.iloc[2], 0)

        app.slider(key="bias_A").set_value(0).run()
        self.assertEqual(app.dataframe[0].value["Simulated (ms)"].iloc[0], 0)
        app.button[0].click().run()
        self.assertEqual(app.slider(key="bias_A").value, -56)
