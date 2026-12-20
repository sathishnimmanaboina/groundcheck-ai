"""Optional UI smoke tests, runnable with unittest or pytest."""
import unittest
from pathlib import Path

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"

try:
    from streamlit.testing.v1 import AppTest
except ImportError:
    AppTest = None


@unittest.skipIf(AppTest is None, "Install requirements.txt to test the web UI")
class AppTests(unittest.TestCase):
    def test_mixed_demo_and_custom_input(self):
        app = AppTest.from_file(APP_PATH).run()
        self.assertFalse(app.exception)
        next(b for b in app.button if b.label == "Evaluate answer").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, "33.3%")
        app.text_area(key="reference").set_value("The fee is $10.")
        app.text_area(key="answer").set_value("The fee is $10.")
        next(b for b in app.button if b.label == "Evaluate answer").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, "100.0%")

    def test_load_and_validate(self):
        app = AppTest.from_file(APP_PATH).run()
        app.selectbox[0].select("supported")
        next(b for b in app.button if b.label == "Load example").click().run()
        self.assertIn("30 days", app.text_area(key="answer").value)
        next(b for b in app.button if b.label == "Evaluate answer").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, "100.0%")
        app.text_area(key="reference").set_value("")
        next(b for b in app.button if b.label == "Evaluate answer").click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any("contain text" in e.value for e in app.error))


if __name__ == "__main__":
    unittest.main()
