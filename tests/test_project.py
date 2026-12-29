"""Smoke checks for the app and its supported upload readers."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import text_tools
from bsee_parser import parse_bsee_report
from file_loader import read_any_file


class ProjectSmokeTests(unittest.TestCase):
    def test_application_renders_without_errors(self):
        app = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=30).run()

        self.assertFalse(app.exception)
        self.assertEqual(len(app.tabs), 4)
        self.assertTrue(any("safety incident analyzer" in title.value.lower() for title in app.title))

    def test_application_starts_if_exception_class_export_is_stale(self):
        error_class = text_tools.NltkResourceError
        del text_tools.NltkResourceError
        try:
            app = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=30).run()
        finally:
            text_tools.NltkResourceError = error_class

        self.assertFalse(app.exception)

    def test_application_analyzes_an_incident(self):
        app = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=30).run()
        app.text_area[0].set_value(
            "Worker electrocuted when an oil well service rig contacted a power line."
        ).run()
        app.button[0].click().run()

        self.assertFalse(app.exception)
        self.assertTrue(any(metric.label == "Predicted category" for metric in app.metric))

    def test_application_analyzes_uploaded_batch(self):
        app = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=30).run()
        fixture = ROOT / "tests" / "fixtures" / "test_upload.xlsx"
        app.file_uploader[0].upload("test_upload.xlsx", fixture.read_bytes()).run()
        run_button = next(button for button in app.button if button.label == "Run batch analysis")
        run_button.click().run()

        self.assertFalse(app.exception)
        self.assertTrue(any(metric.label == "Incidents shown" for metric in app.metric))

    def test_text_upload_fixture_loads_into_common_table(self):
        fixture = ROOT / "tests" / "fixtures" / "test_upload.txt"

        table, warning = read_any_file(fixture)

        self.assertEqual(list(table.columns), ["source_file", "file_type", "text"])
        self.assertEqual(len(table), 1)
        self.assertTrue(table.loc[0, "text"].strip())
        self.assertFalse(warning)

    def test_excel_upload_fixture_loads_into_common_table(self):
        fixture = ROOT / "tests" / "fixtures" / "test_upload.xlsx"

        table, warning = read_any_file(fixture)

        self.assertEqual(list(table.columns), ["source_file", "file_type", "text"])
        self.assertGreater(len(table), 0)
        self.assertTrue(table["text"].str.strip().ne("").all())
        self.assertFalse(warning)

    def test_bsee_report_fields_and_narratives_are_extracted(self):
        report = ROOT / "data" / "raw" / "SM_69_W_T_9-19-2026.pdf"

        parsed = parse_bsee_report(report.read_bytes())

        self.assertEqual(parsed["meta"]["date"], "19-SEP-2026")
        self.assertIn("Lifting / Crane", parsed["form_categories"])
        self.assertTrue(parsed["sections"]["findings"])
        self.assertTrue(parsed["sections"]["probable_cause"])

    @patch("text_tools.nltk_resource_available")
    @patch("text_tools.nltk.download", return_value=True)
    def test_missing_nltk_data_is_downloaded_on_demand(self, download, resource_available):
        resource_count = len(text_tools.NLTK_RESOURCES)
        resource_available.side_effect = [False] * resource_count + [True] * resource_count

        text_tools.require_nltk_resources()

        self.assertEqual(download.call_count, resource_count)


if __name__ == "__main__":
    unittest.main()
