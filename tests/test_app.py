import json
import tempfile
import unittest

from pathlib import Path
from unittest.mock import Mock

import pandas as pd

from app.run_battery_health import process_battery_request


class TestBatteryApplication(unittest.TestCase):

    def setUp(self):
        # Small sample dataset for testing
        self.df = pd.DataFrame([
            {
                "battery_id": "B0005",
                "cycle": 2,
                "SOH": 100.0,
                "voltage_mean": 3.5
            },
            {
                "battery_id": "B0005",
                "cycle": 4,
                "SOH": None,
                "voltage_mean": 3.4
            },
            {
                "battery_id": "B0006",
                "cycle": 2,
                "SOH": 99.0,
                "voltage_mean": 3.6
            }
        ])

        self.feature_names = [
            "cycle",
            "voltage_mean"
        ]

        # Mock the health intelligence component.
        # No real ML model is loaded during these tests.
        self.health_intelligence = Mock()

        self.health_intelligence.generate_report.return_value = {
            "battery_id": "B0005",
            "cycle": 2,
            "predictions": {
                "soh": {"soh_percent": 98.5},
                "rul": {"rul_rounded_observations": 95}
            }
        }

        self.temp_dir = tempfile.TemporaryDirectory()
        self.reports_dir = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_successful_health_report_generation(self):

        report, report_path = process_battery_request(
            df=self.df,
            battery_id="B0005",
            cycle=2,
            health_intelligence=self.health_intelligence,
            feature_names=self.feature_names,
            reports_dir=self.reports_dir
        )

        # Check report structure
        self.assertEqual(report["battery_id"], "B0005")
        self.assertEqual(report["cycle"], 2)

        # Check JSON file was created
        self.assertTrue(report_path.exists())

        # Check saved JSON content
        with report_path.open(encoding="utf-8") as file:
            saved_report = json.load(file)

        self.assertEqual(saved_report["battery_id"], "B0005")

        # Check correct features reached the prediction layer
        self.health_intelligence.generate_report.assert_called_once()

        call_args = (
            self.health_intelligence.generate_report.call_args.kwargs
        )

        self.assertEqual(
            call_args["soh_features"],
            {"cycle": 2.0, "voltage_mean": 3.5}
        )

    def test_unknown_battery_is_rejected(self):

        with self.assertRaisesRegex(
            ValueError, "was not found"
        ):
            process_battery_request(
                self.df,
                "B9999",
                2,
                self.health_intelligence,
                self.feature_names,
                self.reports_dir
            )

        self.health_intelligence.generate_report.assert_not_called()

    def test_unavailable_cycle_is_rejected(self):

        with self.assertRaisesRegex(
            ValueError, "not available for SOH prediction"
        ):
            process_battery_request(
                self.df,
                "B0005",
                100,
                self.health_intelligence,
                self.feature_names,
                self.reports_dir
            )

        self.health_intelligence.generate_report.assert_not_called()

    def test_cycle_without_valid_soh_is_rejected(self):

        with self.assertRaisesRegex(
            ValueError, "not available for SOH prediction"
        ):
            process_battery_request(
                self.df,
                "B0005",
                4,
                self.health_intelligence,
                self.feature_names,
                self.reports_dir
            )

        self.health_intelligence.generate_report.assert_not_called()


if __name__ == "__main__":
    unittest.main()