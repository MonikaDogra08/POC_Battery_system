
import unittest
from unittest.mock import Mock
#We are using a technique called mocking.Instead of loading and executing the actual SOH and RUL models for every test, we simulate their responses.

from industrial_ml.health_intelligence import BatteryHealthIntelligence


class TestBatteryHealthIntelligence(unittest.TestCase):

    def setUp(self):
        """Prepare a mock inference engine for each test."""

        self.inference_engine = Mock()

        self.inference_engine.predict_soh.return_value = {
            "prediction_type": "SOH",
            "soh_percent": 90.0,
            "battery_health_status": "within_0_to_100_range",
            "model_name": "Ridge Regression",
            "prediction_timing": "after_discharge_cycle"
        }

        self.inference_engine.predict_rul.return_value = {
            "prediction_type": "RUL",
            "rul_observations": 50.0,
            "rul_rounded_observations": 50,
            "raw_model_prediction": 50.0,
            "target_unit": "remaining_discharge_observations",
            "eol_threshold_soh_percent": 75,
            "model_name": "Ridge Regression",
            "prediction_timing": "after_discharge_cycle"
        }

        self.health_engine = BatteryHealthIntelligence(
            inference_engine=self.inference_engine
        )

        self.soh_features = {"voltage_mean": 3.5}

    def test_valid_predictions_generate_complete_report(self):
        """Valid SOH and RUL predictions should produce a report."""

        report = self.health_engine.generate_report(
            battery_id="B0005",
            cycle=2,
            soh_features=self.soh_features
        )

        self.assertEqual(report["battery_id"], "B0005")
        self.assertEqual(report["cycle"], 2)

        self.assertEqual(
            report["predictions"]["soh"]["soh_percent"],
            90.0
        )

        self.assertEqual(
            report["predictions"]["rul"]["rul_rounded_observations"],
            50
        )

        self.assertEqual(
            report["health_indicators"]["rul_status"],
            "generated"
        )

        self.inference_engine.predict_soh.assert_called_once()
        self.inference_engine.predict_rul.assert_called_once_with(
            {"SOH": 90.0}
        )

    def test_invalid_soh_prevents_rul_prediction(self):
        """RUL must not be generated from an invalid SOH prediction."""

        self.inference_engine.predict_soh.return_value = {
            "prediction_type": "SOH",
            "soh_percent": 105.0,
            "battery_health_status": "outside_expected_range",
            "model_name": "Ridge Regression",
            "prediction_timing": "after_discharge_cycle"
        }

        report = self.health_engine.generate_report(
            battery_id="B0005",
            cycle=2,
            soh_features=self.soh_features
        )

        self.assertIsNone(report["predictions"]["rul"])

        self.assertEqual(
            report["health_indicators"]["rul_status"],
            "not_generated_invalid_soh_prediction"
        )

        self.assertEqual(
            report["health_indicators"]["eol_proximity"],
            "not_assessed_invalid_soh"
        )

        self.inference_engine.predict_rul.assert_not_called()

    def test_soh_at_eol_threshold(self):
        """SOH exactly at 75% should be at the EOL threshold."""

        self.inference_engine.predict_soh.return_value["soh_percent"] = 75.0

        report = self.health_engine.generate_report(
            battery_id="B0005",
            cycle=100,
            soh_features=self.soh_features
        )

        self.assertEqual(
            report["health_indicators"]["eol_proximity"],
            "at_or_below_project_eol_threshold"
        )

        self.inference_engine.predict_rul.assert_called_once()

    def test_invalid_battery_id_is_rejected(self):
        """Empty battery identifiers should raise ValueError."""

        with self.assertRaises(ValueError):
            self.health_engine.generate_report(
                battery_id=" ",
                cycle=2,
                soh_features=self.soh_features
            )

        self.inference_engine.predict_soh.assert_not_called()

    def test_invalid_cycle_is_rejected(self):
        """Zero or negative cycle numbers should raise ValueError."""

        with self.assertRaises(ValueError):
            self.health_engine.generate_report(
                battery_id="B0005",
                cycle=0,
                soh_features=self.soh_features
            )

        self.inference_engine.predict_soh.assert_not_called()


if __name__ == "__main__":
    unittest.main()


# to run this code use: python -m unittest discover -s tests -v