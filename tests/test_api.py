
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd
from fastapi.testclient import TestClient

import app.api as api


class TestBatteryAPI(unittest.TestCase):

    def setUp(self):
        self.df = pd.DataFrame([
            {
                "battery_id": "B0006",
                "cycle": 102,
                "SOH": 91.5,
                "voltage_mean": 3.6
            },
            {
                "battery_id": "B0006",
                "cycle": 100,
                "SOH": None,
                "voltage_mean": 3.5
            },
            {
                "battery_id": "B0005",
                "cycle": 10,
                "SOH": 98.0,
                "voltage_mean": 3.7
            }
        ])

        self.inference_engine = Mock()
        self.inference_engine.soh_predictor.feature_names = [
            "cycle",
            "voltage_mean"
        ]

        self.health_engine = Mock()
        self.health_engine.generate_report.return_value = {
            "battery_id": "B0006",
            "cycle": 102,
            "predictions": {
                "soh": {"soh_percent": 91.5},
                "rul": {"rul_rounded_observations": 77}
            }
        }
        self.explanation_service = Mock()
        self.explanation_service.explain.return_value = Mock(
            model_dump=lambda: {
                "battery_id": "B0006",
                "cycle": 102,
                "overall_summary": "Battery health assessment generated.",
                "status": "success",
                "predictions": {
                    "soh_percent": 91.5,
                    "rul_rounded_observations": 77
                }
            }
        )

        self.stack = ExitStack()

        self.stack.enter_context(
            patch("app.api.pd.read_csv", return_value=self.df)
        )

        self.stack.enter_context(
            patch(
                "app.api.IndustrialInferenceEngine",
                return_value=self.inference_engine
            )
        )

        self.stack.enter_context(
            patch(
                "app.api.BatteryHealthIntelligence",
                return_value=self.health_engine
            )
        )

        self.stack.enter_context(
            patch(
                "app.api.save_health_report",
                return_value=Path("B0006_test_report.json")
            )
        )
        self.stack.enter_context(
            patch(
                "app.api.BatteryExplanationService",
                return_value=self.explanation_service
            )
        )
        
        self.client = self.stack.enter_context(TestClient(api.app))

    def tearDown(self):
        self.stack.close()

    def test_health_endpoint(self):
        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "healthy")

    def test_available_batteries(self):
        response = self.client.get("/batteries")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["total_batteries"], 2)
        self.assertEqual(
            response.json()["batteries"],
            ["B0005", "B0006"]
        )

    def test_successful_health_prediction(self):
        response = self.client.post(
            "/predict/health",
            json={
                "battery_id": "B0006",
                "cycle": 102
            }
        )

        self.assertEqual(response.status_code, 200)

        result = response.json()

        self.assertEqual(result["report"]["battery_id"], "B0006")
        self.assertEqual(result["report"]["cycle"], 102)
        self.assertEqual(
            result["report_file"],
            "B0006_test_report.json"
        )

        self.health_engine.generate_report.assert_called_once()

    def test_unknown_battery(self):
        response = self.client.post(
            "/predict/health",
            json={
                "battery_id": "B9999",
                "cycle": 102
            }
        )

        self.assertEqual(response.status_code, 404)

    def test_unavailable_cycle(self):
        response = self.client.post(
            "/predict/health",
            json={
                "battery_id": "B0006",
                "cycle": 999
            }
        )

        self.assertEqual(response.status_code, 404)

    def test_cycle_without_valid_soh(self):
        response = self.client.post(
            "/predict/health",
            json={
                "battery_id": "B0006",
                "cycle": 100
            }
        )

        self.assertEqual(response.status_code, 404)

    def test_negative_cycle_rejected(self):
        response = self.client.post(
            "/predict/health",
            json={
                "battery_id": "B0006",
                "cycle": -10
            }
        )

        self.assertEqual(response.status_code, 422)
        
    def test_successful_health_explanation(self):

        response = self.client.post(
            "/explain/health",
            json={
                "battery_id": "B0006",
                "cycle": 102
            }
        )

        self.assertEqual(response.status_code, 200)

        result = response.json()

        self.assertEqual(result["status"], "success")
        self.assertEqual(result["report"]["battery_id"], "B0006")

        self.assertEqual(
            result["explanation"]["status"],
            "success"
        )

        self.explanation_service.explain.assert_called_once()


    def test_unknown_battery_explanation(self):

        response = self.client.post(
            "/explain/health",
            json={
                "battery_id": "B9999",
                "cycle": 102
            }
        )

        self.assertEqual(response.status_code, 404)

        self.explanation_service.explain.assert_not_called()


if __name__ == "__main__":
    unittest.main()


# test the complete test suit: python -m unittest discover -s tests -v
