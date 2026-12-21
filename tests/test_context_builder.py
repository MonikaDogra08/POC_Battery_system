
import unittest
from copy import deepcopy

from industrial_ai.context_builder import (
    build_llm_context,
    ReportValidationError,
)


SAMPLE_REPORT = {
    "report_version": "1.0",
    "battery_id": "B0006",
    "cycle": 102,
    "assessment_timing": "after_discharge_cycle",
    "predictions": {
        "soh": {
            "prediction_type": "SOH",
            "soh_percent": 91.50276207994541,
            "battery_health_status": "within_0_to_100_range",
            "model_name": "Ridge Regression",
            "prediction_timing": "after_discharge_cycle",
        },
        "rul": {
            "prediction_type": "RUL",
            "rul_observations": 76.670282784529,
            "rul_rounded_observations": 77,
            "raw_model_prediction": 76.670282784529,
            "target_unit": "remaining_discharge_observations",
            "eol_threshold_soh_percent": 75,
            "model_name": "Ridge Regression",
            "prediction_timing": "after_discharge_cycle",
        },
    },
    "health_indicators": {
        "soh_range_status": "within_0_to_100_range",
        "eol_threshold_soh_percent": 75.0,
        "eol_proximity": "above_project_eol_threshold",
        "rul_status": "generated",
    },
    "model_information": {
        "soh_model": "Ridge Regression",
        "rul_model": "Ridge Regression",
    },
    "limitations": [
        "SOH and RUL values are model estimates, not direct measurements.",
        "The 75% EOL threshold is a project-defined assumption.",
        "RUL is measured in remaining discharge observations, not days or hours.",
        "Models were developed using four NASA batteries; performance on independent batteries is not established.",
        "This report is not a certified battery safety assessment.",
    ],
}


class TestContextBuilder(unittest.TestCase):

    def test_valid_report_is_extracted(self):
        context = build_llm_context(SAMPLE_REPORT)

        self.assertEqual(context["battery_id"], "B0006")
        self.assertEqual(context["cycle"], 102)
        self.assertEqual(
            context["predictions"]["soh"]["soh_percent"],
            91.50276207994541,
        )
        self.assertEqual(
            context["predictions"]["rul"]["rul_observations"],
            76.670282784529,
        )

    def test_original_report_is_not_modified(self):
        original = deepcopy(SAMPLE_REPORT)

        build_llm_context(SAMPLE_REPORT)

        self.assertEqual(SAMPLE_REPORT, original)

    def test_missing_soh_prediction_is_rejected(self):
        invalid_report = deepcopy(SAMPLE_REPORT)
        del invalid_report["predictions"]["soh"]["soh_percent"]

        with self.assertRaises(ReportValidationError):
            build_llm_context(invalid_report)

    def test_invalid_cycle_is_rejected(self):
        invalid_report = deepcopy(SAMPLE_REPORT)
        invalid_report["cycle"] = 0

        with self.assertRaises(ReportValidationError):
            build_llm_context(invalid_report)

    def test_non_finite_soh_is_rejected(self):
        invalid_report = deepcopy(SAMPLE_REPORT)
        invalid_report["predictions"]["soh"]["soh_percent"] = float("nan")

        with self.assertRaises(ReportValidationError):
            build_llm_context(invalid_report)

    def test_missing_limitations_are_rejected(self):
        invalid_report = deepcopy(SAMPLE_REPORT)
        invalid_report["limitations"] = None

        with self.assertRaises(ReportValidationError):
            build_llm_context(invalid_report)
    
    def test_soh_above_100_is_rejected(self):
        report = {
            "battery_id": "B0006",
            "cycle": 102,
            "predictions": {
                "soh": {
                    "soh_percent": 150,
                },
                "rul": {
                    "rul_observations": 76.67,
                    "rul_rounded_observations": 77,
                    "eol_threshold_soh_percent": 75,
                    "target_unit": "remaining_discharge_observations",
                },
            },
            "health_indicators": {},
            "model_information": {
                "soh_model": "Ridge Regression",
                "rul_model": "Ridge Regression",
            },
            "limitations": [
                "Values are model estimates."
            ],
        }

        with self.assertRaises(ReportValidationError):
            build_llm_context(report)

    def test_negative_rul_is_rejected(self):
        report = {
            "battery_id": "B0006",
            "cycle": 102,
            "predictions": {
                "soh": {
                    "soh_percent": 91.5,
                },
                "rul": {
                    "rul_observations": -10,
                    "rul_rounded_observations": -10,
                    "eol_threshold_soh_percent": 75,
                    "target_unit": "remaining_discharge_observations",
                },
            },
            "health_indicators": {},
            "model_information": {
                "soh_model": "Ridge Regression",
                "rul_model": "Ridge Regression",
            },
            "limitations": [
                "Values are model estimates."
            ],
        }

        with self.assertRaises(ReportValidationError):
            build_llm_context(report)



if __name__ == "__main__":
    unittest.main()


# test with : python -m unittest tests.test_context_builder -v