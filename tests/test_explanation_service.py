
import json
import unittest
from unittest.mock import Mock
from pydantic import ValidationError

from industrial_ai.explanation_service import (
    BatteryExplanationService,
    ExplanationServiceError,
)
from industrial_ai.context_builder import ReportValidationError
from industrial_ai.llm_client import LLMClientError
from industrial_ai.evidence_validator import EvidenceValidationError
from industrial_ai.numerical_validator import NumericalValidationError


def create_valid_report():
    return {
        "report_version": "1.0",
        "battery_id": "B0006",
        "cycle": 102,
        "assessment_timing": "after_discharge_cycle",
        "predictions": {
            "soh": {
                "soh_percent": 91.50276207994541,
                "battery_health_status": "within_0_to_100_range",
                "model_name": "Ridge Regression",
                "prediction_timing": "after_discharge_cycle",
            },
            "rul": {
                "rul_observations": 76.670282784529,
                "rul_rounded_observations": 77,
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


def create_valid_llm_response():
    return {
        "battery_id": "B0006",
        "cycle": 102,
        "answer": (
            "The assessment estimates battery SOH at approximately 91.50%. "
            "The predicted State of Health is 91.50276207994541%. "
            "The estimated remaining useful life is 76.670282784529 "
            "discharge observations."
        ),
        "key_observations": [
            "The SOH estimate is within the 0 to 100 percent range.",
            "The estimated RUL is above zero.",
        ],
        "evidence": [
            {
                "report_field": "predictions.soh.soh_percent",
                "observation": "The report provides the SOH estimate.",
            },
            {
                "report_field": "predictions.rul.rul_observations",
                "observation": "The report provides the RUL estimate.",
            },
        ],
        "recommended_actions": [],
        "limitations": [
            "SOH and RUL values are model estimates, not direct measurements.",
            "The 75% EOL threshold is a project-defined assumption.",
            "RUL is measured in remaining discharge observations, not days or hours.",
            "Models were developed using four NASA batteries; performance on independent batteries is not established.",
            "This report is not a certified battery safety assessment.",
        ],
        "status": "success",
        "predictions": {
            "soh_percent": 91.50276207994541,
            "rul_observations": 76.670282784529,
            "rul_rounded_observations": 77,
            "eol_threshold_soh_percent": 75,
            "rul_target_unit": "remaining_discharge_observations",
        },
    }


class TestBatteryExplanationService(unittest.TestCase):

    def setUp(self):
        self.report = create_valid_report()
        self.llm_client = Mock()

        self.service = BatteryExplanationService(
            llm_client=self.llm_client
        )

        self.set_valid_llm_responses()

    def set_valid_llm_responses(self, response=None):
        """
        First response: scope classification.
        Second response: battery explanation JSON.
        """
        if response is None:
            response = create_valid_llm_response()

        self.llm_client.generate.side_effect = [
            "IN_SCOPE",
            json.dumps(response),
        ]

    def test_successful_explanation_generation(self):
        result = self.service.explain(self.report)

        self.assertEqual(result.battery_id, "B0006")
        self.assertEqual(result.cycle, 102)
        self.assertEqual(result.status, "success")

        self.assertEqual(
            result.predictions["soh_percent"],
            self.report["predictions"]["soh"]["soh_percent"],
        )

        self.assertEqual(self.llm_client.generate.call_count, 2)

    def test_invalid_report_is_rejected_before_llm_call(self):
        invalid_report = create_valid_report()
        del invalid_report["predictions"]["soh"]

        with self.assertRaises(ReportValidationError):
            self.service.explain(invalid_report)

        self.llm_client.generate.assert_not_called()

    def test_invalid_json_is_rejected(self):
        self.llm_client.generate.side_effect = [
            "IN_SCOPE",
            "This is not JSON",
        ]

        with self.assertRaises(ExplanationServiceError):
            self.service.explain(self.report)

    def test_invalid_response_schema_is_rejected(self):
        response = create_valid_llm_response()
        del response["answer"]

        self.set_valid_llm_responses(response)

        with self.assertRaises(ValidationError):
            self.service.explain(self.report)

    
    def test_unsupported_evidence_is_rejected(self):
        response = create_valid_llm_response()
        response["evidence"][0]["report_field"] = (
            "predictions.soh.fake_value"
        )

        self.llm_client.generate.side_effect = [
            "IN_SCOPE",
            json.dumps(response),
            json.dumps(response),
        ]

        with self.assertRaises(EvidenceValidationError):
            self.service.explain(self.report)


    def test_changed_soh_value_is_rejected(self):
        response = create_valid_llm_response()
        response["predictions"]["soh_percent"] = 85.0

        self.set_valid_llm_responses(response)

        with self.assertRaises(NumericalValidationError):
            self.service.explain(self.report)

    def test_llm_failure_is_propagated(self):
        self.llm_client.generate.side_effect = LLMClientError(
            "Ollama connection failed."
        )

        with self.assertRaises(LLMClientError):
            self.service.explain(self.report)

    def test_empty_user_question_is_rejected(self):
        with self.assertRaises(ExplanationServiceError):
            self.service.explain(self.report, user_question=" ")

        self.llm_client.generate.assert_not_called()


if __name__ == "__main__":
    unittest.main()


#python -m unittest tests.test_explanation_service -v