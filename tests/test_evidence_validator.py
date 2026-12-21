
import unittest

from industrial_ai.evidence_validator import (
    validate_evidence,
    EvidenceValidationError,
)


class TestEvidenceValidator(unittest.TestCase):

    def setUp(self):
        self.report = {
            "battery_id": "B0006",
            "cycle": 102,
            "predictions": {
                "soh": {
                    "soh_percent": 91.50276207994541,
                    "battery_health_status": "within_0_to_100_range",
                },
                "rul": {
                    "rul_observations": 76.670282784529,
                    "rul_rounded_observations": 77,
                    "target_unit": "remaining_discharge_observations",
                    "eol_threshold_soh_percent": 75,
                },
            },
            "health_indicators": {},
            "model_information": {},
            "limitations": [
                "SOH and RUL values are model estimates."
            ],
        }

        self.explanation = {
            "battery_id": "B0006",
            "cycle": 102,
            "status": "success",
            "evidence": [
                {
                    "report_field": "predictions.soh.soh_percent",
                    "observation": "The predicted SOH is approximately 91.5%.",
                },
                {
                    "report_field": "predictions.rul.rul_observations",
                    "observation": "The predicted RUL is approximately 76.67 observations.",
                },
            ],
        }

    def test_valid_evidence_is_accepted(self):
        result = validate_evidence(
            self.explanation,
            self.report,
        )

        self.assertTrue(result)

    def test_unknown_field_is_rejected(self):
        self.explanation["evidence"][0]["report_field"] = (
            "predictions.soh.battery_safety"
        )

        with self.assertRaises(EvidenceValidationError):
            validate_evidence(self.explanation, self.report)

    def test_missing_report_field_is_rejected(self):
        self.explanation["evidence"][0]["report_field"] = (
            "predictions.soh.soh_percent"
        )

        del self.report["predictions"]["soh"]["soh_percent"]

        with self.assertRaises(EvidenceValidationError):
            validate_evidence(self.explanation, self.report)

    def test_mismatched_battery_id_is_rejected(self):
        self.explanation["battery_id"] = "B0005"

        with self.assertRaises(EvidenceValidationError):
            validate_evidence(self.explanation, self.report)

    def test_mismatched_cycle_is_rejected(self):
        self.explanation["cycle"] = 100

        with self.assertRaises(EvidenceValidationError):
            validate_evidence(self.explanation, self.report)

    def test_success_without_evidence_is_allowed(self):
        self.explanation["evidence"] = []

        result = validate_evidence(
            self.explanation,
            self.report,
        )

        self.assertTrue(result)


if __name__ == "__main__":
    unittest.main()
