
import unittest
from pydantic import ValidationError

from industrial_ai.response_schema import (
    BatteryExplanation,
    EvidenceItem,
)


class TestBatteryExplanationSchema(unittest.TestCase):

    def test_valid_response(self):
        response = BatteryExplanation(
            battery_id="B0006",
            cycle=102,
            answer="The battery has a predicted SOH of approximately 91.5%.",
            key_observations=[
                "SOH prediction is available."
            ],
            evidence=[
                EvidenceItem(
                    report_field="predictions.soh.soh_percent",
                    observation="SOH prediction is available."
                )
            ],
            recommended_actions=[
                "Continue monitoring battery health."
            ],
            limitations=["This is a model estimate."],
            status="success",
            predictions={
                "soh_percent": 91.50276207994541,
                "rul_observations": 76.670282784529,
                "rul_rounded_observations": 77,
                "eol_threshold_soh_percent": 75,
                "rul_target_unit": "remaining_discharge_observations"
            },
        )

        self.assertEqual(response.battery_id, "B0006")
        self.assertEqual(response.cycle, 102)
        self.assertEqual(response.status, "success")

    def test_invalid_status_is_rejected(self):
        with self.assertRaises(ValidationError):
            BatteryExplanation(
                battery_id="B0006",
                cycle=102,
                overall_summary="Assessment completed.",
                soh_explanation="SOH explanation.",
                rul_explanation="RUL explanation.",
                key_observations=[],
                evidence=[],
                limitations=[],
                status="failed",
            )

    def test_unexpected_field_is_rejected(self):
        with self.assertRaises(ValidationError):
            EvidenceItem(
                report_field="predictions.soh.soh_percent",
                observation="SOH prediction.",
                unsupported_field="unexpected",
            )


if __name__ == "__main__":
    unittest.main()


#test with : python -m unittest tests.test_response_schema -v