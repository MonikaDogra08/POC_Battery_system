
import unittest

from industrial_ai.numerical_validator import (
    validate_numerical_consistency,
    NumericalValidationError,
)


class TestNumericalValidator(unittest.TestCase):

    def setUp(self):

        self.report = {
            "battery_id": "B0006",
            "cycle": 102,
            "predictions": {
                "soh": {
                    "soh_percent": 91.50276207994541,
                },
                "rul": {
                    "rul_observations": 76.670282784529,
                    "rul_rounded_observations": 77,
                    "eol_threshold_soh_percent": 75,
                    "target_unit": "remaining_discharge_observations",
                },
            },
            "health_indicators": {
                "eol_proximity": "above_project_eol_threshold",
                "rul_status": "generated",
            },
        }

        self.explanation = {
            "predictions": {
                "soh_percent": 91.50276207994541,
                "rul_observations": 76.670282784529,
                "rul_rounded_observations": 77,
                "eol_threshold_soh_percent": 75,
                "rul_target_unit": "remaining_discharge_observations",
            }
        }

    def test_correct_values_are_accepted(self):

        result = validate_numerical_consistency(
            self.explanation,
            self.report,
        )

        self.assertTrue(result)

    def test_incorrect_soh_is_rejected(self):

        self.explanation["predictions"]["soh_percent"] = 85.0

        with self.assertRaises(NumericalValidationError):
            validate_numerical_consistency(
                self.explanation, self.report
            )

    def test_incorrect_rul_is_rejected(self):

        self.explanation["predictions"]["rul_observations"] = 90.0

        with self.assertRaises(NumericalValidationError):
            validate_numerical_consistency(
                self.explanation, self.report
            )

    def test_incorrect_rounded_rul_is_rejected(self):

        self.explanation["predictions"]["rul_rounded_observations"] = 80

        with self.assertRaises(NumericalValidationError):
            validate_numerical_consistency(
                self.explanation, self.report
            )

    def test_incorrect_eol_threshold_is_rejected(self):

        self.explanation["predictions"]["eol_threshold_soh_percent"] = 80

        with self.assertRaises(NumericalValidationError):
            validate_numerical_consistency(
                self.explanation, self.report
            )

    def test_incorrect_rul_unit_is_rejected(self):

        self.explanation["predictions"]["rul_target_unit"] = "months"

        with self.assertRaises(NumericalValidationError):
            validate_numerical_consistency(
                self.explanation, self.report
            )

    def test_missing_numerical_field_is_rejected(self):

        del self.explanation["predictions"]["soh_percent"]

        with self.assertRaises(NumericalValidationError):
            validate_numerical_consistency(
                self.explanation, self.report
            )

    def test_nan_value_is_rejected(self):

        self.explanation["predictions"]["soh_percent"] = float("nan")

        with self.assertRaises(NumericalValidationError):
            validate_numerical_consistency(
                self.explanation, self.report
            )

    def test_infinity_value_is_rejected(self):

        self.explanation["predictions"]["rul_observations"] = float("inf")

        with self.assertRaises(NumericalValidationError):
            validate_numerical_consistency(
                self.explanation, self.report
            )
    
    def test_soh_equal_to_eol_threshold_is_accepted(self):

        self.report["predictions"]["soh"]["soh_percent"] = 75.0
        self.explanation["predictions"]["soh_percent"] = 75.0
        self.report["health_indicators"]["eol_proximity"] = (
            "at_or_below_project_eol_threshold"
        )

        result = validate_numerical_consistency(
            self.explanation, self.report
        )

        self.assertTrue(result)

    def test_soh_below_eol_threshold_is_accepted(self):

        self.report["predictions"]["soh"]["soh_percent"] = 72.0
        self.explanation["predictions"]["soh_percent"] = 72.0
        self.report["health_indicators"]["eol_proximity"] = (
            "at_or_below_project_eol_threshold"
        )

        result = validate_numerical_consistency(
            self.explanation, self.report
        )

        self.assertTrue(result)

    def test_zero_rul_with_generated_status_is_accepted(self):

        self.report["predictions"]["rul"]["rul_observations"] = 0.0
        self.report["predictions"]["rul"]["rul_rounded_observations"] = 0

        self.explanation["predictions"]["rul_observations"] = 0.0
        self.explanation["predictions"]["rul_rounded_observations"] = 0

        self.report["health_indicators"]["rul_status"] = "generated"

        result = validate_numerical_consistency(
            self.explanation, self.report
        )

        self.assertTrue(result)

    def test_zero_rul_with_unavailable_status_is_rejected(self):

        self.report["predictions"]["rul"]["rul_observations"] = 0.0
        self.report["predictions"]["rul"]["rul_rounded_observations"] = 0

        self.explanation["predictions"]["rul_observations"] = 0.0
        self.explanation["predictions"]["rul_rounded_observations"] = 0

        self.report["health_indicators"]["rul_status"] = "unavailable"

        with self.assertRaises(NumericalValidationError):
            validate_numerical_consistency(
                self.explanation, self.report
            )



if __name__ == "__main__":
    unittest.main()
