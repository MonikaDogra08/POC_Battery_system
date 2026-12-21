
import unittest

from industrial_ml.rul import RULPredictor


class TestRULPredictor(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.predictor = RULPredictor()
        cls.valid_features = {"SOH": 85.0}

    def test_prediction_returns_expected_structure(self):
        result = self.predictor.predict(self.valid_features)

        self.assertEqual(result["prediction_type"], "RUL")
        self.assertIn("rul_observations", result)
        self.assertIn("rul_rounded_observations", result)
        self.assertEqual(result["model_name"], "Ridge Regression")
        self.assertGreaterEqual(result["rul_observations"], 0)

    def test_missing_feature_is_rejected(self):
        with self.assertRaises(ValueError):
            self.predictor.predict({})

    def test_unexpected_feature_is_rejected(self):
        features = {
            "SOH": 85.0,
            "unknown_feature": 1.0,
        }

        with self.assertRaises(ValueError):
            self.predictor.predict(features)

    def test_nan_is_rejected(self):
        with self.assertRaises(ValueError):
            self.predictor.predict({"SOH": float("nan")})

    def test_infinity_is_rejected(self):
        with self.assertRaises(ValueError):
            self.predictor.predict({"SOH": float("inf")})

    def test_non_numeric_input_is_rejected(self):
        with self.assertRaises((ValueError, TypeError)):
            self.predictor.predict({"SOH": "invalid"})


if __name__ == "__main__":
    unittest.main()
