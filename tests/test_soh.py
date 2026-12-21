
import unittest

from industrial_ml.soh import SOHPredictor


class TestSOHPredictor(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.predictor = SOHPredictor()
        cls.valid_features = {
            name: 1.0 for name in cls.predictor.feature_names
        }

    def test_prediction_returns_expected_structure(self):
        result = self.predictor.predict(self.valid_features)

        self.assertEqual(result["prediction_type"], "SOH")
        self.assertIn("soh_percent", result)
        self.assertEqual(result["model_name"], "Ridge Regression")
        self.assertIn(
            result["battery_health_status"],
            ["within_0_to_100_range", "outside_expected_range"],
        )

    def test_missing_feature_is_rejected(self):
        features = self.valid_features.copy()
        features.pop(self.predictor.feature_names[0])

        with self.assertRaises(ValueError):
            self.predictor.predict(features)

    def test_unexpected_feature_is_rejected(self):
        features = self.valid_features.copy()
        features["unknown_feature"] = 1.0

        with self.assertRaises(ValueError):
            self.predictor.predict(features)

    def test_nan_is_rejected(self):
        features = self.valid_features.copy()
        features[self.predictor.feature_names[0]] = float("nan")

        with self.assertRaises(ValueError):
            self.predictor.predict(features)

    def test_infinity_is_rejected(self):
        features = self.valid_features.copy()
        features[self.predictor.feature_names[0]] = float("inf")

        with self.assertRaises(ValueError):
            self.predictor.predict(features)


if __name__ == "__main__":
    unittest.main()
