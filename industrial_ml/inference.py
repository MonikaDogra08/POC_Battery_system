
# from industrial_ml.soh import SOHPredictor

from industrial_ml.soh import SOHPredictor
from industrial_ml.rul import RULPredictor


class IndustrialInferenceEngine:
    """Central interface for industrial ML predictions."""

    def __init__(self):
        self.soh_predictor = SOHPredictor()
        self.rul_predictor = RULPredictor()

    def predict_soh(self, features: dict) -> dict:
        """Estimate SOH from a completed discharge cycle."""
        return self.soh_predictor.predict(features)

    def predict_rul(self, features: dict) -> dict:
        """Estimate remaining discharge observations from SOH."""
        return self.rul_predictor.predict(features)
