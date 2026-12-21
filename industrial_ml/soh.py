
# from pathlib import Path
# import json

# import joblib
# import pandas as pd


# PROJECT_ROOT = Path(__file__).resolve().parents[1]
# MODEL_PATH = PROJECT_ROOT / "artifacts" / "soh" / "soh_ridge_pipeline.joblib"
# METADATA_PATH = PROJECT_ROOT / "artifacts" / "soh" / "soh_ridge_metadata.json"
import json

import joblib
import pandas as pd

from config.settings import SOH_MODEL_PATH, SOH_METADATA_PATH

class SOHPredictor:
    """Load and run the trained battery SOH prediction pipeline."""
    def __init__(self):
        if not SOH_MODEL_PATH.exists():
            raise FileNotFoundError(
                f"SOH model not found: {SOH_MODEL_PATH}. "
                "Run the model-training and saving cell first."
            )

        if not SOH_METADATA_PATH.exists():
            raise FileNotFoundError(
                f"SOH metadata not found: {SOH_METADATA_PATH}"
            )

        self.model = joblib.load(SOH_MODEL_PATH)

        with SOH_METADATA_PATH.open("r", encoding="utf-8") as file:
            self.metadata = json.load(file)
        self.feature_names = self.metadata["feature_names"]

    def predict(self, features: dict) -> dict:
        """
        Predict SOH from one completed battery discharge cycle.

        Parameters
        ----------
        features : dict
            Feature names and values for a single discharge cycle.

        Returns
        -------
        dict
            Structured SOH prediction and model information.
        """
        if not isinstance(features, dict):
            raise TypeError("features must be a dictionary.")

        missing = [
            name for name in self.feature_names
            if name not in features
        ]
        unexpected = [
            name for name in features
            if name not in self.feature_names
        ]

        if missing:
            raise ValueError(f"Missing required features: {missing}")

        if unexpected:
            raise ValueError(f"Unexpected features: {unexpected}")

        row = pd.DataFrame(
            [[features[name] for name in self.feature_names]],
            columns=self.feature_names,
        )

        # Reject missing, non-numeric, or infinite input values.
        row = row.apply(pd.to_numeric, errors="raise")

        if row.isna().any().any():
            raise ValueError("Feature values must not be missing.")

        if not row.map(lambda value: abs(value) != float("inf")).all().all():
            raise ValueError("Feature values must be finite.")

        prediction = float(self.model.predict(row)[0])

        return {
            "prediction_type": "SOH",
            "soh_percent": prediction,
            "battery_health_status": (
                "within_0_to_100_range"
                if 0 <= prediction <= 100
                else "outside_expected_range"
            ),
            "model_name": self.metadata["model_name"],
            "prediction_timing": "after_discharge_cycle",
        }
