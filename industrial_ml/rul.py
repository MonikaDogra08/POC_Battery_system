
# from pathlib import Path
# import json

# import joblib
# import pandas as pd


# PROJECT_ROOT = Path(__file__).resolve().parents[1]

# MODEL_PATH = (
#     PROJECT_ROOT
#     / "Notebooks"
#     / "artifacts"
#     / "rul"
#     / "rul_ridge_pipeline.joblib"
# )

# METADATA_PATH = (
#     PROJECT_ROOT
#     / "Notebooks"
#     / "artifacts"
#     / "rul"
#     / "rul_ridge_metadata.json"
# )

import json

import joblib
import pandas as pd

from config.settings import RUL_MODEL_PATH, RUL_METADATA_PATH

class RULPredictor:
    """Load and run the trained battery RUL prediction pipeline."""

    def __init__(self):
        if not RUL_MODEL_PATH.exists():
            raise FileNotFoundError(
                f"RUL model not found: {RUL_MODEL_PATH}. "
                "Run the RUL model-training and saving cell first."
            )

        if not RUL_METADATA_PATH.exists():
            raise FileNotFoundError(
                f"RUL metadata not found: {RUL_METADATA_PATH}"
            )

        self.model = joblib.load(RUL_MODEL_PATH)

        with RUL_METADATA_PATH.open("r", encoding="utf-8") as file:
            self.metadata = json.load(file)

        self.feature_names = self.metadata["features"]

    def predict(self, features: dict) -> dict:
        """
        Predict remaining discharge observations from current SOH.

        Parameters
        ----------
        features : dict
            SOH value for a single completed discharge cycle.

        Returns
        -------
        dict
            Structured RUL prediction and model information.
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

        if not row.map(
            lambda value: abs(value) != float("inf")
        ).all().all():
            raise ValueError("Feature values must be finite.")

        raw_prediction = float(self.model.predict(row)[0])

        # RUL cannot be physically negative.
        rul_prediction = max(0.0, raw_prediction)

        return {
            "prediction_type": "RUL",
            "rul_observations": rul_prediction,
            "rul_rounded_observations": round(rul_prediction),
            "raw_model_prediction": raw_prediction,
            "target_unit": self.metadata["target_unit"],
            "eol_threshold_soh_percent": (
                self.metadata["eol_threshold_soh_percent"]
            ),
            "model_name": self.metadata["model_name"],
            "prediction_timing": "after_discharge_cycle",
        }
