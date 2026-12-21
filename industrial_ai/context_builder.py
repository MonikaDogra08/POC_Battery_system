
from math import isfinite
from typing import Any


class ReportValidationError(ValueError):
    """Raised when the ML report is incomplete or contains invalid data."""


def _require_dict(data: Any, field_name: str) -> dict:
    if not isinstance(data, dict):
        raise ReportValidationError(
            f"'{field_name}' must be a dictionary."
        )
    return data


def _require_number(data: dict, key: str, section: str) -> int | float:
    value = data.get(key)

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ReportValidationError(
            f"'{section}.{key}' must be numeric."
        )

    if not isfinite(value):
        raise ReportValidationError(
            f"'{section}.{key}' must be finite."
        )

    return value


def build_llm_context(report: dict) -> dict:
    """
    Extract validated information from an existing battery ML report.

    This function does not calculate or modify SOH or RUL predictions.
    The original report remains unchanged.
    """

    report = _require_dict(report, "report")

    battery_id = report.get("battery_id")
    cycle = report.get("cycle")

    if not isinstance(battery_id, str) or not battery_id.strip():
        raise ReportValidationError("A valid battery_id is required.")

    if isinstance(cycle, bool) or not isinstance(cycle, int) or cycle < 1:
        raise ReportValidationError("Cycle must be a positive integer.")

    predictions = _require_dict(
        report.get("predictions"), "predictions"
    )

    soh = _require_dict(predictions.get("soh"), "predictions.soh")
    rul = _require_dict(predictions.get("rul"), "predictions.rul")

    health = _require_dict(
        report.get("health_indicators"), "health_indicators"
    )

    models = _require_dict(
        report.get("model_information"), "model_information"
    )

    limitations = report.get("limitations")

    if not isinstance(limitations, list) or not all(
        isinstance(item, str) and item.strip()
        for item in limitations
    ):
        raise ReportValidationError(
            "'limitations' must be a list of non-empty strings."
        )

    soh_percent = _require_number(
        soh, "soh_percent", "predictions.soh"
    )

    rul_observations = _require_number(
        rul, "rul_observations", "predictions.rul"
    )

    rul_rounded = rul.get("rul_rounded_observations")

    if isinstance(rul_rounded, bool) or not isinstance(rul_rounded, int):
        raise ReportValidationError(
            "'predictions.rul.rul_rounded_observations' must be an integer."
        )

    eol_threshold = _require_number(
        rul, "eol_threshold_soh_percent", "predictions.rul"
    )
    
    # Validate battery-specific numerical ranges.

    if not 0 <= soh_percent <= 100:
        raise ReportValidationError(
            "SOH must be between 0 and 100 percent."
        )

    if rul_observations < 0:
        raise ReportValidationError(
            "RUL cannot be negative."
        )

    if rul_rounded < 0:
        raise ReportValidationError(
            "Rounded RUL cannot be negative."
        )

    if not 0 <= eol_threshold <= 100:
        raise ReportValidationError(
            "EOL threshold must be between 0 and 100 percent."
        )

    target_unit = rul.get("target_unit")

    if not isinstance(target_unit, str) or not target_unit.strip():
        raise ReportValidationError(
            "A valid RUL target_unit is required."
        )

    soh_model = models.get("soh_model")
    rul_model = models.get("rul_model")

    if not isinstance(soh_model, str) or not soh_model.strip():
        raise ReportValidationError("A valid SOH model name is required.")

    if not isinstance(rul_model, str) or not rul_model.strip():
        raise ReportValidationError("A valid RUL model name is required.")

    return {
        "report_version": report.get("report_version"),
        "battery_id": battery_id,
        "cycle": cycle,
        "assessment_timing": report.get("assessment_timing"),

        "predictions": {
            "soh": {
                "soh_percent": soh_percent,
                "model_name": soh_model,
                "prediction_timing": soh.get("prediction_timing"),
                },
            # "soh": {
            #     "soh_percent": soh_percent,
            #     "battery_health_status": soh.get(

            #     ),
            #     "model_name": soh_model,
            #     "prediction_timing": soh.get("prediction_timing"),
            # },
            "rul": {
                "rul_observations": rul_observations,
                "rul_rounded_observations": rul_rounded,
                "target_unit": target_unit,
                "eol_threshold_soh_percent": eol_threshold,
                "model_name": rul_model,
                "prediction_timing": rul.get("prediction_timing"),
            },
        },

        "health_indicators": health,
        "model_information": models,
        "limitations": list(limitations),
        "metric_interpretation": {
            "soh_percent": {
                "meaning": "Estimated battery State of Health.",
                "unit": "percent",
                "cannot_be_used_as": "charging_efficiency",
            },
            "rul_observations": {
                "meaning": (
                    "The model predicts the number of remaining discharge "
                    "observations. One observation must not be assumed to "
                    "represent one complete discharge cycle."
                ),
                "unit": target_unit,
                "time_conversion_available": False,
                "do_not_convert_to": [
                    "days",
                    "hours",
                    "complete_cycles",
                ],
            },
            "charging_efficiency": {
                "available": False,
                "reason": (
                    "Charging efficiency is not provided by this assessment."
                ),
            },
        },
        "evidence_fields": [
            "battery_id",
            "cycle",
            "predictions.soh.soh_percent",
            # "predictions.soh.battery_health_status",
            "predictions.rul.rul_observations",
            "predictions.rul.rul_rounded_observations",
            "predictions.rul.target_unit",
            "predictions.rul.eol_threshold_soh_percent",
            "health_indicators.soh_range_status",
            "health_indicators.eol_threshold_soh_percent",
            "health_indicators.eol_proximity",
            "health_indicators.rul_status",
            "model_information",
            "limitations",
        ],
    }
