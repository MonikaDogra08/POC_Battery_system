
import math


class NumericalValidationError(ValueError):
    """Raised when an LLM explanation changes numerical report values."""


def _get_number(data, path):
    current = data

    for key in path.split("."):
        if not isinstance(current, dict) or key not in current:
            raise NumericalValidationError(
                f"Required numerical field '{path}' is missing."
            )
        current = current[key]

    if (
        isinstance(current, bool)
        or not isinstance(current, (int, float))
        or not math.isfinite(current)
    ):
        raise NumericalValidationError(
            f"'{path}' must contain a finite number."
        )

    return float(current)


def validate_numerical_consistency(
    explanation: dict,
    report: dict,
) -> bool:
    """
    Verify that numerical values and units in the explanation
    match the original ML assessment report.

    The explanation schema must contain the original prediction
    values as explicit structured fields.
    """

    if hasattr(explanation, "model_dump"):
        explanation = explanation.model_dump()

    if not isinstance(explanation, dict) or not isinstance(report, dict):
        raise NumericalValidationError(
            "Explanation and report must be dictionaries or valid models."
        )

    predictions = explanation.get("predictions")

    if not isinstance(predictions, dict):
        raise NumericalValidationError(
            "Explanation must contain structured predictions."
        )

    expected_fields = {
        "soh_percent": "predictions.soh.soh_percent",
        "rul_observations": "predictions.rul.rul_observations",
        "rul_rounded_observations": (
            "predictions.rul.rul_rounded_observations"
        ),
        "eol_threshold_soh_percent": (
            "predictions.rul.eol_threshold_soh_percent"
        ),
    }

    expected_unit = report.get("predictions", {}).get(
        "rul", {}
    ).get("target_unit")

    if not isinstance(expected_unit, str) or not expected_unit.strip():
        raise NumericalValidationError(
            "Original RUL unit is missing."
        )

    for field, report_path in expected_fields.items():

        actual = predictions.get(field)
        expected = _get_number(report, report_path)

        if (
            isinstance(actual, bool)
            or not isinstance(actual, (int, float))
            or not math.isfinite(actual)
        ):
            raise NumericalValidationError(
                f"Explanation field '{field}' must be numeric."
            )

        if not math.isclose(
            float(actual),
            expected,
            rel_tol=1e-10,
            abs_tol=1e-10,
        ):
            raise NumericalValidationError(
                f"Numerical mismatch for '{field}': "
                f"expected {expected}, received {actual}."
            )

    actual_unit = predictions.get("rul_target_unit")

    if actual_unit != expected_unit:
        raise NumericalValidationError(
            f"RUL unit mismatch: expected '{expected_unit}', "
            f"received '{actual_unit}'."
        )

    # Validate SOH against the project-defined EOL threshold.
    soh = _get_number(report, "predictions.soh.soh_percent")
    eol_threshold = _get_number(
        report,
        "predictions.rul.eol_threshold_soh_percent",
    )

    if soh <= eol_threshold:
        expected_eol_proximity = "at_or_below_project_eol_threshold"
    else:
        expected_eol_proximity = "above_project_eol_threshold"

    actual_eol_proximity = (
        report.get("health_indicators", {}).get("eol_proximity")
    )

    if actual_eol_proximity != expected_eol_proximity:
        raise NumericalValidationError(
            "EOL proximity indicator contradicts SOH and EOL threshold."
        )

    # Validate that zero RUL is still a generated prediction.
    rul = _get_number(report, "predictions.rul.rul_observations")
    rul_status = (
        report.get("health_indicators", {}).get("rul_status")
    )

    if rul == 0 and rul_status != "generated":
        raise NumericalValidationError(
            "Zero RUL must be treated as a generated prediction, "
            "not as missing or unavailable."
        )

    return True
