
class EvidenceValidationError(ValueError):
    """Raised when an LLM explanation contains unsupported evidence."""


def _get_nested_value(data: dict, field_path: str):
    """
    Retrieve a value using a dotted field path.

    Example:
    predictions.soh.soh_percent
    """

    current = data

    for key in field_path.split("."):
        if not isinstance(current, dict) or key not in current:
            raise EvidenceValidationError(
                f"Evidence field '{field_path}' does not exist in the report."
            )

        current = current[key]

    return current


def validate_evidence(explanation, report: dict) -> bool:
    """
    Validate the evidence references supplied by the LLM.

    Checks:
    1. Every cited field is an approved report field.
    2. Every cited field actually exists in the report.
    3. Battery ID and cycle match the original report.
    4. Evidence is optional when an answer uses general
    battery engineering knowledge without battery-specific claims.

    Returns True when all checks pass.
    """

    # Support both Pydantic models and dictionaries.
    if hasattr(explanation, "model_dump"):
        explanation = explanation.model_dump()

    if not isinstance(explanation, dict):
        raise EvidenceValidationError(
            "Explanation must be a dictionary or Pydantic model."
        )

    if not isinstance(report, dict):
        raise EvidenceValidationError(
            "Original report must be a dictionary."
        )

    # Verify that the explanation refers to the correct assessment.
    if explanation.get("battery_id") != report.get("battery_id"):
        raise EvidenceValidationError(
            "Battery ID does not match the original report."
        )

    if explanation.get("cycle") != report.get("cycle"):
        raise EvidenceValidationError(
            "Cycle does not match the original report."
        )

    evidence = explanation.get("evidence")

    if not isinstance(evidence, list):
        raise EvidenceValidationError(
            "Explanation evidence must be a list."
        )

    # Only fields explicitly approved by the context builder are allowed.
    allowed_fields = {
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
        }

    for item in evidence:

        if hasattr(item, "model_dump"):
            item = item.model_dump()

        if not isinstance(item, dict):
            raise EvidenceValidationError(
                "Each evidence item must be a dictionary."
            )

        field_path = item.get("report_field")

        if not isinstance(field_path, str) or not field_path.strip():
            raise EvidenceValidationError(
                "Evidence must contain a valid report_field."
            )

        if field_path not in allowed_fields:
            raise EvidenceValidationError(
                f"Evidence field '{field_path}' is not approved."
            )

        # Confirm the approved field actually exists.
        _get_nested_value(report, field_path)

    return True
