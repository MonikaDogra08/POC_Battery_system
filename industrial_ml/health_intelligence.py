from industrial_ml.inference import IndustrialInferenceEngine


class BatteryHealthIntelligence:
    """
    Combines SOH and RUL predictions into a structured
    battery-health intelligence report.
    """

    def __init__(self, inference_engine=None):
        self.inference_engine = (
            inference_engine or IndustrialInferenceEngine()
        )

    def generate_report(
        self,
        battery_id: str,
        cycle: int,
        soh_features: dict
    ) -> dict:
        """
        Generate a battery-health report after a completed
        discharge cycle.

        Parameters
        ----------
        battery_id : str
            Battery identifier, for example B0005.

        cycle : int
            Original NASA dataset cycle number.

        soh_features : dict
            Features required by the SOH prediction model.
        """

        # Validate report-level metadata
        if not isinstance(battery_id, str) or not battery_id.strip():
            raise ValueError("battery_id must be a non-empty string.")

        if isinstance(cycle, bool) or not isinstance(cycle, int) or cycle < 1:
            raise ValueError("cycle must be a positive integer.")

        # Step 1: Predict State of Health
        soh_result = self.inference_engine.predict_soh(soh_features)

        soh_value = float(soh_result["soh_percent"])
        soh_status = soh_result["battery_health_status"]

        # Step 2: Generate RUL only when SOH is within its expected range
        if soh_status == "within_0_to_100_range":
            rul_result = self.inference_engine.predict_rul(
                {"SOH": soh_value}
            )
            rul_status = "generated"
        else:
            rul_result = None
            rul_status = "not_generated_invalid_soh_prediction"

        # Step 3: Compare SOH with the project's EOL threshold
        eol_threshold = 75.0

        if soh_status != "within_0_to_100_range":
            eol_proximity = "not_assessed_invalid_soh"
        elif soh_value <= eol_threshold:
            eol_proximity = "at_or_below_project_eol_threshold"
        else:
            eol_proximity = "above_project_eol_threshold"

        # Step 4: Assemble the structured report
        report = {
            "report_version": "1.0",
            "battery_id": battery_id,
            "cycle": cycle,
            "assessment_timing": "after_discharge_cycle",

            "predictions": {
                "soh": soh_result,
                "rul": rul_result
            },

            "health_indicators": {
                "soh_range_status": soh_status,
                "eol_threshold_soh_percent": eol_threshold,
                "eol_proximity": eol_proximity,
                "rul_status": rul_status
            },

            "model_information": {
                "soh_model": soh_result["model_name"],
                "rul_model": (
                    rul_result["model_name"]
                    if rul_result is not None
                    else None
                )
            },

            "limitations": [
                "SOH and RUL values are model estimates, not direct measurements.",
                "The 75% EOL threshold is a project-defined assumption.",
                "RUL is measured in remaining discharge observations, not days or hours.",
                "Models were developed using four NASA batteries; "
                "performance on independent batteries is not established.",
                "This report is not a certified battery safety assessment."
            ]
        }

        return report