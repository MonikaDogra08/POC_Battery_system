
import json

# from langchain_core.messages import SystemMessage
from pydantic import ValidationError

from industrial_ai.context_builder import (
    build_llm_context,
    ReportValidationError,
)
from industrial_ai.prompts import build_battery_prompt
from industrial_ai.llm_client import (
    BatteryLLMClient,
    LLMClientError,
)
from industrial_ai.response_schema import BatteryExplanation
from industrial_ai.evidence_validator import (
    validate_evidence,
    EvidenceValidationError,
)
from industrial_ai.numerical_validator import (
    validate_numerical_consistency,
    NumericalValidationError,
)

from industrial_ai.scope_classifier import (
    BatteryScopeClassifier,
    OUT_OF_SCOPE_MESSAGE,
)
class ExplanationServiceError(RuntimeError):
    """Raised when a battery explanation cannot be generated or validated."""


class BatteryExplanationService:
    """
    Coordinates battery report validation, LLM generation,
    structured response parsing and output validation.
    """

    def __init__(self, llm_client=None):
        self.llm_client = llm_client or BatteryLLMClient()
        self.scope_classifier = BatteryScopeClassifier(self.llm_client)
        self.prompt = build_battery_prompt()
        
    def _parse_llm_json(self, raw_response: str) -> dict:
        """Parse JSON returned by the LLM."""

        try:
            cleaned_response = raw_response.strip()

            if cleaned_response.startswith("```"):
                lines = cleaned_response.splitlines()

                if lines and lines[0].strip().startswith("```"):
                    lines = lines[1:]

                if lines and lines[-1].strip() == "```":
                    lines = lines[:-1]

                cleaned_response = "\n".join(lines).strip()

            response_data = json.loads(cleaned_response)

            if not isinstance(response_data, dict):
                raise ExplanationServiceError(
                    "The LLM response must be a JSON object."
                )

            return response_data

        except json.JSONDecodeError as exc:
            raise ExplanationServiceError(
                "The LLM did not return valid JSON."
            ) from exc
        
    def _generate_with_evidence_retry(
        self,
        messages,
        context: dict,
        ) -> dict:
        """
        Generate an explanation and retry once if evidence is invalid.

        All responses must still pass the normal validation pipeline.
        """

        raw_response = self.llm_client.generate(messages)
        print("\n========== RAW QWEN RESPONSE ==========")
        print(raw_response)
        print("=======================================\n")
        response_data = self._parse_llm_json(raw_response)

        try:
            # Check the response's evidence against the original context.
            self._validate_response_evidence(response_data, context)
            return response_data

        except EvidenceValidationError:
            allowed_fields = context.get("evidence_fields", [])

            retry_messages = list(messages)

            retry_messages.append(
                (
                    "human",
                    """
        Your previous response contained an invalid evidence reference.

        Regenerate the complete JSON response.

        You may ONLY use these exact evidence paths:
        {allowed_fields}

        Do not create, modify, or expand any evidence path.
        If no approved field supports the answer, return an empty evidence list.

        Return valid JSON only.
    """.format(
                        allowed_fields=json.dumps(allowed_fields)
                    ),
                )
            )

            raw_response = self.llm_client.generate(retry_messages)
            response_data = self._parse_llm_json(raw_response)

            # Do not allow another retry.
            self._validate_response_evidence(response_data, context)

            return response_data
    
    def _validate_response_evidence(
        self,
        response_data: dict,
        context: dict,
        ) -> None:
        """Check raw LLM evidence paths against the context allowlist."""

        allowed_fields = set(context.get("evidence_fields", []))

        evidence = response_data.get("evidence", [])

        if not isinstance(evidence, list):
            raise EvidenceValidationError(
                "LLM evidence must be a list."
            )

        for item in evidence:
            if isinstance(item, str):
                field_path = item
            elif isinstance(item, dict):
                field_path = item.get("report_field")
            else:
                raise EvidenceValidationError(
                    "Invalid evidence item format."
                )

            if not isinstance(field_path, str) or not field_path.strip():
                raise EvidenceValidationError(
                    "Evidence must contain a valid report_field."
                )

            if field_path not in allowed_fields:
                raise EvidenceValidationError(
                    f"Evidence field '{field_path}' is not approved."
                )

    def _build_assessment_interpretation(self, report: dict) -> dict:
        """Derive authoritative battery assessment facts from the report."""

        soh = report["predictions"]["soh"]["soh_percent"]
        eol_threshold = report["predictions"]["rul"][
            "eol_threshold_soh_percent"
        ]
        rul = report["predictions"]["rul"]["rul_observations"]
        rul_status = report["health_indicators"]["rul_status"]

        if soh < eol_threshold:
            soh_interpretation = "below_project_eol_threshold"
        elif soh == eol_threshold:
            soh_interpretation = "at_project_eol_threshold"
        else:
            soh_interpretation = "above_project_eol_threshold"

        return {
            "soh_interpretation": soh_interpretation,
            "eol_threshold_crossed": soh < eol_threshold,
            "rul_is_zero": rul == 0,
            "rul_prediction_generated": rul_status == "generated",
        }

    def explain(
        self,
        report: dict,
        user_question: str = "Explain the battery health assessment.",
    ) -> BatteryExplanation:
        """
        Generate and validate a battery assessment explanation.

        The original ML report remains unchanged.
        """
        
        if not isinstance(user_question, str) or not user_question.strip():
            raise ExplanationServiceError(
                "A valid user question is required."
            )

        try:
            # 1. Validate the report before making any LLM calls.
            context = build_llm_context(report)

            context["assessment_interpretation"] = (
                self._build_assessment_interpretation(report)
            )

            print("\n========== LLM INPUT CONTEXT ==========")
            print(json.dumps(context, indent=2))
            print("=======================================\n")
            print("\n========== ASSESSMENT INTERPRETATION ==========")
            print(json.dumps(context["assessment_interpretation"], indent=2))
            print("===============================================\n")
            
            # 2. Check whether the question belongs to the application.
            if not self.scope_classifier.is_in_scope(user_question):
                return BatteryExplanation(
                    battery_id=report["battery_id"],
                    cycle=report["cycle"],
                    answer=OUT_OF_SCOPE_MESSAGE,
                    key_observations=[],
                    evidence=[],
                    recommended_actions=[],
                    limitations=[],
                    status="out_of_scope",
                    predictions=None,
                )
        
            messages = self.prompt.format_messages(
                user_question=user_question,
                report_context=json.dumps(
                    context,
                    indent=2,
                    ensure_ascii=False,
                ),
            )
            print("\n========== ACTUAL PROMPT MESSAGES ==========")

            for message in messages:
                print(f"\n--- {message.type.upper()} ---")
                print(message.content)

            print("============================================\n")

            # 4. Generate the explanation.
            # Retry once only if Qwen generates an unsupported evidence path.
            response_data = self._generate_with_evidence_retry(
                messages=messages,
                context=context,
            )
            
            # 6. Validate the original LLM response BEFORE modifying it.
            # This ensures missing fields and altered predictions are detected.

            llm_explanation = BatteryExplanation.model_validate(response_data)
            # Python will inject authoritative predictions if they are missing.

            if llm_explanation.predictions is not None:
                validate_numerical_consistency(llm_explanation, report)

            # Convert the validated response back into a dictionary.
            response_data = llm_explanation.model_dump()

            # 7. Inject authoritative values from the original ML report.
            # The final response must use the original ML predictions.

            predictions = report["predictions"]

            response_data["battery_id"] = report["battery_id"]
            response_data["cycle"] = report["cycle"]

            response_data["limitations"] = list(report["limitations"])

            response_data["predictions"] = {
                "soh_percent": predictions["soh"]["soh_percent"],
                "rul_observations": predictions["rul"]["rul_observations"],
                "rul_rounded_observations": (
                    predictions["rul"]["rul_rounded_observations"]
                ),
                "eol_threshold_soh_percent": (
                    predictions["rul"]["eol_threshold_soh_percent"]
                ),
                "rul_target_unit": predictions["rul"]["target_unit"],
            }

            # 7. Normalize and verify evidence against the original report.
            normalized_evidence = []

            for item in response_data.get("evidence", []):

                field_path = (
                    item if isinstance(item, str)
                    else item.get("report_field") if isinstance(item, dict)
                    else None
                )

                if not field_path:
                    raise ExplanationServiceError("Invalid evidence format.")

                value = report

                for key in field_path.split("."):
                    if not isinstance(value, dict) or key not in value:
                        raise EvidenceValidationError(
                            f"Evidence field does not exist: {field_path}"
                        )
                    value = value[key]

                normalized_evidence.append({
                    "report_field": field_path,
                    "observation": (
                        f"Source value: {json.dumps(value, ensure_ascii=False)}"
                    )
                })

            response_data["evidence"] = normalized_evidence

            # 8. Validate the generated response.
            explanation = BatteryExplanation.model_validate(response_data)

            validate_evidence(explanation, report)

            validate_numerical_consistency(explanation, report)

            return explanation


        except (
            ReportValidationError,
            EvidenceValidationError,
            NumericalValidationError,
            ValidationError,
            LLMClientError,
            ExplanationServiceError,
        ):
            raise

        except Exception as exc:
            raise ExplanationServiceError(
                "Unexpected failure while generating the battery explanation."
            ) from exc
