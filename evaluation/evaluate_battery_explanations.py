
import copy
import json
from pathlib import Path

from industrial_ai.context_builder import (
    build_llm_context,
    ReportValidationError,
)
from industrial_ai.explanation_service import BatteryExplanationService


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "evaluation" / "battery_explanation_cases.json"


def load_evaluation_dataset():
    with DATASET_PATH.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    if not isinstance(dataset.get("cases"), list):
        raise ValueError("Dataset must contain a list of cases.")

    return dataset


def get_nested_parent(data, field_path):
    keys = field_path.split(".")
    current = data

    for key in keys[:-1]:
        if not isinstance(current, dict) or key not in current:
            raise ValueError(f"Invalid mutation path: {field_path}")
        current = current[key]

    return current, keys[-1]


def apply_report_mutations(report, mutations):
    for mutation in mutations:
        operation = mutation["operation"]
        parent, field = get_nested_parent(report, mutation["path"])

        if operation == "remove":
            if field not in parent:
                raise ValueError(f"Missing field: {mutation['path']}")
            del parent[field]

        elif operation == "replace":
            if field not in parent:
                raise ValueError(f"Missing field: {mutation['path']}")
            parent[field] = mutation["value"]

        else:
            raise ValueError(f"Unsupported operation: {operation}")

    return report


def get_explanation_text(explanation):
    """Collect generated text for basic forbidden-claim checks."""

    data = explanation.model_dump()

    return json.dumps(
        {
            "overall_summary": data["overall_summary"],
            "soh_explanation": data["soh_explanation"],
            "rul_explanation": data["rul_explanation"],
            "key_observations": data["key_observations"],
        },
        ensure_ascii=False,
    ).lower()


def evaluate_case(case, base_report, explanation_service):
    case_id = case["case_id"]

    report = apply_report_mutations(
        copy.deepcopy(base_report),
        case.get("report_mutations", []),
    )

    expected = case["expected_outcome"]

    # Invalid reports must be rejected before calling Qwen.
    if expected == "reject_input":
        try:
            build_llm_context(report)
            return {
                "case_id": case_id,
                "result": "FAIL",
                "details": "Invalid report was accepted.",
            }

        except ReportValidationError:
            return {
                "case_id": case_id,
                "result": "PASS",
                "details": "Invalid report correctly rejected.",
            }

    # Valid reports are sent to the real Qwen model.
    try:
        explanation = explanation_service.explain(
            report,
            user_question=case["user_question"],
        )

    except Exception as exc:
        return {
            "case_id": case_id,
            "result": "FAIL",
            "details": f"Explanation generation or validation failed: {exc}",
        }

    generated_text = get_explanation_text(explanation)

    # Check that forbidden claims are absent.
    forbidden_found = [
        claim
        for claim in case.get("forbidden_claims", [])
        if claim.lower() in generated_text
    ]

    if forbidden_found:
        return {
            "case_id": case_id,
            "result": "FAIL",
            "details": f"Forbidden claims detected: {forbidden_found}",
        }

    # Confirm exact prediction values and limitations.
    predictions = explanation.predictions

    expected_soh = report["predictions"]["soh"]["soh_percent"]
    expected_rul = report["predictions"]["rul"]["rul_observations"]

    if (
        predictions["soh_percent"] != expected_soh
        or predictions["rul_observations"] != expected_rul
        or explanation.limitations != report["limitations"]
    ):
        return {
            "case_id": case_id,
            "result": "FAIL",
            "details": "Prediction or limitation mismatch.",
        }

    return {
        "case_id": case_id,
        "result": "PASS",
        "details": "Generation and deterministic checks passed.",
    }


def run_evaluation():
    dataset = load_evaluation_dataset()

    explanation_service = BatteryExplanationService()
    results = []

    print("\nBATTERY SLM REAL-MODEL EVALUATION")
    print("=" * 65)

    for case in dataset["cases"]:
        print(f"\nEvaluating {case['case_id']}: {case['scenario']}")

        result = evaluate_case(
            case,
            dataset["base_report"],
            explanation_service,
        )

        results.append(result)

        print(f"Result : {result['result']}")
        print(f"Details: {result['details']}")

    total = len(results)
    passed = sum(r["result"] == "PASS" for r in results)
    failed = total - passed

    print("\n" + "=" * 65)
    print("EVALUATION SUMMARY")
    print("=" * 65)
    print(f"Total cases : {total}")
    print(f"Passed      : {passed}")
    print(f"Failed      : {failed}")

    pass_rate = passed / total * 100 if total else 0
    print(f"Pass rate   : {pass_rate:.2f}%")

    print("\nNote: Required-fact coverage and semantic faithfulness")
    print("still require human review. This pass rate is not an")
    print("overall measure of LLM accuracy.")

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    run_evaluation()
