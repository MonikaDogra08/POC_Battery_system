import argparse   # Reads values in the terminal (like --battery-id B0005)
import json
import pandas as pd
import logging
from config.logging_config import configure_logging   
configure_logging()                                    
logger = logging.getLogger(__name__)                  
from pathlib import Path 
from datetime import datetime, timezone
from industrial_ml.inference import IndustrialInferenceEngine   
from industrial_ml.health_intelligence import BatteryHealthIntelligence 
from config.settings import (
    BATTERY_FEATURES_PATH,      
    REPORTS_DIR                 
)
from app.battery_service import (
    get_valid_battery_record,
    extract_soh_features,
    save_health_report
)
from industrial_ai.explanation_service import BatteryExplanationService

def parse_arguments():
    """Read battery ID and cycle number."""

    parser = argparse.ArgumentParser(
        description="Generate an industrial battery health report."
    )

    parser.add_argument(
        "--battery-id",
        required=True,
        help="Battery ID, for example B0005 or B0006."
    )

    parser.add_argument(
        "--cycle",
        type=int,
        required=True,
        help="Original dataset cycle number to assess."
    )
    parser.add_argument(
        "--explain",
        action="store_true",
        help="Generate and save an AI explanation of the battery health report."
        )

    return parser.parse_args()

# process_battery_request() :function is primarily for testing the complete workflow independently of command-line parsing and real model initialization.
def process_battery_request(
    df,
    battery_id,
    cycle,
    health_intelligence,
    feature_names,
    reports_dir
):
    """Execute the complete battery health reporting workflow."""

    record = get_valid_battery_record(
        df, battery_id, cycle
    )

    soh_features = extract_soh_features(
        record, feature_names
    )

    report = health_intelligence.generate_report(
        battery_id=battery_id,
        cycle=cycle,
        soh_features=soh_features
    )

    report_path = save_health_report(
        report, reports_dir
    )

    return report, report_path

def main():

    # 1. Read command-line arguments
    args = parse_arguments()
    battery_id = args.battery_id.strip().upper()
    cycle = args.cycle

    # 2. Define project paths
    df = pd.read_csv(BATTERY_FEATURES_PATH)

    # 4. Find the requested valid battery observation
    battery_record = get_valid_battery_record(
        df=df,
        battery_id=battery_id,
        cycle=cycle
    )

    # 5. Initialize inference engine
    inference_engine = IndustrialInferenceEngine()

    # 6. Extract the features required by the SOH model
    soh_features = extract_soh_features(
        record=battery_record,
        feature_names=inference_engine.soh_predictor.feature_names
    )

    # 7. Initialize Battery Health Intelligence
    health_engine = BatteryHealthIntelligence(
        inference_engine=inference_engine
    )

    # 8. Generate battery health report
    report = health_engine.generate_report(
        battery_id=battery_id,
        cycle=cycle,
        soh_features=soh_features
    )

    # 9. Save JSON report
    report_path = save_health_report(
        report=report,
        reports_dir=REPORTS_DIR
    )

    # 10. Display report
    print("\n========== BATTERY HEALTH REPORT ==========\n")
    print(json.dumps(report, indent=4))

    print("\nReport saved successfully:")
    print(report_path)

    print("\n============================================\n")
    # 11. Generate and save AI explanation (optional)
    if args.explain:
        explanation_service = BatteryExplanationService()

        explanation = explanation_service.explain(report)

        explanation_path = (
            Path(REPORTS_DIR)
            / f"{battery_id}_explanation_{cycle}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
        )

        with explanation_path.open("w", encoding="utf-8") as file:
            json.dump(
                explanation.model_dump(),
                file,
                indent=4,
                ensure_ascii=False
            )

        print("\nAI explanation saved successfully:")
        print(explanation_path)


if __name__ == "__main__":
    try:
        main()

    except ValueError as error:            #Handles invalid battery IDs, cycles, and validation errors
        print(f"\nError: {error}")
        raise SystemExit(1)
    
    except FileNotFoundError as error:
        logger.exception("Required file or dataset not found: %s", error)
        raise SystemExit(1)


# to run this module use:  python -m app.run_battery_health --battery-id B0006 --cycle 100 
#python -m app.run_battery_health --battery-id B0006 --cycle 100 --explain

# we genarised this code using argparse ( which can help us to test it for any battery from cmd line)
# argparse	--->Accepts user input from the terminal
# --battery-id	--->Specifies which battery to assess
# .strip().upper()	--->Normalizes input such as b0005
# available_batteries--->Checks available battery IDs
# battery_records.empty	--->Prevents processing batteries without valid SOH observations