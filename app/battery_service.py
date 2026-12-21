from datetime import datetime, timezone
from pathlib import Path
import json
import pandas as pd


#Find a valid battery record
def get_valid_battery_record(df, battery_id, cycle):
    """Find the requested battery cycle with a valid SOH value."""

    battery_records = df[df["battery_id"] == battery_id]

    if battery_records.empty:
        raise ValueError(
            f"Battery '{battery_id}' was not found."
        )

    valid_records = battery_records[
        battery_records["SOH"].notna()
    ].sort_values("cycle")

    if valid_records.empty:
        raise ValueError(
            f"No valid SOH observations found for {battery_id}."
        )

    selected_record = valid_records[
        valid_records["cycle"] == cycle
    ]

    if selected_record.empty:
        available_cycles = (
            valid_records["cycle"].astype(int).tolist()
        )

        raise ValueError(
            f"Cycle {cycle} is not available for SOH prediction "
            f"for battery {battery_id}.\n"
            f"Available valid cycles: {available_cycles}"
        )

    return selected_record.iloc[0]

#Extract model features
def extract_soh_features(record, feature_names):
    """Extract the exact features required by the SOH model."""

    return {
        feature: float(record[feature])
        for feature in feature_names
    }
    
#Save the JSON report
def save_health_report(report, reports_dir):

    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    battery_id = report["battery_id"]

    report_path = (
        reports_dir /
        f"{battery_id}_health_report_{timestamp}.json"
    )

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    return report_path

