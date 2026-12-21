import logging
import re
import numpy as np
from config.logging_config import configure_logging
from industrial_ai.explanation_service import BatteryExplanationService
configure_logging()

logger = logging.getLogger(__name__)
from contextlib import asynccontextmanager
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from config.settings import BATTERY_FEATURES_PATH, REPORTS_DIR
from industrial_ml.inference import IndustrialInferenceEngine
from industrial_ml.health_intelligence import BatteryHealthIntelligence
from app.battery_service import (
    get_valid_battery_record,
    extract_soh_features,
    save_health_report
)
import ast
import pandas as pd
from fastapi import HTTPException
import json
from pathlib import Path

# --------------------------------------------------
# 1. API request schema
# --------------------------------------------------

class HealthPredictionRequest(BaseModel):

    battery_id: str = Field(
        min_length=1,
        description="Battery identifier, for example B0006"
    )

    cycle: int = Field(
        gt=0,
        description="Original dataset cycle number"
    )
    
class HealthExplanationRequest(HealthPredictionRequest):

    user_question: str = Field(
        default="Explain the battery health assessment.",
        min_length=1,
        description="Question about the battery health assessment."
    )


def calculate_measurement_mean(value):
    """
    Calculate the average of measurements within a cycle.

    Supports:
    - Numeric values
    - Python lists and tuples
    - NumPy arrays
    - Array-like strings with or without commas
    """

    if value is None:
        return None

    if isinstance(value, str):

        # Extract numeric values from array-like strings.
        numbers = re.findall(
            r"[-+]?(?:\d*\.)?\d+(?:[eE][-+]?\d+)?",
            value
        )

        if not numbers:
            return None

        values = numbers

    elif isinstance(value, (list, tuple, np.ndarray)):
        values = np.asarray(value).flatten()

    else:
        values = [value]

    numeric_values = pd.to_numeric(
        pd.Series(values),
        errors="coerce"
    ).dropna()

    # Ignore invalid and infinite measurements.
    numeric_values = numeric_values[
        np.isfinite(numeric_values)
    ]

    if numeric_values.empty:
        return None

    return float(numeric_values.mean())



# --------------------------------------------------
# 2. Initialize application resources
# --------------------------------------------------
#This initializes the dataset and ML models when the API starts, rather than loading them for every incoming request.

@asynccontextmanager
async def lifespan(app: FastAPI):

    # -------------------------------
    # Application startup
    # -------------------------------

    # Load processed dataset once when API starts
    df = pd.read_csv(BATTERY_FEATURES_PATH)
    # Load complete historical dataset for dashboard analytics
    historical_data_path = Path(BATTERY_FEATURES_PATH).with_name(
        "nasa_battery_cycles.csv"
    )
    historical_df = pd.read_csv(
        historical_data_path,
        engine="python"
    )

    # Load trained prediction models
    inference_engine = IndustrialInferenceEngine()

    # Initialize health intelligence layer
    health_engine = BatteryHealthIntelligence(
        inference_engine=inference_engine
    )
    explanation_service = BatteryExplanationService()
    app.state.explanation_service = explanation_service
    # Store resources for API endpoints
    app.state.df = df
    app.state.historical_df = historical_df
    app.state.inference_engine = inference_engine
    app.state.health_engine = health_engine

    logger.info("Battery Health API started successfully.")

    # Application remains active while serving requests
    yield

    # -------------------------------
    # Application shutdown
    # -------------------------------

    logger.info("Battery Health API shutting down.")



# --------------------------------------------------
# 3. Create FastAPI application
# --------------------------------------------------

app = FastAPI(
    title="Industrial Battery Health API",
    description=(
        "API for battery SOH prediction, RUL estimation "
        "and battery health reporting."
    ),
    version="1.0.0",
    lifespan=lifespan
    
)

@app.get("/")
def root():

    return {
        "message": "Welcome to Industrial Battery Health API",
        "documentation": "/docs",
        "available_endpoints": [
            "/health",
            "/batteries",
            "/predict/health"
        ]
    }

# --------------------------------------------------
# 4. Health check endpoint
# --------------------------------------------------

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "service": "Industrial Battery Health API"
    }


# --------------------------------------------------
# 5. List available batteries
# --------------------------------------------------

@app.get("/batteries")
def get_available_batteries():

    df = app.state.df

    batteries = sorted(
        df["battery_id"].dropna().unique().tolist()
    )

    return {
        "total_batteries": len(batteries),
        "batteries": batteries
    }
    
# historical data endpoint

@app.get("/batteries/{battery_id}/history")
def get_battery_history(
    battery_id: str,
    cycle_type: str | None = None
    ):
    """
    Return complete historical records for a battery.

    Optionally filter by cycle type:
    charge, discharge, or impedance.
    """

    df = app.state.historical_df

    # Validate battery ID
    battery_ids = df["battery_id"].dropna().unique()

    if battery_id not in battery_ids:
        raise HTTPException(
            status_code=404,
            detail=f"Battery {battery_id} not found."
        )

    # Retrieve all historical records for the battery
    battery_history = df[
        df["battery_id"] == battery_id
    ].copy()

    # Optional cycle-type filtering
    if cycle_type:
        battery_history = battery_history[
            battery_history["type"].str.lower()
            == cycle_type.lower()
        ]

    # Sort records chronologically
    battery_history = battery_history.sort_values(
        by=["cycle", "type"]
    )

    # Convert NaN values to JSON null safely
    records = json.loads(
        battery_history.to_json(orient="records")
    )

    return {
        "battery_id": battery_id,
        "cycle_type_filter": cycle_type,
        "total_records": len(records),
        "cycle_types_available": sorted(
            df["type"].dropna().unique().tolist()
        ),
        "records": records
    }

@app.get("/batteries/{battery_id}/analytics")
def get_battery_analytics(
    battery_id: str,
    cycle_type: str | None = None
):
    """
    Return summarized historical measurements
    for interactive dashboard visualizations.
    """

    historical_df = app.state.historical_df
    ml_df = app.state.df

    if battery_id not in historical_df["battery_id"].values:
        raise HTTPException(
            status_code=404,
            detail=f"Battery {battery_id} not found."
        )

    battery_df = historical_df[
        historical_df["battery_id"] == battery_id
    ].copy()

    if cycle_type:
        battery_df = battery_df[
            battery_df["type"].str.lower()
            == cycle_type.lower()
        ]

    # Retrieve SOH labels from the processed ML dataset.
    soh_lookup = {}
    # we use the processed dataset only to retrieve SOH labels. The historical measurements still come from the complete dataset.
    soh_records = ml_df[
        ml_df["battery_id"] == battery_id
    ][["cycle", "SOH"]].drop_duplicates(
        subset=["cycle"]
    )

    for _, row in soh_records.iterrows():
        if pd.notna(row["SOH"]):
            soh_lookup[int(row["cycle"])] = float(row["SOH"])

    # Summarize measurements within each cycle.
    records = []

    for _, row in battery_df.iterrows():

        cycle = int(row["cycle"])

        records.append({
            "battery_id": battery_id,
            "cycle": cycle,
            "type": row["type"],
            "ambient_temperature": calculate_measurement_mean(
                row.get("ambient_temperature")
            ),
            "soh": soh_lookup.get(cycle),
            "voltage_mean": calculate_measurement_mean(
                row.get("Voltage_measured")
            ),
            "current_mean": calculate_measurement_mean(
                row.get("Current_measured")
            ),
            "temperature_mean": calculate_measurement_mean(
                row.get("Temperature_measured")
            ),
            "capacity": calculate_measurement_mean(
                row.get("Capacity")
            ),
            "re": calculate_measurement_mean(row.get("Re")),
            "rct": calculate_measurement_mean(row.get("Rct")),
        })

    return {
        "battery_id": battery_id,
        "cycle_type_filter": cycle_type,
        "total_records": len(records),
        "records": records
    }


@app.get("/batteries/{battery_id}/summary")
def get_battery_summary(battery_id: str):
    """
    Return compact historical data and ML coverage metrics
    for the selected battery.
    """

    historical_df = app.state.historical_df
    ml_df = app.state.df

    # Validate battery availability in historical data.
    battery_history = historical_df[
        historical_df["battery_id"] == battery_id
    ].copy()

    if battery_history.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No historical data found for {battery_id}"
        )

    # Get ML feature records for the selected battery.
    battery_ml = ml_df[
        ml_df["battery_id"] == battery_id
    ].copy()

    # Count historical records by cycle type.
    cycle_counts = (
        battery_history["type"]
        .str.lower()
        .value_counts()
    )

    # Count distinct historical and ML-eligible cycles.
    historical_cycles = set(
        battery_history["cycle"].dropna().astype(int)
    )

    ml_cycles = set(
        battery_ml["cycle"].dropna().astype(int)
    )

    # Count cycles having valid SOH labels.
    valid_soh_cycles = (
        battery_ml.loc[
            battery_ml["SOH"].notna(), "cycle"
        ]
        .dropna()
        .astype(int)
        .nunique()
    )

    return {
        "battery_id": battery_id,

        "total_historical_records": int(
            len(battery_history)
        ),

        "total_historical_cycles": len(
            historical_cycles
        ),

        "charge_records": int(
            cycle_counts.get("charge", 0)
        ),

        "discharge_records": int(
            cycle_counts.get("discharge", 0)
        ),

        "impedance_records": int(
            cycle_counts.get("impedance", 0)
        ),

        "valid_soh_cycles": int(
            valid_soh_cycles
        ),

        "cycles_with_ml_features": len(
            ml_cycles
        ),

        "historical_cycles_without_ml_features": len(
            historical_cycles - ml_cycles
        )
    }

def generate_health_report(battery_id: str, cycle: int):

    df = app.state.df
    inference_engine = app.state.inference_engine
    health_engine = app.state.health_engine

    try:
        battery_record = get_valid_battery_record(
            df=df,
            battery_id=battery_id,
            cycle=cycle
        )

    except ValueError as error:
        raise HTTPException(
            status_code=404,
            detail=str(error)
        )

    soh_features = extract_soh_features(
        record=battery_record,
        feature_names=inference_engine.soh_predictor.feature_names
    )

    return health_engine.generate_report(
        battery_id=battery_id,
        cycle=cycle,
        soh_features=soh_features
    )

# --------------------------------------------------
# 6. Generate battery health report
# --------------------------------------------------

@app.post("/predict/health")
def predict_battery_health(request: HealthPredictionRequest):

    battery_id = request.battery_id.strip().upper()
    cycle = request.cycle

    report = generate_health_report(
        battery_id=battery_id,
        cycle=cycle
    )

    report_path = save_health_report(
        report=report,
        reports_dir=REPORTS_DIR
    )

    return {
        "status": "success",
        "message": "Battery health prediction completed successfully.",
        "report": report,
        "report_file": report_path.name
    }
    
@app.post("/explain/health")
def explain_battery_health(request: HealthExplanationRequest):

    battery_id = request.battery_id.strip().upper()
    cycle = request.cycle

    # Generate the original ML assessment report.
    report = generate_health_report(
        battery_id=battery_id,
        cycle=cycle
    )

    # Generate and validate the AI explanation.
    explanation_service = app.state.explanation_service

    try:
        explanation = explanation_service.explain(
            report=report,
            user_question=request.user_question
        )

    except Exception:
        logger.exception("Battery health explanation failed.")

        raise HTTPException(
            status_code=502,
            detail="Unable to generate a validated battery health explanation."
        )

    return {
        "status": "success",
        "message": "Battery health explanation generated successfully.",
        "report": report,
        "explanation": explanation.model_dump()
    }
# to start the FAST API server:python -m uvicorn app.api:app --reload 
# without reload: uvicorn app.api:app --host 127.0.0.1 --port 8000
# run : http://127.0.0.1:8000/docs FastApi link
# user has to apss the response in the body of predict_battery_health in api : {
#   "battery_id": "B0006",
#   "cycle": 102
