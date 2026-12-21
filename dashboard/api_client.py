
import requests

API_BASE_URL = "http://127.0.0.1:8000"


def get_batteries():
    response = requests.get(
        f"{API_BASE_URL}/batteries",
        timeout=10
    )
    response.raise_for_status()
    return response.json()


def get_health_prediction(battery_id: str, cycle: int):
    response = requests.post(
        f"{API_BASE_URL}/predict/health",
        json={
            "battery_id": battery_id,
            "cycle": cycle
        },
        timeout=30
    ) 
    response.raise_for_status()
    return response.json()


def get_health_explanation(
    battery_id: str,
    cycle: int,
    user_question: str = None
):
    payload = {
        "battery_id": battery_id,
        "cycle": cycle,
        "user_question": user_question
    }

    response = requests.post(
        f"{API_BASE_URL}/explain/health",
        json=payload,
        timeout=120
    )
    response.raise_for_status()
    return response.json()


def get_battery_analytics(
    battery_id: str,
    cycle_type: str = None
):
    params = {}

    if cycle_type:
        params["cycle_type"] = cycle_type

    response = requests.get(
        f"{API_BASE_URL}/batteries/{battery_id}/analytics",
        params=params,
        timeout=30,
    )

    response.raise_for_status()
    return response.json()
