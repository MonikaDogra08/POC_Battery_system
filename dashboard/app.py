import json
import requests
import pandas as pd
import plotly.express as px
import streamlit as st

from api_client import (
    get_batteries,
    get_health_prediction,
    get_battery_analytics,
    get_health_explanation,
)



# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Industrial Battery Intelligence",
    page_icon="🔋",
    layout="wide",
    initial_sidebar_state="expanded",
)



# --------------------------------------------------
# Professional industrial theme
# --------------------------------------------------

st.markdown(
    """
    <style>
    /* ---------- Main application ---------- */
    .stApp,
    [data-testid="stAppViewContainer"] {
        background-color: #0B1118;
        color: #E6EDF3;
    }

    [data-testid="stHeader"] {
        background-color: #0B1118;
    }

    /* Keep the top toolbar (including Deploy) visible */
    [data-testid="stToolbar"] {
        visibility: visible !important;
    }

    /* The >> button that reopens the sidebar: white icon, like << */
    [data-testid="stExpandSidebarButton"],
    [data-testid="stExpandSidebarButton"] *,
    [data-testid="stSidebarCollapsedControl"],
    [data-testid="stSidebarCollapsedControl"] *,
    [data-testid="collapsedControl"],
    [data-testid="collapsedControl"] * {
        visibility: visible !important;
        color: #FFFFFF !important;
        fill: #FFFFFF !important;
        opacity: 1 !important;
    }

    .block-container {
        padding-top: 2rem;
    }

    h1, h2, h3, p, label {
        color: #E6EDF3;
    }

    /* ---------- Sidebar ---------- */
    [data-testid="stSidebar"] {
        background-color: #080F17;
        border-right: 1px solid #233444;
    }

    [data-testid="stSidebar"] * {
        color: #E6EDF3;
    }

    /* ---------- Dropdowns (sidebar and main area) ---------- */
    /* Step 1: make every inner part transparent ... */
    [data-baseweb="select"] div,
    [data-baseweb="select"] span {
        background-color: transparent !important;
        color: #E6EDF3 !important;
    }

    /* Step 2: ... then colour the outer box (must come after step 1) */
    [data-baseweb="select"] {
        background-color: #172534 !important;
        border-radius: 8px !important;
    }

    [data-baseweb="select"] > div {
        background-color: #172534 !important;
        border: 1px solid #34495A !important;
        border-radius: 8px !important;
    }

    /* The selected value text */
    [data-baseweb="select"] input {
        background-color: transparent !important;
        color: #E6EDF3 !important;
        -webkit-text-fill-color: #E6EDF3 !important;
    }

    /* The options inside the dropdown list */
    ul[role="listbox"],
    li[role="option"] {
        background-color: #172534 !important;
        color: #E6EDF3 !important;
    }

    li[role="option"]:hover,
    li[role="option"][aria-selected="true"] {
        background-color: #23405A !important;
    }

    /* The dropdown arrow */
    [data-baseweb="select"] svg {
        fill: #55D27A !important;
        color: #55D27A !important;
    }

    /* Help tooltips (the small ? icons) and dropdown lists */
    [data-baseweb="popover"],
    [data-baseweb="popover"] > div,
    [data-baseweb="tooltip"],
    [data-testid="stTooltipContent"] {
        background-color: #172534 !important;
        color: #E6EDF3 !important;
        border-radius: 8px !important;
    }

    [data-baseweb="popover"] > div {
        border: 1px solid #34495A !important;
    }

    [data-testid="stTooltipContent"] p,
    [data-testid="stTooltipContent"] div {
        color: #E6EDF3 !important;
        background-color: transparent !important;
    }

    /* The list that opens when you click a dropdown */
    [data-baseweb="popover"] ul,
    [data-baseweb="popover"] [data-baseweb="menu"] {
        background-color: #172534 !important;
    }

    [data-baseweb="popover"] li {
        background-color: #172534 !important;
        color: #E6EDF3 !important;
    }

    [data-baseweb="popover"] li:hover {
        background-color: #23405A !important;
    }

    /* ---------- Number input ---------- */
    [data-testid="stNumberInput"] [data-baseweb="input"] {
        background-color: #172534 !important;
        border: 1px solid #34495A !important;
        border-radius: 8px !important;
    }

    [data-testid="stNumberInput"] [data-baseweb="base-input"] {
        background-color: #172534 !important;
        border: none !important;
    }

    [data-testid="stNumberInput"] input {
        background-color: #172534 !important;
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
    }

    [data-testid="stNumberInput"] button {
        background-color: #172534 !important;
        border: none !important;
    }

    [data-testid="stNumberInput"] button svg {
        fill: #E6EDF3 !important;
    }

    /* ---------- Dashboard header ---------- */
    .main-header {
        background: linear-gradient(
            115deg,
            #111D29 0%,
            #142C3C 65%,
            #15513F 100%
        );
        padding: 26px 30px;
        border: 1px solid #263C4B;
        border-radius: 12px;
        margin-bottom: 22px;
    }

    .main-header h1 {
        color: #FFFFFF;
        font-size: 28px;
        font-weight: 700;
        margin: 0 0 6px 0;
        padding: 0;
    }

    .main-header p {
        color: #A9BAC8;
        margin: 0;
        font-size: 14px;
    }

    /* ---------- KPI cards ---------- */
    div[data-testid="stMetric"] {
        background-color: #111C27;
        border: 1px solid #263746;
        border-left: 3px solid #55D27A;
        padding: 14px 16px;
        border-radius: 10px;
        min-height: 130px;
    }

    div[data-testid="stMetricLabel"] {
        color: #A9BAC8;
    }

    div[data-testid="stMetricValue"] {
        color: #FFFFFF;
        font-weight: 700;
    }

    /* Battery health ring card */
    .health-card {
        display: flex;
        align-items: center;
        gap: 18px;
        background-color: #111C27;
        border: 1px solid #263746;
        border-radius: 10px;
        padding: 14px 18px;
        height: 130px;
        box-sizing: border-box;
    }

    .health-ring {
        width: 96px;
        height: 96px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }

    .health-ring-inner {
        width: 74px;
        height: 74px;
        border-radius: 50%;
        background-color: #111C27;
        display: flex;
        align-items: center;
        justify-content: center;
        color: #FFFFFF;
        font-size: 20px;
        font-weight: 700;
    }

    .health-label {
        color: #A9BAC8;
        font-size: 14px;
    }

    .health-status {
        font-size: 18px;
        font-weight: 700;
        margin-top: 4px;
    }

    /* ---------- Buttons ---------- */
    div.stButton > button[kind="primary"] {
        background-color: #238B50;
        border: 1px solid #238B50;
        color: #FFFFFF;
        border-radius: 8px;
        font-weight: 600;
    }

    div.stButton > button[kind="primary"]:hover {
        background-color: #2BA45F;
        border-color: #2BA45F;
        color: #FFFFFF;
    }

    /* Download button (was white with white text) */
    [data-testid="stDownloadButton"] button {
        background-color: transparent;
        border: 1px solid #238B50;
        border-radius: 8px;
        font-weight: 600;
    }

    [data-testid="stDownloadButton"] button,
    [data-testid="stDownloadButton"] button p {
        color: #55D27A !important;
    }

    [data-testid="stDownloadButton"] button:hover {
        background-color: #15301F;
        border-color: #55D27A;
    }

    /* ---------- Messages and expander ---------- */
    [data-testid="stAlert"] {
        background-color: #142534 !important;
        border: 1px solid #294457 !important;
    }

    [data-testid="stExpander"] {
        background-color: #111C27;
        border: 1px solid #263746;
        border-radius: 10px;
    }

    .small-note {
        color: #A9BAC8;
        font-size: 12px;
    }

    /* ---------- Chart cards ---------- */
    div[data-testid="stPlotlyChart"] {
        background-color: #111C27;
        border: 1px solid #263746;
        border-radius: 12px;
        padding: 0;
        overflow: hidden;
    }
    /* ---------- Dropdowns (newer Streamlit: react-aria ComboBox) ---------- */
    /* The box that holds the value and the arrow button */
    [data-testid="stSelectbox"] [role="group"] {
        background-color: #1B2837 !important;
        border: 1px solid #34495A !important;
        border-radius: 8px !important;
    }

    /* The selected value text (e.g. B0005) */
    [data-testid="stSelectbox"] input[role="combobox"] {
        background-color: transparent !important;
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
    }

    /* The arrow button */
    [data-testid="stSelectbox"] button {
        background-color: transparent !important;
        color: #55D27A !important;
    }

    [data-testid="stSelectbox"] button svg {
        fill: #55D27A !important;
        color: #55D27A !important;
    }

    /* The list that opens when you click the dropdown */
    .react-aria-Popover,
    .react-aria-Popover *,
    [role="listbox"],
    [role="listbox"] [role="option"] {
        background-color: #172534 !important;
        color: #E6EDF3 !important;
        -webkit-text-fill-color: #E6EDF3 !important;
    }

    .react-aria-Popover {
        border: 1px solid #34495A !important;
        border-radius: 8px !important;
    }

    [role="listbox"] [role="option"]:hover,
    [role="listbox"] [role="option"][aria-selected="true"],
    [role="listbox"] [role="option"][data-focused="true"] {
        background-color: #23405A !important;
    }

    /* Help tooltips (the small ? icons) */
    [role="tooltip"],
    [role="tooltip"] *,
    [data-testid="stTooltipContent"],
    [data-testid="stTooltipContent"] * {
        background-color: #172534 !important;
        color: #E6EDF3 !important;
    }
    /* ---------- Battery dropdown and Assessment cycle: same look ---------- */
    /* Outer box: same background, border and corners */
    [data-testid="stSelectbox"] [role="group"],
    [data-testid="stNumberInput"] [role="group"],
    [data-testid="stNumberInput"] [data-baseweb="input"] {
        background-color: #1B2837 !important;
        border: 1px solid #34495A !important;
        border-radius: 8px !important;
        box-shadow: none !important;
    }

    /* Inner parts: same background, no extra (white) borders */
    [data-testid="stNumberInput"] [data-baseweb="base-input"],
    [data-testid="stNumberInput"] input,
    [data-testid="stNumberInput"] button {
        background-color: #1B2837 !important;
        border: none !important;
        box-shadow: none !important;
        outline: none !important;
    }

    [data-testid="stNumberInput"] input {
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
    }

    [data-testid="stNumberInput"] button,
    [data-testid="stNumberInput"] button svg {
        color: #E6EDF3 !important;
        fill: #E6EDF3 !important;
    }

    /* Catch-all: recolour every border / shadow / outline inside the number box */
    [data-testid="stNumberInput"] *,
    [data-testid="stNumberInput"] *::before,
    [data-testid="stNumberInput"] *::after {
        border-color: #34495A !important;
        box-shadow: none !important;
        outline: none !important;
        background-image: none !important;
    }

    /* Help (?) icons inside the KPI cards: green and clearly visible */
    [data-testid="stMetric"] svg,
    [data-testid="stMetric"] svg *,
    [data-testid="stMetric"] [data-testid*="Icon"],
    [data-testid="stMetric"] [data-testid*="Icon"] *,
    [data-testid="stTooltipIcon"],
    [data-testid="stTooltipIcon"] * {
        color: #55D27A !important;
        stroke: #55D27A !important;
        opacity: 1 !important;
    }

    /* Slightly smaller KPI values so "96 observations" is not cut off */
    div[data-testid="stMetricValue"],
    div[data-testid="stMetricValue"] * {
        font-size: 1.8rem !important;
    }

    /* Green border when the box is clicked, on both */
    [data-testid="stSelectbox"] [role="group"]:focus-within,
    [data-testid="stNumberInput"] [role="group"]:focus-within,
    [data-testid="stNumberInput"] [data-baseweb="input"]:focus-within {
        border-color: #55D27A !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# Dashboard header
# --------------------------------------------------

st.markdown(
    """
    <div class="main-header">
        <h1>🔋 Industrial Battery Intelligence</h1>
        <p>Understand battery health, historical performance
        and predicted remaining life.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# Sidebar - battery and assessment settings
# --------------------------------------------------

st.sidebar.markdown("## Control Panel")
st.sidebar.caption("Choose a battery and assessment cycle.")

try:
    battery_response = get_batteries()

    if isinstance(battery_response, dict):
        battery_list = battery_response.get(
            "batteries",
            battery_response.get("data", []),
        )
    else:
        battery_list = battery_response

    if not battery_list:
        st.error("No battery information was returned by the API.")
        st.stop()

    battery_id = st.sidebar.selectbox(
        "Battery",
        options=battery_list,
    )

except Exception as error:
    st.error(
        "Unable to connect to FastAPI. "
        "Please ensure the API server is running."
    )
    st.caption(f"Details: {error}")
    st.stop()

cycle = st.sidebar.number_input(
    "Assessment cycle",
    min_value=1,
    value=100,
    step=1,
)

# The button now lives in the sidebar with the other controls
run_assessment = st.sidebar.button(
    "Run Health Assessment",
    type="primary",
    use_container_width=True,
)

st.sidebar.markdown("---")
st.sidebar.caption(
    "Historical charts use recorded NASA battery-cycle data. "
    "They are not live sensor readings."
)


# --------------------------------------------------
# Health assessment request
# --------------------------------------------------

if run_assessment:
    # Clear previous assessment so stale results are not displayed.
    st.session_state.pop("ai_explanation_result", None)
    st.session_state.pop("health_result", None)
    st.session_state.pop("health_result_battery", None)

    with st.spinner("Running battery health assessment..."):
        try:
            result = get_health_prediction(
                battery_id=battery_id,
                cycle=int(cycle),
            )

            st.session_state["health_result"] = result
            st.session_state["health_result_battery"] = battery_id

        except requests.exceptions.HTTPError as error:

            if error.response is not None and error.response.status_code == 404:
                st.warning(
                    f"""
                    **ML assessment is not available**

                    No ML observation was found for:

                    - Battery: **{battery_id}**
                    - Cycle: **{int(cycle)}**

                    SOH and RUL predictions are available only for
                    cycles present in the ML feature dataset.

                    Please select another cycle with an available
                    ML observation.
                    """
                )
            else:
                st.error(f"Assessment failed: {error}")

        except requests.exceptions.ConnectionError:
            st.error(
                "Unable to connect to the prediction service. "
                "Please ensure FastAPI is running."
            )

        except Exception as error:
            st.error(f"Assessment failed: {error}")


# --------------------------------------------------
# Assessment results
# --------------------------------------------------

st.subheader("Battery Health Assessment")

if "health_result" not in st.session_state:
    st.info(
        "Select a battery and cycle in the control panel, then click "
        "Run Health Assessment to view predicted SOH and remaining "
        "useful life."
    )

else:
    result = st.session_state["health_result"]

    if result.get("status") != "success":
        st.error(result.get("message", "Assessment unsuccessful."))

    else:
        report = result.get("report", {})
        predictions = report.get("predictions", {})

        soh_data = predictions.get("soh", {})
        rul_data = predictions.get("rul", {})

        soh = soh_data.get("soh_percent")
        rul = rul_data.get("rul_rounded_observations")
        eol_threshold = rul_data.get("eol_threshold_soh_percent")

        # Values for the health ring
        soh_value = min(max(float(soh), 0.0), 100.0) if soh is not None else 0.0
        above_eol = (
            soh is not None
            and eol_threshold is not None
            and float(soh) >= float(eol_threshold)
        )
        ring_color = "#55D27A" if above_eol else "#F2B84B"
        status_text = "Above EOL threshold" if above_eol else "Check EOL threshold"

        ring_col, kpi1, kpi2, kpi3 = st.columns([1.3, 1, 1, 1])

        with ring_col:
            st.markdown(
                f"""
                <div class="health-card">
                    <div class="health-ring"
                        style="background: conic-gradient({ring_color} {soh_value}%, #233444 0);">
                        <div class="health-ring-inner">{soh_value:.0f}%</div>
                    </div>
                    <div>
                        <div class="health-label">Battery Health</div>
                        <div class="health-status" style="color:{ring_color};">
                            {status_text}
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with kpi1:
            st.metric(
                label="State of Health (SOH)",
                value=f"{float(soh):.2f}%" if soh is not None else "N/A",
                help=(
                    "MEANING:\n\n"
                    "SOH represents the battery's current capacity "
                    "relative to its reference capacity.\n\n"
                    "FORMULA USED TO CREATE THE TRAINING TARGET:\n"
                    "SOH (%) = (Current discharge capacity / "
                    "First observed valid discharge capacity) x 100\n\n"
                    "EXAMPLE:\n"
                    "(1.8 Ah / 2.0 Ah) x 100 = 90%\n\n"
                    "HOW WE PREDICT IT:\n"
                    "Our trained Ridge Regression model uses 13 "
                    "engineered battery-cycle features, including "
                    "voltage, current and temperature measurements.\n\n"
                    "HOW IT IS DISPLAYED:\n"
                    "The predicted SOH is displayed as a percentage "
                    "rounded to two decimal places.\n\n"
                    "NOTE:\n"
                    "The formula defines the training target. The "
                    "displayed value is an ML prediction, not a direct "
                    "capacity measurement."
                ),
            )

        with kpi2:
            st.metric(
                label="Remaining Useful Life (RUL)",
                value=f"{rul} observations" if rul is not None else "N/A",
                help=(
                    "MEANING:\n\n"
                    "RUL estimates how many discharge observations "
                    "remain before the project's defined End-of-Life "
                    "threshold is reached.\n\n"
                    "HOW WE CALCULATE IT:\n"
                    "Our trained Ridge Regression RUL model uses "
                    "the predicted SOH as its input and estimates "
                    "the remaining discharge observations.\n\n"
                    "HOW IT IS DISPLAYED:\n"
                    "The continuous model prediction is rounded to "
                    "a whole number.\n\n"
                    "EXAMPLE:\n"
                    "A prediction of 96.27 is displayed as "
                    "96 observations.\n\n"
                    "NOTE:\n"
                    "These are remaining discharge observations, "
                    "not days, months or hours."
                ),
            )

        with kpi3:
            st.metric(
                label="End-of-Life (EOL) Threshold",
                value=(
                    f"{float(eol_threshold):.0f}%"
                    if eol_threshold is not None
                    else "N/A"
                ),
                help=(
                    "MEANING:\n\n"
                    "The EOL threshold is the project-defined SOH "
                    "limit used for RUL estimation.\n\n"
                    "THRESHOLD USED:\n"
                    "75% SOH.\n\n"
                    "HOW IT IS USED:\n"
                    "The RUL model estimates the remaining discharge "
                    "observations until the defined EOL endpoint.\n\n"
                    "HOW IT IS DISPLAYED:\n"
                    "The threshold is displayed as a percentage "
                    "with no decimal places.\n\n"
                    "IMPORTANT:\n"
                    "75% is a project-specific assumption, not a "
                    "universal battery end-of-life standard or "
                    "a certified battery safety limit."
                ),
            )

        # Status message
        if soh is not None and eol_threshold is not None:
            if above_eol:
                st.success(
                    f"Predicted SOH is above the project-defined "
                    f"{float(eol_threshold):.0f}% EOL threshold."
                )
            else:
                st.warning(
                    f"Predicted SOH is at or below the project-defined "
                    f"{float(eol_threshold):.0f}% EOL threshold."
                )

        # Assessment details on one line
        model_info = report.get("model_information", {})
        st.caption(
            f"Battery: {report.get('battery_id', 'N/A')}  |  "
            f"Cycle: {report.get('cycle', 'N/A')}  |  "
            f"Assessment timing: {report.get('assessment_timing', 'N/A')}  |  "
            f"SOH model: {model_info.get('soh_model', 'N/A')}  |  "
            f"RUL model: {model_info.get('rul_model', 'N/A')}"
        )

        with st.expander("Important limitations and interpretation"):
            limitations = report.get("limitations", [])
            for limitation in limitations:
                st.write(f"• {limitation}")

        st.download_button(
            label="Download Assessment Report",
            data=json.dumps(result, indent=4),
            file_name=(
                f"{report.get('battery_id', 'battery')}_"
                f"cycle_{report.get('cycle', 'unknown')}_"
                "assessment.json"
            ),
            mime="application/json",
        )


# --------------------------------------------------
# AI-powered battery health explanation
# --------------------------------------------------

st.markdown("---")
st.subheader("AI Battery Health Assistant")

st.caption(
    "Understand the ML assessment through an AI-generated explanation."
)

# Use the assessment that was actually generated,
# not potentially changed sidebar selections.
if "health_result" not in st.session_state:
    st.info(
        "Run a battery health assessment first to generate "
        "an AI explanation."
    )

else:
    assessment_result = st.session_state["health_result"]

    if assessment_result.get("status") != "success":
        st.info(
            "A successful health assessment is required "
            "before generating an AI explanation."
        )

    else:
        assessment_report = assessment_result.get("report", {})

        assessed_battery = assessment_report.get(
            "battery_id",
            st.session_state.get("health_result_battery"),
        )

        assessed_cycle = assessment_report.get("cycle")

        # st.markdown(
        #     f"**Assessment:** {assessed_battery} "
        #     f"| **Cycle:** {assessed_cycle}"
        # )

        user_question = st.text_input(
            "Ask a question about this battery assessment",
            placeholder=(
                "Example: Why is this battery's health declining?"
            ),
            key="ai_health_question",
        )

        generate_explanation = st.button(
            "Generate AI Explanation",
            type="primary",
            use_container_width=False,
        )

        if generate_explanation:

            # Clear any previous explanation.
            st.session_state.pop("ai_explanation_result", None)

            with st.spinner(
                "Generating battery health explanation..."
            ):
                try:
                    explanation_result = get_health_explanation(
                        battery_id=assessed_battery,
                        cycle=int(assessed_cycle),
                        user_question=user_question.strip() or None,
                    )

                    st.session_state["ai_explanation_result"] = (
                        explanation_result
                    )

                except requests.exceptions.HTTPError as error:
                    st.error(
                        f"AI explanation request failed: {error}"
                    )

                except requests.exceptions.ConnectionError:
                    st.error(
                        "Unable to connect to the AI explanation service. "
                        "Please ensure FastAPI and Ollama are running."
                    )

                except requests.exceptions.Timeout:
                    st.error(
                        "The AI explanation request timed out. "
                        "Please try again."
                    )

                except Exception as error:
                    st.error(
                        f"Unable to generate AI explanation: {error}"
                    )

        # Display the generated explanation.
        if "ai_explanation_result" in st.session_state:

            api_result = st.session_state["ai_explanation_result"]

            # Extract the explanation from the FastAPI response.
            if isinstance(api_result, dict):
                explanation = api_result.get("explanation")

                # Support alternative response wrappers if needed.
                if not isinstance(explanation, dict):
                    explanation = api_result.get(
                        "data",
                        api_result.get("result", api_result),
                    )
            else:
                explanation = None

            if isinstance(explanation, dict):

                answer = explanation.get("answer")
                status = explanation.get("status", "success")
                
                st.markdown("### AI Battery Health Insights")

                # Display the answer based on response status.
                if status == "out_of_scope":
                    st.info(answer)

                elif answer:
                    st.markdown("**Explanation**")
                    st.markdown(answer)

                else:
                    st.error(
                        "The AI response did not contain an answer."
                    )
                    st.json(api_result)

                # Handle insufficient evidence.
                if status == "insufficient_evidence":
                    st.warning(
                        "The assistant could not establish a "
                        "sufficient evidence-based answer. "
                        "Review the limitations above."
                    )

                # Display key observations only for valid battery explanations.
                if status == "success":

                    observations = explanation.get(
                        "key_observations", []
                    )

                    if observations:
                        st.markdown("**Key Observations**")
                        for observation in observations:
                            st.markdown(f"- {observation}")

                    # Display supporting evidence.
                    evidence = explanation.get("evidence", [])

                    if evidence:
                        with st.expander("Supporting Evidence"):
                            for item in evidence:
                                st.write(item)

                    # Display recommended actions.
                    actions = explanation.get(
                        "recommended_actions", []
                    )

                    if actions:
                        st.markdown("**Recommended Actions**")
                        for action in actions:
                            st.markdown(f"- {action}")


            else:
                st.error(
                    "The AI service returned an unexpected response."
                )
                st.json(api_result)


# --------------------------------------------------
# Historical analytics filters and data
# --------------------------------------------------

st.markdown("---")
st.subheader("Historical data performance analytics")
st.caption(
    "Views of battery health, electrical behaviour, "
    "temperature and impedance."
)

filter_col, note_col = st.columns([1, 3])

with filter_col:
    cycle_filter = st.selectbox(
        "Cycle type filter",
        options=["All", "charge", "discharge", "impedance"],
        key="analytics_cycle_filter",
    )

with note_col:
    st.markdown(
        '<p class="small-note" style="padding-top:32px;">'
        "The filter applies to SOH, voltage, current and temperature."
        "</p>",
        unsafe_allow_html=True,
    )

selected_type = None if cycle_filter == "All" else cycle_filter

try:
    analytics = get_battery_analytics(battery_id, selected_type)
    history_df = pd.DataFrame(analytics.get("records", []))

    # Keep the impedance charts available even when another cycle
    # type is selected in the main analytics filter.
    if cycle_filter == "impedance":
        impedance_df = history_df.copy()
    else:
        impedance_analytics = get_battery_analytics(
            battery_id,
            "impedance",
        )
        impedance_df = pd.DataFrame(
            impedance_analytics.get("records", [])
        )

    if not history_df.empty:
        history_df = history_df.sort_values("cycle")

    if not impedance_df.empty:
        impedance_df = impedance_df.sort_values("cycle")

    # --------------------------------------------------
    # Reusable compact chart renderer
    # --------------------------------------------------

    def render_chart(
        title,
        dataframe,
        value_column,
        y_label,
        line_color="#55D27A",
        color_by_type=False,
    ):
        if dataframe.empty or value_column not in dataframe.columns:
            st.markdown(f"**{title}**")
            st.info("No records available for this selection.")
            return

        chart_df = dataframe.dropna(
            subset=["cycle", value_column]
        ).copy()

        chart_df[value_column] = pd.to_numeric(
            chart_df[value_column],
            errors="coerce",
        )

        chart_df = chart_df.dropna(subset=[value_column])

        if chart_df.empty:
            st.markdown(f"**{title}**")
            st.info("No valid numeric measurements available.")
            return

        chart_kwargs = {}

        if color_by_type and "type" in chart_df.columns:
            chart_kwargs["color"] = "type"
            chart_kwargs["color_discrete_map"] = {
                "charge": "#55D27A",
                "discharge": "#42A5F5",
                "impedance": "#F2B84B",
            }

        fig = px.line(
            chart_df,
            x="cycle",
            y=value_column,
            labels={
                "cycle": "Cycle Number",
                value_column: y_label,
                "type": "Cycle Type",
            },
            **chart_kwargs,
        )

        fig.update_traces(
            line=dict(width=2),
            hovertemplate=(
                "<b>%{fullData.name}</b><br>"
                "Cycle: %{x}<br>"
                f"{y_label}: %{{y:.4f}}"
                "<extra></extra>"
            ),
        )

        # Single-colour charts: set the line colour and name
        if not color_by_type:
            for trace in fig.data:
                trace.name = title
                trace.line.color = line_color

        fig.update_layout(
            template="plotly_dark",
            height=320,
            margin=dict(l=45, r=20, t=60, b=45),
            hovermode="x unified",
            # The title now sits inside the chart card
            title=dict(
                text=title,
                x=0.03,
                y=0.94,
                xanchor="left",
                yanchor="top",
                font=dict(size=15, color="#FFFFFF"),
            ),
            # Legend is only needed when there are several lines
            showlegend=color_by_type,
            legend=dict(
                orientation="h",
                yanchor="top",
                y=1.14,
                xanchor="right",
                x=0.98,
                title_text="",
                font=dict(size=11, color="#DCE6EF"),
            ),
            font=dict(
                family="Arial, sans-serif",
                size=11,
                color="#DCE6EF",
            ),
            paper_bgcolor="#111C27",
            plot_bgcolor="#111C27",
            xaxis=dict(
                title="Cycle Number",
                showgrid=False,
                zeroline=False,
                color="#A9BAC8",
                linecolor="#34495A",
            ),
            yaxis=dict(
                title=y_label,
                showgrid=True,
                gridcolor="#263746",
                zeroline=False,
                color="#A9BAC8",
                linecolor="#34495A",
            ),
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            config={"displayModeBar": False},
        )

    # --------------------------------------------------
    # Six charts - two per row
    # --------------------------------------------------

    row1 = st.columns(2, gap="medium")

    with row1[0]:
        soh_df = (
            history_df.dropna(subset=["soh"])
            if "soh" in history_df.columns
            else pd.DataFrame()
        )
        render_chart(
            "State of Health (SOH)",
            soh_df,
            "soh",
            "SOH (%)",
            line_color="#55D27A",
        )

    with row1[1]:
        render_chart(
            "Average Voltage",
            history_df,
            "voltage_mean",
            "Voltage (V)",
            color_by_type=True,
        )

    row2 = st.columns(2, gap="medium")

    with row2[0]:
        render_chart(
            "Average Current",
            history_df,
            "current_mean",
            "Current (A)",
            color_by_type=True,
        )

    with row2[1]:
        render_chart(
            "Average Temperature",
            history_df,
            "temperature_mean",
            "Temperature (°C)",
            color_by_type=True,
        )

    row3 = st.columns(2, gap="medium")

    with row3[0]:
        render_chart(
            "Ohmic Resistance (Re)",
            impedance_df,
            "re",
            "Resistance (Ω)",
            line_color="#B18AE8",
        )

    with row3[1]:
        render_chart(
            "Charge Transfer Resistance (Rct)",
            impedance_df,
            "rct",
            "Resistance (Ω)",
            line_color="#F2B84B",
        )

except Exception as error:
    st.error(f"Unable to load historical analytics: {error}")

# python -m streamlit run dashboard/app.py
