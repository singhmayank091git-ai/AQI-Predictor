"""
app.py -- Streamlit entry point for the Delhi AQI Predictor.

Layout (plain Streamlit, no custom CSS -- style pass comes later):
  Tab 1: Live Forecast
  Tab 2: Demo Mode (placeholder)

Rule: all logic lives in src/. This file only handles display.
"""

import streamlit as st
import plotly.graph_objects as go
import pandas as pd


def render_pollutant_breakdown(result: dict) -> None:
    """Show today's PM2.5, PM10 and NO2 values and which one drives the AQI."""
    pollutants = result.get("today_pollutants") or {}
    subs = result.get("today_sub_indices") or {}
    if not pollutants:
        return

    render_section_header("WHAT DRIVES IT", "What is driving today's AQI")
    cols = st.columns(len(pollutants))
    for col, (name, value) in zip(cols, pollutants.items()):
        is_driver = name == result.get("dominant_pollutant")
        with col:
            label = f"{name} · drives AQI" if is_driver else name
            sub_text = f"Sub-index: {subs[name]}" if name in subs else ""
            render_metric_card(label, f"{value} µg/m³", subtitle=sub_text)
    st.caption(
        "PM2.5 is the main driver. PM10 and NO2 are indicative and still under verification."
    )



def answer_question(question: str, data: dict) -> str:
    """Return a fixed answer built from today's and tomorrow's live numbers."""
    today = data["today_aqi"]
    tmrw = data["predicted_aqi"]
    tmrw_cat = data["predicted_category"]
    driver = data["dominant_pollutant"]
    tmrw_cat_advice = get_advice(tmrw_cat)

    if question == "Is the air safe to breathe right now?":
        return (
            f"Today's AQI is {today} ({data['today_category']}). "
            f"{get_advice(data['today_category'])} "
            "If you have chest pain or trouble breathing, get medical help immediately."
        )
    if question == "Can I go for a run or exercise tomorrow?":
        if tmrw >= 301:
            return (
                f"Tomorrow is forecast at {tmrw} ({tmrw_cat}). Avoid outdoor exercise. "
                "Exercise indoors instead."
            )
        if tmrw >= 201:
            return (
                f"Tomorrow is forecast at {tmrw} ({tmrw_cat}). Keep outdoor exercise "
                "light and short, or move it indoors."
            )
        return f"Tomorrow is forecast at {tmrw} ({tmrw_cat}). Outdoor exercise is generally fine."
    if question == "Should I wear a mask tomorrow?":
        if tmrw >= 301:
            return (
                f"Tomorrow is forecast at {tmrw} ({tmrw_cat}). Wear an N95 mask if you must go outside."
            )
        if tmrw >= 201:
            return (
                f"Tomorrow is forecast at {tmrw} ({tmrw_cat}). A mask is advisable outdoors, "
                "especially for sensitive people."
            )
        return f"Tomorrow is forecast at {tmrw} ({tmrw_cat}). A mask is not needed for most people."
    if question == "Should my child go to school tomorrow?":
        if tmrw >= 301:
            return (
                f"Tomorrow is forecast at {tmrw} ({tmrw_cat}). Children should stay mostly indoors. "
                "Please speak to your school about outdoor activities and check with your doctor "
                "if your child has asthma or other conditions."
            )
        return (
            f"Tomorrow is forecast at {tmrw} ({tmrw_cat}). {tmrw_cat_advice} "
            "Check with your school about outdoor activities."
        )
    if question == "What is driving the pollution?":
        return (
            f"{driver} is the pollutant with the highest sub-index today. "
            "The highest sub-index sets the overall AQI."
        )
    if question == "Who is most at risk?":
        return (
            "Children, older adults, pregnant women, outdoor workers, and people with asthma "
            "or heart or lung disease are most at risk. This is general information, not medical advice."
        )
    return "Please choose a question from the list."



from src.predict import fetch_live_inputs, predict_tomorrow
from src.data_fetch import DataFetchError
from src.advice import CATEGORY_COLORS, PRECAUTIONS, get_advice, get_category
from src.ui_styles import (
    inject_styles,
    render_editorial_card,
    render_metric_card,
    render_section_header,
)
from src.ui_motion import MOTION_CSS

# ---------------------------------------------------------------------------
# Constant: typical model error from test data.
# Source: data/processed/model_results_v3.csv, Random Forest, full test period
# (2019-01-01 to 2020-06-30). Used in the disclaimer note below.
# ---------------------------------------------------------------------------
MODEL_MAE_TYPICAL = 38  # AQI points

# ---------------------------------------------------------------------------
# Page config -- must be the first Streamlit call
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Delhi AQI Predictor",
    page_icon="🌫️",
    layout="centered",
)
inject_styles()
st.markdown(MOTION_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Cache helpers
# ---------------------------------------------------------------------------

@st.cache_resource
def _load_model_once():
    """
    Warm-up: importing predict_tomorrow triggers model load.
    We cache the module-level model by calling predict_tomorrow once here.
    In practice the real cache is the @st.cache_data wrapper below.
    """
    pass  # model is loaded lazily inside predict_tomorrow()


@st.cache_data(ttl=3600)
def cached_live_inputs():
    """
    Fetch and cache live pollutant + weather inputs for 1 hour so APIs are not
    called on every page refresh. Clear with st.cache_data.clear().
    """
    return fetch_live_inputs()


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="editorial-topbar">
        <span class="editorial-brand">Delhi Air Watch</span>
        <span class="editorial-status-pill">CPCB Scale · Live</span>
    </div>
    <div class="editorial-hero">
        <h1>Delhi AQI Predictor</h1>
        <p class="editorial-subtitle">Tomorrow's air quality, predicted by machine learning.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_live, tab_demo = st.tabs(["Live Forecast", "Demo Mode"])

# ===========================================================================
# DEMO MODE TAB (placeholder)
# ===========================================================================
with tab_demo:
    st.info("Coming next.")

# ===========================================================================
# LIVE FORECAST TAB
# ===========================================================================
with tab_live:

    # -- Refresh button ------------------------------------------------------
    if st.button("Refresh data"):
        # Clear the cache so the next run fetches fresh data from the API
        st.cache_data.clear()
        st.rerun()

    # -- Fetch data ----------------------------------------------------------
    try:
        live_inputs = cached_live_inputs()
        data = predict_tomorrow(live_inputs=live_inputs)

    except DataFetchError as e:
        st.error(
            f"**Could not fetch live air quality data.**\n\n"
            f"Reason: {e}\n\n"
            "Check your internet connection and try refreshing."
        )
        st.info(
            "The **Demo Mode** tab will work without an internet connection "
            "— it uses historical data saved on this device."
        )
        st.stop()

    except FileNotFoundError as e:
        st.error(
            f"**Model file not found.**\n\n"
            f"Reason: {e}\n\n"
            "Make sure `models/delhi_aqi_model_v3_full.joblib` exists. "
            "Run `python src/train_final.py` to generate it."
        )
        st.info(
            "The **Demo Mode** tab will work without an internet connection "
            "— it uses historical data saved on this device."
        )
        st.stop()

    except ValueError as e:
        st.error(
            f"**Something went wrong building the prediction.**\n\n"
            f"Reason: {e}"
        )
        st.info(
            "The **Demo Mode** tab will work without an internet connection "
            "— it uses historical data saved on this device."
        )
        st.stop()

    # -- Unpack result -------------------------------------------------------
    today_aqi          = data["today_aqi"]
    today_category     = data["today_category"]
    predicted_aqi      = data["predicted_aqi"]
    predicted_category = data["predicted_category"]
    dominant           = data["dominant_pollutant"]
    history_df         = data["history"]           # DataFrame: date, aqi, category
    weather_tmrw       = data["weather_tomorrow"]  # dict or {}
    is_partial         = data["is_partial_day"]
    source             = data["source"]
    station_count      = data["today_station_count"]

    # Delta vs today (shown as the metric delta so Streamlit colours it)
    aqi_change = predicted_aqi - today_aqi

    # -- Fallback warning & data source caption ------------------------------
    if source != "OpenAQ (CPCB stations)":
        st.warning(
            "Live CPCB station data is unavailable, so this forecast uses "
            "modelled data, which may underestimate severe pollution."
        )

    if station_count is not None:
        st.caption(f"Data source: {source}, {station_count} stations.")
    else:
        st.caption(f"Data source: {source}.")

    data_latest_time_ist = data.get("data_latest_time_ist")
    data_age_hours = data.get("data_age_hours")
    if data_latest_time_ist and data_age_hours is not None:
        hhmm = data_latest_time_ist.split()[1][:5] if len(data_latest_time_ist.split()) >= 2 else data_latest_time_ist
        st.caption(f"Data up to {hhmm} IST ({data_age_hours} h ago)")
        if data_age_hours > 3:
            st.warning(
                f"The pollution data is about {data_age_hours} hours old. "
                "Treat today's values as delayed, not live."
            )

    # -- Partial-day notice --------------------------------------------------
    if is_partial:
        st.info("Today's value includes forecast data for the remaining hours of the day.")

    # -- Three metric cards --------------------------------------------------
    render_section_header("FORECAST", "Today and tomorrow")
    col1, col2, col3 = st.columns(3)

    with col1:
        render_metric_card("Current AQI", str(today_aqi), subtitle=today_category)

    with col2:
        delta_sign = "+" if aqi_change >= 0 else ""
        render_metric_card(
            "Tomorrow's Predicted AQI",
            str(predicted_aqi),
            subtitle=predicted_category,
            badge=f"{delta_sign}{aqi_change} vs today",
        )

    with col3:
        render_metric_card(
            "Dominant Pollutant",
            str(dominant),
            subtitle="Highest sub-index today",
        )

    # -- Pollutant breakdown -------------------------------------------------
    render_pollutant_breakdown(data)

    # -- Built-in advisor ----------------------------------------------------
    render_section_header("ASK", "Ask the advisor")
    questions = [
        "Is the air safe to breathe right now?",
        "Can I go for a run or exercise tomorrow?",
        "Should I wear a mask tomorrow?",
        "Should my child go to school tomorrow?",
        "What is driving the pollution?",
        "Who is most at risk?",
    ]
    chosen = st.pills(
        "Choose a question",
        questions,
        selection_mode="single",
        key="advisor_q",
        label_visibility="collapsed",
    )
    if chosen:
        render_editorial_card("Advisor", answer_question(chosen, data))
    st.caption("Answers use today's live data and general guidance. They are not medical advice.")

    # -- Model accuracy note -------------------------------------------------
    st.caption(
        f"Typical model error: about {MODEL_MAE_TYPICAL} AQI points "
        "(average over 2019–2020 test data), so treat the category as a guide."
    )

    # -- Category colour badge -----------------------------------------------
    # Choose text colour: dark on Good / Satisfactory / Moderate / Poor,
    # white on Very Poor (#FF0000) and Severe (#C00000).
    _light_text_cats = {"Very Poor", "Severe"}
    _dark_text_cats  = {"Moderate"}   # yellow background needs dark text too
    text_colour = "#FFFFFF" if predicted_category in _light_text_cats else "#1A1A1A"
    bg_colour   = CATEGORY_COLORS.get(predicted_category, "#CCCCCC")

    st.markdown(
        f"""
        <div class="category-badge-wrap">
            <span class="category-badge-pill" style="background-color: {bg_colour}; color: {text_colour};">
                Tomorrow's category: {predicted_category}
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # -- What you should do --------------------------------------------------
    render_section_header("WHAT TO DO", "What you should do")
    precaution_text = get_advice(predicted_category)
    render_editorial_card("Precautions", precaution_text)

    # -- Weather context caption ---------------------------------------------
    if weather_tmrw:
        wind_speed = weather_tmrw.get("wind_mean", None)
        rain_mm    = weather_tmrw.get("rain_sum",  None)
        temp_c     = weather_tmrw.get("temp_mean", None)

        # Build the base sentence
        weather_parts = []
        if temp_c is not None:
            weather_parts.append(f"Temperature: {temp_c} °C")
        if wind_speed is not None:
            weather_parts.append(f"Wind: {wind_speed} km/h")
        if rain_mm is not None:
            weather_parts.append(f"Rain: {rain_mm} mm")

        weather_line = "Tomorrow's forecast — " + " | ".join(weather_parts) if weather_parts else ""

        # Add contextual notes (not stated as proven causes)
        context_notes = []
        if wind_speed is not None and wind_speed < 5:
            context_notes.append(
                "Light winds are forecast, which let pollution build up."
            )
        if rain_mm is not None and rain_mm > 2:
            context_notes.append(
                "Rain is forecast, which helps wash pollution out."
            )

        # First line: the data items separated by " | "
        # Context sentences (if any) go on their own line so they're not
        # glued to the measurement values.
        if weather_line:
            if context_notes:
                st.caption(weather_line + "\n\n" + "  \n".join(context_notes))
            else:
                st.caption(weather_line)

    # -- Plotly AQI chart ----------------------------------------------------
    render_section_header("TREND", "AQI over the last 7 days + tomorrow's forecast")

    # Build history series (past 7 complete days + today)
    chart_dates = []
    chart_aqi   = []

    for dt, row in history_df.iterrows():
        chart_dates.append(dt)
        chart_aqi.append(int(round(row["aqi"])) if pd.notna(row["aqi"]) else None)

    # Add today as the last historical point
    today_ts = pd.Timestamp(data["today_date"])
    chart_dates.append(today_ts)
    chart_aqi.append(today_aqi)

    # Tomorrow as a separate dashed segment connected from today's value
    tomorrow_ts = today_ts + pd.Timedelta(days=1)

    fig = go.Figure()

    # Historical + today line — hover shows date, AQI, category
    history_categories = []
    for dt in chart_dates[:-1]:      # all points except today (last in list)
        ts = pd.Timestamp(dt)
        if ts in history_df.index:
            history_categories.append(history_df.loc[ts, "category"])
        else:
            history_categories.append("")
    history_categories.append(today_category)   # today

    # Coloured AQI category bands behind the line
    valid_vals = [v for v in chart_aqi + [predicted_aqi] if v is not None]
    y_top = min(500, max(valid_vals) + 45) if valid_vals else 300
    y_top = max(y_top, 110)
    _aqi_bands = [
        (0, 50, "Good"),
        (50, 100, "Satisfactory"),
        (100, 200, "Moderate"),
        (200, 300, "Poor"),
        (300, 400, "Very Poor"),
        (400, 500, "Severe"),
    ]
    for y0, y1, band_cat in _aqi_bands:
        if y0 < y_top:
            fig.add_hrect(
                y0=y0,
                y1=min(y1, y_top),
                fillcolor=CATEGORY_COLORS.get(band_cat, "#ECE3D3"),
                opacity=0.12,
                layer="below",
                line_width=0,
            )

    history_marker_colors = [CATEGORY_COLORS.get(cat, "#1A1A1A") for cat in history_categories]

    fig.add_trace(go.Scatter(
        x=chart_dates,
        y=chart_aqi,
        mode="lines+markers",
        name="Observed AQI",
        line=dict(color="#1A1A1A", width=3, shape="spline"),
        fill="tozeroy",
        fillcolor="rgba(26, 26, 26, 0.06)",
        marker=dict(
            size=8,
            color=history_marker_colors,
            line=dict(color="#1A1A1A", width=1.5),
        ),
        customdata=history_categories,
        hovertemplate="%{x|%d %b}<br>AQI: %{y}<br>%{customdata}<extra></extra>",
    ))

    # Dotted segment from today → tomorrow's prediction
    tmrw_color = CATEGORY_COLORS.get(predicted_category, "#1A1A1A")
    today_color = CATEGORY_COLORS.get(today_category, "#1A1A1A")
    fig.add_trace(go.Scatter(
        x=[today_ts, tomorrow_ts],
        y=[today_aqi, predicted_aqi],
        mode="lines+markers",
        name="Predicted (tomorrow)",
        line=dict(color="#1A1A1A", width=2.5, dash="dot"),
        marker=dict(
            size=[8, 13],
            symbol=["circle", "diamond"],
            color=[today_color, tmrw_color],
            line=dict(color="#1A1A1A", width=1.5),
        ),
        customdata=[today_category, predicted_category],
        hovertemplate="%{x|%d %b}<br>AQI: %{y}<br>%{customdata}<extra></extra>",
    ))

    # Shared font settings for ticks and legend
    _tick_font = dict(color="#6B6459", family="DM Sans, sans-serif", size=12)
    _legend_font = dict(color="#1A1A1A", family="DM Sans, sans-serif", size=12)

    fig.update_layout(
        height=380,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=_legend_font,
        legend=dict(
            orientation="h",
            y=1.1,
            x=0,
            bgcolor="rgba(0,0,0,0)",
            font=_legend_font,
        ),
        margin=dict(l=56, r=28, t=56, b=64),
        xaxis=dict(
            title=None,
            showgrid=False,
            showline=False,
            tickformat="%d %b",
            tickfont=_tick_font,
            automargin=True,
        ),
        yaxis=dict(
            title=None,
            gridcolor="rgba(26, 26, 26, 0.06)",
            showline=False,
            range=[0, y_top],
            tickfont=_tick_font,
            automargin=True,
        ),
        hoverlabel=dict(font=_legend_font, bgcolor="#FFFFFF", bordercolor="#ECE3D3"),
    )

    # theme=None prevents Streamlit from overriding the colours we just set
    st.plotly_chart(fig, use_container_width=True, theme=None, config={"displayModeBar": False})
    st.caption("Scale: AQI (calculated) using the Indian CPCB formula from PM2.5, PM10 and NO2.")

    # -- Footer --------------------------------------------------------------
    st.markdown(
        """
        <div class="editorial-footer">
            General guidance only, not medical advice.
            AQI is calculated with the CPCB formula from PM2.5, PM10 and NO2.
            Data: CPCB (training), Open-Meteo (live, modelled).
            Data: OpenAQ (CPCB stations) with attribution to CPCB.
        </div>
        """,
        unsafe_allow_html=True,
    )

