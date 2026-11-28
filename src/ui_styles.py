"""
src/ui_styles.py -- Global editorial CSS and HTML card helpers for Delhi AQI Predictor.

Implements the warm cream, editorial landing-page aesthetic (CLAUDE.md Section 6,
Option A) using Plus Jakarta Sans and DM Sans from Google Fonts, white rounded
cards (#FFFFFF with #ECE3D3 border), dark ink (#1A1A1A) pill buttons/tabs,
and no animations.
"""

import html
import streamlit as st


GLOBAL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

:root {
    --bg-cream: #F8EBD3;
    --bg-cream-soft: #FDF8EE;
    --ink: #1A1A1A;
    --muted: #6B6459;
    --card-bg: #FFFFFF;
    --card-border: #ECE3D3;
    --pill-bg: #FAF4E8;
    --font-display: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    --font-body: 'DM Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

/* Hide Streamlit default chrome (header, menu, footer, toolbar) */
header[data-testid="stHeader"],
#MainMenu,
footer,
[data-testid="stToolbar"],
[data-testid="stDecoration"],
[data-testid="stStatusWidget"] {
    display: none !important;
    visibility: hidden !important;
    height: 0 !important;
}

/* Warm cream editorial page background */
html, body,
[data-testid="stAppViewContainer"],
.stApp {
    background: linear-gradient(180deg, #F8EBD3 0%, #FDF8EE 38%, #FFFFFF 82%) !important;
    color: var(--ink) !important;
    font-family: var(--font-body) !important;
}

/* Main container spacing */
[data-testid="stMainBlockContainer"],
.block-container {
    max-width: 820px !important;
    padding-top: 2rem !important;
    padding-bottom: 3rem !important;
    padding-left: 1.25rem !important;
    padding-right: 1.25rem !important;
}

/* Global typography */
h1, h2, h3, h4,
.editorial-heading {
    font-family: var(--font-display) !important;
    color: var(--ink) !important;
    letter-spacing: -0.03em !important;
}

p, span, div, label, caption,
[data-testid="stCaptionContainer"],
[data-testid="stMarkdownContainer"] {
    font-family: var(--font-body) !important;
}

[data-testid="stCaptionContainer"] {
    color: var(--muted) !important;
    font-size: 0.84rem !important;
}

/* Editorial Hero Header */
.editorial-topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 1.25rem;
}

.editorial-brand {
    font-family: var(--font-display);
    font-weight: 800;
    font-size: 0.95rem;
    letter-spacing: -0.02em;
    color: var(--ink);
    text-transform: uppercase;
}

.editorial-status-pill {
    display: inline-block;
    background: var(--card-bg);
    border: 1px solid var(--card-border);
    border-radius: 999px;
    padding: 4px 12px;
    font-size: 0.72rem;
    font-weight: 500;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--muted);
}

.editorial-hero {
    text-align: center;
    margin: 0.5rem 0 1.75rem 0;
}

.editorial-hero h1 {
    font-family: var(--font-display) !important;
    font-weight: 800 !important;
    font-size: clamp(2.35rem, 5.5vw, 3.75rem) !important;
    line-height: 1.06 !important;
    letter-spacing: -0.035em !important;
    color: var(--ink) !important;
    margin: 0 0 0.65rem 0 !important;
}

.editorial-subtitle {
    font-family: var(--font-body);
    font-size: 1.05rem;
    color: var(--muted);
    margin: 0;
}

/* Pill Tabs */
[data-baseweb="tab-list"] {
    gap: 8px !important;
    background: rgba(255, 255, 255, 0.65) !important;
    border: 1px solid var(--card-border) !important;
    border-radius: 999px !important;
    padding: 5px !important;
    width: fit-content !important;
    margin: 0 auto 1.5rem auto !important;
}

[data-baseweb="tab-highlight"],
[data-baseweb="tab-border"] {
    display: none !important;
}

[data-baseweb="tab"] {
    border-radius: 999px !important;
    padding: 8px 20px !important;
    font-family: var(--font-body) !important;
    font-size: 0.85rem !important;
    font-weight: 500 !important;
    color: var(--muted) !important;
    background: transparent !important;
    border: none !important;
}

[data-baseweb="tab"][aria-selected="true"] {
    background: var(--ink) !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
}

/* Primary Pill Buttons (Refresh etc.) */
.stButton > button {
    background-color: var(--ink) !important;
    color: #FFFFFF !important;
    border: 1px solid var(--ink) !important;
    border-radius: 999px !important;
    padding: 0.45rem 1.25rem !important;
    font-family: var(--font-body) !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.02em !important;
}

.stButton > button:hover {
    background-color: #333333 !important;
    border-color: #333333 !important;
    color: #FFFFFF !important;
}

/* Section Tag + Centred Heading */
.section-header {
    text-align: center;
    margin: 2rem 0 1.15rem 0;
}

.section-pill-tag {
    display: inline-block;
    background: var(--card-bg);
    border: 1px solid var(--card-border);
    border-radius: 999px;
    padding: 5px 14px;
    font-family: var(--font-body);
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 0.65rem;
}

.section-title {
    font-family: var(--font-display);
    font-weight: 800;
    font-size: clamp(1.45rem, 3.2vw, 2rem);
    line-height: 1.15;
    letter-spacing: -0.03em;
    color: var(--ink);
    margin: 0;
}

/* White Rounded Metric & Breakdown Cards */
.aqi-card {
    background: var(--card-bg);
    border: 1px solid var(--card-border);
    border-radius: 24px;
    padding: 1.25rem 1.35rem;
    height: 100%;
    box-sizing: border-box;
    margin-bottom: 0.5rem;
}

.aqi-card-label {
    font-family: var(--font-body);
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 0.55rem;
}

.aqi-card-value {
    font-family: var(--font-display);
    font-weight: 800;
    font-size: clamp(1.85rem, 3.5vw, 2.5rem);
    line-height: 1.05;
    letter-spacing: -0.03em;
    color: var(--ink);
    margin-bottom: 0.45rem;
}

.aqi-card-sub {
    font-family: var(--font-body);
    font-size: 0.85rem;
    font-weight: 500;
    color: var(--muted);
}

.aqi-delta-pill {
    display: inline-block;
    background: var(--pill-bg);
    border: 1px solid var(--card-border);
    border-radius: 999px;
    padding: 2px 10px;
    font-size: 0.76rem;
    font-weight: 600;
    color: var(--ink);
    margin-left: 6px;
}

/* Slimmer Category Badge Pill */
.category-badge-wrap {
    text-align: center;
    margin: 1rem 0 0.75rem 0;
}

.category-badge-pill {
    display: inline-block;
    padding: 9px 24px;
    border-radius: 999px;
    font-family: var(--font-display);
    font-weight: 700;
    font-size: 0.98rem;
    letter-spacing: -0.01em;
    border: 1px solid rgba(26, 26, 26, 0.08);
}

/* Advisor & Precaution White Cards */
.editorial-card {
    background: var(--card-bg);
    border: 1px solid var(--card-border);
    border-radius: 24px;
    padding: 1.35rem 1.5rem;
    margin: 0.65rem 0 0.85rem 0;
}

.editorial-card-label {
    font-family: var(--font-body);
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 0.45rem;
}

.editorial-card-body {
    font-family: var(--font-body);
    font-size: 1rem;
    line-height: 1.55;
    color: var(--ink);
    margin: 0;
}

/* Style st.pills for the Advisor */
[data-testid="stPills"] {
    display: flex;
    justify-content: center;
}

[data-testid="stPills"] button {
    background-color: var(--card-bg) !important;
    color: var(--ink) !important;
    border: 1px solid var(--card-border) !important;
    border-radius: 999px !important;
    font-family: var(--font-body) !important;
    font-size: 0.85rem !important;
    font-weight: 500 !important;
    padding: 0.45rem 1rem !important;
}

[data-testid="stPills"] button:hover {
    border-color: var(--ink) !important;
}

[data-testid="stPills"] button[aria-checked="true"],
[data-testid="stPills"] button[kind="pillsActive"] {
    background-color: var(--ink) !important;
    color: #FFFFFF !important;
    border-color: var(--ink) !important;
}

/* Fallback st.metric styling in case st.metric is rendered anywhere */
[data-testid="stMetric"] {
    background: var(--card-bg);
    border: 1px solid var(--card-border);
    border-radius: 24px;
    padding: 1.15rem 1.25rem;
}

[data-testid="stMetricLabel"] p {
    font-size: 0.72rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.08em !important;
    text-transform: uppercase !important;
    color: var(--muted) !important;
}

[data-testid="stMetricValue"] {
    font-family: var(--font-display) !important;
    font-weight: 800 !important;
    color: var(--ink) !important;
}

/* White rounded card wrapper for Plotly chart */
[data-testid="stPlotlyChart"] {
    background: var(--card-bg);
    border: 1px solid var(--card-border);
    border-radius: 24px;
    padding: 1rem 1rem 0.4rem 1rem;
    margin: 0.5rem 0 0.65rem 0;
    overflow: hidden;
}

/* Footer */
.editorial-footer {
    margin-top: 2.25rem;
    padding-top: 1.25rem;
    border-top: 1px solid var(--card-border);
    text-align: center;
    font-family: var(--font-body);
    font-size: 0.78rem;
    line-height: 1.5;
    color: var(--muted);
}

/* Mobile responsiveness (~390px) */
@media (max-width: 640px) {
    [data-testid="stMainBlockContainer"],
    .block-container {
        padding-top: 1.25rem !important;
        padding-left: 0.9rem !important;
        padding-right: 0.9rem !important;
    }

    .aqi-card {
        border-radius: 20px;
        padding: 1rem 1.15rem;
    }

    .editorial-card {
        border-radius: 20px;
        padding: 1.1rem 1.2rem;
    }

    [data-baseweb="tab"] {
        padding: 7px 14px !important;
        font-size: 0.8rem !important;
    }
}
</style>
"""


def inject_styles() -> None:
    """Inject the global editorial CSS block into the Streamlit app."""
    st.markdown(GLOBAL_CSS, unsafe_allow_html=True)


def render_section_header(tag: str, title: str) -> None:
    """Render a small uppercase pill tag above a centred bold section heading."""
    safe_tag = html.escape(tag)
    safe_title = html.escape(title)
    st.markdown(
        f"""
        <div class="section-header">
            <div class="section-pill-tag">{safe_tag}</div>
            <h2 class="section-title">{safe_title}</h2>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(label: str, value: str, subtitle: str = "", badge: str = "") -> None:
    """Render a white rounded metric card with an uppercase label and bold value."""
    safe_label = html.escape(str(label))
    safe_value = html.escape(str(value))
    safe_sub = html.escape(str(subtitle)) if subtitle else ""
    badge_html = f'<span class="aqi-delta-pill">{html.escape(badge)}</span>' if badge else ""
    sub_html = f'<div class="aqi-card-sub">{safe_sub}{badge_html}</div>' if (safe_sub or badge_html) else ""
    st.markdown(
        f"""
        <div class="aqi-card">
            <div class="aqi-card-label">{safe_label}</div>
            <div class="aqi-card-value">{safe_value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_editorial_card(label: str, body: str) -> None:
    """Render a white rounded card with a small uppercase label and body text."""
    safe_label = html.escape(str(label))
    safe_body = html.escape(str(body))
    st.markdown(
        f"""
        <div class="editorial-card">
            <div class="editorial-card-label">{safe_label}</div>
            <p class="editorial-card-body">{safe_body}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
