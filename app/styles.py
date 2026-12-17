"""SmartBiz AI - Dashboard styling (CSS) and small UI helpers."""

import streamlit as st

PRIMARY = "#2563eb"
GREEN = "#10b981"
AMBER = "#f59e0b"
RED = "#ef4444"
PURPLE = "#8b5cf6"
NAVY = "#0f172a"
CHART_COLORS = [PRIMARY, GREEN, AMBER, PURPLE, RED, "#06b6d4", "#64748b"]

STATUS_COLORS = {
    "Stockout": "#dc2626",
    "Critical": "#f97316",
    "Reorder now": "#f59e0b",
    "OK": "#10b981",
    "Overstock": "#8b5cf6",
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"], .stApp { font-family: 'Inter', sans-serif; }
.stApp { background: #f6f8fc; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1400px; }

/* Sidebar */
section[data-testid="stSidebar"] { background: #0f172a; }
section[data-testid="stSidebar"] * { color: #e2e8f0; }
section[data-testid="stSidebar"] hr { border-color: #1e293b; }
section[data-testid="stSidebar"] [data-baseweb="tag"] { background: #2563eb; }

/* Inputs in the main area: white box, dark readable text */
[data-testid="stMain"] div[data-baseweb="input"],
[data-testid="stMain"] div[data-baseweb="base-input"],
[data-testid="stMain"] div[data-baseweb="select"] > div {
    background: #ffffff !important; border-color: #cbd5e1 !important;
}
[data-testid="stMain"] input, [data-testid="stMain"] textarea,
[data-testid="stMain"] div[data-baseweb="select"] * {
    color: #0f172a !important; -webkit-text-fill-color: #0f172a !important;
}
[data-testid="stMain"] input::placeholder {
    color: #94a3b8 !important; -webkit-text-fill-color: #94a3b8 !important;
}

/* Inputs in the dark sidebar: dark box, light readable text */
section[data-testid="stSidebar"] div[data-baseweb="select"] > div,
section[data-testid="stSidebar"] div[data-baseweb="input"],
section[data-testid="stSidebar"] div[data-baseweb="base-input"] {
    background: #1e293b !important; border-color: #334155 !important;
}
section[data-testid="stSidebar"] input {
    color: #f8fafc !important; -webkit-text-fill-color: #f8fafc !important;
}
section[data-testid="stSidebar"] input::placeholder {
    color: #94a3b8 !important; -webkit-text-fill-color: #94a3b8 !important;
}

/* Dropdown lists (they open outside the page, so style them separately) */
div[data-baseweb="popover"] li, div[data-baseweb="popover"] div { color: #0f172a; }

/* Page header */
.page-title { font-size: 1.7rem; font-weight: 700; color: #0f172a; margin: 0; }
.page-sub { color: #64748b; font-size: 0.95rem; margin: 0.2rem 0 1.2rem 0; }

/* KPI cards */
.kpi-card {
    background: #ffffff; border-radius: 14px; padding: 1.05rem 1.2rem;
    border: 1px solid #e5eaf2; box-shadow: 0 1px 3px rgba(15,23,42,0.05);
    border-left: 5px solid var(--accent, #2563eb); height: 100%;
}
.kpi-label { font-size: 0.78rem; font-weight: 600; color: #64748b;
             text-transform: uppercase; letter-spacing: 0.04em; }
.kpi-value { font-size: 1.75rem; font-weight: 700; color: #0f172a; margin-top: 0.15rem; }
.kpi-note { font-size: 0.8rem; color: #94a3b8; margin-top: 0.1rem; }

/* Section cards */
.section-title { font-size: 1.05rem; font-weight: 600; color: #0f172a; margin: 1.4rem 0 0.5rem 0; }
.info-box { background: #eff6ff; border: 1px solid #bfdbfe; color: #1e3a8a;
            padding: 0.7rem 1rem; border-radius: 10px; font-size: 0.88rem; }
.warn-box { background: #fffbeb; border: 1px solid #fde68a; color: #92400e;
            padding: 0.7rem 1rem; border-radius: 10px; font-size: 0.88rem; }
.empty-box { background: #ffffff; border: 2px dashed #cbd5e1; border-radius: 14px;
             padding: 2.2rem; text-align: center; color: #475569; margin-top: 1rem; }
.brand { font-size: 1.25rem; font-weight: 700; color: #ffffff !important; }
.brand-sub { font-size: 0.75rem; color: #94a3b8 !important; margin-bottom: 0.8rem; }
div[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden;
                                 border: 1px solid #e5eaf2; }
</style>
"""


def apply_style():
    st.markdown(CSS, unsafe_allow_html=True)


def render_brand():
    """Brand block shown at the top of the sidebar, above the page menu."""
    st.logo("assets/logo.svg", size="large")


def page_header(title, subtitle):
    st.markdown(f'<p class="page-title">{title}</p><p class="page-sub">{subtitle}</p>',
                unsafe_allow_html=True)


def section(title):
    st.markdown(f'<p class="section-title">{title}</p>', unsafe_allow_html=True)


def kpi_card(label, value, note="", accent=PRIMARY):
    st.markdown(
        f'<div class="kpi-card" style="--accent:{accent}">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-note">{note}&nbsp;</div></div>',
        unsafe_allow_html=True,
    )


def info_box(text):
    st.markdown(f'<div class="info-box">{text}</div>', unsafe_allow_html=True)


def warn_box(text):
    st.markdown(f'<div class="warn-box">{text}</div>', unsafe_allow_html=True)


def empty_state(title, message):
    st.markdown(f'<div class="empty-box"><h3>{title}</h3><p>{message}</p></div>',
                unsafe_allow_html=True)


def style_figure(fig, height=380):
    """Apply a consistent clean look to a Plotly figure."""
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#ffffff",
        font=dict(family="Inter, sans-serif", color="#334155"),
        legend=dict(orientation="h", y=-0.2),
        colorway=CHART_COLORS,
    )
    fig.update_xaxes(gridcolor="#eef2f7")
    fig.update_yaxes(gridcolor="#eef2f7")
    return fig


def money(value):
    """Compact number format, e.g. 828.8M, 39.7K."""
    value = float(value)
    for limit, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(value) >= limit:
            return f"{value / limit:,.1f}{suffix}"
    return f"{value:,.0f}"