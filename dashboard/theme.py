"""CSS + plotly styling for the dashboard."""
import plotly.graph_objects as go
import streamlit as st

# ---------- palette ----------
BG       = "#0a0e14"
SURFACE  = "#131820"
BORDER   = "#1f2933"
TEXT     = "#e6edf3"
MUTED    = "#8b949e"
GREEN    = "#3fb950"
RED      = "#f85149"
BLUE     = "#58a6ff"
PURPLE   = "#a371f7"
ORANGE   = "#d29922"
GRAY     = "#6e7681"


CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {{
    font-family: 'Inter', -apple-system, system-ui, sans-serif;
}}

.stApp {{ background: {BG}; }}
[data-testid="stSidebar"] {{
    background: {BG};
    border-right: 1px solid {BORDER};
}}
[data-testid="stHeader"] {{ background: {BG}; }}

/* --- stat cards --- */
.stat {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 12px;
    padding: 16px 18px;
    height: 100%;
    transition: border-color 0.15s;
}}
.stat:hover {{ border-color: #2d3748; }}
.stat-label {{
    font-size: 0.70rem;
    color: {MUTED};
    text-transform: uppercase;
    letter-spacing: 0.06em;
    font-weight: 500;
    margin-bottom: 6px;
}}
.stat-value {{
    font-size: 1.55rem;
    font-weight: 600;
    color: {TEXT};
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.02em;
    line-height: 1.15;
}}
.stat .delta {{
    font-size: 0.78rem;
    margin-top: 4px;
    font-weight: 500;
}}
.delta.pos {{ color: {GREEN}; }}
.delta.neg {{ color: {RED}; }}
.delta.neu {{ color: {MUTED}; }}

/* --- section header --- */
.sec {{
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: {MUTED};
    font-weight: 600;
    margin: 24px 0 12px;
    padding-bottom: 8px;
    border-bottom: 1px solid {BORDER};
}}

/* --- tabs --- */
.stTabs [data-baseweb="tab-list"] {{
    gap: 2px;
    background: transparent;
    border-bottom: 1px solid {BORDER};
}}
.stTabs [data-baseweb="tab"] {{
    color: {MUTED};
    border-radius: 8px 8px 0 0;
    padding: 10px 20px;
    font-weight: 500;
    font-size: 0.9rem;
}}
.stTabs [aria-selected="true"] {{
    color: {TEXT};
    background: {SURFACE};
    border-bottom: 2px solid {BLUE};
}}

/* --- buttons --- */
.stButton button {{
    border-radius: 8px;
    font-weight: 500;
    border: 1px solid {BORDER};
    transition: all 0.15s;
}}
.stButton button[kind="primary"] {{
    background: {GREEN};
    border-color: {GREEN};
    color: #0a0e14;
}}
.stButton button[kind="primary"]:hover {{
    background: #4ac95f;
    border-color: #4ac95f;
}}
.stButton button[kind="secondary"] {{
    background: {SURFACE};
    color: {TEXT};
}}
.stButton button[kind="secondary"]:hover {{
    border-color: {RED};
    color: {RED};
}}

/* --- dataframe --- */
[data-testid="stDataFrame"] {{
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid {BORDER};
}}

/* --- headings --- */
h1 {{ font-weight: 700; letter-spacing: -0.03em; }}
h2 {{ font-weight: 600; letter-spacing: -0.02em; }}
h3 {{ font-weight: 600; letter-spacing: -0.01em; }}

/* --- divider --- */
hr {{ border-color: {BORDER}; }}

/* --- sidebar brand --- */
.brand {{
    font-size: 1.4rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    color: {TEXT};
    margin-bottom: 2px;
}}
.brand-sub {{
    font-size: 0.78rem;
    color: {MUTED};
    margin-bottom: 20px;
}}
.status-pill {{
    display: inline-block;
    padding: 4px 10px;
    border-radius: 12px;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}}
.status-live {{ background: rgba(63,185,80,0.15); color: {GREEN}; }}
.status-paused {{ background: rgba(110,118,129,0.15); color: {MUTED}; }}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def stat_card(label: str, value: str, delta: str | None = None, color: str | None = None):
    """HTML stat card — better than st.metric for our look."""
    delta_html = ""
    if delta:
        cls = "pos" if delta.startswith("+") else "neg" if delta.startswith("-") else "neu"
        delta_html = f'<div class="delta {cls}">{delta}</div>'
    style = f"color:{color};" if color else ""
    st.markdown(
        f'<div class="stat"><div class="stat-label">{label}</div>'
        f'<div class="stat-value" style="{style}">{value}</div>{delta_html}</div>',
        unsafe_allow_html=True,
    )


def section(title: str):
    st.markdown(f'<div class="sec">{title}</div>', unsafe_allow_html=True)


def chart_layout(title: str = "", height: int = 340,
                 showlegend: bool = False,
                 legend: dict | None = None,
                 barmode: str | None = None) -> dict:
    d = dict(
        title=dict(text=title, font=dict(size=13, color=MUTED), x=0, xanchor="left"),
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT, family="Inter, system-ui", size=12),
        margin=dict(l=10, r=10, t=36, b=10),
        xaxis=dict(gridcolor=BORDER, linecolor=BORDER, zerolinecolor=BORDER,
                   tickfont=dict(color=MUTED, size=11)),
        yaxis=dict(gridcolor=BORDER, linecolor=BORDER, zerolinecolor=BORDER,
                   tickfont=dict(color=MUTED, size=11)),
        hoverlabel=dict(bgcolor=SURFACE, bordercolor=BORDER, font_color=TEXT),
        showlegend=showlegend,
    )
    if legend is not None:
        d["legend"] = legend
    if barmode is not None:
        d["barmode"] = barmode
    return d


# ---------- formatters ----------
def fmt_money(x: float) -> str:
    return f"${x:,.2f}"

def fmt_money_signed(x: float) -> str:
    return f"{'+' if x >= 0 else ''}${x:,.2f}"

def fmt_pct(x: float, signed: bool = True) -> str:
    if signed:
        return f"{x*100:+.2f}%"
    return f"{x*100:.2f}%"

def fmt_int(x: float) -> str:
    return f"{x:,.0f}"