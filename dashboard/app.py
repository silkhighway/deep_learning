"""Dashboard entry point — run with:
    streamlit run dashboard/app.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import streamlit as st

st.set_page_config(
    page_title="AMD AI Trader",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

from dashboard.theme import inject_css
from dashboard.controls import render_sidebar
from dashboard.state import load_state
from dashboard.views import performance, operations, forecasting, portfolio


inject_css()

# ---- sidebar (start/stop + status) ----
render_sidebar()

# ---- main header ----
state = load_state()

st.markdown("# Trading engine")
if state["latest_run"]:
    s = state["latest_run"]["summary"]
    eq = s.get("final_equity", 0)
    pnl = s.get("net_pnl", 0)
    pct = (pnl / s.get("initial_capital", 100_000)) * 100
    color = "#3fb950" if pnl >= 0 else "#f85149"
    st.markdown(
        f'<div style="display:flex;gap:24px;align-items:baseline;'
        f'margin-bottom:8px;color:#8b949e;font-size:0.9rem;">'
        f'<span>equity <span style="color:{color};font-weight:600;font-size:1.15rem;">'
        f'${eq:,.2f}</span></span>'
        f'<span>net P&L <span style="color:{color};font-weight:600;">'
        f'{pnl:+,.2f} ({pct:+.2f}%)</span></span>'
        f'<span>run <code style="color:#e6edf3;">{state["latest_run"]["run_id"]}</code></span>'
        f'</div>',
        unsafe_allow_html=True,
    )
else:
    st.caption("No runs yet — click **Start trading** in the sidebar, then run `python main.py`.")

st.markdown("")

# ---- tabs ----
tab_perf, tab_ops, tab_fc, tab_pf = st.tabs(
    ["📊  Performance", "🧾  Operations", "🔮  Forecasting", "💼  Portfolio"]
)

with tab_perf:
    performance.render(state)
with tab_ops:
    operations.render(state)
with tab_fc:
    forecasting.render(state)
with tab_pf:
    portfolio.render(state)