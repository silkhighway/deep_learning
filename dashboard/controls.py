"""Sidebar: start/stop trading, status, refresh."""
from pathlib import Path
import streamlit as st

from .state import load_state, refresh, FLAG


def render_sidebar():
    st.markdown('<div class="brand">AMD AI Trader</div>', unsafe_allow_html=True)
    st.markdown('<div class="brand-sub">neural pipeline · live</div>', unsafe_allow_html=True)

    state = load_state()

    # --- status pill ---
    if state["trading_enabled"]:
        st.markdown('<span class="status-pill status-live">● live</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="status-pill status-paused">● paused</span>', unsafe_allow_html=True)

    st.markdown("")

    # --- start / stop ---
    if state["trading_enabled"]:
        if st.button("⏸  Stop trading", use_container_width=True, type="secondary"):
            FLAG.unlink(missing_ok=True)
            refresh()
            st.rerun()
    else:
        if st.button("▶  Start trading", use_container_width=True, type="primary"):
            FLAG.parent.mkdir(parents=True, exist_ok=True)
            FLAG.touch()
            refresh()
            st.rerun()

    if st.button("🔄  Refresh data", use_container_width=True):
        refresh()
        st.rerun()

    st.markdown("---")

    # --- status block ---
    st.markdown('<div class="sec">status</div>', unsafe_allow_html=True)
    st.caption(f"**Last bar** · {state['last_bar'] or '—'}")
    st.caption(f"**Cursor** · {state['cursor'] or '—'}")
    pending = state["pending_bars"]
    if pending:
        st.caption(f"**Pending** · {pending} bar{'s' if pending > 1 else ''}")
    else:
        st.caption("**Pending** · up to date ✓")
    st.caption(f"**Chain blocks** · {len(state['chain'])}")

    if state["latest_run"]:
        s = state["latest_run"]["summary"]
        eq = s.get("final_equity", 0)
        color = "#3fb950" if eq >= 100_000 else "#f85149"
        st.markdown(
            f'<div style="margin-top:14px;padding:12px;background:#131820;'
            f'border:1px solid #1f2933;border-radius:10px;">'
            f'<div style="font-size:0.68rem;color:#8b949e;text-transform:uppercase;'
            f'letter-spacing:0.06em;margin-bottom:4px;">equity</div>'
            f'<div style="font-size:1.3rem;font-weight:600;color:{color};'
            f'font-variant-numeric:tabular-nums;">${eq:,.2f}</div></div>',
            unsafe_allow_html=True,
        )

    if state["latest_run"]:
        st.caption(f"**Run** · `{state['latest_run']['run_id']}`")