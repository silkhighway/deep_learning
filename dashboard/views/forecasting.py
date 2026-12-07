"""Forecasting view — model metrics, prediction vs actual, distribution."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ..theme import (
    stat_card, section, chart_layout,
    fmt_pct,
    GREEN, RED, BLUE, MUTED, PURPLE, ORANGE, BORDER,
)


def render(state: dict):
    metrics = state["model_metrics"]
    if not metrics:
        st.info("No model metrics yet. Train prevision first.")
        return

    latest = state["latest_run"]
    decisions = latest["decisions"] if latest else []

    # ============================================================
    section("model performance")

    wf  = metrics.get("walk_forward_mean", {})
    te  = metrics.get("test", {})
    data = metrics.get("data", {})

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        ic = wf.get("ic", 0.0)
        stat_card("Information coefficient",
                  f"{ic:+.4f}",
                  delta=f"test: {te.get('ic', 0):+.3f}",
                  color=GREEN if ic > 0 else RED if ic < 0 else MUTED)
    with c2:
        dir_acc = wf.get("direction_acc", 0.0)
        stat_card("Direction accuracy",
                  f"{dir_acc*100:.1f}%",
                  delta="50% = coin flip",
                  color=GREEN if dir_acc > 0.5 else MUTED)
    with c3:
        r2 = wf.get("r2", 0.0)
        stat_card("R² (walk-forward)", f"{r2:+.4f}",
                  delta=f"test: {te.get('r2', 0):+.4f}",
                  color=GREEN if r2 > 0 else RED)
    with c4:
        mae = wf.get("mae", 0.0)
        rmse = wf.get("mse", 0.0) ** 0.5
        stat_card("MAE / RMSE", f"{mae:.5f}", delta=f"RMSE {rmse:.5f}")

    st.caption(
        f"Trained on {data.get('train_dates', ['—','—'])[0]} → "
        f"{data.get('train_dates', ['—','—'])[1]} · "
        f"test holdout {data.get('test_dates', ['—','—'])[0]} → "
        f"{data.get('test_dates', ['—','—'])[1]}"
    )

    # ============================================================
    if decisions:
        section("predictions vs actual")
        prices = state["prices"].copy()
        if not prices.empty:
            prices["date"] = prices["date"].astype(str)
            date_to_close = dict(zip(prices["date"], prices["close"]))
            sorted_dates = sorted(date_to_close.keys())

            def next_close(ts):
                for d in sorted_dates:
                    if d > ts:
                        return date_to_close[d]
                return None

            rows = []
            for d in decisions:
                nc = next_close(d["ts"])
                if nc is None:
                    continue
                actual = float(np.log(nc / d["price"]))
                rows.append({
                    "date":   d["ts"],
                    "pred":   d["pred_logret"],
                    "actual": actual,
                    "err":    d["pred_logret"] - actual,
                })
            preds_df = pd.DataFrame(rows)

            if not preds_df.empty:
                c1, c2 = st.columns(2)

                with c1:
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=preds_df["date"], y=preds_df["pred"],
                        mode="lines+markers", name="predicted",
                        line=dict(color=BLUE, width=1.5),
                        marker=dict(size=5),
                        hovertemplate="%{x}<br>%{y:+.5f}<extra></extra>",
                    ))
                    fig.add_trace(go.Scatter(
                        x=preds_df["date"], y=preds_df["actual"],
                        mode="lines+markers", name="actual",
                        line=dict(color=PURPLE, width=1.5),
                        marker=dict(size=5),
                        hovertemplate="%{x}<br>%{y:+.5f}<extra></extra>",
                    ))
                    fig.update_layout(**chart_layout(
                        "predicted vs actual next-day return", height=280,
                        showlegend=True,
                        legend=dict(orientation="h", y=1.12, x=0,
                                    font=dict(color=MUTED, size=11)),
                    ))
                    st.plotly_chart(fig, use_container_width=True,
                                    config={"displayModeBar": False})

                with c2:
                    fig_s = go.Figure()
                    fig_s.add_trace(go.Scatter(
                        x=preds_df["actual"], y=preds_df["pred"],
                        mode="markers",
                        marker=dict(size=8, color=BLUE, opacity=0.7,
                                    line=dict(width=0)),
                        hovertemplate="actual %{x:+.4f}<br>pred %{y:+.4f}<extra></extra>",
                    ))
                    lo = min(preds_df["actual"].min(), preds_df["pred"].min())
                    hi = max(preds_df["actual"].max(), preds_df["pred"].max())
                    fig_s.add_trace(go.Scatter(
                        x=[lo, hi], y=[lo, hi],
                        mode="lines",
                        line=dict(color=MUTED, dash="dash", width=1),
                        showlegend=False, hoverinfo="skip",
                    ))
                    fig_s.update_layout(**chart_layout("pred vs actual (y=x baseline)",
                                                       height=280))
                    fig_s.update_xaxes(title="actual")
                    fig_s.update_yaxes(title="predicted")
                    st.plotly_chart(fig_s, use_container_width=True,
                                    config={"displayModeBar": False})

                mae_live = float(preds_df["err"].abs().mean())
                rmse_live = float((preds_df["err"] ** 2).mean() ** 0.5)
                c1, c2, c3 = st.columns(3)
                with c1:
                    stat_card("Live MAE", f"{mae_live:.5f}",
                              delta=f"{len(preds_df)} predictions")
                with c2:
                    stat_card("Live RMSE", f"{rmse_live:.5f}",
                              color=MUTED)
                with c3:
                    bias = float(preds_df["err"].mean())
                    stat_card("Bias", f"{bias:+.5f}",
                              delta="mean error",
                              color=GREEN if abs(bias) < mae_live * 0.5 else RED)

    # ============================================================
    if decisions:
        section("prediction distribution")
        ps = np.array([d["pred_logret"] for d in decisions])
        cs = np.array([d["conviction"] for d in decisions])
        fig = go.Figure(go.Histogram(
            x=ps, nbinsx=15,
            marker_color=BLUE, opacity=0.75,
            hovertemplate="pred %{x:+.5f}<br>%{y} bars<extra></extra>",
        ))
        fig.update_layout(**chart_layout(
            f"replay predictions · mean {ps.mean():+.5f} · std {ps.std():.5f}",
            height=220))
        fig.update_xaxes(title="predicted log-return")
        st.plotly_chart(fig, use_container_width=True,
                        config={"displayModeBar": False})

        st.caption(
            f"Threshold: **±{state['latest_run']['summary'].get('threshold', 0):.5f}** "
            f"· reference scale: {state['latest_run']['summary'].get('reference_scale', 0):.5f} "
            f"· gating: p70"
        )

    # ============================================================
    section("features")
    feats = state["feature_state"].get("columns", [])
    if feats:
        st.caption(f"{len(feats)} features per window · lookback 60 bars")
        cols = st.columns(4)
        for i, f in enumerate(feats):
            with cols[i % 4]:
                st.code(f, language=None)