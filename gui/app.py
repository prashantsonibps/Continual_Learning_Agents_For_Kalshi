from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
import pandas as pd
import plotly.express as px
import streamlit as st

from meta.outer_loop import run_outer_loop_once

st.set_page_config(page_title="Continual Learning Agent", layout="wide")
st.title("Continual Learning Trading Agent Monitor")

logs_dir = Path("logs")
config_dir = Path("config")

left, right = st.columns([1, 1])

with left:
    st.subheader("Current Config")

    mp = json.loads((config_dir / "market_prefs.json").read_text())
    sp = json.loads((config_dir / "strategy_params.json").read_text())
    rl = json.loads((config_dir / "risk_limits.json").read_text())

    st.write("Category weights")
    st.json(mp.get("category_weights", {}))

    st.write("Strategy weights")
    st.json(sp.get("strategy_weights", {}))

    st.write("Risk limits")
    st.json(rl)

    if st.button("Run Outer Loop Now"):
        run_outer_loop_once(
            logs_dir=logs_dir,
            config_dir=config_dir,
            mode="backtest",
            outer_loop_run_id="gui_manual",
        )
        st.success("Outer loop updated configs from logs")

    ev_path = logs_dir / "outer_loop_events.csv"
    st.subheader("Outer Loop Events (recent)")
    if ev_path.exists():
        ev = pd.read_csv(ev_path).tail(30)
        st.dataframe(ev, use_container_width=True)
    else:
        st.info("No outer_loop_events.csv yet. Run meta loop at least once.")

with right:
    st.subheader("Latest Trades Log")

    trades_path = logs_dir / "trades_backtest.csv"
    if not trades_path.exists():
        st.info("No trades_backtest.csv yet. Run python -m backtest.run_backtest first.")
    else:
        df = pd.read_csv(trades_path).tail(5000)
        st.dataframe(df.tail(40), use_container_width=True)

        st.subheader("PnL over steps")
        d2 = df[df["action"].isin(["BUY_YES", "BUY_NO", "REJECT", "HOLD", "GLOBAL"])].copy()
        if not d2.empty and "episode_pnl" in d2.columns:
            d2["step_idx"] = range(len(d2))
            fig = px.line(d2, x="step_idx", y="episode_pnl", color="mode")
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Market category selection frequency")
        d3 = df[df["market_id"].astype(str).str.len() > 0]
        if not d3.empty and "category" in d3.columns:
            cat_counts = d3.groupby("category").size().reset_index(name="count")
            fig2 = px.bar(cat_counts, x="category", y="count")
            st.plotly_chart(fig2, use_container_width=True)

        st.subheader("Strategy usage frequency")
        d4 = df[df["strategy_name"].astype(str).str.len() > 0]
        if not d4.empty and "strategy_name" in d4.columns:
            s_counts = d4.groupby("strategy_name").size().reset_index(name="count")
            fig3 = px.bar(s_counts, x="strategy_name", y="count")
            st.plotly_chart(fig3, use_container_width=True)

        st.subheader("Top traded markets")
        if "market_id" in df.columns:
            topm = (
                df[df["market_id"].astype(str).str.len() > 0]
                .groupby("market_id")
                .size()
                .sort_values(ascending=False)
                .head(15)
            )
            st.dataframe(topm.reset_index(name="count"), use_container_width=True)

        st.subheader("Category weights over time (from outer loop)")
        if ev_path.exists():
            ev = pd.read_csv(ev_path)
            if "ts" in ev.columns and "category_weights_json" in ev.columns:
                rows = []
                for _, r in ev.iterrows():
                    try:
                        cw = json.loads(r["category_weights_json"])
                        for k, v in cw.items():
                            rows.append({"ts": r["ts"], "category": k, "weight": float(v)})
                    except Exception:
                        pass
                if rows:
                    wdf = pd.DataFrame(rows)
                    fig4 = px.line(wdf, x="ts", y="weight", color="category")
                    st.plotly_chart(fig4, use_container_width=True)
