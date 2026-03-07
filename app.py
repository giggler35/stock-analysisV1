"""
app.py — Stock Analysis Web App (Streamlit)

Deploy to Streamlit Community Cloud:
  1. Push this repo to GitHub
  2. Visit https://share.streamlit.io → New app → select repo → app.py
  3. Click Deploy!

Local run:
  pip install -r requirements.txt
  streamlit run app.py
"""

import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="Stock Analysis Tool",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  .main-header {
    font-size: 2.2rem; font-weight: 700;
    background: linear-gradient(90deg, #00d4ff, #7b2ff7);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  }
  .metric-card {
    background: #1e1e2e; border-radius: 10px;
    padding: 16px; margin: 4px;
    border: 1px solid #2a2a4a;
  }
  .signal-buy  { color: #26a69a; font-weight: bold; }
  .signal-sell { color: #ef5350; font-weight: bold; }
  .signal-hold { color: #FFD700; font-weight: bold; }
  div[data-testid="stMetricValue"] { font-size: 1.4rem; }
</style>
""", unsafe_allow_html=True)


# ── Lazy imports (avoid crashing at startup if a lib is missing) ──────────────
@st.cache_resource(show_spinner=False)
def _load_modules():
    from stock_analysis.data         import fetch_multiple, get_close_matrix
    from stock_analysis.technical    import TechnicalIndicators, TechnicalMatrix
    from stock_analysis.fundamental  import FundamentalMatrix, DCFModel, FundamentalAnalysis
    from stock_analysis.portfolio    import PortfolioMetrics, MonteCarlo, DrawdownAnalysis
    from stock_analysis.scoring      import ScoringEngine
    from stock_analysis.screening    import Screener
    from stock_analysis.backtesting  import (Backtest, SMACrossStrategy,
                                              RSIMeanRevertStrategy, MACDStrategy)
    from stock_analysis.visualization import ChartBuilder, HeatmapBuilder
    return dict(
        fetch_multiple=fetch_multiple, get_close_matrix=get_close_matrix,
        TechnicalIndicators=TechnicalIndicators, TechnicalMatrix=TechnicalMatrix,
        FundamentalMatrix=FundamentalMatrix, DCFModel=DCFModel,
        FundamentalAnalysis=FundamentalAnalysis,
        PortfolioMetrics=PortfolioMetrics, MonteCarlo=MonteCarlo,
        DrawdownAnalysis=DrawdownAnalysis,
        ScoringEngine=ScoringEngine, Screener=Screener,
        Backtest=Backtest, SMACrossStrategy=SMACrossStrategy,
        RSIMeanRevertStrategy=RSIMeanRevertStrategy, MACDStrategy=MACDStrategy,
        ChartBuilder=ChartBuilder, HeatmapBuilder=HeatmapBuilder,
    )

m = _load_modules()


# ── Data fetching (cached per ticker+period) ──────────────────────────────────
@st.cache_data(ttl=3600, show_spinner="Fetching market data…")
def load_data(tickers_tuple, period):
    tickers = list(tickers_tuple)
    data      = m["fetch_multiple"](tickers, period=period)
    close_mat = m["get_close_matrix"](tickers, period=period)
    return data, close_mat


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    st.markdown("---")

    ticker_input = st.text_input(
        "Ticker symbols (comma-separated)",
        value="AAPL, MSFT, GOOGL, AMZN, NVDA",
        help="Enter one or more stock symbols, e.g. AAPL, TSLA, MSFT",
    )
    tickers = [t.strip().upper() for t in ticker_input.split(",") if t.strip()]

    period = st.selectbox(
        "Historical period",
        options=["6mo", "1y", "2y", "5y", "max"],
        index=2,
    )

    st.markdown("---")
    st.markdown("### 💼 Portfolio Weights")
    st.caption("Used in Portfolio & Risk tab. Weights auto-normalise.")
    weights = {}
    for t in tickers:
        weights[t] = st.slider(t, 0, 100, 100 // len(tickers), step=5, key=f"w_{t}")
    total_w = sum(weights.values()) or 1
    weights = {t: v / total_w for t, v in weights.items()}

    st.markdown("---")
    fetch_btn = st.button("🔄 Fetch / Refresh Data", type="primary", use_container_width=True)
    st.caption("Data is cached for 1 hour. Click to force refresh.")

    if fetch_btn:
        st.cache_data.clear()
        st.rerun()


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<p class="main-header">📈 Stock Analysis Tool</p>', unsafe_allow_html=True)
st.caption(f"Analysing: **{', '.join(tickers)}** · Period: **{period}** · Powered by yfinance")
st.markdown("---")

# ── Load data ─────────────────────────────────────────────────────────────────
if not tickers:
    st.warning("Enter at least one ticker in the sidebar.")
    st.stop()

with st.spinner("Loading market data…"):
    try:
        data, close_mat = load_data(tuple(tickers), period)
    except Exception as e:
        st.error(f"Failed to fetch data: {e}")
        st.stop()

loaded_tickers = list(data.keys())
if not loaded_tickers:
    st.error("No data returned. Check the ticker symbols.")
    st.stop()

# ── Tabs ──────────────────────────────────────────────────────────────────────
tabs = st.tabs([
    "📊 Technical",
    "📋 Fundamentals",
    "💼 Portfolio & Risk",
    "🏆 Scoring & Signals",
    "⏱️ Backtesting",
    "🔍 Screener",
    "🔮 Price Prediction",
])


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — TECHNICAL ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[0]:
    st.subheader("Technical Analysis")

    col1, col2 = st.columns([3, 1])
    with col1:
        chart_ticker = st.selectbox("Select ticker for chart", loaded_tickers, key="chart_tk")
    with col2:
        show_bb  = st.checkbox("Bollinger Bands", True)
        show_rsi = st.checkbox("RSI panel", True)
        show_mac = st.checkbox("MACD panel", True)

    # Candlestick chart
    try:
        cb  = m["ChartBuilder"]()
        fig = cb.candlestick(
            data[chart_ticker], ticker=chart_ticker,
            show_bb=show_bb, show_rsi=show_rsi, show_macd=show_mac,
        )
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.error(f"Chart error: {e}")

    st.markdown("---")

    # Multi-ticker price comparison
    st.subheader("Price Comparison (normalised, base = 100)")
    try:
        fig2 = cb.multi_ticker(close_mat, normalised=True)
        st.plotly_chart(fig2, use_container_width=True)
    except Exception as e:
        st.warning(f"Comparison chart unavailable: {e}")

    st.markdown("---")

    # Signal matrix
    st.subheader("Signal Matrix")
    st.caption("**+1** = Bullish · **0** = Neutral · **-1** = Bearish")
    try:
        tm  = m["TechnicalMatrix"](data)
        summary = tm.summary()
        st.dataframe(summary, use_container_width=True)

        sig_mat = tm.signal_matrix(labels=True)
        st.markdown("##### Indicator signals per ticker")
        st.dataframe(sig_mat, use_container_width=True)
    except Exception as e:
        st.warning(f"Signal matrix unavailable: {e}")

    # Latest indicator values
    st.markdown("---")
    st.subheader("Latest Indicator Values")
    try:
        ti  = m["TechnicalIndicators"](data[chart_ticker])
        out = ti.all()
        disp_cols = [c for c in out.columns if c not in ["Open","High","Low","Volume"]]
        st.dataframe(out[disp_cols].tail(5).round(3), use_container_width=True)
    except Exception as e:
        st.warning(f"Indicator table unavailable: {e}")

    # ── Advanced Metrics Dashboard
    st.markdown("---")
    st.subheader("📐 Advanced Metrics Dashboard")
    try:
        ti_adv  = m["TechnicalIndicators"](data[chart_ticker])
        adv_all = ti_adv.all()
        last    = adv_all.iloc[-1]

        # ── Row 1 — Momentum cluster
        st.markdown("##### Momentum Indicators")
        m1, m2, m3, m4, m5 = st.columns(5)
        with m1:
            rsi_val = last.get(f"RSI_14", last.get("RSI_14", None))
            rsi_v   = round(float(rsi_val), 1) if rsi_val is not None and not np.isnan(float(rsi_val)) else None
            colour  = "🟢" if rsi_v and rsi_v < 40 else ("🔴" if rsi_v and rsi_v > 60 else "🟡")
            st.metric("RSI-14", f"{rsi_v} {colour}" if rsi_v else "N/A")
        with m2:
            wr = last.get("Williams_R")
            wr_v = round(float(wr), 1) if wr is not None and not np.isnan(float(wr)) else None
            colour = "🟢" if wr_v and wr_v < -80 else ("🔴" if wr_v and wr_v > -20 else "🟡")
            st.metric("Williams %R", f"{wr_v} {colour}" if wr_v else "N/A")
        with m3:
            cci = last.get("CCI")
            cci_v = round(float(cci), 1) if cci is not None and not np.isnan(float(cci)) else None
            colour = "🟢" if cci_v and cci_v < -100 else ("🔴" if cci_v and cci_v > 100 else "🟡")
            st.metric("CCI-20", f"{cci_v} {colour}" if cci_v else "N/A")
        with m4:
            mfi = last.get("MFI")
            mfi_v = round(float(mfi), 1) if mfi is not None and not np.isnan(float(mfi)) else None
            colour = "🟢" if mfi_v and mfi_v < 20 else ("🔴" if mfi_v and mfi_v > 80 else "🟡")
            st.metric("MFI-14", f"{mfi_v} {colour}" if mfi_v else "N/A")
        with m5:
            tsi = last.get("TSI")
            tsi_v = round(float(tsi), 2) if tsi is not None and not np.isnan(float(tsi)) else None
            colour = "🟢" if tsi_v and tsi_v > 0 else "🔴"
            st.metric("TSI", f"{tsi_v} {colour}" if tsi_v else "N/A")

        # ── Row 2 — Trend & Volatility cluster
        st.markdown("##### Trend & Volatility Indicators")
        t1, t2, t3, t4, t5 = st.columns(5)
        with t1:
            adx = last.get("ADX")
            adx_v = round(float(adx), 1) if adx is not None and not np.isnan(float(adx)) else None
            di_p  = last.get("DI_Plus",  0)
            di_m  = last.get("DI_Minus", 0)
            trend_icon = "↑" if di_p > di_m else "↓"
            st.metric("ADX", f"{adx_v} {trend_icon}" if adx_v else "N/A", help="ADX>25 = strong trend")
        with t2:
            ich = last.get("Ich_Signal")
            ich_label = {1:"☁️ Above Cloud",0:"☁️ In Cloud",-1:"☁️ Below Cloud"}.get(int(ich) if ich is not None else 0, "N/A")
            st.metric("Ichimoku", ich_label)
        with t3:
            vwap_dev = last.get("VWAP_Dev_Pct")
            vd_v = round(float(vwap_dev), 2) if vwap_dev is not None and not np.isnan(float(vwap_dev)) else None
            colour = "🟢" if vd_v and vd_v < 0 else ("🔴" if vd_v and vd_v > 2 else "🟡")
            st.metric("VWAP Dev %", f"{vd_v}% {colour}" if vd_v else "N/A")
        with t4:
            bb_pct = last.get("BB_PctB")
            bbp_v = round(float(bb_pct), 2) if bb_pct is not None and not np.isnan(float(bb_pct)) else None
            colour = "🟢" if bbp_v and bbp_v < 0.2 else ("🔴" if bbp_v and bbp_v > 0.8 else "🟡")
            st.metric("BB %B", f"{bbp_v} {colour}" if bbp_v else "N/A")
        with t5:
            uo = last.get("UO")
            uo_v = round(float(uo), 1) if uo is not None and not np.isnan(float(uo)) else None
            colour = "🟢" if uo_v and uo_v < 30 else ("🔴" if uo_v and uo_v > 70 else "🟡")
            st.metric("Ult. Oscillator", f"{uo_v} {colour}" if uo_v else "N/A")

        # ── Ichimoku Cloud Chart
        st.markdown("---")
        st.markdown("##### Ichimoku Cloud")
        try:
            ichi_df = adv_all[["Close","Ich_Tenkan","Ich_Kijun","Ich_SenkouA","Ich_SenkouB"]].dropna(subset=["Ich_SenkouA","Ich_SenkouB"]).tail(120)
            fig_ich = go.Figure()
            # Cloud fill
            fig_ich.add_trace(go.Scatter(x=ichi_df.index, y=ichi_df["Ich_SenkouA"],
                name="Senkou A", line=dict(color="rgba(38,166,154,0.4)"), showlegend=True))
            fig_ich.add_trace(go.Scatter(x=ichi_df.index, y=ichi_df["Ich_SenkouB"],
                name="Senkou B", fill="tonexty",
                fillcolor="rgba(38,166,154,0.12)", line=dict(color="rgba(239,83,80,0.4)"), showlegend=True))
            fig_ich.add_trace(go.Scatter(x=ichi_df.index, y=ichi_df["Close"],
                name="Close", line=dict(color="#FFD700", width=2)))
            fig_ich.add_trace(go.Scatter(x=ichi_df.index, y=ichi_df["Ich_Tenkan"],
                name="Tenkan", line=dict(color="#ef5350", dash="dot", width=1)))
            fig_ich.add_trace(go.Scatter(x=ichi_df.index, y=ichi_df["Ich_Kijun"],
                name="Kijun", line=dict(color="#26a69a", dash="dot", width=1)))
            fig_ich.update_layout(template="plotly_dark", height=350,
                title=f"{chart_ticker} — Ichimoku Cloud")
            st.plotly_chart(fig_ich, use_container_width=True)
        except Exception as e:
            st.warning(f"Ichimoku chart error: {e}")

        # ── ADX + DI chart
        st.markdown("##### ADX Trend Strength")
        try:
            adx_df = adv_all[["ADX","DI_Plus","DI_Minus"]].dropna().tail(90)
            fig_adx = go.Figure()
            fig_adx.add_trace(go.Scatter(x=adx_df.index, y=adx_df["ADX"],
                name="ADX", line=dict(color="#7b2ff7", width=2)))
            fig_adx.add_trace(go.Scatter(x=adx_df.index, y=adx_df["DI_Plus"],
                name="DI+", line=dict(color="#26a69a", width=1.5)))
            fig_adx.add_trace(go.Scatter(x=adx_df.index, y=adx_df["DI_Minus"],
                name="DI−", line=dict(color="#ef5350", width=1.5)))
            fig_adx.add_shape(
                type="line",
                x0=0, x1=1, xref="paper",
                y0=25, y1=25,
                line=dict(color="grey", dash="dash", width=1),
            )
            fig_adx.add_annotation(
                x=0, xref="paper", y=25,
                text="Trend threshold (25)", showarrow=False,
                font=dict(color="grey", size=11),
                xanchor="left", yanchor="bottom",
            )
            fig_adx.update_layout(template="plotly_dark", height=300,
                title=f"{chart_ticker} — ADX / DI")
            st.plotly_chart(fig_adx, use_container_width=True)
        except Exception as e:
            st.warning(f"ADX chart error: {e}")

    except Exception as e:
        st.warning(f"Advanced metrics error: {e}")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — FUNDAMENTAL ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[1]:
    st.subheader("Fundamental Analysis")
    st.info("Fundamental data is fetched from Yahoo Finance. Some fields may be unavailable for certain tickers.")

    with st.spinner("Fetching fundamental data…"):
        try:
            fm = m["FundamentalMatrix"](loaded_tickers)

            # Sector breakdown
            sector_df = fm.sector_breakdown()
            st.markdown("##### Sector / Industry")
            st.dataframe(sector_df, use_container_width=True)

            st.markdown("---")

            # Valuation matrix
            st.markdown("##### Valuation Metrics")
            val = fm.valuation_matrix()
            st.dataframe(val.apply(pd.to_numeric, errors="coerce").round(2), use_container_width=True)

            # Profitability
            st.markdown("##### Profitability Metrics")
            prof = fm.profitability_matrix()
            st.dataframe(prof.apply(pd.to_numeric, errors="coerce").round(4), use_container_width=True)

            # Growth
            st.markdown("##### Growth Metrics")
            growth = fm.growth_matrix()
            st.dataframe(growth.apply(pd.to_numeric, errors="coerce").round(4), use_container_width=True)

            # Fundamental ranking
            st.markdown("---")
            st.markdown("##### Fundamental Ranking (composite score 0–100)")
            rank = fm.rank()
            score_col = "Fundamental Score"
            if score_col in rank.columns:
                st.dataframe(rank[[score_col]].round(1), use_container_width=True)

        except Exception as e:
            st.error(f"Fundamental data error: {e}")

    # DCF Section
    st.markdown("---")
    st.subheader("DCF Valuation")

    dcf_cols = st.columns(2)
    with dcf_cols[0]:
        disc_rate = st.slider("Discount rate (%)", 6, 20, 10, step=1) / 100
    with dcf_cols[1]:
        mos       = st.slider("Margin of safety (%)", 0, 40, 20, step=5) / 100

    if st.button("Run DCF on all tickers", use_container_width=True):
        with st.spinner("Running DCF models…"):
            try:
                dcf_table = fm.dcf_comparison(discount_rate=disc_rate, margin_of_safety=mos)
                if not dcf_table.empty:
                    # Colour-code verdict
                    def _colour_verdict(v):
                        if "UNDER" in str(v):   return "background-color: #1b5e20; color: white"
                        if "OVER"  in str(v):   return "background-color: #b71c1c; color: white"
                        return "background-color: #f57f17; color: white"

                    styled = dcf_table.style.applymap(_colour_verdict, subset=["Verdict"])
                    st.dataframe(styled, use_container_width=True)
                else:
                    st.warning("DCF could not be computed for any ticker (missing Free Cash Flow data).")
            except Exception as e:
                st.error(f"DCF error: {e}")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — PORTFOLIO & RISK
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[2]:
    st.subheader("Portfolio & Risk Metrics")
    st.caption(f"Portfolio weights: { {t: f'{w*100:.0f}%' for t,w in weights.items()} }")

    try:
        pm = m["PortfolioMetrics"](close_mat, weights=weights)

        # KPI metrics row
        summary = pm.summary()
        kpi_keys = ["Total Return","CAGR","Ann. Volatility","Sharpe Ratio",
                    "Sortino Ratio","Max Drawdown","VaR (95%, 1-day)"]
        kpi_cols = st.columns(len([k for k in kpi_keys if k in summary.index]))
        for i, key in enumerate([k for k in kpi_keys if k in summary.index]):
            with kpi_cols[i]:
                st.metric(key, summary[key])

        st.markdown("---")

        # Asset-level metrics
        st.subheader("Per-Asset Metrics")
        st.dataframe(pm.asset_metrics().round(4), use_container_width=True)

        st.markdown("---")

        # Correlation heatmap (Plotly version for Streamlit)
        st.subheader("Return Correlation Matrix")
        corr = pm.correlation_matrix()
        fig_corr = go.Figure(go.Heatmap(
            z=corr.values, x=corr.columns, y=corr.index,
            colorscale="RdYlGn", zmid=0, zmin=-1, zmax=1,
            text=corr.round(2).values,
            texttemplate="%{text}",
            colorbar=dict(title="Correlation"),
        ))
        fig_corr.update_layout(
            title="Pairwise Return Correlation",
            template="plotly_dark", height=400,
        )
        st.plotly_chart(fig_corr, use_container_width=True)

        st.markdown("---")

        # Drawdown chart
        st.subheader("Drawdown Analysis")
        cb2 = m["ChartBuilder"]()
        fig_dd = cb2.drawdown(pm.port_ret, ticker="Portfolio")
        st.plotly_chart(fig_dd, use_container_width=True)

        da = m["DrawdownAnalysis"](pm.port_ret)
        st.markdown("##### Top Drawdown Periods")
        st.dataframe(da.drawdown_periods(top_n=5), use_container_width=True)

        st.markdown("---")

        # Monte Carlo
        st.subheader("Monte Carlo Simulation")
        mc_cols = st.columns(3)
        with mc_cols[0]:
            init_val  = st.number_input("Initial portfolio value ($)", value=100000, step=10000)
        with mc_cols[1]:
            n_sims    = st.select_slider("Simulations", [200, 500, 1000, 2000], value=1000)
        with mc_cols[2]:
            horizon   = st.slider("Horizon (trading days)", 63, 504, 252, step=63)

        if st.button("▶ Run Monte Carlo", use_container_width=True):
            with st.spinner(f"Running {n_sims:,} simulations…"):
                mc     = m["MonteCarlo"](pm.port_ret, initial_value=init_val,
                                         n_sims=n_sims, horizon_days=horizon)
                mc_res = mc.run()
                fig_mc = cb2.monte_carlo(mc_res, ticker="Portfolio", n_sample_paths=150)
                st.plotly_chart(fig_mc, use_container_width=True)
                st.dataframe(mc_res.summary(init_val).to_frame(), use_container_width=True)

                # Stress test
                shock = st.slider("Stress-test shock (%)", -50, -5, -20, step=5) / 100
                st.markdown(f"##### Stress Test ({shock*100:+.0f}% immediate shock)")
                st.dataframe(mc.stress_test(shock).to_frame(), use_container_width=True)

    except Exception as e:
        st.error(f"Portfolio metrics error: {e}")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4 — SCORING & SIGNALS
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[3]:
    st.subheader("Composite Scoring & Buy / Hold / Sell Signals")

    weight_cols = st.columns(3)
    with weight_cols[0]:
        w_tech  = st.slider("Technical weight",    0, 100, 40, step=5, key="wt")
    with weight_cols[1]:
        w_fund  = st.slider("Fundamental weight",  0, 100, 35, step=5, key="wf")
    with weight_cols[2]:
        w_risk  = st.slider("Risk weight",         0, 100, 25, step=5, key="wr")

    with st.spinner("Scoring tickers…"):
        try:
            engine = m["ScoringEngine"](data)
            scores = engine.custom_weights(
                technical=w_tech/100, fundamental=w_fund/100, risk=w_risk/100
            )

            # Signal colour map
            def _colour_signal(v):
                if v == "BUY":  return "color: #26a69a; font-weight: bold"
                if v == "SELL": return "color: #ef5350; font-weight: bold"
                return "color: #FFD700; font-weight: bold"

            styled = scores.style.applymap(_colour_signal, subset=["Signal"])
            st.dataframe(styled, use_container_width=True)

            # Bar chart of composite scores
            cb3 = m["ChartBuilder"]()
            fig_sc = cb3.score_bars(scores, title="Composite Scores")
            st.plotly_chart(fig_sc, use_container_width=True)

            # Heatmap of sub-scores (Plotly)
            st.markdown("##### Score Breakdown Heatmap")
            sub_cols = ["Technical Score","Fundamental Score","Risk Score","Composite Score"]
            sub_df   = scores[[c for c in sub_cols if c in scores.columns]].apply(
                pd.to_numeric, errors="coerce"
            )
            fig_heat = go.Figure(go.Heatmap(
                z=sub_df.values,
                x=sub_df.columns,
                y=sub_df.index,
                colorscale="RdYlGn",
                zmin=0, zmax=100,
                text=sub_df.round(1).values,
                texttemplate="%{text}",
                colorbar=dict(title="Score (0–100)"),
            ))
            fig_heat.update_layout(template="plotly_dark", height=350)
            st.plotly_chart(fig_heat, use_container_width=True)

        except Exception as e:
            st.error(f"Scoring error: {e}")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 5 — BACKTESTING
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[4]:
    st.subheader("Strategy Backtesting")

    bt_cols = st.columns(3)
    with bt_cols[0]:
        bt_ticker = st.selectbox("Ticker", loaded_tickers, key="bt_tk")
    with bt_cols[1]:
        strategy_name = st.selectbox(
            "Strategy",
            ["SMA Crossover", "RSI Mean-Revert", "MACD Crossover", "All (compare)"],
        )
    with bt_cols[2]:
        init_cap = st.number_input("Initial capital ($)", value=100000, step=10000, key="bt_cap")

    # Strategy params
    param_cols = st.columns(4)
    with param_cols[0]: sma_fast  = st.number_input("SMA fast window", 5, 100, 20, key="sf")
    with param_cols[1]: sma_slow  = st.number_input("SMA slow window", 10, 300, 50, key="ss")
    with param_cols[2]: rsi_os    = st.number_input("RSI oversold",  10, 45, 30, key="ro")
    with param_cols[3]: rsi_ob    = st.number_input("RSI overbought",55, 90, 70, key="rb")

    if st.button("▶ Run Backtest", use_container_width=True):
        with st.spinner("Backtesting…"):
            try:
                Backtest        = m["Backtest"]
                df_bt           = data[bt_ticker]
                strats = {
                    "SMA Crossover":   m["SMACrossStrategy"](int(sma_fast), int(sma_slow)),
                    "RSI Mean-Revert": m["RSIMeanRevertStrategy"](14, int(rsi_os), int(rsi_ob)),
                    "MACD Crossover":  m["MACDStrategy"](),
                }

                if strategy_name == "All (compare)":
                    comparison = Backtest.compare(
                        df_bt, list(strats.values()), ticker=bt_ticker, initial_cap=init_cap
                    )
                    st.markdown("##### Strategy Comparison")
                    st.dataframe(comparison, use_container_width=True)
                    # run individual for equity curve (first strategy)
                    bt_obj = Backtest(df_bt, list(strats.values())[0],
                                      initial_cap=init_cap, ticker=bt_ticker)
                    res    = bt_obj.run()
                else:
                    strat  = strats[strategy_name]
                    bt_obj = Backtest(df_bt, strat, initial_cap=init_cap, ticker=bt_ticker)
                    res    = bt_obj.run()
                    st.markdown("##### Performance Summary")
                    st.dataframe(res.summary().to_frame(), use_container_width=True)

                # Equity curve
                st.markdown("##### Equity Curve")
                fig_eq = go.Figure()
                fig_eq.add_trace(go.Scatter(
                    x=res.equity_curve.index,
                    y=res.equity_curve.values,
                    mode="lines",
                    line=dict(color="#26a69a", width=2),
                    fill="tozeroy",
                    fillcolor="rgba(38,166,154,0.1)",
                    name="Portfolio Value",
                ))
                fig_eq.add_shape(
                    type="line",
                    x0=0, x1=1, xref="paper",
                    y0=init_cap, y1=init_cap,
                    line=dict(color="grey", dash="dash", width=1),
                )
                fig_eq.add_annotation(
                    x=0, xref="paper", y=init_cap,
                    text="Initial Capital", showarrow=False,
                    font=dict(color="grey", size=11),
                    xanchor="left", yanchor="bottom",
                )
                fig_eq.update_layout(
                    title=f"{bt_ticker} — {strategy_name} Equity Curve",
                    xaxis_title="Date", yaxis_title="Portfolio Value ($)",
                    template="plotly_dark", height=400,
                )
                st.plotly_chart(fig_eq, use_container_width=True)

                # Trade log
                if not res.trade_log.empty:
                    st.markdown("##### Trade Log")
                    st.dataframe(res.trade_log, use_container_width=True)

            except Exception as e:
                st.error(f"Backtest error: {e}")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 6 — SCREENER
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[5]:
    st.subheader("Stock Screener")
    st.info("Screen the tickers in your watchlist using custom technical + fundamental criteria.")

    preset = st.radio(
        "Preset screen",
        ["Custom", "Oversold Value (RSI<35 & P/E<20)",
         "High Quality (ROE>20% & Net Margin>10%)",
         "Growth Momentum (Earnings Growth>15%)"],
        horizontal=True,
    )

    rules = {}
    if preset == "Custom":
        st.markdown("##### Define custom rules")
        n_rules = st.number_input("Number of rules", 1, 8, 2, step=1)
        r_cols  = st.columns(3)
        for i in range(int(n_rules)):
            with r_cols[0]:
                metric = st.text_input(f"Metric #{i+1}", value=["RSI_14","P/E (TTM)"][min(i,1)],
                                        key=f"m{i}")
            with r_cols[1]:
                op     = st.selectbox(f"Operator #{i+1}", ["<","<=",">",">=","=="],
                                       key=f"op{i}")
            with r_cols[2]:
                thresh = st.number_input(f"Threshold #{i+1}",
                                          value=[35.0, 25.0][min(i,1)], key=f"th{i}")
            if metric:
                rules[metric] = (op, thresh)

    logic = st.radio("Logic", ["All rules (AND)", "Any rule (OR)"], horizontal=True)

    if st.button("🔍 Run Screen", use_container_width=True):
        with st.spinner("Screening…"):
            try:
                screener = m["Screener"](data)
                if preset == "Oversold Value (RSI<35 & P/E<20)":
                    result = screener.oversold_value()
                elif preset == "High Quality (ROE>20% & Net Margin>10%)":
                    result = screener.high_quality()
                elif preset == "Growth Momentum (Earnings Growth>15%)":
                    result = screener.growth_momentum()
                else:
                    result = screener.run(rules, require_all=(logic == "All rules (AND)"))

                if result.empty:
                    st.warning("No tickers passed the screen with these criteria.")
                else:
                    st.success(f"✅ {len(result)} ticker(s) passed: **{', '.join(result.index)}**")
                    st.dataframe(result.round(4), use_container_width=True)
            except Exception as e:
                st.error(f"Screener error: {e}")

    st.markdown("---")
    st.subheader("Watchlist Snapshot")
    if st.button("📋 Show snapshot for all tickers", use_container_width=True):
        with st.spinner("Building snapshot…"):
            try:
                screener  = m["Screener"](data)
                snap      = screener.snapshot_table()
                st.dataframe(snap.round(4), use_container_width=True)
            except Exception as e:
                st.error(f"Snapshot error: {e}")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 7 — PRICE PREDICTION
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[6]:
    st.subheader("🔮 10-Day Price Prediction")
    st.info(
        "Uses three ML models (**Ridge Regression, Random Forest, Holt-Winters**) blended with a "
        "**Market Sentiment Engine** that proxies news reactions & supply-chain pressure from OHLCV signals. "
        "Adjust the sentiment weight below to control how much market emotion influences the forecast. "
        "⚠️ Predictions are indicative only — not financial advice."
    )

    # ── Controls row ──────────────────────────────────────────────────────────
    ctrl1, ctrl2, ctrl3 = st.columns([2, 1, 1])
    with ctrl1:
        pred_ticker  = st.selectbox("Select ticker", loaded_tickers, key="pred_tk")
    with ctrl2:
        pred_horizon = st.slider("Forecast horizon (days)", 5, 20, 10, step=1)
    with ctrl3:
        sentiment_weight = st.slider(
            "🧠 Sentiment weight",
            min_value=0, max_value=60, value=20, step=5,
            help="How much weight to give the Market Sentiment Engine "
                 "(news reaction + supply-chain proxy) vs pure ML models.\n\n"
                 "0% = pure ML · 20% = default blend · 60% = sentiment-dominant",
        ) / 100.0

    # Explain the current weight split
    ml_w = round((1 - sentiment_weight) * 100)
    st.caption(
        f"**Weight split →** ML models: **{ml_w}%** "
        f"(Ridge 30% · Random Forest 45% · Holt-Winters 25% of that {ml_w}%) "
        f"| Sentiment Engine: **{round(sentiment_weight*100)}%**"
    )

    show_ci       = st.checkbox("Show 95% confidence band", True)
    show_all_mdl  = st.checkbox("Show individual model lines", True)
    show_sent_line = st.checkbox("Show sentiment-adjusted line", True)

    if st.button("▶ Run Prediction", type="primary", use_container_width=True):
        with st.spinner(f"Training models on {pred_ticker} · sentiment weight = {round(sentiment_weight*100)}%…"):
            try:
                from stock_analysis.prediction import PricePrediction

                predictor = PricePrediction(data[pred_ticker], horizon=pred_horizon)
                result    = predictor.run(sentiment_weight=sentiment_weight)

                dates     = result["dates"]
                last_date = data[pred_ticker].index[-1]
                last_px   = result["last_price"]

                # ── Prediction chart ──────────────────────────────────────────
                hist_tail = data[pred_ticker]["Close"].tail(60)

                fig_pred = go.Figure()

                # Historical price
                fig_pred.add_trace(go.Scatter(
                    x=hist_tail.index, y=hist_tail.values,
                    name="Historical Close", mode="lines",
                    line=dict(color="#aaaaaa", width=2),
                ))

                # Bridge dot at last known price
                fig_pred.add_trace(go.Scatter(
                    x=[last_date, dates[0]], y=[last_px, result["ensemble"][0]],
                    name="Bridge", mode="lines",
                    line=dict(color="#555555", width=1, dash="dot"),
                    showlegend=False,
                ))

                if show_ci:
                    # Confidence band
                    fig_pred.add_trace(go.Scatter(
                        x=dates + dates[::-1],
                        y=result["upper_ci"] + result["lower_ci"][::-1],
                        fill="toself",
                        fillcolor="rgba(100,100,255,0.12)",
                        line=dict(color="rgba(255,255,255,0)"),
                        name="95% CI",
                        showlegend=True,
                    ))

                # Ensemble
                fig_pred.add_trace(go.Scatter(
                    x=dates, y=result["ensemble"],
                    name="Ensemble (best)", mode="lines+markers",
                    line=dict(color="#FFD700", width=3),
                    marker=dict(size=7),
                ))

                if show_sent_line:
                    fig_pred.add_trace(go.Scatter(
                        x=dates, y=result["sentiment_adjusted"],
                        name="Sentiment-Adjusted", mode="lines",
                        line=dict(color="#FF8C00", width=2, dash="dashdot"),
                    ))

                if show_all_mdl:
                    fig_pred.add_trace(go.Scatter(
                        x=dates, y=result["linear"],
                        name="Ridge Regression", mode="lines",
                        line=dict(color="#26a69a", width=1.2, dash="dash"),
                    ))
                    fig_pred.add_trace(go.Scatter(
                        x=dates, y=result["rf"],
                        name="Random Forest", mode="lines",
                        line=dict(color="#7b2ff7", width=1.2, dash="dash"),
                    ))
                    fig_pred.add_trace(go.Scatter(
                        x=dates, y=result["holt"],
                        name="Holt-Winters", mode="lines",
                        line=dict(color="#ef5350", width=1.2, dash="dash"),
                    ))

                # add_vline with annotation_text breaks on older Plotly + date axes;
                # use add_shape instead which is universally supported
                fig_pred.add_shape(
                    type="line",
                    x0=str(last_date), x1=str(last_date),
                    y0=0, y1=1, yref="paper",
                    line=dict(color="grey", dash="dash", width=1),
                )
                fig_pred.add_annotation(
                    x=str(last_date), y=1, yref="paper",
                    text="Today", showarrow=False,
                    font=dict(color="grey", size=11),
                    xanchor="left", yanchor="top",
                )
                fig_pred.update_layout(
                    title=f"{pred_ticker} — {pred_horizon}-Day Price Forecast",
                    xaxis_title="Date", yaxis_title="Price ($)",
                    template="plotly_dark", height=480,
                    legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
                )
                st.plotly_chart(fig_pred, use_container_width=True)

                # ── Forecast table ────────────────────────────────────────────
                st.markdown("##### 📅 Day-by-Day Forecast Table")
                pred_table = pd.DataFrame({
                    "Date":           [d.strftime("%Y-%m-%d") for d in dates],
                    "Ensemble ($)":   [round(p, 2) for p in result["ensemble"]],
                    "Lower CI ($)":   [round(p, 2) for p in result["lower_ci"]],
                    "Upper CI ($)":   [round(p, 2) for p in result["upper_ci"]],
                    "Ridge ($)":      [round(p, 2) for p in result["linear"]],
                    "Rnd Forest ($)": [round(p, 2) for p in result["rf"]],
                    "Holt-Winters ($)": [round(p, 2) for p in result["holt"]],
                    "Δ vs Today (%)": [round((p / last_px - 1) * 100, 2) for p in result["ensemble"]],
                }).set_index("Date")

                def _colour_delta(v):
                    return "color: #26a69a" if v > 0 else "color: #ef5350"

                styled_table = pred_table.style.applymap(_colour_delta, subset=["Δ vs Today (%)"])
                st.dataframe(styled_table, use_container_width=True)

                # ── KPIs ──────────────────────────────────────────────────────
                st.markdown("##### 🎯 Forecast Summary")
                final_ens   = result["ensemble"][-1]
                max_ens     = max(result["ensemble"])
                min_ens     = min(result["ensemble"])
                direction   = "📈 Bullish" if final_ens > last_px else "📉 Bearish"
                kp1, kp2, kp3, kp4 = st.columns(4)
                with kp1:
                    st.metric("Current Price", f"${last_px:,.2f}")
                with kp2:
                    delta_pct = (final_ens / last_px - 1) * 100
                    st.metric(f"Day-{pred_horizon} Target", f"${final_ens:,.2f}",
                              delta=f"{delta_pct:+.2f}%")
                with kp3:
                    st.metric("Forecast High", f"${max_ens:,.2f}",
                              delta=f"{(max_ens/last_px-1)*100:+.2f}%")
                with kp4:
                    st.metric("Direction", direction)

                # ── Model accuracy ────────────────────────────────────────────
                st.markdown("---")
                st.markdown("##### 🏋️ In-Sample Model Accuracy (lower is better)")
                mets = result["metrics"]
                mc1, mc2, mc3 = st.columns(3)
                for col, (name, val) in zip([mc1, mc2, mc3], mets.items()):
                    with col:
                        colour = "normal" if val < 2 else ("off" if val > 5 else "normal")
                        st.metric(name, f"{val:.2f}%")

                # ── Feature importance ────────────────────────────────────────
                st.markdown("---")
                st.markdown("##### 🔑 Top Feature Importances (Random Forest)")
                fi_top = result["feature_importance"].head(15)
                fig_fi = go.Figure(go.Bar(
                    x=fi_top.values, y=fi_top.index,
                    orientation="h",
                    marker=dict(
                        color=fi_top.values,
                        colorscale="Viridis",
                        showscale=False,
                    ),
                ))
                fig_fi.update_layout(
                    template="plotly_dark", height=360,
                    xaxis_title="Importance", yaxis_title="Feature",
                    yaxis=dict(autorange="reversed"),
                    title="Which features drive the forecast?",
                )
                st.plotly_chart(fig_fi, use_container_width=True)

                # ── Sentiment Breakdown ───────────────────────────────────────
                st.markdown("---")
                st.markdown("##### 🧠 Sentiment Engine Breakdown")
                sent = result["sentiment"]
                composite = sent["composite"]
                sub = sent["sub_scores"]

                # Composite gauge
                sent_col1, sent_col2 = st.columns([1, 2])
                with sent_col1:
                    if composite > 0.15:
                        sent_label = "📈 Bullish"
                        sent_color = "#26a69a"
                    elif composite < -0.15:
                        sent_label = "📉 Bearish"
                        sent_color = "#ef5350"
                    else:
                        sent_label = "➡️ Neutral"
                        sent_color = "#FFD700"
                    st.metric(
                        "Composite Sentiment",
                        f"{sent_label}  {composite:+.3f}",
                        delta=f"Weight in forecast: {round(sentiment_weight*100)}%",
                        help="Composite of 7 market-observable signals. "
                             "Range: −1 (extreme bearish) → +1 (extreme bullish)."
                    )
                    st.caption(
                        f"Sentiment nudge decays with a 3-day half-life, so "
                        f"its influence fades as the forecast looks further ahead."
                    )

                with sent_col2:
                    # Horizontal bar chart of sub-scores
                    sub_names  = list(sub.keys())
                    sub_vals   = list(sub.values())
                    bar_colors = ["#26a69a" if v >= 0 else "#ef5350" for v in sub_vals]
                    fig_sent = go.Figure(go.Bar(
                        x=sub_vals,
                        y=sub_names,
                        orientation="h",
                        marker_color=bar_colors,
                        text=[f"{v:+.3f}" for v in sub_vals],
                        textposition="outside",
                    ))
                    fig_sent.add_shape(
                        type="line", x0=0, x1=0, y0=-0.5, y1=len(sub_names)-0.5,
                        line=dict(color="grey", dash="dash", width=1),
                    )
                    fig_sent.update_layout(
                        template="plotly_dark", height=280,
                        xaxis=dict(range=[-1.2, 1.2], title="Score (−1 = Bearish, +1 = Bullish)"),
                        yaxis=dict(title=""),
                        title="Sentiment Signal Breakdown",
                        margin=dict(l=10, r=40, t=40, b=10),
                        showlegend=False,
                    )
                    st.plotly_chart(fig_sent, use_container_width=True)

                # Signal descriptions
                with st.expander("ℹ️ What does each sentiment signal measure?"):
                    st.markdown("""
| Signal | What it captures |
|---|---|
| **Abnormal Volume** | Volume spike above rolling average, signed by price direction — news events cause surges |
| **Price Gap** | Average signed overnight gap over 5 sessions — reflects off-hours news surprises |
| **RSI Emotion Spread** | Fast RSI(5) minus slow RSI(14) — measures short-term over-reaction / panic buying-selling |
| **Volatility Regime** | ATR spike vs its historical baseline — high volatility = uncertainty / supply disruption fear |
| **Supply-Chain Press.** | Candle body-to-range ratio — narrow bodies on wide ranges signal order-book thinning |
| **Momentum Accel.** | 2nd derivative of log-price — positive = accelerating trend (news catalyst), negative = exhaustion |
| **OBV Divergence** | OBV trend vs price trend — smart-money accumulation/distribution vs retail action |
""")

                # ── Sentiment vs ML comparison chart ─────────────────────────
                fig_comp = go.Figure()
                fig_comp.add_trace(go.Scatter(
                    x=dates, y=result["ml_ensemble"],
                    name="Pure ML", mode="lines",
                    line=dict(color="#7b2ff7", width=2, dash="dash"),
                ))
                fig_comp.add_trace(go.Scatter(
                    x=dates, y=result["sentiment_adjusted"],
                    name=f"Sentiment Adjusted", mode="lines",
                    line=dict(color="#FF8C00", width=2, dash="dashdot"),
                ))
                fig_comp.add_trace(go.Scatter(
                    x=dates, y=result["ensemble"],
                    name=f"Final Blend ({round(sentiment_weight*100)}% sentiment)", mode="lines+markers",
                    line=dict(color="#FFD700", width=2.5),
                    marker=dict(size=6),
                ))
                fig_comp.update_layout(
                    template="plotly_dark", height=300,
                    title="ML vs Sentiment vs Final Blend",
                    xaxis_title="Date", yaxis_title="Price ($)",
                )
                st.plotly_chart(fig_comp, use_container_width=True)

                # ── Scenario analysis ─────────────────────────────────────────
                st.markdown("---")
                st.markdown("##### 🎲 Scenario Analysis")
                ens_arr = np.array(result["ensemble"])
                bull    = ens_arr * 1.05      # +5% optimistic bias
                bear    = ens_arr * 0.95      # -5% pessimistic bias

                fig_sc = go.Figure()
                fig_sc.add_trace(go.Scatter(x=dates, y=bull.tolist(),
                    name="Bull (+5%)", line=dict(color="#26a69a", dash="dot")))
                fig_sc.add_trace(go.Scatter(x=dates, y=ens_arr.tolist(),
                    name="Base (Ensemble)", line=dict(color="#FFD700", width=2)))
                fig_sc.add_trace(go.Scatter(x=dates, y=bear.tolist(),
                    name="Bear (−5%)", line=dict(color="#ef5350", dash="dot"),
                    fill="tonexty", fillcolor="rgba(239,83,80,0.08)"))
                fig_sc.add_shape(
                    type="line",
                    x0=0, x1=1, xref="paper",
                    y0=last_px, y1=last_px,
                    line=dict(color="grey", dash="dash", width=1),
                )
                fig_sc.add_annotation(
                    x=0, xref="paper", y=last_px,
                    text=f"Current ${last_px:.2f}", showarrow=False,
                    font=dict(color="grey", size=11),
                    xanchor="left", yanchor="bottom",
                )
                fig_sc.update_layout(
                    template="plotly_dark", height=350,
                    title="Bull / Base / Bear Scenarios",
                    xaxis_title="Date", yaxis_title="Price ($)",
                )
                st.plotly_chart(fig_sc, use_container_width=True)

            except Exception as e:
                st.error(f"Prediction error: {e}")
                import traceback
                st.code(traceback.format_exc())


# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption(
    "📈 Stock Analysis Tool · Data via [yfinance](https://github.com/ranaroussi/yfinance) · "
    "Built with [Streamlit](https://streamlit.io) · "
    "[View on GitHub](https://github.com) · Not financial advice."
)
