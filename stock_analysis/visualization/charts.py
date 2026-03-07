"""
charts.py — Interactive charts built with Plotly.

Charts
------
• Candlestick chart with SMA / EMA / BB overlays
• RSI, MACD, Volume sub-panels
• Multi-ticker close price comparison
• Monte Carlo simulation fan chart
• Drawdown underwater chart
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import List, Optional, Dict

from ..technical.indicators  import TechnicalIndicators
from ..config                import TA


class ChartBuilder:
    """
    All charts return a Plotly Figure object.
    Call .show() to display in browser / Jupyter, or .write_html() to save.

    Usage
    -----
    cb  = ChartBuilder()
    fig = cb.candlestick(df, "AAPL")
    fig.show()
    """

    TEMPLATE = "plotly_dark"

    # ── Candlestick (full dashboard) ──────────────────────────────────────────

    def candlestick(
        self,
        df: pd.DataFrame,
        ticker: str = "",
        sma_windows: List[int] = TA["sma_windows"],
        show_volume: bool = True,
        show_rsi: bool = True,
        show_macd: bool = True,
        show_bb: bool = True,
    ) -> go.Figure:
        """
        Interactive candlestick chart with technical indicator overlays.

        Sub-panels: Volume, RSI, MACD (optional).
        """
        ti  = TechnicalIndicators(df)
        out = ti.all()

        rows   = 1 + show_volume + show_rsi + show_macd
        heights = [0.50] + ([0.15] * (rows - 1))

        row_titles = [f"{ticker} — Candlestick"]
        if show_volume: row_titles.append("Volume")
        if show_rsi:    row_titles.append("RSI")
        if show_macd:   row_titles.append("MACD")

        fig = make_subplots(
            rows=rows, cols=1, shared_xaxes=True,
            row_heights=heights,
            vertical_spacing=0.03,
        )

        # ── Candlestick ───────────────────────────────────────────────────────
        fig.add_trace(go.Candlestick(
            x=out.index, open=out["Open"], high=out["High"],
            low=out["Low"], close=out["Close"],
            name="OHLC", increasing_line_color="#26a69a",
            decreasing_line_color="#ef5350",
        ), row=1, col=1)

        colours = ["#FFD700", "#FF6347", "#00CED1"]
        for i, w in enumerate(sma_windows):
            col = f"SMA_{w}"
            if col in out:
                fig.add_trace(go.Scatter(
                    x=out.index, y=out[col], name=f"SMA {w}",
                    line=dict(color=colours[i % len(colours)], width=1.2),
                ), row=1, col=1)

        if show_bb and "BB_Upper" in out:
            fig.add_trace(go.Scatter(
                x=out.index, y=out["BB_Upper"], name="BB Upper",
                line=dict(color="rgba(150,150,255,0.5)", dash="dot"), showlegend=True,
            ), row=1, col=1)
            fig.add_trace(go.Scatter(
                x=out.index, y=out["BB_Lower"], name="BB Lower",
                line=dict(color="rgba(150,150,255,0.5)", dash="dot"),
                fill="tonexty", fillcolor="rgba(150,150,255,0.05)",
            ), row=1, col=1)

        # ── Volume ────────────────────────────────────────────────────────────
        r = 2
        if show_volume:
            colours_vol = np.where(out["Close"] >= out["Open"], "#26a69a", "#ef5350")
            fig.add_trace(go.Bar(
                x=out.index, y=out["Volume"], name="Volume",
                marker_color=colours_vol,
            ), row=r, col=1)
            r += 1

        # ── RSI ───────────────────────────────────────────────────────────────
        rsi_col = f"RSI_{TA['rsi_period']}"
        if show_rsi and rsi_col in out:
            fig.add_trace(go.Scatter(
                x=out.index, y=out[rsi_col], name="RSI",
                line=dict(color="#9b59b6", width=1.5),
            ), row=r, col=1)
            fig.add_hline(y=70, line_dash="dash", line_color="red",   row=r, col=1)
            fig.add_hline(y=30, line_dash="dash", line_color="green", row=r, col=1)
            r += 1

        # ── MACD ──────────────────────────────────────────────────────────────
        if show_macd and "MACD" in out:
            hist_colors = np.where(out["MACD_Hist"] >= 0, "#26a69a", "#ef5350")
            fig.add_trace(go.Bar(
                x=out.index, y=out["MACD_Hist"], name="MACD Hist",
                marker_color=hist_colors,
            ), row=r, col=1)
            fig.add_trace(go.Scatter(
                x=out.index, y=out["MACD"], name="MACD",
                line=dict(color="#3498db", width=1.2),
            ), row=r, col=1)
            fig.add_trace(go.Scatter(
                x=out.index, y=out["MACD_Signal"], name="Signal",
                line=dict(color="#e74c3c", width=1.2),
            ), row=r, col=1)

        fig.update_layout(
            title=f"{ticker} — Technical Analysis Dashboard",
            template=self.TEMPLATE,
            xaxis_rangeslider_visible=False,
            height=800,
            legend=dict(orientation="h", y=-0.05),
        )
        return fig

    # ── Multi-ticker comparison ───────────────────────────────────────────────

    def multi_ticker(
        self,
        close_matrix: pd.DataFrame,
        normalised: bool = True,
        title: str = "Multi-Ticker Comparison",
    ) -> go.Figure:
        """
        Overlay normalised (or raw) close price series for multiple tickers.
        """
        fig  = go.Figure()
        data = close_matrix.dropna(how="all")
        if normalised:
            data = data / data.iloc[0] * 100

        for col in data.columns:
            fig.add_trace(go.Scatter(x=data.index, y=data[col], name=col, mode="lines"))

        fig.update_layout(
            title=title + (" (Normalised, base=100)" if normalised else ""),
            xaxis_title="Date",
            yaxis_title="Index (base=100)" if normalised else "Price ($)",
            template=self.TEMPLATE,
            height=500,
        )
        return fig

    # ── Monte Carlo fan chart ─────────────────────────────────────────────────

    def monte_carlo(
        self,
        mc_result,                  # MCResult object
        ticker: str = "Portfolio",
        n_sample_paths: int = 100,
    ) -> go.Figure:
        """Visualise Monte Carlo simulation paths with percentile fan."""
        fig  = go.Figure()
        days = list(range(mc_result.horizon_days))
        p    = mc_result.percentiles

        # Sample paths
        idx = np.random.choice(mc_result.n_sims, size=min(n_sample_paths, mc_result.n_sims), replace=False)
        for i in idx:
            fig.add_trace(go.Scatter(
                x=days, y=mc_result.simulations[i],
                mode="lines", line=dict(color="rgba(100,180,255,0.06)"),
                showlegend=False,
            ))

        # Percentile bands
        band_cfg = [
            ("p95", "p5",  "rgba(255,165,0,0.15)", "5th–95th Pctl"),
            ("p75", "p25", "rgba(255,165,0,0.25)", "25th–75th Pctl"),
        ]
        for hi, lo, fill, name in band_cfg:
            fig.add_trace(go.Scatter(
                x=days + days[::-1],
                y=list(p[hi]) + list(p[lo])[::-1],
                fill="toself", fillcolor=fill,
                line=dict(color="rgba(0,0,0,0)"), name=name,
            ))

        # Median
        fig.add_trace(go.Scatter(
            x=days, y=p["p50"], name="Median",
            line=dict(color="orange", width=2),
        ))

        fig.update_layout(
            title=f"Monte Carlo Simulation — {ticker} ({mc_result.n_sims:,} paths)",
            xaxis_title="Trading Days",
            yaxis_title="Portfolio Value ($)",
            template=self.TEMPLATE,
            height=500,
        )
        return fig

    # ── Drawdown underwater chart ─────────────────────────────────────────────

    def drawdown(self, returns: pd.Series, ticker: str = "Portfolio") -> go.Figure:
        """Underwater (drawdown) chart."""
        from ..portfolio.drawdown import DrawdownAnalysis
        dd_data = DrawdownAnalysis(returns).underwater_plot_data()

        fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                            row_heights=[0.6, 0.4], vertical_spacing=0.05)

        fig.add_trace(go.Scatter(
            x=dd_data.index, y=dd_data["Wealth Index"],
            name="Wealth Index", line=dict(color="#26a69a"),
        ), row=1, col=1)

        fig.add_trace(go.Scatter(
            x=dd_data.index, y=dd_data["Drawdown"] * 100,
            name="Drawdown %", fill="tozeroy",
            line=dict(color="#ef5350"), fillcolor="rgba(239,83,80,0.3)",
        ), row=2, col=1)

        fig.update_layout(
            title=f"{ticker} — Drawdown Analysis",
            template=self.TEMPLATE, height=500,
        )
        fig.update_yaxes(title_text="Drawdown (%)", row=2, col=1)
        return fig

    # ── Scoring bar chart ─────────────────────────────────────────────────────

    def score_bars(self, scores_df: pd.DataFrame, title: str = "Composite Scores") -> go.Figure:
        """Horizontal bar chart of composite scores per ticker."""
        df = scores_df.sort_values("Composite Score")
        colors = ["#ef5350" if s < 40 else "#FFD700" if s < 60 else "#26a69a"
                  for s in df["Composite Score"]]

        fig = go.Figure(go.Bar(
            x=df["Composite Score"],
            y=df.index,
            orientation="h",
            marker_color=colors,
            text=df["Signal"],
            textposition="outside",
        ))
        fig.update_layout(
            title=title,
            xaxis=dict(range=[0, 100], title="Composite Score (0–100)"),
            template=self.TEMPLATE,
            height=max(300, 60 * len(df)),
        )
        return fig
