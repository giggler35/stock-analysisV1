"""
heatmaps.py — Correlation and signal heatmaps using Seaborn / Matplotlib.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")            # non-interactive backend; call plt.show() in notebooks
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Optional, Union


class HeatmapBuilder:
    """
    Build heatmap figures for correlation matrices and signal grids.

    Usage
    -----
    hb = HeatmapBuilder()
    fig = hb.correlation(corr_matrix)
    fig.savefig("corr.png")
    """

    FIGSIZE_DEFAULT = (10, 8)

    # ── Correlation heatmap ───────────────────────────────────────────────────

    def correlation(
        self,
        corr_matrix: pd.DataFrame,
        title: str = "Return Correlation Matrix",
        figsize: tuple = FIGSIZE_DEFAULT,
        cmap: str = "RdYlGn",
    ) -> plt.Figure:
        """
        Annotated correlation heatmap.

        Parameters
        ----------
        corr_matrix : square DataFrame of pairwise correlations
        """
        fig, ax = plt.subplots(figsize=figsize)
        mask    = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)   # upper triangle
        sns.heatmap(
            corr_matrix,
            mask=mask,
            annot=True,
            fmt=".2f",
            cmap=cmap,
            vmin=-1, vmax=1,
            linewidths=0.5,
            ax=ax,
            square=True,
            cbar_kws={"shrink": 0.8},
        )
        ax.set_title(title, fontsize=14, pad=12)
        plt.tight_layout()
        return fig

    # ── Technical signal heatmap ──────────────────────────────────────────────

    def signal_heatmap(
        self,
        signal_matrix: pd.DataFrame,
        title: str = "Technical Signal Matrix",
        figsize: Optional[tuple] = None,
    ) -> plt.Figure:
        """
        Heatmap of signal values (−1 / 0 / +1) across tickers and indicators.

        Rows = indicators, columns = tickers.
        """
        # Ensure numeric
        mat = signal_matrix.apply(pd.to_numeric, errors="coerce").fillna(0)
        if figsize is None:
            figsize = (max(6, mat.shape[1] * 1.5), max(4, mat.shape[0] * 0.6))

        fig, ax = plt.subplots(figsize=figsize)
        cmap    = sns.diverging_palette(10, 130, as_cmap=True)   # red→green
        sns.heatmap(
            mat,
            annot=True,
            fmt=".0f",
            cmap=cmap,
            vmin=-1, vmax=1,
            linewidths=0.5,
            ax=ax,
            cbar_kws={"label": "Signal  (-1=Sell  0=Neutral  +1=Buy)"},
        )
        ax.set_title(title, fontsize=13, pad=12)
        ax.set_xlabel("Ticker", fontsize=11)
        ax.set_ylabel("Indicator", fontsize=11)
        plt.tight_layout()
        return fig

    # ── Scoring heatmap ───────────────────────────────────────────────────────

    def score_heatmap(
        self,
        scores_df: pd.DataFrame,
        cols: Optional[list] = None,
        title: str = "Composite Score Breakdown",
        figsize: Optional[tuple] = None,
    ) -> plt.Figure:
        """
        Heatmap of sub-scores and composite score per ticker.
        """
        score_cols = cols or ["Technical Score", "Fundamental Score", "Risk Score", "Composite Score"]
        mat = scores_df[[c for c in score_cols if c in scores_df.columns]].apply(pd.to_numeric, errors="coerce")

        if figsize is None:
            figsize = (max(6, mat.shape[1] * 2), max(4, mat.shape[0] * 0.6))

        fig, ax = plt.subplots(figsize=figsize)
        cmap    = sns.color_palette("RdYlGn", as_cmap=True)
        sns.heatmap(
            mat,
            annot=True,
            fmt=".1f",
            cmap=cmap,
            vmin=0, vmax=100,
            linewidths=0.5,
            ax=ax,
        )
        ax.set_title(title, fontsize=13, pad=12)
        plt.tight_layout()
        return fig

    # ── Returns heatmap (monthly) ─────────────────────────────────────────────

    def monthly_returns(
        self,
        returns: pd.Series,
        title: str = "Monthly Returns (%)",
        figsize: tuple = (12, 6),
    ) -> plt.Figure:
        """
        Calendar heatmap of monthly returns (rows = year, cols = month).
        """
        df       = returns.copy()
        df.index = pd.to_datetime(df.index)
        monthly  = df.resample("ME").apply(lambda x: (1 + x).prod() - 1) * 100

        table = monthly.groupby([monthly.index.year, monthly.index.month]).first().unstack()
        table.columns = ["Jan","Feb","Mar","Apr","May","Jun",
                          "Jul","Aug","Sep","Oct","Nov","Dec"]

        fig, ax = plt.subplots(figsize=figsize)
        cmap    = sns.diverging_palette(10, 130, as_cmap=True)
        sns.heatmap(
            table,
            annot=True,
            fmt=".1f",
            cmap=cmap,
            center=0,
            linewidths=0.5,
            ax=ax,
        )
        ax.set_title(title, fontsize=13, pad=12)
        ax.set_xlabel("")
        ax.set_ylabel("Year")
        plt.tight_layout()
        return fig

    # ── Save helper ───────────────────────────────────────────────────────────

    @staticmethod
    def save(fig: plt.Figure, path: Union[str, Path], dpi: int = 150):
        """Save a Matplotlib figure to disk."""
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        print(f"[HeatmapBuilder] Saved → {path}")
