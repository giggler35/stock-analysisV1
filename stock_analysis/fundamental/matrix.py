"""
matrix.py — Multi-ticker fundamental comparison matrix.
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Optional

from .ratios import FundamentalAnalysis
from .dcf    import DCFModel


class FundamentalMatrix:
    """
    Build a peer-comparison fundamental matrix across multiple tickers.

    Usage
    -----
    fm   = FundamentalMatrix(["AAPL", "MSFT", "GOOGL"])
    df   = fm.comparison()          # Full ratio table
    dcf  = fm.dcf_comparison()      # Side-by-side DCF valuations
    rank = fm.rank()                # Ranked by composite fundamental score
    """

    VALUATION_COLS = ["P/E (TTM)", "Forward P/E", "P/B", "EV/EBITDA", "PEG Ratio"]
    PROFIT_COLS    = ["Gross Margin", "Operating Margin", "Net Margin", "ROE", "ROA"]
    DEBT_COLS      = ["Debt/Equity", "Current Ratio", "Free Cash Flow ($B)"]
    GROWTH_COLS    = ["Revenue Growth (YoY)", "Earnings Growth (YoY)"]

    def __init__(self, tickers: List[str]):
        self.tickers = [t.upper() for t in tickers]

    # ── Internal ──────────────────────────────────────────────────────────────

    def _fetch_all(self) -> Dict[str, dict]:
        records = {}
        for t in self.tickers:
            try:
                records[t] = FundamentalAnalysis(t).ratios()
            except Exception as e:
                print(f"[FundamentalMatrix] Error for {t}: {e}")
        return records

    # ── Public API ────────────────────────────────────────────────────────────

    def comparison(self, cols: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Full side-by-side ratio comparison.
        Pass *cols* to restrict to specific metrics.
        """
        records = self._fetch_all()
        df = pd.DataFrame(records).T
        df.index.name = "Ticker"
        if cols:
            df = df[[c for c in cols if c in df.columns]]
        return df

    def valuation_matrix(self) -> pd.DataFrame:
        return self.comparison(self.VALUATION_COLS)

    def profitability_matrix(self) -> pd.DataFrame:
        return self.comparison(self.PROFIT_COLS)

    def growth_matrix(self) -> pd.DataFrame:
        return self.comparison(self.GROWTH_COLS)

    def dcf_comparison(
        self,
        discount_rate: float = 0.10,
        margin_of_safety: float = 0.20,
    ) -> pd.DataFrame:
        """
        Run DCF on each ticker and return a side-by-side comparison table.
        Tickers for which DCF cannot be computed are silently skipped.
        """
        rows = []
        for t in self.tickers:
            try:
                res = DCFModel(
                    t,
                    discount_rate=discount_rate,
                    margin_of_safety=margin_of_safety,
                ).run()
                rows.append({
                    "Ticker":           t,
                    "Current Price":    round(res.current_price, 2),
                    "Intrinsic Value":  round(res.intrinsic_value, 2),
                    "Fair Value (MoS)": round(res.fair_value, 2),
                    "Upside %":         round(res.upside_pct, 1),
                    "Verdict":          res.verdict,
                    "FCF Base ($B)":    round(res.fcf_base / 1e9, 2),
                    "Growth Rate":      round(res.growth_rate * 100, 1),
                })
            except Exception as e:
                print(f"[FundamentalMatrix] DCF skipped for {t}: {e}")

        df = pd.DataFrame(rows).set_index("Ticker") if rows else pd.DataFrame()
        return df.sort_values("Upside %", ascending=False) if not df.empty else df

    def sector_breakdown(self) -> pd.DataFrame:
        """Return a table showing sector / industry for each ticker."""
        records = self._fetch_all()
        return pd.DataFrame([
            {"Ticker": t, "Sector": v.get("Sector", "—"), "Industry": v.get("Industry", "—")}
            for t, v in records.items()
        ]).set_index("Ticker")

    def rank(self) -> pd.DataFrame:
        """
        Rank tickers by a composite fundamental score (higher = better).

        Scoring
        -------
        • Low valuation  → P/E ↓, EV/EBITDA ↓
        • High quality   → Net Margin ↑, ROE ↑
        • High growth    → Revenue Growth ↑, Earnings Growth ↑
        • Low debt       → Debt/Equity ↓
        """
        df = self.comparison().apply(pd.to_numeric, errors="coerce")

        score = pd.Series(0.0, index=df.index)

        def _rank(col, ascending=True):
            """Return percentile rank (0–1). NaN → 0.5."""
            s = df.get(col, pd.Series(dtype=float))
            ranked = s.rank(pct=True, ascending=ascending, na_option="keep")
            return ranked.fillna(0.5)

        # Lower valuation is better
        score += _rank("P/E (TTM)",     ascending=True)  * 0.15
        score += _rank("EV/EBITDA",     ascending=True)  * 0.10
        score += _rank("P/B",           ascending=True)  * 0.05

        # Higher profitability is better
        score += _rank("Net Margin",    ascending=False) * 0.20
        score += _rank("ROE",           ascending=False) * 0.15

        # Higher growth is better
        score += _rank("Revenue Growth (YoY)",  ascending=False) * 0.15
        score += _rank("Earnings Growth (YoY)", ascending=False) * 0.10

        # Lower debt is better
        score += _rank("Debt/Equity",   ascending=True)  * 0.10

        df["Fundamental Score"] = (score * 100).round(1)
        return df[["Fundamental Score"] + [c for c in df.columns if c != "Fundamental Score"]]\
               .sort_values("Fundamental Score", ascending=False)
