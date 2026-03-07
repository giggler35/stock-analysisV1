"""
ratios.py — Fundamental ratio extraction and trend analysis.

Pulls data from yfinance info + financial statements and computes:
  - Valuation  : P/E, P/B, EV/EBITDA, P/S
  - Profitability: gross/operating/net margins, ROE, ROA, ROIC
  - Debt        : Debt/Equity, Current Ratio, Interest Coverage
  - Growth      : Revenue growth, EPS growth (YoY)
  - Dividend    : Yield, Payout ratio
"""

import numpy as np
import pandas as pd
import yfinance as yf
from typing import Optional


class FundamentalAnalysis:
    """
    Extract and organise fundamental data for a single ticker.

    Usage
    -----
    fa = FundamentalAnalysis("AAPL")
    ratios = fa.ratios()           # dict of current ratios
    trends = fa.eps_trend()        # DataFrame of EPS over time
    """

    def __init__(self, ticker: str):
        self.ticker = ticker.upper()
        self._tkr   = yf.Ticker(self.ticker)
        self._info  = None   # lazy

    # ── Lazy loaders ──────────────────────────────────────────────────────────

    @property
    def info(self) -> dict:
        if self._info is None:
            self._info = self._tkr.info or {}
        return self._info

    def _safe(self, key, default=np.nan):
        v = self.info.get(key, default)
        return default if v is None else v

    # ── Valuation ratios ──────────────────────────────────────────────────────

    def valuation(self) -> dict:
        return {
            "P/E (TTM)":        self._safe("trailingPE"),
            "Forward P/E":      self._safe("forwardPE"),
            "P/B":              self._safe("priceToBook"),
            "P/S (TTM)":        self._safe("priceToSalesTrailing12Months"),
            "EV/EBITDA":        self._safe("enterpriseToEbitda"),
            "EV/Revenue":       self._safe("enterpriseToRevenue"),
            "PEG Ratio":        self._safe("pegRatio"),
            "Market Cap ($B)":  round(self._safe("marketCap", 0) / 1e9, 2),
            "Enterprise Value ($B)": round(self._safe("enterpriseValue", 0) / 1e9, 2),
        }

    # ── Profitability ─────────────────────────────────────────────────────────

    def profitability(self) -> dict:
        return {
            "Gross Margin":      self._safe("grossMargins"),
            "Operating Margin":  self._safe("operatingMargins"),
            "Net Margin":        self._safe("profitMargins"),
            "ROE":               self._safe("returnOnEquity"),
            "ROA":               self._safe("returnOnAssets"),
            "EBITDA ($B)":       round(self._safe("ebitda", 0) / 1e9, 2),
        }

    # ── Debt & liquidity ──────────────────────────────────────────────────────

    def debt_liquidity(self) -> dict:
        return {
            "Debt/Equity":       self._safe("debtToEquity"),
            "Current Ratio":     self._safe("currentRatio"),
            "Quick Ratio":       self._safe("quickRatio"),
            "Total Debt ($B)":   round(self._safe("totalDebt", 0) / 1e9, 2),
            "Cash ($B)":         round(self._safe("totalCash", 0) / 1e9, 2),
            "Free Cash Flow ($B)": round(self._safe("freeCashflow", 0) / 1e9, 2),
        }

    # ── Growth ────────────────────────────────────────────────────────────────

    def growth(self) -> dict:
        return {
            "Revenue Growth (YoY)":  self._safe("revenueGrowth"),
            "Earnings Growth (YoY)": self._safe("earningsGrowth"),
            "EPS (TTM)":             self._safe("trailingEps"),
            "Forward EPS":           self._safe("forwardEps"),
            "Revenue ($B)":          round(self._safe("totalRevenue", 0) / 1e9, 2),
        }

    # ── Dividends ─────────────────────────────────────────────────────────────

    def dividends(self) -> dict:
        return {
            "Dividend Yield":     self._safe("dividendYield"),
            "Dividend Rate":      self._safe("dividendRate"),
            "Payout Ratio":       self._safe("payoutRatio"),
            "5Y Avg Div Yield":   self._safe("fiveYearAvgDividendYield"),
        }

    # ── Aggregated ratios dict ────────────────────────────────────────────────

    def ratios(self) -> dict:
        return {
            **self.valuation(),
            **self.profitability(),
            **self.debt_liquidity(),
            **self.growth(),
            **self.dividends(),
            "Ticker": self.ticker,
            "Sector": self._safe("sector", "—"),
            "Industry": self._safe("industry", "—"),
        }

    # ── Trend DataFrames ──────────────────────────────────────────────────────

    def eps_trend(self) -> pd.DataFrame:
        """Annual EPS from income statement."""
        try:
            stmt = self._tkr.financials
            if stmt is None or stmt.empty:
                return pd.DataFrame()
            net_income  = stmt.loc["Net Income"] if "Net Income" in stmt.index else None
            shares = self._safe("sharesOutstanding", np.nan)
            if net_income is None or np.isnan(shares):
                return pd.DataFrame()
            eps = net_income / shares
            return eps.rename("EPS").to_frame().T
        except Exception:
            return pd.DataFrame()

    def revenue_trend(self) -> pd.DataFrame:
        """Annual revenue from income statement."""
        try:
            stmt = self._tkr.financials
            if stmt is None or stmt.empty:
                return pd.DataFrame()
            rev = stmt.loc["Total Revenue"] if "Total Revenue" in stmt.index else None
            if rev is None:
                return pd.DataFrame()
            return (rev / 1e9).rename("Revenue_B").to_frame().T
        except Exception:
            return pd.DataFrame()

    def margin_trend(self) -> pd.DataFrame:
        """Net margin trend computed from income statement."""
        try:
            stmt = self._tkr.financials
            if stmt is None or stmt.empty:
                return pd.DataFrame()
            ni  = stmt.loc["Net Income"]    if "Net Income"    in stmt.index else None
            rev = stmt.loc["Total Revenue"] if "Total Revenue" in stmt.index else None
            if ni is None or rev is None:
                return pd.DataFrame()
            return (ni / rev).rename("Net Margin").to_frame().T
        except Exception:
            return pd.DataFrame()
