"""
matrix.py — Side-by-side technical signal comparison across multiple tickers.
"""

import pandas as pd
from typing import Dict, List
from .indicators import TechnicalIndicators


class TechnicalMatrix:
    """
    Build a multi-ticker technical-analysis signal matrix.

    Usage
    -----
    tm  = TechnicalMatrix({"AAPL": df_aapl, "MSFT": df_msft})
    mat = tm.signal_matrix()   # DataFrame: rows = signals, cols = tickers
    """

    SIGNAL_LABELS = {1: "BUY ↑", 0: "NEUTRAL →", -1: "SELL ↓"}

    def __init__(self, data: Dict[str, pd.DataFrame]):
        self.data = data

    # ── Internal ──────────────────────────────────────────────────────────────

    def _signals_for(self, ticker: str) -> dict:
        try:
            return TechnicalIndicators(self.data[ticker]).signal_summary()
        except Exception as e:
            print(f"[TechnicalMatrix] Error processing {ticker}: {e}")
            return {}

    # ── Public API ────────────────────────────────────────────────────────────

    def signal_matrix(self, labels: bool = False) -> pd.DataFrame:
        """
        Return DataFrame with signal values (-1 / 0 / 1) or text labels.

        Parameters
        ----------
        labels : If True, replace numeric values with BUY / NEUTRAL / SELL text.
        """
        records = {}
        for ticker in self.data:
            records[ticker] = self._signals_for(ticker)

        df = pd.DataFrame(records).fillna(0).astype(int)

        if labels:
            return df.applymap(lambda v: self.SIGNAL_LABELS.get(v, "—"))
        return df

    def composite_score(self) -> pd.Series:
        """
        Average signal score per ticker  (range: −1 … +1).
        Higher = more bullish technical picture.
        """
        mat = self.signal_matrix()
        return mat.mean().sort_values(ascending=False).rename("Technical Score")

    def latest_values(self) -> pd.DataFrame:
        """
        Return a DataFrame of the latest indicator values for each ticker.
        Useful for side-by-side price / indicator comparison.
        """
        rows = {}
        for ticker, df in self.data.items():
            try:
                computed = TechnicalIndicators(df).all()
                rows[ticker] = computed.iloc[-1].to_dict()
            except Exception as e:
                print(f"[TechnicalMatrix] latest_values error for {ticker}: {e}")
        return pd.DataFrame(rows).T

    def summary(self) -> pd.DataFrame:
        """
        Human-readable summary table: composite score + BUY count + SELL count.
        """
        mat   = self.signal_matrix()
        score = self.composite_score()
        buy   = (mat == 1).sum().rename("BUY signals")
        sell  = (mat == -1).sum().rename("SELL signals")
        neut  = (mat == 0).sum().rename("NEUTRAL signals")
        out   = pd.concat([score, buy, sell, neut], axis=1)
        out.index.name = "Ticker"
        return out.sort_values("Technical Score", ascending=False)
