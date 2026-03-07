"""
screener.py — Filter stocks by custom technical + fundamental criteria.

Screener criteria are expressed as simple dict rules, e.g.:
    {"RSI_14": ("<", 30), "P/E (TTM)": ("<", 20), "Volume": (">", 1_000_000)}

Operators supported: "<", "<=", ">", ">=", "==", "!="
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any, Optional

from ..technical.indicators  import TechnicalIndicators
from ..fundamental.ratios    import FundamentalAnalysis
from ..config                import SCREENING_DEFAULTS


# Rule type: {metric_name: (operator, threshold)}
RuleDict = Dict[str, Tuple[str, Any]]


def _apply_op(value: float, op: str, threshold: float) -> bool:
    """Evaluate a single rule against a numeric value."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return False
    ops = {"<": value < threshold, "<=": value <= threshold,
           ">": value > threshold, ">=": value >= threshold,
           "==": value == threshold, "!=": value != threshold}
    return ops.get(op, False)


class Screener:
    """
    Screen a universe of stocks against user-defined criteria.

    Parameters
    ----------
    data : {ticker: OHLCV DataFrame}

    Usage
    -----
    rules = {
        "RSI_14":    ("<", 35),
        "P/E (TTM)": ("<", 20),
        "Net Margin":(">", 0.10),
    }
    screener = Screener(data)
    results  = screener.run(rules)
    """

    def __init__(self, data: Dict[str, pd.DataFrame]):
        self.data = {t.upper(): df for t, df in data.items()}

    # ── Build metric snapshot per ticker ──────────────────────────────────────

    def _snapshot(self, ticker: str) -> dict:
        """Return latest technical + fundamental values for a ticker."""
        snapshot = {"Ticker": ticker}

        # Technical indicators (latest row)
        try:
            ti  = TechnicalIndicators(self.data[ticker])
            out = ti.all().iloc[-1]
            snapshot.update(out.to_dict())
        except Exception:
            pass

        # Fundamental ratios
        try:
            snapshot.update(FundamentalAnalysis(ticker).ratios())
        except Exception:
            pass

        return snapshot

    # ── Screening ─────────────────────────────────────────────────────────────

    def run(self, rules: RuleDict, require_all: bool = True) -> pd.DataFrame:
        """
        Apply rules to every ticker and return passing ones.

        Parameters
        ----------
        rules       : dict of {metric: (operator, threshold)}
        require_all : True = AND logic (all rules pass); False = OR logic
        """
        passing = []
        for ticker in self.data:
            snap = self._snapshot(ticker)
            results = []
            for metric, (op, threshold) in rules.items():
                val = snap.get(metric, np.nan)
                try:
                    val = float(val)
                except (TypeError, ValueError):
                    val = np.nan
                results.append(_apply_op(val, op, threshold))

            if (all(results) if require_all else any(results)):
                passing.append(snap)

        if not passing:
            return pd.DataFrame()

        df = pd.DataFrame(passing).set_index("Ticker")
        # Keep only columns requested in rules + common columns
        keep = list(rules.keys()) + ["Close", "Volume", "P/E (TTM)", "Net Margin", "RSI_14"]
        available = [c for c in keep if c in df.columns]
        return df[available].sort_index()

    # ── Preset screens ────────────────────────────────────────────────────────

    def oversold_value(self) -> pd.DataFrame:
        """Classic value + oversold: RSI < 35 AND P/E < 20."""
        return self.run({
            f"RSI_{14}":    ("<", 35),
            "P/E (TTM)":    ("<", 20),
        })

    def growth_momentum(self) -> pd.DataFrame:
        """High-growth + positive momentum: EG > 15% AND ROC > 0."""
        return self.run({
            "Earnings Growth (YoY)": (">", 0.15),
            "ROC_12":                (">", 0),
        })

    def high_quality(self) -> pd.DataFrame:
        """High quality: ROE > 20%, Net Margin > 10%, low debt."""
        return self.run({
            "ROE":           (">", 0.20),
            "Net Margin":    (">", 0.10),
            "Debt/Equity":   ("<", 1.0),
        })

    def custom(self, **kwargs) -> pd.DataFrame:
        """
        Convenient keyword-based screener.

        Example:
            screener.custom(RSI_14=("<", 30), **{"P/E (TTM)": ("<", 15)})
        """
        return self.run(kwargs)

    # ── Watchlist ─────────────────────────────────────────────────────────────

    def snapshot_table(self, cols: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Return a quick-look table of key metrics for all tickers
        (no filtering — good for watchlist review).
        """
        rows = [self._snapshot(t) for t in self.data]
        df   = pd.DataFrame(rows).set_index("Ticker")
        default_cols = [
            "Close", "Volume",
            f"RSI_{14}", "MACD_Hist",
            "P/E (TTM)", "EV/EBITDA", "Net Margin", "ROE",
            "Revenue Growth (YoY)", "Debt/Equity",
        ]
        keep = cols or [c for c in default_cols if c in df.columns]
        return df[keep]
