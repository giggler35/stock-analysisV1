"""
drawdown.py — Drawdown analysis and duration statistics.
"""

import numpy as np
import pandas as pd
from typing import Tuple


class DrawdownAnalysis:
    """
    Analyse drawdowns for a return series.

    Parameters
    ----------
    returns : Daily (or periodic) return series.
    """

    def __init__(self, returns: pd.Series):
        self.returns  = returns.dropna()
        self._wealth  = (1 + self.returns).cumprod()
        self._peak    = self._wealth.cummax()
        self._dd_ser  = (self._wealth / self._peak) - 1   # drawdown series (≤ 0)

    # ── Basic metrics ─────────────────────────────────────────────────────────

    def max_drawdown(self) -> float:
        """Maximum drawdown (negative value, e.g. -0.35 = -35%)."""
        return float(self._dd_ser.min())

    def drawdown_series(self) -> pd.Series:
        """Full time-series of drawdown levels."""
        return self._dd_ser

    def underwater_plot_data(self) -> pd.DataFrame:
        """Convenience: returns DataFrame with wealth index and drawdown."""
        return pd.DataFrame({
            "Wealth Index": self._wealth,
            "Peak":         self._peak,
            "Drawdown":     self._dd_ser,
        })

    # ── Drawdown periods ──────────────────────────────────────────────────────

    def drawdown_periods(self, top_n: int = 5) -> pd.DataFrame:
        """
        Identify discrete drawdown periods (start, trough, recovery dates, depth).

        Returns the top N drawdowns by depth.
        """
        dd      = self._dd_ser
        in_dd   = False
        periods = []
        start   = None
        trough  = None
        depth   = 0.0

        for date, val in dd.items():
            if val < 0 and not in_dd:
                in_dd  = True
                start  = date
                trough = date
                depth  = val
            elif val < depth and in_dd:
                trough = date
                depth  = val
            elif val == 0 and in_dd:
                periods.append({
                    "Start":       start,
                    "Trough":      trough,
                    "Recovery":    date,
                    "Depth":       round(depth * 100, 2),
                    "Duration (d)": (date - start).days,
                    "Recovery (d)": (date - trough).days,
                })
                in_dd = False
                depth = 0.0

        # If still in drawdown at end
        if in_dd:
            periods.append({
                "Start":       start,
                "Trough":      trough,
                "Recovery":    None,
                "Depth":       round(depth * 100, 2),
                "Duration (d)": (dd.index[-1] - start).days,
                "Recovery (d)": None,
            })

        df = pd.DataFrame(periods)
        if df.empty:
            return df
        return df.nsmallest(top_n, "Depth").reset_index(drop=True)

    # ── Duration stats ────────────────────────────────────────────────────────

    def duration_stats(self) -> dict:
        """Average and maximum drawdown duration statistics."""
        periods = self.drawdown_periods(top_n=100)
        if periods.empty:
            return {}
        durations = periods["Duration (d)"].dropna()
        return {
            "Avg Drawdown Duration (days)": round(durations.mean(), 1),
            "Max Drawdown Duration (days)": int(durations.max()),
            "Number of Drawdown Periods":   len(periods),
        }

    # ── Summary ───────────────────────────────────────────────────────────────

    def summary(self) -> dict:
        dur = self.duration_stats()
        return {
            "Max Drawdown":  f"{self.max_drawdown()*100:.2f}%",
            **dur,
        }
