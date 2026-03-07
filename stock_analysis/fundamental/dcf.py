"""
dcf.py — Discounted Cash Flow (DCF) valuation model.

Method
------
1. Use trailing Free Cash Flow (FCF) as the base.
2. Project FCF forward using expected growth rate (defaults to analyst
   earnings-growth estimate, falls back to a conservative 8 %).
3. Apply a declining growth taper so growth slows toward the terminal rate.
4. Discount all projected FCFs at the weighted average cost of capital (WACC)
   proxy (configurable discount rate).
5. Compute terminal value via the Gordon Growth Model.
6. Sum PV of FCFs + PV of terminal value → Enterprise Value.
7. Subtract net debt → Equity Value → divide by shares → intrinsic value/share.
8. Apply margin-of-safety discount.
"""

import numpy as np
import yfinance as yf
from dataclasses import dataclass, field
from typing import List, Optional

from ..config import DCF as DCF_CFG


@dataclass
class DCFResult:
    ticker:             str
    intrinsic_value:    float          # Per share, before margin of safety
    fair_value:         float          # Per share, after margin of safety
    current_price:      float
    upside_pct:         float          # (fair_value / current_price - 1) × 100
    fcf_base:           float          # Trailing FCF ($)
    growth_rate:        float          # Applied first-year FCF growth rate
    discount_rate:      float
    terminal_growth:    float
    margin_of_safety:   float
    projected_fcfs:     List[float]    # List of projected annual FCFs
    pv_fcfs:            List[float]    # Present value of each projected FCF
    pv_terminal:        float
    equity_value:       float
    shares:             float
    verdict:            str = field(init=False)

    def __post_init__(self):
        if self.upside_pct >= 20:
            self.verdict = "UNDERVALUED"
        elif self.upside_pct <= -20:
            self.verdict = "OVERVALUED"
        else:
            self.verdict = "FAIRLY VALUED"

    def __str__(self):
        lines = [
            f"{'─'*50}",
            f"  DCF Valuation — {self.ticker}",
            f"{'─'*50}",
            f"  Base FCF           : ${self.fcf_base/1e9:.2f}B",
            f"  Growth rate        : {self.growth_rate*100:.1f}%",
            f"  Discount rate      : {self.discount_rate*100:.1f}%",
            f"  Terminal growth    : {self.terminal_growth*100:.1f}%",
            f"  Intrinsic value    : ${self.intrinsic_value:.2f}",
            f"  Margin of safety   : {self.margin_of_safety*100:.0f}%",
            f"  Fair value         : ${self.fair_value:.2f}",
            f"  Current price      : ${self.current_price:.2f}",
            f"  Upside / (Downside): {self.upside_pct:+.1f}%",
            f"  Verdict            : {self.verdict}",
            f"{'─'*50}",
        ]
        return "\n".join(lines)


class DCFModel:
    """
    Single-ticker DCF valuation.

    Usage
    -----
    model  = DCFModel("AAPL")
    result = model.run()
    print(result)
    """

    def __init__(
        self,
        ticker: str,
        projection_years: int   = DCF_CFG["projection_years"],
        terminal_growth:  float = DCF_CFG["terminal_growth"],
        discount_rate:    float = DCF_CFG["discount_rate"],
        margin_of_safety: float = DCF_CFG["margin_of_safety"],
        growth_override:  Optional[float] = None,
    ):
        self.ticker           = ticker.upper()
        self.projection_years = projection_years
        self.terminal_growth  = terminal_growth
        self.discount_rate    = discount_rate
        self.margin_of_safety = margin_of_safety
        self.growth_override  = growth_override
        self._tkr             = yf.Ticker(self.ticker)

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _info_val(self, key, default=np.nan):
        v = self._tkr.info.get(key)
        return default if v is None else v

    def _estimate_growth(self) -> float:
        """Use analyst 5-year EPS growth; fall back to 8 %."""
        g = self._info_val("earningsGrowth", None)
        if g and 0 < g < 1.5:
            return float(g)
        return 0.08

    def _taper_growth(self, year: int, initial: float) -> float:
        """
        Linearly taper growth from *initial* down to *terminal_growth*
        over the projection period.
        """
        slope = (self.terminal_growth - initial) / max(self.projection_years - 1, 1)
        return initial + slope * (year - 1)

    # ── Main method ───────────────────────────────────────────────────────────

    def run(self) -> DCFResult:
        info   = self._tkr.info
        price  = self._info_val("currentPrice") or self._info_val("regularMarketPrice", np.nan)
        fcf    = self._info_val("freeCashflow", np.nan)
        shares = self._info_val("sharesOutstanding", np.nan)

        if np.isnan(fcf) or fcf <= 0:
            raise ValueError(
                f"[DCF] Free Cash Flow is not available or non-positive for '{self.ticker}'. "
                "Cannot perform DCF valuation."
            )
        if np.isnan(shares) or shares <= 0:
            raise ValueError(f"[DCF] Shares outstanding not available for '{self.ticker}'.")

        growth = self.growth_override if self.growth_override is not None else self._estimate_growth()

        # Net debt = Total Debt - Cash
        total_debt = self._info_val("totalDebt", 0) or 0
        cash       = self._info_val("totalCash", 0) or 0
        net_debt   = total_debt - cash

        # Project FCFs
        projected_fcfs = []
        pv_fcfs        = []
        cf = fcf
        for yr in range(1, self.projection_years + 1):
            g     = self._taper_growth(yr, growth)
            cf    = cf * (1 + g)
            pv    = cf / (1 + self.discount_rate) ** yr
            projected_fcfs.append(cf)
            pv_fcfs.append(pv)

        # Terminal value (Gordon Growth at end of projection)
        terminal_fcf = projected_fcfs[-1] * (1 + self.terminal_growth)
        terminal_val = terminal_fcf / (self.discount_rate - self.terminal_growth)
        pv_terminal  = terminal_val / (1 + self.discount_rate) ** self.projection_years

        # Equity value
        equity_value     = sum(pv_fcfs) + pv_terminal - net_debt
        intrinsic_value  = equity_value / shares
        fair_value       = intrinsic_value * (1 - self.margin_of_safety)
        upside           = (fair_value / price - 1) * 100 if price and not np.isnan(price) else np.nan

        return DCFResult(
            ticker=self.ticker,
            intrinsic_value=intrinsic_value,
            fair_value=fair_value,
            current_price=price,
            upside_pct=upside,
            fcf_base=fcf,
            growth_rate=growth,
            discount_rate=self.discount_rate,
            terminal_growth=self.terminal_growth,
            margin_of_safety=self.margin_of_safety,
            projected_fcfs=projected_fcfs,
            pv_fcfs=pv_fcfs,
            pv_terminal=pv_terminal,
            equity_value=equity_value,
            shares=shares,
        )
