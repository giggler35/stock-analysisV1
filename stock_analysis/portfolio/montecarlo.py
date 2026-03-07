"""
montecarlo.py — Monte Carlo simulation for portfolio projections.

Uses Geometric Brownian Motion (GBM) parameterised from historical returns.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Dict, Optional

from ..config import RISK


@dataclass
class MCResult:
    simulations:    np.ndarray   # shape (n_sims, horizon_days)
    percentiles:    pd.DataFrame  # index = day, columns = [5, 25, 50, 75, 95]
    final_dist:     pd.Series    # distribution of final portfolio values
    initial_value:  float
    horizon_days:   int
    n_sims:         int

    def summary(self, initial_value: Optional[float] = None) -> pd.Series:
        iv    = initial_value or self.initial_value
        final = self.final_dist * (iv / self.initial_value)
        return pd.Series({
            "Initial Value":         f"${iv:,.0f}",
            "Median Final Value":    f"${final.median():,.0f}",
            "5th Pct Final Value":   f"${final.quantile(0.05):,.0f}",
            "95th Pct Final Value":  f"${final.quantile(0.95):,.0f}",
            "Prob. Profit":          f"{(final > iv).mean()*100:.1f}%",
            "Prob. Loss > 20%":      f"{(final < iv*0.8).mean()*100:.1f}%",
            "Simulations":           self.n_sims,
            "Horizon (days)":        self.horizon_days,
        }, name="Monte Carlo Summary")


class MonteCarlo:
    """
    Run Monte Carlo projection for a portfolio of assets.

    Parameters
    ----------
    returns        : Historical daily return series (portfolio-level or single asset)
    initial_value  : Starting portfolio value in dollars (default 100,000)
    n_sims         : Number of simulation paths
    horizon_days   : Number of trading days to project
    """

    def __init__(
        self,
        returns: pd.Series,
        initial_value: float     = 100_000,
        n_sims: int              = RISK["mc_simulations"],
        horizon_days: int        = RISK["mc_horizon_days"],
    ):
        self.returns       = returns.dropna()
        self.initial_value = initial_value
        self.n_sims        = n_sims
        self.horizon_days  = horizon_days

        # Estimate drift and vol from historical data
        self.mu    = float(self.returns.mean())
        self.sigma = float(self.returns.std())

    # ── GBM simulation ────────────────────────────────────────────────────────

    def run(self, seed: int = 42) -> MCResult:
        """
        Simulate portfolio paths using Geometric Brownian Motion.

        Returns MCResult with simulation paths and statistics.
        """
        rng        = np.random.default_rng(seed)
        dt         = 1   # 1 day per step

        # Drift-adjusted daily return (GBM log-normal)
        drift      = self.mu - 0.5 * self.sigma ** 2

        # Random shocks: shape (n_sims, horizon_days)
        shocks     = rng.normal(0, 1, (self.n_sims, self.horizon_days))
        daily_rets = np.exp(drift * dt + self.sigma * np.sqrt(dt) * shocks)

        # Cumulative product from initial value
        paths      = self.initial_value * np.cumprod(daily_rets, axis=1)

        # Percentile paths
        pctiles = pd.DataFrame(
            np.percentile(paths, [5, 25, 50, 75, 95], axis=0).T,
            columns=["p5", "p25", "p50", "p75", "p95"],
        )

        return MCResult(
            simulations   = paths,
            percentiles   = pctiles,
            final_dist    = pd.Series(paths[:, -1]),
            initial_value = self.initial_value,
            horizon_days  = self.horizon_days,
            n_sims        = self.n_sims,
        )

    # ── Stress tests ─────────────────────────────────────────────────────────

    def stress_test(self, shock_pct: float = -0.20) -> pd.Series:
        """
        Apply an instantaneous shock and re-simulate from the shocked level.

        Parameters
        ----------
        shock_pct : Immediate portfolio drawdown (e.g. -0.20 = -20%)
        """
        shocked = self.initial_value * (1 + shock_pct)
        mc_s    = MonteCarlo(
            self.returns,
            initial_value=shocked,
            n_sims=self.n_sims,
            horizon_days=self.horizon_days,
        )
        result = mc_s.run()
        s      = result.summary(initial_value=self.initial_value)
        s.name = f"Stress Test ({shock_pct*100:+.0f}% shock)"
        return s
