"""
metrics.py — Portfolio & risk metric calculations.

Metrics
-------
Return       : Total, CAGR, annualised return
Risk         : Volatility, Sharpe, Sortino, Calmar, Beta, Alpha
Correlation  : Full correlation matrix across holdings
Tail risk    : VaR and CVaR (Historical Simulation)
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional

from ..config import RISK


class PortfolioMetrics:
    """
    Compute portfolio-level and per-asset risk metrics.

    Parameters
    ----------
    prices      : DataFrame of adjusted close prices (columns = tickers, index = date)
    weights     : Dict mapping ticker → weight (must sum to 1). Equal-weight if None.
    risk_free   : Annual risk-free rate (default from config)
    trading_days: Trading days per year (default 252)

    Usage
    -----
    pm = PortfolioMetrics(close_matrix, weights={"AAPL": 0.5, "MSFT": 0.5})
    pm.summary()
    """

    def __init__(
        self,
        prices: pd.DataFrame,
        weights: Optional[Dict[str, float]] = None,
        risk_free: float = RISK["risk_free_rate"],
        trading_days: int = RISK["trading_days"],
    ):
        self.prices       = prices.dropna(how="all").ffill().bfill()
        self.tickers      = list(prices.columns)
        self.n            = len(self.tickers)
        self.trading_days = trading_days
        self.risk_free    = risk_free

        # Normalise weights
        if weights is None:
            self.weights = {t: 1 / self.n for t in self.tickers}
        else:
            total = sum(weights.values())
            self.weights = {t: w / total for t, w in weights.items()}

        self._w_arr = np.array([self.weights.get(t, 0) for t in self.tickers])

        # Daily returns
        self.returns   = self.prices.pct_change().dropna()
        self.port_ret  = (self.returns * self._w_arr).sum(axis=1)

    # ── Individual asset metrics ──────────────────────────────────────────────

    def asset_metrics(self) -> pd.DataFrame:
        """Per-asset annualised return, volatility, and Sharpe ratio."""
        ann_ret  = self.returns.mean() * self.trading_days
        ann_vol  = self.returns.std()  * np.sqrt(self.trading_days)
        sharpe   = (ann_ret - self.risk_free) / ann_vol.replace(0, np.nan)
        return pd.DataFrame({
            "Ann. Return":    ann_ret,
            "Ann. Volatility": ann_vol,
            "Sharpe":         sharpe,
        }).round(4)

    # ── Portfolio-level metrics ───────────────────────────────────────────────

    def total_return(self) -> float:
        """Total portfolio return over the full period."""
        return float((1 + self.port_ret).prod() - 1)

    def cagr(self) -> float:
        """Compound Annual Growth Rate."""
        years = len(self.port_ret) / self.trading_days
        return float((1 + self.total_return()) ** (1 / max(years, 1e-6)) - 1)

    def annualised_vol(self) -> float:
        return float(self.port_ret.std() * np.sqrt(self.trading_days))

    def sharpe_ratio(self) -> float:
        daily_rf = (1 + self.risk_free) ** (1 / self.trading_days) - 1
        excess   = self.port_ret - daily_rf
        return float(excess.mean() / excess.std() * np.sqrt(self.trading_days))

    def sortino_ratio(self) -> float:
        """Sortino ratio uses downside deviation instead of total volatility."""
        daily_rf   = (1 + self.risk_free) ** (1 / self.trading_days) - 1
        excess     = self.port_ret - daily_rf
        downside   = excess[excess < 0].std() * np.sqrt(self.trading_days)
        ann_excess = excess.mean() * self.trading_days
        return float(ann_excess / downside) if downside != 0 else np.nan

    def calmar_ratio(self) -> float:
        """Calmar ratio = CAGR / Max Drawdown."""
        from .drawdown import DrawdownAnalysis
        dd   = DrawdownAnalysis(self.port_ret)
        mdd  = abs(dd.max_drawdown())
        return float(self.cagr() / mdd) if mdd != 0 else np.nan

    # ── Market-relative metrics (requires benchmark) ──────────────────────────

    def beta_alpha(self, benchmark_returns: pd.Series) -> Dict[str, float]:
        """
        Compute Beta and Jensen's Alpha relative to a benchmark.

        Parameters
        ----------
        benchmark_returns : Daily return series of the benchmark (e.g. SPY).
        """
        aligned   = pd.concat([self.port_ret, benchmark_returns], axis=1).dropna()
        port, mkt = aligned.iloc[:, 0], aligned.iloc[:, 1]

        cov_mat = np.cov(port, mkt)
        beta    = cov_mat[0, 1] / cov_mat[1, 1]

        daily_rf = (1 + self.risk_free) ** (1 / self.trading_days) - 1
        alpha    = (port.mean() - daily_rf) - beta * (mkt.mean() - daily_rf)
        alpha   *= self.trading_days   # annualise

        return {"Beta": round(beta, 4), "Alpha": round(alpha, 4)}

    # ── Correlation matrix ────────────────────────────────────────────────────

    def correlation_matrix(self) -> pd.DataFrame:
        """Pairwise return correlation matrix across all holdings."""
        return self.returns.corr().round(4)

    # ── Tail risk ─────────────────────────────────────────────────────────────

    def var(
        self,
        confidence: float = RISK["var_confidence"],
        portfolio_value: float = 1.0,
    ) -> float:
        """
        Historical-simulation Value at Risk (daily, in $ or as fraction of value).

        A positive number represents the potential loss.
        """
        quantile = 1 - confidence
        var_pct  = float(self.port_ret.quantile(quantile))
        return abs(var_pct * portfolio_value)

    def cvar(
        self,
        confidence: float = RISK["var_confidence"],
        portfolio_value: float = 1.0,
    ) -> float:
        """
        Conditional VaR (Expected Shortfall) — mean of losses beyond VaR.
        """
        quantile  = 1 - confidence
        threshold = float(self.port_ret.quantile(quantile))
        tail      = self.port_ret[self.port_ret <= threshold]
        cvar_pct  = float(tail.mean()) if not tail.empty else 0.0
        return abs(cvar_pct * portfolio_value)

    # ── Summary ───────────────────────────────────────────────────────────────

    def summary(self) -> pd.Series:
        """Return a Series of all key portfolio metrics."""
        from .drawdown import DrawdownAnalysis
        dd = DrawdownAnalysis(self.port_ret)
        return pd.Series({
            "Total Return":       f"{self.total_return()*100:.2f}%",
            "CAGR":               f"{self.cagr()*100:.2f}%",
            "Ann. Volatility":    f"{self.annualised_vol()*100:.2f}%",
            "Sharpe Ratio":       round(self.sharpe_ratio(), 3),
            "Sortino Ratio":      round(self.sortino_ratio(), 3),
            "Calmar Ratio":       round(self.calmar_ratio(), 3),
            "Max Drawdown":       f"{dd.max_drawdown()*100:.2f}%",
            "VaR (95%, 1-day)":   f"{self.var()*100:.2f}%",
            "CVaR (95%, 1-day)":  f"{self.cvar()*100:.2f}%",
        }, name="Portfolio Metrics")
