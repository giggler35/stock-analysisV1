"""
engine.py — Composite scoring & ranking engine.

Combines:
  • Technical signals    (40 % default weight)
  • Fundamental quality  (35 % default weight)
  • Risk/momentum        (25 % default weight)

Produces a 0–100 composite score per ticker and Buy / Hold / Sell signal.
All weights are user-configurable.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional

from ..config import SCORING_WEIGHTS
from ..technical.indicators import TechnicalIndicators
from ..fundamental.ratios   import FundamentalAnalysis


class ScoringEngine:
    """
    Composite buy/hold/sell scoring across multiple tickers.

    Parameters
    ----------
    data    : dict  {ticker: OHLCV DataFrame}
    weights : dict  with keys 'technical', 'fundamental', 'risk'
               (values must sum to 1.0; defaults from config)

    Usage
    -----
    engine = ScoringEngine(data)
    scores = engine.score_all()    # DataFrame sorted by score desc
    """

    BUY_THRESHOLD  = 60
    SELL_THRESHOLD = 40

    def __init__(
        self,
        data: Dict[str, pd.DataFrame],
        weights: Optional[Dict[str, float]] = None,
    ):
        self.data    = {t.upper(): df for t, df in data.items()}
        self.weights = weights or SCORING_WEIGHTS
        # Normalise weights
        total = sum(self.weights.values())
        self.weights = {k: v / total for k, v in self.weights.items()}

    # ── Technical sub-score (0–100) ───────────────────────────────────────────

    def _technical_score(self, ticker: str) -> float:
        try:
            sigs  = TechnicalIndicators(self.data[ticker]).signal_summary()
            vals  = list(sigs.values())
            if not vals:
                return 50.0
            # Map -1/0/+1 → 0/50/100 and average
            mapped = [(v + 1) * 50 for v in vals]
            return float(np.mean(mapped))
        except Exception:
            return 50.0

    # ── Fundamental sub-score (0–100) ────────────────────────────────────────

    def _fundamental_score(self, ticker: str) -> float:
        """
        Score based on valuation, profitability, and growth.
        Each criterion contributes partial points.
        """
        try:
            fa    = FundamentalAnalysis(ticker)
            info  = fa.ratios()
            score = 0.0
            max_s = 0.0

            def _add(key, good_if, threshold, pts):
                nonlocal score, max_s
                max_s += pts
                v = info.get(key)
                if v is None or (isinstance(v, float) and np.isnan(v)):
                    score += pts * 0.5   # neutral if missing
                    return
                try:
                    v = float(v)
                    if good_if == "<" and v < threshold:
                        score += pts
                    elif good_if == ">" and v > threshold:
                        score += pts
                    else:
                        # Partial credit: closer to threshold = higher score
                        ratio = v / threshold if threshold != 0 else 1
                        credit = pts * max(0, 1 - abs(ratio - 1))
                        score += credit
                except Exception:
                    score += pts * 0.5

            # Valuation
            _add("P/E (TTM)",          "<", 25,   15)
            _add("EV/EBITDA",          "<", 15,   10)
            _add("P/B",                "<", 5,    10)
            # Profitability
            _add("Net Margin",         ">", 0.10, 15)
            _add("ROE",                ">", 0.15, 15)
            # Growth
            _add("Revenue Growth (YoY)", ">", 0.05, 15)
            _add("Earnings Growth (YoY)", ">", 0.05, 10)
            # Debt
            _add("Debt/Equity",        "<", 1.0,  10)

            return (score / max_s) * 100 if max_s > 0 else 50.0
        except Exception:
            return 50.0

    # ── Risk sub-score (0–100) ────────────────────────────────────────────────

    def _risk_score(self, ticker: str) -> float:
        """
        Risk-adjusted momentum score using rolling Sharpe and volatility.
        Lower volatility + positive momentum → higher score.
        """
        try:
            df  = self.data[ticker]["Close"].pct_change().dropna()
            if len(df) < 20:
                return 50.0

            # Rolling 63-day Sharpe (≈ 3 months)
            win      = min(63, len(df))
            roll_mu  = df.rolling(win).mean().iloc[-1]
            roll_sig = df.rolling(win).std().iloc[-1]
            sharpe   = (roll_mu * 252) / (roll_sig * np.sqrt(252)) if roll_sig > 0 else 0

            # Recent momentum (21-day return)
            mom = float(df.tail(21).add(1).prod() - 1) if len(df) >= 21 else 0

            # Normalise sharpe to 0–100 (clip at ±3)
            sharpe_norm = (min(max(sharpe, -3), 3) + 3) / 6 * 100

            # Normalise momentum (-20% to +20%) to 0–100
            mom_norm = (min(max(mom, -0.2), 0.2) + 0.2) / 0.4 * 100

            return float(0.6 * sharpe_norm + 0.4 * mom_norm)
        except Exception:
            return 50.0

    # ── Composite score ───────────────────────────────────────────────────────

    def score(self, ticker: str) -> Dict[str, float]:
        """Return sub-scores and composite score for a single ticker."""
        t_score = self._technical_score(ticker)
        f_score = self._fundamental_score(ticker)
        r_score = self._risk_score(ticker)

        composite = (
            t_score * self.weights.get("technical",   0.40) +
            f_score * self.weights.get("fundamental", 0.35) +
            r_score * self.weights.get("risk",        0.25)
        )

        if composite >= self.BUY_THRESHOLD:
            signal = "BUY"
        elif composite <= self.SELL_THRESHOLD:
            signal = "SELL"
        else:
            signal = "HOLD"

        return {
            "Technical Score":    round(t_score, 1),
            "Fundamental Score":  round(f_score, 1),
            "Risk Score":         round(r_score, 1),
            "Composite Score":    round(composite, 1),
            "Signal":             signal,
        }

    def score_all(self) -> pd.DataFrame:
        """Score all tickers and return ranked DataFrame."""
        rows = []
        for ticker in self.data:
            row = {"Ticker": ticker}
            row.update(self.score(ticker))
            rows.append(row)
        df = pd.DataFrame(rows).set_index("Ticker")
        return df.sort_values("Composite Score", ascending=False)

    # ── Sector ranking ────────────────────────────────────────────────────────

    def sector_ranking(self) -> pd.DataFrame:
        """
        Score all tickers and aggregate to sector-level average scores.
        Requires fundamental data to include a Sector field.
        """
        all_scores = self.score_all().reset_index()

        sector_map = {}
        for ticker in self.data:
            try:
                sector_map[ticker] = FundamentalAnalysis(ticker).info.get("sector", "Unknown")
            except Exception:
                sector_map[ticker] = "Unknown"

        all_scores["Sector"] = all_scores["Ticker"].map(sector_map)
        return (
            all_scores
            .groupby("Sector")["Composite Score"]
            .mean()
            .round(1)
            .sort_values(ascending=False)
            .rename("Avg Composite Score")
            .to_frame()
        )

    # ── Custom weighted score ─────────────────────────────────────────────────

    def custom_weights(
        self,
        technical: float = 0.40,
        fundamental: float = 0.35,
        risk: float = 0.25,
    ) -> pd.DataFrame:
        """Re-run scoring with custom user-defined weights."""
        original = self.weights.copy()
        total    = technical + fundamental + risk
        self.weights = {
            "technical":   technical / total,
            "fundamental": fundamental / total,
            "risk":        risk / total,
        }
        result       = self.score_all()
        self.weights = original
        return result
