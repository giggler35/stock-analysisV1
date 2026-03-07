"""
engine.py — Pure-Python signal-based backtesting engine.

Design
------
• A Strategy is a callable that receives an OHLCV+indicator DataFrame
  (up to bar i) and returns a signal: +1 (long), 0 (flat), -1 (short).
• The engine iterates bar-by-bar, executing trades with configurable
  commission and slippage.
• BacktestResult contains full trade log + performance metrics.

Built-in strategies (use as baselines or examples):
  - SMACrossStrategy    : Buy when fast SMA > slow SMA
  - RSIMeanRevertStrategy: Buy RSI < oversold, sell RSI > overbought
  - MACDStrategy        : Trade MACD histogram crossovers

Usage
-----
bt  = Backtest(df, SMACrossStrategy(20, 50))
res = bt.run()
print(res.summary())
res.trade_log
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Callable, List, Optional

from ..technical.indicators import TechnicalIndicators


# ── Strategy protocol ─────────────────────────────────────────────────────────

StrategyFn = Callable[[pd.DataFrame], int]   # receives bar slice → {-1, 0, 1}


# ── Built-in strategies ───────────────────────────────────────────────────────

class SMACrossStrategy:
    """Buy when fast SMA > slow SMA; flat otherwise."""
    def __init__(self, fast: int = 20, slow: int = 50):
        self.fast, self.slow = fast, slow

    def __call__(self, df: pd.DataFrame) -> int:
        if len(df) < self.slow + 1:
            return 0
        close     = df["Close"]
        fast_sma  = close.rolling(self.fast).mean().iloc[-1]
        slow_sma  = close.rolling(self.slow).mean().iloc[-1]
        prev_fast = close.rolling(self.fast).mean().iloc[-2]
        prev_slow = close.rolling(self.slow).mean().iloc[-2]
        if np.isnan(fast_sma) or np.isnan(slow_sma):
            return 0
        if prev_fast <= prev_slow and fast_sma > slow_sma:
            return 1    # crossover → buy
        if prev_fast >= prev_slow and fast_sma < slow_sma:
            return -1   # cross-under → short / exit
        return 0        # hold current position


class RSIMeanRevertStrategy:
    """Buy on RSI oversold; sell on RSI overbought."""
    def __init__(self, period: int = 14, oversold: float = 30, overbought: float = 70):
        self.period     = period
        self.oversold   = oversold
        self.overbought = overbought

    def __call__(self, df: pd.DataFrame) -> int:
        if len(df) < self.period + 2:
            return 0
        d    = df["Close"].diff()
        gain = d.clip(lower=0).ewm(com=self.period - 1, adjust=False).mean()
        loss = (-d.clip(upper=0)).ewm(com=self.period - 1, adjust=False).mean()
        rs   = gain / loss.replace(0, np.nan)
        rsi  = 100 - 100 / (1 + rs)
        v    = rsi.iloc[-1]
        if v < self.oversold:   return 1
        if v > self.overbought: return -1
        return 0


class MACDStrategy:
    """Buy on MACD histogram positive cross; sell on negative cross."""
    def __init__(self, fast: int = 12, slow: int = 26, signal: int = 9):
        self.fast, self.slow, self.signal = fast, slow, signal

    def __call__(self, df: pd.DataFrame) -> int:
        if len(df) < self.slow + self.signal + 2:
            return 0
        ema_f = df["Close"].ewm(span=self.fast,   adjust=False).mean()
        ema_s = df["Close"].ewm(span=self.slow,   adjust=False).mean()
        macd  = ema_f - ema_s
        sig   = macd.ewm(span=self.signal, adjust=False).mean()
        hist  = macd - sig
        if hist.iloc[-1] > 0 and hist.iloc[-2] <= 0: return 1
        if hist.iloc[-1] < 0 and hist.iloc[-2] >= 0: return -1
        return 0


# ── Result ────────────────────────────────────────────────────────────────────

@dataclass
class BacktestResult:
    ticker:       str
    strategy:     str
    equity_curve: pd.Series
    trade_log:    pd.DataFrame
    returns:      pd.Series
    initial_cap:  float

    def summary(self) -> pd.Series:
        from ..portfolio.metrics  import PortfolioMetrics
        from ..portfolio.drawdown import DrawdownAnalysis

        pm  = PortfolioMetrics(self.equity_curve.pct_change().dropna().to_frame("ret"), {})
        dd  = DrawdownAnalysis(self.returns)
        tl  = self.trade_log

        wins      = tl[tl["PnL"] > 0]
        losses    = tl[tl["PnL"] <= 0]
        win_rate  = len(wins) / len(tl) * 100 if len(tl) > 0 else 0
        avg_win   = wins["PnL"].mean()   if not wins.empty   else 0
        avg_loss  = losses["PnL"].mean() if not losses.empty else 0
        pf        = abs(avg_win * len(wins)) / (abs(avg_loss) * len(losses) + 1e-9)

        total_ret = (self.equity_curve.iloc[-1] / self.initial_cap - 1) * 100
        days      = max((self.equity_curve.index[-1] - self.equity_curve.index[0]).days, 1)
        cagr      = ((self.equity_curve.iloc[-1] / self.initial_cap) ** (365 / days) - 1) * 100

        return pd.Series({
            "Ticker":          self.ticker,
            "Strategy":        self.strategy,
            "Total Return":    f"{total_ret:.2f}%",
            "CAGR":            f"{cagr:.2f}%",
            "Sharpe Ratio":    round(pm.sharpe_ratio(), 3),
            "Max Drawdown":    f"{dd.max_drawdown()*100:.2f}%",
            "Total Trades":    len(tl),
            "Win Rate":        f"{win_rate:.1f}%",
            "Avg Win ($)":     round(avg_win, 2),
            "Avg Loss ($)":    round(avg_loss, 2),
            "Profit Factor":   round(pf, 2),
            "Final Equity":    f"${self.equity_curve.iloc[-1]:,.0f}",
        }, name="Backtest Results")


# ── Engine ────────────────────────────────────────────────────────────────────

class Backtest:
    """
    Bar-by-bar backtesting engine.

    Parameters
    ----------
    df           : OHLCV DataFrame
    strategy     : Strategy callable (signature: df_slice → {-1, 0, 1})
    initial_cap  : Starting capital in dollars
    commission   : Per-trade commission as fraction of trade value (default 0.1%)
    slippage     : Slippage as fraction of price (default 0.05%)
    allow_short  : If False, treat -1 signals as 'flat' (no short selling)
    """

    def __init__(
        self,
        df: pd.DataFrame,
        strategy: StrategyFn,
        initial_cap: float = 100_000,
        commission: float  = 0.001,
        slippage: float    = 0.0005,
        allow_short: bool  = False,
        ticker: str        = "STOCK",
    ):
        self.df          = df.reset_index()
        self.strategy    = strategy
        self.initial_cap = initial_cap
        self.commission  = commission
        self.slippage    = slippage
        self.allow_short = allow_short
        self.ticker      = ticker

    # ── Execution helpers ─────────────────────────────────────────────────────

    def _fill_price(self, bar: pd.Series, direction: int) -> float:
        """Simulate slippage around the open price of the next bar."""
        price = float(bar["Open"])
        return price * (1 + direction * self.slippage)

    def _commission_cost(self, shares: float, price: float) -> float:
        return abs(shares * price * self.commission)

    # ── Main loop ─────────────────────────────────────────────────────────────

    def run(self) -> BacktestResult:
        df         = self.df.copy()
        cash       = self.initial_cap
        shares     = 0.0
        position   = 0        # current position: +1 long, 0 flat, -1 short
        equity     = []
        trade_log  = []

        for i in range(1, len(df)):
            bar = df.iloc[i]

            # Generate signal from history up to previous bar
            hist   = df.iloc[:i].set_index("date") if "date" in df.columns else df.iloc[:i]
            signal = self.strategy(hist)
            if not self.allow_short and signal == -1:
                signal = 0    # flatten only

            price = self._fill_price(bar, signal)

            # ── Execute trade if signal changed ───────────────────────────────
            if signal != position:
                # Close existing position
                if position == 1 and shares > 0:
                    proceeds  = shares * price
                    cost      = self._commission_cost(shares, price)
                    cash     += proceeds - cost
                    pnl       = proceeds - cost - (shares * trade_log[-1]["Entry Price"]
                                                   if trade_log else proceeds)
                    if trade_log:
                        trade_log[-1].update({
                            "Exit Date":  bar.get("date", i),
                            "Exit Price": round(price, 4),
                            "PnL":        round(cash - trade_log[-1]["Cash Before"], 2),
                        })
                    shares   = 0.0
                    position = 0

                elif position == -1 and shares < 0:
                    cost      = abs(shares) * price + self._commission_cost(shares, price)
                    cash     -= cost
                    shares    = 0.0
                    position  = 0

                # Open new position
                if signal == 1:
                    max_shares  = cash / (price * (1 + self.commission))
                    shares      = np.floor(max_shares)
                    cost        = shares * price * (1 + self.commission)
                    cash       -= cost
                    position    = 1
                    trade_log.append({
                        "Entry Date":   bar.get("date", i),
                        "Entry Price":  round(price, 4),
                        "Shares":       shares,
                        "Direction":    "LONG",
                        "Exit Date":    None,
                        "Exit Price":   None,
                        "PnL":          None,
                        "Cash Before":  cash + cost,
                    })

                elif signal == -1 and self.allow_short:
                    shares      = -np.floor(cash / (price * (1 + self.commission)))
                    proceeds    = abs(shares) * price * (1 - self.commission)
                    cash       += proceeds
                    position    = -1
                    trade_log.append({
                        "Entry Date":   bar.get("date", i),
                        "Entry Price":  round(price, 4),
                        "Shares":       shares,
                        "Direction":    "SHORT",
                        "Exit Date":    None,
                        "Exit Price":   None,
                        "PnL":          None,
                        "Cash Before":  cash - proceeds,
                    })

            # Mark-to-market equity
            close    = float(bar["Close"])
            mkt_val  = shares * close if shares >= 0 else -shares * (2 * price - close)
            equity.append(cash + mkt_val)

        date_col = "date" if "date" in df.columns else df.index
        dates    = df[date_col].iloc[1:] if "date" in df.columns else df.index[1:]

        equity_series = pd.Series(equity, index=dates, name="Equity")
        returns       = equity_series.pct_change().dropna()

        tl_df = pd.DataFrame(trade_log) if trade_log else pd.DataFrame(columns=[
            "Entry Date","Entry Price","Shares","Direction",
            "Exit Date","Exit Price","PnL","Cash Before",
        ])
        tl_df = tl_df.drop(columns=["Cash Before"], errors="ignore")

        strategy_name = type(self.strategy).__name__

        return BacktestResult(
            ticker=self.ticker,
            strategy=strategy_name,
            equity_curve=equity_series,
            trade_log=tl_df,
            returns=returns,
            initial_cap=self.initial_cap,
        )

    # ── Multi-strategy comparison ─────────────────────────────────────────────

    @classmethod
    def compare(
        cls,
        df: pd.DataFrame,
        strategies: List[StrategyFn],
        ticker: str = "STOCK",
        initial_cap: float = 100_000,
    ) -> pd.DataFrame:
        """
        Run multiple strategies on the same data and return a comparison table.
        """
        rows = []
        for strat in strategies:
            bt  = cls(df, strat, initial_cap=initial_cap, ticker=ticker)
            res = bt.run()
            rows.append(res.summary())
        return pd.DataFrame(rows).set_index("Strategy")
