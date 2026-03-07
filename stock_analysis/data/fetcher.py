"""
fetcher.py — OHLCV data ingestion via yfinance with SQLite caching.
Supports corporate-action-adjusted prices and multi-ticker fetching.
"""

import yfinance as yf
import pandas as pd
from typing import List, Dict

from ..config import DEFAULT_PERIOD, DEFAULT_INTERVAL
from .cache import CacheManager

_cache = CacheManager()


# ── Single ticker ─────────────────────────────────────────────────────────────

def fetch_ohlcv(
    ticker: str,
    period: str = DEFAULT_PERIOD,
    interval: str = DEFAULT_INTERVAL,
    use_cache: bool = True,
    auto_adjust: bool = True,
) -> pd.DataFrame:
    """
    Fetch OHLCV data for a single ticker.

    Parameters
    ----------
    ticker      : Stock symbol, e.g. "AAPL"
    period      : yfinance period string, e.g. "2y", "6mo", "max"
    interval    : Bar size — "1d", "1wk", "1mo"
    use_cache   : Read from / write to SQLite cache when True
    auto_adjust : Adjust prices for splits & dividends (recommended)

    Returns
    -------
    DataFrame with columns [Open, High, Low, Close, Volume]
    """
    ticker = ticker.upper()

    if use_cache and _cache.is_fresh(ticker, interval):
        df = _cache.load(ticker, interval)
        if df is not None:
            return df

    tkr = yf.Ticker(ticker)
    df  = tkr.history(period=period, interval=interval, auto_adjust=auto_adjust)

    if df.empty:
        raise ValueError(f"No data returned for ticker '{ticker}'. Check the symbol.")

    # Flatten MultiIndex columns returned by newer yfinance versions (≥ 0.2.38)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Normalise column names to Title Case and select OHLCV subset
    df.columns = [str(c).strip().title() for c in df.columns]
    available = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    df = df[available].copy()
    if "Close" not in df.columns:
        raise ValueError(f"'Close' column not found for '{ticker}'. Columns: {list(df.columns)}")

    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "date"

    if use_cache:
        _cache.save(ticker, df, interval)

    return df


# ── Multiple tickers ──────────────────────────────────────────────────────────

def fetch_multiple(
    tickers: List[str],
    period: str = DEFAULT_PERIOD,
    interval: str = DEFAULT_INTERVAL,
    use_cache: bool = True,
) -> Dict[str, pd.DataFrame]:
    """
    Fetch OHLCV data for a list of tickers.

    Returns
    -------
    dict mapping ticker → DataFrame
    """
    result = {}
    failed = []
    for t in tickers:
        try:
            result[t.upper()] = fetch_ohlcv(t, period=period, interval=interval, use_cache=use_cache)
        except Exception as e:
            print(f"[fetcher] Warning: could not fetch {t}: {e}")
            failed.append(t)
    if failed:
        print(f"[fetcher] Failed tickers: {failed}")
    return result


# ── Fundamental / metadata helpers ───────────────────────────────────────────

def get_info(ticker: str) -> dict:
    """Return yfinance's full info dict for a ticker (fundamental data)."""
    return yf.Ticker(ticker.upper()).info


def get_financials(ticker: str) -> Dict[str, pd.DataFrame]:
    """
    Return key financial statement DataFrames.

    Keys: 'income_stmt', 'balance_sheet', 'cashflow'
    """
    t = yf.Ticker(ticker.upper())
    return {
        "income_stmt":   t.financials,
        "balance_sheet": t.balance_sheet,
        "cashflow":      t.cashflow,
    }


def get_dividends(ticker: str) -> pd.Series:
    """Return dividend history."""
    return yf.Ticker(ticker.upper()).dividends


def get_splits(ticker: str) -> pd.Series:
    """Return stock-split history."""
    return yf.Ticker(ticker.upper()).splits


def get_close_matrix(tickers: List[str], period: str = DEFAULT_PERIOD) -> pd.DataFrame:
    """
    Return a single DataFrame of adjusted closing prices aligned by date.
    Columns = tickers, index = date.
    """
    data = fetch_multiple(tickers, period=period)
    frames = {t: df["Close"] for t, df in data.items()}
    return pd.DataFrame(frames).dropna(how="all")
