"""
cache.py — SQLite-backed OHLCV cache to avoid redundant API calls.
"""

import sqlite3
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

from ..config import CACHE_DB


class CacheManager:
    """Lightweight SQLite cache for OHLCV price data."""

    def __init__(self, db_path: Path = CACHE_DB):
        self.db_path = db_path
        self._init_db()

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _connect(self):
        return sqlite3.connect(self.db_path)

    def _init_db(self):
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS ohlcv (
                    ticker   TEXT,
                    date     TEXT,
                    open     REAL,
                    high     REAL,
                    low      REAL,
                    close    REAL,
                    volume   REAL,
                    interval TEXT,
                    PRIMARY KEY (ticker, date, interval)
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS meta (
                    ticker    TEXT,
                    interval  TEXT,
                    fetched   TEXT,
                    PRIMARY KEY (ticker, interval)
                )
            """)
            conn.commit()

    # ── Public API ────────────────────────────────────────────────────────────

    def is_fresh(self, ticker: str, interval: str = "1d", max_age_hours: int = 12) -> bool:
        """Return True if cached data is younger than *max_age_hours*."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT fetched FROM meta WHERE ticker=? AND interval=?",
                (ticker.upper(), interval),
            ).fetchone()
        if not row:
            return False
        fetched = datetime.fromisoformat(row[0])
        return datetime.utcnow() - fetched < timedelta(hours=max_age_hours)

    def load(self, ticker: str, interval: str = "1d") -> Optional[pd.DataFrame]:
        """Load cached OHLCV data; returns None if cache is empty."""
        with self._connect() as conn:
            df = pd.read_sql_query(
                "SELECT date, open, high, low, close, volume FROM ohlcv "
                "WHERE ticker=? AND interval=? ORDER BY date",
                conn,
                params=(ticker.upper(), interval),
                parse_dates=["date"],
                index_col="date",
            )
        if df.empty:
            return None
        # SQL returns lowercase column names; restore to Title Case expected everywhere
        df.rename(columns={
            "open": "Open", "high": "High", "low": "Low",
            "close": "Close", "volume": "Volume",
        }, inplace=True)
        return df

    def save(self, ticker: str, df: pd.DataFrame, interval: str = "1d"):
        """Persist an OHLCV DataFrame into the cache."""
        ticker = ticker.upper()
        rows = [
            (ticker, str(idx.date()), row.Open, row.High, row.Low, row.Close, row.Volume, interval)
            for idx, row in df.iterrows()
        ]
        with self._connect() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO ohlcv VALUES (?,?,?,?,?,?,?,?)", rows
            )
            conn.execute(
                "INSERT OR REPLACE INTO meta VALUES (?,?,?)",
                (ticker, interval, datetime.utcnow().isoformat()),
            )
            conn.commit()

    def clear(self, ticker: Optional[str] = None):
        """Clear cache for a specific ticker, or all tickers if None."""
        with self._connect() as conn:
            if ticker:
                conn.execute("DELETE FROM ohlcv WHERE ticker=?", (ticker.upper(),))
                conn.execute("DELETE FROM meta  WHERE ticker=?", (ticker.upper(),))
            else:
                conn.execute("DELETE FROM ohlcv")
                conn.execute("DELETE FROM meta")
            conn.commit()
