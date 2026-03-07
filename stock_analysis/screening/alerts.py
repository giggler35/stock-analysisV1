"""
alerts.py — Price and indicator threshold alert system.

Alerts are evaluated against the latest market data and can be
checked on-demand or saved to a JSON watchlist file.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Optional

from ..config                import CACHE_DIR
from ..technical.indicators  import TechnicalIndicators

WATCHLIST_FILE = CACHE_DIR / "watchlist.json"


class Alert:
    """Represents a single price or indicator alert."""

    def __init__(
        self,
        ticker: str,
        metric: str,
        operator: str,
        threshold: float,
        note: str = "",
    ):
        self.ticker    = ticker.upper()
        self.metric    = metric
        self.operator  = operator
        self.threshold = threshold
        self.note      = note
        self.created   = datetime.now().isoformat()
        self.triggered = False
        self.triggered_at: Optional[str] = None
        self.triggered_value: Optional[float] = None

    def to_dict(self) -> dict:
        return self.__dict__.copy()

    @classmethod
    def from_dict(cls, d: dict) -> "Alert":
        a = cls(d["ticker"], d["metric"], d["operator"], d["threshold"], d.get("note",""))
        a.created         = d.get("created", a.created)
        a.triggered       = d.get("triggered", False)
        a.triggered_at    = d.get("triggered_at")
        a.triggered_value = d.get("triggered_value")
        return a

    def check(self, value: float) -> bool:
        from ..screening.screener import _apply_op
        result = _apply_op(value, self.operator, self.threshold)
        if result and not self.triggered:
            self.triggered       = True
            self.triggered_at    = datetime.now().isoformat()
            self.triggered_value = value
        return result

    def __repr__(self):
        status = f"TRIGGERED @ {self.triggered_value:.2f}" if self.triggered else "pending"
        return (
            f"Alert({self.ticker}: {self.metric} {self.operator} {self.threshold}"
            f"  [{status}]  {self.note})"
        )


class AlertManager:
    """
    Manage a persistent watchlist of price/indicator alerts.

    Usage
    -----
    am = AlertManager()
    am.add("AAPL", "Close", "<", 150, note="Support level")
    am.add("TSLA", "RSI_14", "<", 30, note="Oversold")
    results = am.check_all(data)  # data = {ticker: OHLCV DataFrame}
    """

    def __init__(self, watchlist_path: Path = WATCHLIST_FILE):
        self.path   = watchlist_path
        self.alerts: List[Alert] = []
        self._load()

    # ── Persistence ───────────────────────────────────────────────────────────

    def _load(self):
        if self.path.exists():
            try:
                raw = json.loads(self.path.read_text())
                self.alerts = [Alert.from_dict(d) for d in raw]
            except Exception:
                self.alerts = []

    def _save(self):
        self.path.write_text(json.dumps([a.to_dict() for a in self.alerts], indent=2))

    # ── CRUD ──────────────────────────────────────────────────────────────────

    def add(
        self,
        ticker: str,
        metric: str,
        operator: str,
        threshold: float,
        note: str = "",
    ) -> Alert:
        """Add a new alert to the watchlist."""
        a = Alert(ticker, metric, operator, threshold, note)
        self.alerts.append(a)
        self._save()
        print(f"[AlertManager] Added: {a}")
        return a

    def remove(self, ticker: str, metric: Optional[str] = None):
        """Remove alerts for a ticker (and optionally a specific metric)."""
        before = len(self.alerts)
        if metric:
            self.alerts = [a for a in self.alerts
                           if not (a.ticker == ticker.upper() and a.metric == metric)]
        else:
            self.alerts = [a for a in self.alerts if a.ticker != ticker.upper()]
        self._save()
        print(f"[AlertManager] Removed {before - len(self.alerts)} alert(s).")

    def clear_triggered(self):
        """Remove alerts that have already fired."""
        self.alerts = [a for a in self.alerts if not a.triggered]
        self._save()

    def list_all(self) -> pd.DataFrame:
        """Return all alerts as a DataFrame."""
        if not self.alerts:
            return pd.DataFrame()
        return pd.DataFrame([a.to_dict() for a in self.alerts])

    # ── Evaluation ────────────────────────────────────────────────────────────

    def _get_metric_value(self, ticker: str, metric: str, df: pd.DataFrame) -> float:
        """Look up the latest value of a metric (OHLCV or indicator)."""
        # Direct OHLCV columns
        if metric in df.columns:
            return float(df[metric].iloc[-1])

        # Computed technical indicators
        try:
            ti  = TechnicalIndicators(df)
            out = ti.all()
            if metric in out.columns:
                return float(out[metric].iloc[-1])
        except Exception:
            pass

        return np.nan

    def check_all(
        self,
        data: Dict[str, pd.DataFrame],
        print_triggered: bool = True,
    ) -> pd.DataFrame:
        """
        Evaluate all alerts against the latest data.

        Parameters
        ----------
        data : {ticker: OHLCV DataFrame}

        Returns
        -------
        DataFrame of triggered alerts (empty if none triggered).
        """
        triggered = []
        for alert in self.alerts:
            if alert.ticker not in data:
                continue
            val = self._get_metric_value(alert.ticker, alert.metric, data[alert.ticker])
            fired = alert.check(val)
            if fired:
                triggered.append(alert.to_dict())
                if print_triggered:
                    print(f"🔔 ALERT TRIGGERED: {alert}")

        self._save()
        return pd.DataFrame(triggered) if triggered else pd.DataFrame()

    # ── Preset watchlists ─────────────────────────────────────────────────────

    def add_price_alert(self, ticker: str, price: float, direction: str = "below", note: str = ""):
        """Shortcut: add a simple price-level alert."""
        op = "<" if direction == "below" else ">"
        return self.add(ticker, "Close", op, price, note=note or f"Price {direction} ${price}")

    def add_rsi_alert(self, ticker: str, level: float = 30, note: str = ""):
        """Shortcut: alert when RSI crosses a level (default: oversold < 30)."""
        op = "<" if level <= 50 else ">"
        return self.add(ticker, "RSI_14", op, level, note=note or f"RSI {op} {level}")
