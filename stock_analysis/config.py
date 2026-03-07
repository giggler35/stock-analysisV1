"""
config.py — Central configuration for the Stock Analysis Tool.
Edit these defaults to customise behaviour across all modules.
"""

from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent.parent
CACHE_DIR  = BASE_DIR / "cache"
REPORT_DIR = BASE_DIR / "reports"

for _d in (CACHE_DIR, REPORT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

CACHE_DB = CACHE_DIR / "stock_cache.db"

# ── Data source ───────────────────────────────────────────────────────────────
DEFAULT_SOURCE   = "yfinance"   # "yfinance" | "alpha_vantage" | "polygon"
ALPHA_VANTAGE_KEY = ""          # Set your key here if using Alpha Vantage
POLYGON_KEY       = ""          # Set your key here if using Polygon.io

# ── Default fetch parameters ──────────────────────────────────────────────────
DEFAULT_PERIOD   = "2y"         # yfinance period string
DEFAULT_INTERVAL = "1d"         # "1d" | "1wk" | "1mo"

# ── Technical analysis defaults ───────────────────────────────────────────────
TA = {
    "sma_windows":    [20, 50, 200],
    "ema_windows":    [12, 26],
    "rsi_period":     14,
    "macd_fast":      12,
    "macd_slow":      26,
    "macd_signal":    9,
    "bb_window":      20,
    "bb_std":         2.0,
    "atr_period":     14,
    "stoch_k":        14,
    "stoch_d":        3,
    "roc_period":     12,
    "sar_af":         0.02,
    "sar_max_af":     0.20,
    "kc_window":      20,
    "kc_atr_mult":    1.5,
    "obv_smooth":     5,
    "cmf_period":     20,
    "vwap_window":    14,
}

# ── Fundamental analysis defaults ─────────────────────────────────────────────
DCF = {
    "projection_years": 5,
    "terminal_growth":  0.025,   # 2.5 %
    "discount_rate":    0.10,    # 10 %
    "margin_of_safety": 0.20,    # 20 %
}

# ── Risk / portfolio defaults ─────────────────────────────────────────────────
RISK = {
    "risk_free_rate":     0.05,   # 5 % annual
    "var_confidence":     0.95,
    "mc_simulations":     1000,
    "mc_horizon_days":    252,
    "trading_days":       252,
}

# ── Scoring engine weights (must sum to 1.0) ──────────────────────────────────
SCORING_WEIGHTS = {
    "technical":    0.40,
    "fundamental":  0.35,
    "risk":         0.25,
}

# ── Screening defaults ────────────────────────────────────────────────────────
SCREENING_DEFAULTS = {
    "rsi_oversold":   30,
    "rsi_overbought": 70,
    "pe_max":         25,
    "min_volume":     500_000,
}
