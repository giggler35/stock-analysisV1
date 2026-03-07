"""
indicators.py — Full technical-analysis indicator library.

All indicators accept a standard OHLCV DataFrame and return a new DataFrame
with the indicator columns appended (original columns preserved).

Indicator families
------------------
Trend     : SMA, EMA, VWAP, Parabolic SAR
Momentum  : RSI, MACD, Stochastic Oscillator, Rate-of-Change
Volatility: Bollinger Bands, ATR, Keltner Channels
Volume    : OBV, VWAP, Chaikin Money Flow
"""

import numpy as np
import pandas as pd
from typing import Optional, List
from ..config import TA


class TechnicalIndicators:
    """
    Compute technical indicators on an OHLCV DataFrame.

    Usage
    -----
    ti  = TechnicalIndicators(df)
    out = ti.all()            # compute every indicator
    rsi = ti.rsi()["RSI_14"] # just one indicator
    """

    def __init__(self, df: pd.DataFrame, cfg: dict = TA):
        required = {"Open", "High", "Low", "Close", "Volume"}
        missing  = required - set(df.columns)
        if missing:
            raise ValueError(f"DataFrame is missing columns: {missing}")
        self.df  = df.copy()
        self.cfg = cfg

    # ── Utilities ─────────────────────────────────────────────────────────────

    @staticmethod
    def _true_range(df: pd.DataFrame) -> pd.Series:
        h_l  = df["High"] - df["Low"]
        h_pc = (df["High"] - df["Close"].shift(1)).abs()
        l_pc = (df["Low"]  - df["Close"].shift(1)).abs()
        return pd.concat([h_l, h_pc, l_pc], axis=1).max(axis=1)

    # ── Trend ─────────────────────────────────────────────────────────────────

    def sma(self, windows: Optional[list] = None) -> pd.DataFrame:
        """Simple Moving Average for each window."""
        df  = self.df.copy()
        ws  = windows or self.cfg["sma_windows"]
        for w in ws:
            df[f"SMA_{w}"] = df["Close"].rolling(w).mean()
        return df

    def ema(self, windows: Optional[list] = None) -> pd.DataFrame:
        """Exponential Moving Average for each window."""
        df = self.df.copy()
        ws = windows or self.cfg["ema_windows"]
        for w in ws:
            df[f"EMA_{w}"] = df["Close"].ewm(span=w, adjust=False).mean()
        return df

    def vwap(self, window: Optional[int] = None) -> pd.DataFrame:
        """
        Rolling VWAP (Volume-Weighted Average Price).
        Uses a rolling window so it works on multi-day data.
        """
        df  = self.df.copy()
        win = window or self.cfg["vwap_window"]
        tp  = (df["High"] + df["Low"] + df["Close"]) / 3
        df["VWAP"] = (tp * df["Volume"]).rolling(win).sum() / df["Volume"].rolling(win).sum()
        return df

    def parabolic_sar(self, af: Optional[float] = None, max_af: Optional[float] = None) -> pd.DataFrame:
        """Parabolic SAR (Stop-and-Reverse)."""
        df     = self.df.copy()
        af_    = af     or self.cfg["sar_af"]
        max_af_= max_af or self.cfg["sar_max_af"]

        high, low = df["High"].values, df["Low"].values
        n         = len(df)
        sar       = np.zeros(n)
        ep        = np.zeros(n)
        trend     = np.zeros(n, dtype=int)   # 1 = up, -1 = down
        acc_f     = np.zeros(n)

        # Initialise
        trend[0] = 1
        sar[0]   = low[0]
        ep[0]    = high[0]
        acc_f[0] = af_

        for i in range(1, n):
            if trend[i - 1] == 1:                        # uptrend
                sar[i] = sar[i-1] + acc_f[i-1] * (ep[i-1] - sar[i-1])
                sar[i] = min(sar[i], low[i-1], low[max(0, i-2)])
                if low[i] < sar[i]:                      # reversal
                    trend[i] = -1
                    sar[i]   = ep[i-1]
                    ep[i]    = low[i]
                    acc_f[i] = af_
                else:
                    trend[i] = 1
                    ep[i]    = max(ep[i-1], high[i])
                    acc_f[i] = min(acc_f[i-1] + af_ if high[i] > ep[i-1] else acc_f[i-1], max_af_)
            else:                                        # downtrend
                sar[i] = sar[i-1] + acc_f[i-1] * (ep[i-1] - sar[i-1])
                sar[i] = max(sar[i], high[i-1], high[max(0, i-2)])
                if high[i] > sar[i]:                     # reversal
                    trend[i] = 1
                    sar[i]   = ep[i-1]
                    ep[i]    = high[i]
                    acc_f[i] = af_
                else:
                    trend[i] = -1
                    ep[i]    = min(ep[i-1], low[i])
                    acc_f[i] = min(acc_f[i-1] + af_ if low[i] < ep[i-1] else acc_f[i-1], max_af_)

        df["SAR"]       = sar
        df["SAR_Trend"] = trend          # 1 = bullish, -1 = bearish
        return df

    # ── Momentum ──────────────────────────────────────────────────────────────

    def rsi(self, period: Optional[int] = None) -> pd.DataFrame:
        """Relative Strength Index."""
        df  = self.df.copy()
        p   = period or self.cfg["rsi_period"]
        d   = df["Close"].diff()
        gain = d.clip(lower=0).ewm(com=p - 1, adjust=False).mean()
        loss = (-d.clip(upper=0)).ewm(com=p - 1, adjust=False).mean()
        rs  = gain / loss.replace(0, np.nan)
        df[f"RSI_{p}"] = 100 - 100 / (1 + rs)
        return df

    def macd(
        self,
        fast: Optional[int] = None,
        slow: Optional[int] = None,
        signal: Optional[int] = None,
    ) -> pd.DataFrame:
        """MACD, Signal line, and Histogram."""
        df  = self.df.copy()
        f   = fast   or self.cfg["macd_fast"]
        s   = slow   or self.cfg["macd_slow"]
        sig = signal or self.cfg["macd_signal"]
        ema_f = df["Close"].ewm(span=f, adjust=False).mean()
        ema_s = df["Close"].ewm(span=s, adjust=False).mean()
        df["MACD"]        = ema_f - ema_s
        df["MACD_Signal"] = df["MACD"].ewm(span=sig, adjust=False).mean()
        df["MACD_Hist"]   = df["MACD"] - df["MACD_Signal"]
        return df

    def stochastic(self, k: Optional[int] = None, d: Optional[int] = None) -> pd.DataFrame:
        """Stochastic Oscillator (%K and %D)."""
        df  = self.df.copy()
        k_  = k or self.cfg["stoch_k"]
        d_  = d or self.cfg["stoch_d"]
        low_min  = df["Low"].rolling(k_).min()
        high_max = df["High"].rolling(k_).max()
        df["STOCH_K"] = 100 * (df["Close"] - low_min) / (high_max - low_min).replace(0, np.nan)
        df["STOCH_D"] = df["STOCH_K"].rolling(d_).mean()
        return df

    def roc(self, period: Optional[int] = None) -> pd.DataFrame:
        """Rate of Change (momentum %)."""
        df = self.df.copy()
        p  = period or self.cfg["roc_period"]
        df[f"ROC_{p}"] = df["Close"].pct_change(p) * 100
        return df

    # ── Volatility ────────────────────────────────────────────────────────────

    def bollinger_bands(self, window: Optional[int] = None, std: Optional[float] = None) -> pd.DataFrame:
        """Bollinger Bands (upper, middle, lower) and %B."""
        df  = self.df.copy()
        w   = window or self.cfg["bb_window"]
        s   = std    or self.cfg["bb_std"]
        mid = df["Close"].rolling(w).mean()
        sd  = df["Close"].rolling(w).std()
        df["BB_Upper"]  = mid + s * sd
        df["BB_Middle"] = mid
        df["BB_Lower"]  = mid - s * sd
        df["BB_Width"]  = (df["BB_Upper"] - df["BB_Lower"]) / mid
        df["BB_PctB"]   = (df["Close"] - df["BB_Lower"]) / (df["BB_Upper"] - df["BB_Lower"]).replace(0, np.nan)
        return df

    def atr(self, period: Optional[int] = None) -> pd.DataFrame:
        """Average True Range."""
        df = self.df.copy()
        p  = period or self.cfg["atr_period"]
        tr = self._true_range(df)
        df[f"ATR_{p}"] = tr.ewm(com=p - 1, adjust=False).mean()
        return df

    def keltner_channels(self, window: Optional[int] = None, mult: Optional[float] = None) -> pd.DataFrame:
        """Keltner Channels (EMA ± multiplier × ATR)."""
        df   = self.df.copy()
        w    = window or self.cfg["kc_window"]
        m    = mult   or self.cfg["kc_atr_mult"]
        mid  = df["Close"].ewm(span=w, adjust=False).mean()
        tr   = self._true_range(df)
        atr  = tr.ewm(com=w - 1, adjust=False).mean()
        df["KC_Upper"]  = mid + m * atr
        df["KC_Middle"] = mid
        df["KC_Lower"]  = mid - m * atr
        return df

    # ── Volume ────────────────────────────────────────────────────────────────

    def obv(self, smooth: Optional[int] = None) -> pd.DataFrame:
        """On-Balance Volume (with optional EMA smoothing)."""
        df  = self.df.copy()
        s   = smooth or self.cfg["obv_smooth"]
        direction = np.sign(df["Close"].diff()).fillna(0)
        df["OBV"]     = (direction * df["Volume"]).cumsum()
        df["OBV_EMA"] = df["OBV"].ewm(span=s, adjust=False).mean()
        return df

    def chaikin_money_flow(self, period: Optional[int] = None) -> pd.DataFrame:
        """Chaikin Money Flow."""
        df = self.df.copy()
        p  = period or self.cfg["cmf_period"]
        mfv = ((df["Close"] - df["Low"]) - (df["High"] - df["Close"])) / (
            (df["High"] - df["Low"]).replace(0, np.nan)
        ) * df["Volume"]
        df["CMF"] = mfv.rolling(p).sum() / df["Volume"].rolling(p).sum()
        return df

    # ── Advanced Indicators ───────────────────────────────────────────────────

    def williams_r(self, period: Optional[int] = None) -> pd.DataFrame:
        """Williams %R — overbought/oversold oscillator (-100 to 0)."""
        df = self.df.copy()
        p  = period or 14
        high_max = df["High"].rolling(p).max()
        low_min  = df["Low"].rolling(p).min()
        df["Williams_R"] = -100 * (high_max - df["Close"]) / (high_max - low_min).replace(0, np.nan)
        return df

    def cci(self, period: Optional[int] = None) -> pd.DataFrame:
        """Commodity Channel Index — deviation from statistical mean."""
        df = self.df.copy()
        p  = period or 20
        tp  = (df["High"] + df["Low"] + df["Close"]) / 3
        sma = tp.rolling(p).mean()
        mad = tp.rolling(p).apply(lambda x: np.abs(x - x.mean()).mean())
        df["CCI"] = (tp - sma) / (0.015 * mad.replace(0, np.nan))
        return df

    def adx(self, period: Optional[int] = None) -> pd.DataFrame:
        """Average Directional Index (ADX) + DI+/DI- components."""
        df = self.df.copy()
        p  = period or 14
        high, low, close = df["High"], df["Low"], df["Close"]

        # True Range
        tr = self._true_range(df)

        # Directional movement
        up_move   = high.diff()
        down_move = -low.diff()
        dm_plus   = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
        dm_minus  = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

        tr_s   = pd.Series(tr.values, index=df.index).ewm(com=p-1, adjust=False).mean()
        dp_s   = pd.Series(dm_plus,  index=df.index).ewm(com=p-1, adjust=False).mean()
        dm_s   = pd.Series(dm_minus, index=df.index).ewm(com=p-1, adjust=False).mean()

        di_plus  = 100 * dp_s / tr_s.replace(0, np.nan)
        di_minus = 100 * dm_s / tr_s.replace(0, np.nan)
        dx       = 100 * (di_plus - di_minus).abs() / (di_plus + di_minus).replace(0, np.nan)

        df["DI_Plus"]  = di_plus
        df["DI_Minus"] = di_minus
        df["ADX"]      = dx.ewm(com=p-1, adjust=False).mean()
        return df

    def mfi(self, period: Optional[int] = None) -> pd.DataFrame:
        """Money Flow Index — volume-weighted RSI."""
        df = self.df.copy()
        p  = period or 14
        tp = (df["High"] + df["Low"] + df["Close"]) / 3
        mf = tp * df["Volume"]
        pos_mf = mf.where(tp > tp.shift(1), 0)
        neg_mf = mf.where(tp < tp.shift(1), 0)
        mfr    = pos_mf.rolling(p).sum() / neg_mf.rolling(p).sum().replace(0, np.nan)
        df["MFI"] = 100 - 100 / (1 + mfr)
        return df

    def ichimoku(self) -> pd.DataFrame:
        """Ichimoku Cloud — Tenkan, Kijun, Senkou A/B, Chikou."""
        df = self.df.copy()
        # Tenkan-sen (9)
        t9_high = df["High"].rolling(9).max()
        t9_low  = df["Low"].rolling(9).min()
        df["Ich_Tenkan"] = (t9_high + t9_low) / 2
        # Kijun-sen (26)
        k26_high = df["High"].rolling(26).max()
        k26_low  = df["Low"].rolling(26).min()
        df["Ich_Kijun"]  = (k26_high + k26_low) / 2
        # Senkou Span A (shifted 26 forward)
        df["Ich_SenkouA"] = ((df["Ich_Tenkan"] + df["Ich_Kijun"]) / 2).shift(26)
        # Senkou Span B (52 period, shifted 26 forward)
        b52_high = df["High"].rolling(52).max()
        b52_low  = df["Low"].rolling(52).min()
        df["Ich_SenkouB"] = ((b52_high + b52_low) / 2).shift(26)
        # Chikou Span (close shifted -26)
        df["Ich_Chikou"]  = df["Close"].shift(-26)
        # Cloud signal: price above cloud = bullish
        df["Ich_Signal"]  = np.where(
            (df["Close"] > df["Ich_SenkouA"]) & (df["Close"] > df["Ich_SenkouB"]), 1,
            np.where(
                (df["Close"] < df["Ich_SenkouA"]) & (df["Close"] < df["Ich_SenkouB"]), -1, 0
            )
        )
        return df

    def vwap_deviation(self, window: Optional[int] = None) -> pd.DataFrame:
        """VWAP Deviation — how far price sits above/below VWAP (z-score style)."""
        df  = self.df.copy()
        win = window or 20
        tp  = (df["High"] + df["Low"] + df["Close"]) / 3
        vwap = (tp * df["Volume"]).rolling(win).sum() / df["Volume"].rolling(win).sum()
        dev  = (df["Close"] - vwap) / vwap.replace(0, np.nan) * 100
        df["VWAP_Dev_Pct"] = dev
        # Rolling z-score
        df["VWAP_ZScore"]  = (dev - dev.rolling(win).mean()) / dev.rolling(win).std()
        return df

    def tsi(self, r: int = 25, s: int = 13) -> pd.DataFrame:
        """True Strength Index — double-smoothed price momentum."""
        df = self.df.copy()
        pc  = df["Close"].diff()
        apc = pc.abs()
        ema1_pc  = pc.ewm(span=r, adjust=False).mean()
        ema2_pc  = ema1_pc.ewm(span=s, adjust=False).mean()
        ema1_apc = apc.ewm(span=r, adjust=False).mean()
        ema2_apc = ema1_apc.ewm(span=s, adjust=False).mean()
        df["TSI"] = 100 * ema2_pc / ema2_apc.replace(0, np.nan)
        return df

    def ultimate_oscillator(self) -> pd.DataFrame:
        """Ultimate Oscillator (7/14/28 period blend)."""
        df  = self.df.copy()
        pc  = df["Close"].shift(1)
        bp  = df["Close"] - pd.concat([df["Low"], pc], axis=1).min(axis=1)
        tr  = pd.concat([df["High"], pc], axis=1).max(axis=1) - \
              pd.concat([df["Low"],  pc], axis=1).min(axis=1)
        avg7  = bp.rolling(7).sum()  / tr.rolling(7).sum().replace(0, np.nan)
        avg14 = bp.rolling(14).sum() / tr.rolling(14).sum().replace(0, np.nan)
        avg28 = bp.rolling(28).sum() / tr.rolling(28).sum().replace(0, np.nan)
        df["UO"] = 100 * (4 * avg7 + 2 * avg14 + avg28) / 7
        return df

    # ── All indicators combined ───────────────────────────────────────────────

    def all(self) -> pd.DataFrame:
        """Compute every indicator and return a single merged DataFrame."""
        frames = [
            self.sma(),
            self.ema(),
            self.vwap(),
            self.parabolic_sar(),
            self.rsi(),
            self.macd(),
            self.stochastic(),
            self.roc(),
            self.bollinger_bands(),
            self.atr(),
            self.keltner_channels(),
            self.obv(),
            self.chaikin_money_flow(),
            # ── Advanced
            self.williams_r(),
            self.cci(),
            self.adx(),
            self.mfi(),
            self.ichimoku(),
            self.vwap_deviation(),
            self.tsi(),
            self.ultimate_oscillator(),
        ]
        base   = frames[0]
        extras = [f.drop(columns=self.df.columns, errors="ignore") for f in frames[1:]]
        return pd.concat([base] + extras, axis=1)

    # ── Signal summaries ──────────────────────────────────────────────────────

    def signal_summary(self) -> dict:
        """
        Return a dict of simple Buy / Neutral / Sell signals for each indicator.
        Values: +1 (bullish), 0 (neutral), -1 (bearish).
        """
        df  = self.all()
        row = df.iloc[-1]
        signals = {}

        # SMA crossovers
        for w in self.cfg["sma_windows"]:
            col = f"SMA_{w}"
            if col in row:
                signals[col] = 1 if row["Close"] > row[col] else -1

        # EMA crossovers
        for w in self.cfg["ema_windows"]:
            col = f"EMA_{w}"
            if col in row:
                signals[col] = 1 if row["Close"] > row[col] else -1

        # RSI
        rsi_col = f"RSI_{self.cfg['rsi_period']}"
        if rsi_col in row:
            v = row[rsi_col]
            signals["RSI"] = 1 if v < 30 else (-1 if v > 70 else 0)

        # MACD
        if "MACD_Hist" in row:
            signals["MACD"] = 1 if row["MACD_Hist"] > 0 else -1

        # Stochastic
        if "STOCH_K" in row:
            v = row["STOCH_K"]
            signals["Stochastic"] = 1 if v < 20 else (-1 if v > 80 else 0)

        # Bollinger Bands
        if "BB_PctB" in row:
            v = row["BB_PctB"]
            signals["Bollinger"] = 1 if v < 0.2 else (-1 if v > 0.8 else 0)

        # Parabolic SAR
        if "SAR_Trend" in row:
            signals["SAR"] = int(row["SAR_Trend"])

        # OBV trend (compare last vs 5-bar ago)
        if "OBV" in df.columns and len(df) > 5:
            signals["OBV"] = 1 if df["OBV"].iloc[-1] > df["OBV"].iloc[-5] else -1

        # CMF
        if "CMF" in row:
            signals["CMF"] = 1 if row["CMF"] > 0 else -1

        # Williams %R
        if "Williams_R" in row:
            v = row["Williams_R"]
            signals["Williams_R"] = 1 if v < -80 else (-1 if v > -20 else 0)

        # CCI
        if "CCI" in row:
            v = row["CCI"]
            signals["CCI"] = 1 if v < -100 else (-1 if v > 100 else 0)

        # ADX (trend strength)
        if "ADX" in row and "DI_Plus" in row and "DI_Minus" in row:
            adx = row["ADX"]
            if adx > 25:
                signals["ADX"] = 1 if row["DI_Plus"] > row["DI_Minus"] else -1
            else:
                signals["ADX"] = 0

        # MFI
        if "MFI" in row:
            v = row["MFI"]
            signals["MFI"] = 1 if v < 20 else (-1 if v > 80 else 0)

        # Ichimoku cloud
        if "Ich_Signal" in row:
            signals["Ichimoku"] = int(row["Ich_Signal"])

        # VWAP deviation
        if "VWAP_ZScore" in row:
            v = row["VWAP_ZScore"]
            signals["VWAP_Dev"] = 1 if v < -1.5 else (-1 if v > 1.5 else 0)

        # TSI
        if "TSI" in row:
            signals["TSI"] = 1 if row["TSI"] > 0 else -1

        # Ultimate Oscillator
        if "UO" in row:
            v = row["UO"]
            signals["UltOsc"] = 1 if v < 30 else (-1 if v > 70 else 0)

        return signals
