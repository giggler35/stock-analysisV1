"""
prediction.py — 10-Day Price Prediction Engine (pure NumPy, no sklearn)

Models
------
1. Ridge Regression      — closed-form OLS + L2 regularisation
2. Random Forest         — bootstrap-bagged decision trees (NumPy)
3. Exponential-Smoothing AR — Holt-Winters style + autoregression
4. Sentiment Engine      — market-derived proxy for news & supply-chain shocks
5. Ensemble              — configurable weighted blend of all four

Sentiment Signals (market-observable proxies for news / supply-chain)
----------------------------------------------------------------------
• Abnormal Volume Burst    — unusual volume vs rolling avg (signals news events)
• Price Gap Score          — opening gaps over last 5 sessions (market surprise)
• RSI Emotion Spread       — RSI-5 vs RSI-14 divergence (short-term overreaction)
• Volatility Regime        — ATR spike ratio (fear / uncertainty)
• Supply-Chain Pressure    — rolling cost-of-carry proxy: high/low range expansion
  relative to trend (wide candles without volume = supply imbalance)
• Momentum Acceleration    — 2nd derivative of price (trend reversal heat)
• OBV Divergence           — OBV trend vs price trend (smart-money sentiment)

Each signal is normalised to [-1, +1].  The composite sentiment score drives a
per-horizon price nudge that decays with forecast distance.
"""

import numpy as np
import pandas as pd
import warnings

warnings.filterwarnings("ignore")


# ══════════════════════════════════════════════════════════════════════════════
# Feature Engineering
# ══════════════════════════════════════════════════════════════════════════════

def _build_features(df: pd.DataFrame, n_lags: int = 10) -> pd.DataFrame:
    out = df.copy()

    # Price lags
    for i in range(1, n_lags + 1):
        out[f"lag_{i}"] = out["Close"].shift(i)

    # Returns
    out["ret_1"]  = out["Close"].pct_change(1)
    out["ret_5"]  = out["Close"].pct_change(5)
    out["ret_10"] = out["Close"].pct_change(10)

    # Log price
    out["log_close"] = np.log(np.maximum(out["Close"], 1e-9))

    # RSI-14
    d    = out["Close"].diff()
    gain = d.clip(lower=0).ewm(com=13, adjust=False).mean()
    loss = (-d.clip(upper=0)).ewm(com=13, adjust=False).mean()
    rs   = gain / loss.replace(0, np.nan)
    out["RSI_14"] = 100 - 100 / (1 + rs)

    # MACD histogram
    ema12 = out["Close"].ewm(span=12, adjust=False).mean()
    ema26 = out["Close"].ewm(span=26, adjust=False).mean()
    macd  = ema12 - ema26
    sig   = macd.ewm(span=9, adjust=False).mean()
    out["MACD_Hist"] = macd - sig

    # Bollinger %B
    sma20 = out["Close"].rolling(20).mean()
    std20 = out["Close"].rolling(20).std()
    bb_up = sma20 + 2 * std20
    bb_lo = sma20 - 2 * std20
    out["BB_PctB"]  = (out["Close"] - bb_lo) / (bb_up - bb_lo).replace(0, np.nan)
    out["BB_Width"] = (bb_up - bb_lo) / sma20.replace(0, np.nan)

    # ATR %
    h_l   = out["High"] - out["Low"]
    h_pc  = (out["High"] - out["Close"].shift(1)).abs()
    l_pc  = (out["Low"]  - out["Close"].shift(1)).abs()
    tr    = pd.concat([h_l, h_pc, l_pc], axis=1).max(axis=1)
    atr   = tr.ewm(com=13, adjust=False).mean()
    out["ATR_pct"] = atr / out["Close"].replace(0, np.nan)

    # Stochastic %K
    low14  = out["Low"].rolling(14).min()
    high14 = out["High"].rolling(14).max()
    out["STOCH_K"] = 100 * (out["Close"] - low14) / (high14 - low14).replace(0, np.nan)

    # OBV (normalised)
    direction  = np.sign(out["Close"].diff()).fillna(0)
    obv        = (direction * out["Volume"]).cumsum()
    obv_max    = obv.abs().rolling(20).max().replace(0, np.nan)
    out["OBV_norm"] = obv / obv_max

    # SMA ratio
    sma50 = out["Close"].rolling(50).mean()
    out["SMA_ratio"] = sma20 / sma50.replace(0, np.nan)

    # EMA ratio
    ema9  = out["Close"].ewm(span=9,  adjust=False).mean()
    ema21 = out["Close"].ewm(span=21, adjust=False).mean()
    out["EMA_ratio"] = ema9 / ema21.replace(0, np.nan)

    # Volume ratio
    out["Vol_ratio"] = out["Volume"] / out["Volume"].rolling(20).mean().replace(0, np.nan)

    # Day-of-week
    if hasattr(out.index, "dayofweek"):
        out["dow"] = out.index.dayofweek
    else:
        out["dow"] = 0

    # Williams %R
    out["Williams_R"] = -100 * (high14 - out["Close"]) / (high14 - low14).replace(0, np.nan)

    # CCI
    tp    = (out["High"] + out["Low"] + out["Close"]) / 3
    tp_s  = tp.rolling(20).mean()
    tp_m  = tp.rolling(20).apply(lambda x: np.abs(x - x.mean()).mean())
    out["CCI"] = (tp - tp_s) / (0.015 * tp_m.replace(0, np.nan))

    # Target: next-day LOG RETURN (more stable for iterative prediction)
    out["target"] = np.log(out["Close"].shift(-1) / out["Close"].replace(0, np.nan))

    return out.dropna()


# ══════════════════════════════════════════════════════════════════════════════
# NumPy Ridge Regression
# ══════════════════════════════════════════════════════════════════════════════

class _RidgeNumpy:
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.coef_  = None
        self.mean_  = None
        self.std_   = None

    def _scale(self, X):
        return (X - self.mean_) / np.where(self.std_ == 0, 1, self.std_)

    def fit(self, X, y):
        self.mean_ = X.mean(axis=0)
        self.std_  = X.std(axis=0)
        Xs = self._scale(X)
        n, p = Xs.shape
        A    = Xs.T @ Xs + self.alpha * np.eye(p)
        b    = Xs.T @ y
        self.coef_ = np.linalg.solve(A, b)
        return self

    def predict(self, X):
        return self._scale(X) @ self.coef_


# ══════════════════════════════════════════════════════════════════════════════
# NumPy Decision Tree (Regression, limited depth)
# ══════════════════════════════════════════════════════════════════════════════

class _Node:
    __slots__ = ("feat","thresh","left","right","val")
    def __init__(self):
        self.feat   = None
        self.thresh = None
        self.left   = None
        self.right  = None
        self.val    = None


class _DecisionTreeNumpy:
    def __init__(self, max_depth: int = 5, min_samples: int = 5, max_features: float = 0.7):
        self.max_depth   = max_depth
        self.min_samples = min_samples
        self.max_features = max_features
        self.root = None

    def fit(self, X, y):
        self.root = self._build(X, y, 0)
        return self

    def _build(self, X, y, depth):
        node = _Node()
        node.val = float(np.mean(y))
        if depth >= self.max_depth or len(y) <= self.min_samples:
            return node
        n_feats = max(1, int(X.shape[1] * self.max_features))
        feats   = np.random.choice(X.shape[1], n_feats, replace=False)
        best_mse, best_f, best_t = np.inf, None, None
        for f in feats:
            vals = np.unique(X[:, f])
            if len(vals) < 2:
                continue
            thresholds = (vals[:-1] + vals[1:]) / 2
            # Limit to 32 candidate splits for speed
            if len(thresholds) > 32:
                thresholds = np.random.choice(thresholds, 32, replace=False)
            for t in thresholds:
                left  = y[X[:, f] <= t]
                right = y[X[:, f] >  t]
                if len(left) < 1 or len(right) < 1:
                    continue
                mse = len(left) * left.var() + len(right) * right.var()
                if mse < best_mse:
                    best_mse, best_f, best_t = mse, f, t
        if best_f is None:
            return node
        mask = X[:, best_f] <= best_t
        node.feat   = best_f
        node.thresh = best_t
        node.left   = self._build(X[mask],  y[mask],  depth + 1)
        node.right  = self._build(X[~mask], y[~mask], depth + 1)
        return node

    def _predict_one(self, x, node):
        if node.feat is None:
            return node.val
        if x[node.feat] <= node.thresh:
            return self._predict_one(x, node.left)
        return self._predict_one(x, node.right)

    def predict(self, X):
        return np.array([self._predict_one(x, self.root) for x in X])


# ══════════════════════════════════════════════════════════════════════════════
# NumPy Random Forest
# ══════════════════════════════════════════════════════════════════════════════

class _RandomForestNumpy:
    def __init__(self, n_estimators: int = 80, max_depth: int = 5,
                 max_features: float = 0.7, random_state: int = 42):
        self.n_estimators = n_estimators
        self.max_depth    = max_depth
        self.max_features = max_features
        np.random.seed(random_state)
        self.trees = []
        self.oob_preds_ = None

    def fit(self, X, y):
        n = len(X)
        self.trees = []
        oob_sum   = np.zeros(n)
        oob_count = np.zeros(n)
        for _ in range(self.n_estimators):
            idx  = np.random.choice(n, n, replace=True)
            oob  = np.setdiff1d(np.arange(n), idx)
            tree = _DecisionTreeNumpy(max_depth=self.max_depth,
                                      max_features=self.max_features)
            tree.fit(X[idx], y[idx])
            self.trees.append(tree)
            if len(oob) > 0:
                oob_sum[oob]   += tree.predict(X[oob])
                oob_count[oob] += 1
        mask = oob_count > 0
        self.oob_preds_          = np.full(n, np.nan)
        self.oob_preds_[mask]    = oob_sum[mask] / oob_count[mask]
        # Feature importance via OOB permutation (fast approximation)
        self._feat_imp = np.zeros(X.shape[1])
        base_err = np.nanmean((y[mask] - self.oob_preds_[mask]) ** 2)
        for f in range(X.shape[1]):
            X2 = X.copy()
            X2[:, f] = np.random.permutation(X2[:, f])
            pp2 = self.predict(X2)
            self._feat_imp[f] = max(0, np.nanmean((y - pp2) ** 2) - base_err)
        total = self._feat_imp.sum()
        if total > 0:
            self._feat_imp /= total
        return self

    def predict(self, X):
        preds = np.column_stack([t.predict(X) for t in self.trees])
        return preds.mean(axis=1)

    def feature_importances(self):
        return self._feat_imp


# ══════════════════════════════════════════════════════════════════════════════
# Holt-Winters Exponential Smoothing (additive, no seasonality)
# ══════════════════════════════════════════════════════════════════════════════

class _HoltWinters:
    """Holt's double exponential smoothing (linear trend model)."""

    def __init__(self, alpha: float = 0.3, beta: float = 0.1):
        self.alpha = alpha
        self.beta  = beta

    def fit_predict(self, series: np.ndarray, horizon: int) -> np.ndarray:
        n = len(series)
        level = series[0]
        trend = series[1] - series[0]

        for i in range(1, n):
            prev_level = level
            level = self.alpha * series[i] + (1 - self.alpha) * (level + trend)
            trend = self.beta  * (level - prev_level) + (1 - self.beta) * trend

        return np.array([level + (h + 1) * trend for h in range(horizon)])


# ══════════════════════════════════════════════════════════════════════════════
# Sentiment Engine  (market-observable proxies for news & supply-chain)
# ══════════════════════════════════════════════════════════════════════════════

class SentimentEngine:
    """
    Derive a composite sentiment score from pure OHLCV data.

    Because real-time news feeds are not available, we use seven
    market-behaviour signals that consistently lead or coincide with
    news / supply-chain shocks in the empirical literature:

    Signal                  Rationale
    ──────────────────────  ────────────────────────────────────────────────
    Abnormal Volume Burst   News events cause volume surges; direction of
                            the price move determines bullish/bearish bias.
    Price Gap Score         Overnight gaps reflect off-hours news surprises.
    RSI Emotion Spread      Fast RSI overtaking slow RSI = panic buying/selling.
    Volatility Regime       ATR spike = uncertainty / supply disruption fear.
    Supply-Chain Pressure   High/Low range expansion without proportional
                            volume = order-book thinning (supply imbalance).
    Momentum Acceleration   Convexity of price curve = trend exhaustion signal.
    OBV Divergence          Smart-money accumulation/distribution vs price.

    All signals are standardised to [-1, +1] then averaged with equal weight.
    The composite score in (-1, +1) is converted to a per-step return nudge.
    """

    # How quickly the sentiment effect decays over the forecast horizon
    DECAY_HALFLIFE = 3   # days: sentiment is halved every 3 trading days

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()

    # ── Individual signals ────────────────────────────────────────────────────

    def _abnormal_volume(self, lookback: int = 20) -> float:
        """
        Volume z-score over last bar, signed by the price direction.
        Captures news-driven volume spikes.
        """
        vol  = self.df["Volume"].values.astype(float)
        ret  = self.df["Close"].pct_change().values
        if len(vol) < lookback + 1:
            return 0.0
        mu   = vol[-lookback-1:-1].mean()
        sig  = vol[-lookback-1:-1].std()
        if sig == 0:
            return 0.0
        z      = (vol[-1] - mu) / sig
        # Sign: volume burst up on up-day = bullish; on down-day = bearish
        signed = z * np.sign(ret[-1]) if not np.isnan(ret[-1]) else 0.0
        return float(np.clip(signed / 3.0, -1.0, 1.0))   # normalise ÷3 std

    def _price_gap_score(self, n_sessions: int = 5) -> float:
        """
        Average signed gap (open vs prior close) over recent sessions.
        Gaps > 0.5% are treated as news surprises.
        """
        df  = self.df
        if len(df) < n_sessions + 1:
            return 0.0
        tail   = df.iloc[-(n_sessions + 1):]
        gaps   = (tail["Open"].values[1:] / tail["Close"].values[:-1]) - 1
        # Only gaps larger than 0.3% count
        sig    = np.where(np.abs(gaps) > 0.003, gaps, 0.0)
        score  = np.tanh(sig.mean() / 0.01)   # scale: 1% avg gap → ~0.76
        return float(np.clip(score, -1.0, 1.0))

    def _rsi_emotion_spread(self) -> float:
        """
        Fast RSI (5) minus slow RSI (14) — normalised.
        Positive spread = short-term bullish momentum burst (emotional buying).
        Negative spread = panic / capitulation.
        """
        close = self.df["Close"]
        if len(close) < 20:
            return 0.0
        def _rsi(s, p):
            d = s.diff()
            g = d.clip(lower=0).ewm(com=p-1, adjust=False).mean()
            l = (-d.clip(upper=0)).ewm(com=p-1, adjust=False).mean()
            return (100 - 100 / (1 + g / l.replace(0, np.nan))).iloc[-1]
        r5  = _rsi(close, 5)
        r14 = _rsi(close, 14)
        if np.isnan(r5) or np.isnan(r14):
            return 0.0
        spread = (r5 - r14) / 50.0   # normalise: max spread ~50 pts → ±1
        return float(np.clip(spread, -1.0, 1.0))

    def _volatility_regime(self, lookback: int = 20) -> float:
        """
        ATR spike ratio: current ATR / rolling mean ATR.
        High ratio = uncertainty / supply-chain fear → bearish nudge.
        Low ratio  = calm markets → slight bullish bias.
        Returns a NEGATED score (high vol = negative sentiment).
        """
        h, l, c = self.df["High"].values, self.df["Low"].values, self.df["Close"].values
        if len(c) < lookback + 2:
            return 0.0
        tr  = np.maximum(h[1:] - l[1:],
              np.maximum(np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])))
        atr_now  = tr[-lookback:].mean()
        atr_base = tr[-lookback*2:-lookback].mean() if len(tr) >= lookback*2 else tr.mean()
        if atr_base == 0:
            return 0.0
        ratio  = atr_now / atr_base   # >1 = elevated fear
        score  = np.tanh(-(ratio - 1.0) / 0.5)   # spike of +50% → -0.76
        return float(np.clip(score, -1.0, 1.0))

    def _supply_chain_pressure(self, lookback: int = 10) -> float:
        """
        Candle body-to-range ratio: narrow body on wide range = order-book
        thinning, which is a proxy for supply-chain disruption anxiety.
        Score is negative when ranges expand without directional conviction.
        """
        df = self.df
        if len(df) < lookback + 1:
            return 0.0
        tail   = df.iloc[-lookback:]
        ranges = (tail["High"] - tail["Low"]).values
        bodies = (tail["Close"] - tail["Open"]).abs().values
        # Ratio: body/range; near 0 = doji/spinning top = indecision
        ratio  = np.where(ranges > 0, bodies / ranges, 0.5)
        mean_r = ratio.mean()
        # Low body/range (< 0.3) = supply-chain uncertainty → negative
        score  = np.tanh((mean_r - 0.35) / 0.15)
        return float(np.clip(score, -1.0, 1.0))

    def _momentum_acceleration(self, window: int = 5) -> float:
        """
        2nd derivative of log-price over recent window.
        Positive = accelerating uptrend (news-driven momentum).
        Negative = decelerating / reversing (negative news catalyst).
        """
        lp = np.log(np.maximum(self.df["Close"].values, 1e-9))
        if len(lp) < window * 2:
            return 0.0
        tail   = lp[-window*2:]
        vel1   = np.diff(tail[:window]).mean()
        vel2   = np.diff(tail[window:]).mean()
        accel  = vel2 - vel1
        score  = np.tanh(accel / 0.005)   # 0.5% per day acceleration → ~0.76
        return float(np.clip(score, -1.0, 1.0))

    def _obv_divergence(self, lookback: int = 14) -> float:
        """
        OBV trend vs price trend divergence.
        OBV rising + price falling = bullish divergence (accumulation).
        OBV falling + price rising = bearish divergence (distribution).
        """
        close = self.df["Close"].values
        vol   = self.df["Volume"].values.astype(float)
        if len(close) < lookback + 2:
            return 0.0
        direction = np.sign(np.diff(close))
        obv = np.cumsum(direction * vol[1:])
        obv_tail   = obv[-lookback:]
        price_tail = close[-lookback:]
        # Linear slope of each
        x = np.arange(lookback, dtype=float)
        obv_slope   = np.polyfit(x, obv_tail   / (np.abs(obv_tail).mean()   + 1e-9), 1)[0]
        price_slope = np.polyfit(x, price_tail / (price_tail.mean() + 1e-9), 1)[0]
        # Divergence: if OBV trend contradicts price trend
        div    = obv_slope - price_slope
        score  = np.tanh(div / 0.05)
        return float(np.clip(score, -1.0, 1.0))

    # ── Composite score ───────────────────────────────────────────────────────

    def score(self) -> dict:
        """
        Return composite sentiment score and all sub-scores.

        Returns
        -------
        dict:
            composite          : float in [-1, +1]  (overall sentiment)
            sub_scores         : dict of named signals
            nudge_per_day      : list[float] — daily price-return nudge for
                                 each forecast horizon step (decays exponentially)
        """
        signals = {
            "Abnormal Volume":    self._abnormal_volume(),
            "Price Gap":          self._price_gap_score(),
            "RSI Emotion Spread": self._rsi_emotion_spread(),
            "Volatility Regime":  self._volatility_regime(),
            "Supply-Chain Press.":self._supply_chain_pressure(),
            "Momentum Accel.":    self._momentum_acceleration(),
            "OBV Divergence":     self._obv_divergence(),
        }

        # Equal-weight composite
        composite = float(np.mean(list(signals.values())))

        # Per-day nudge: composite maps to a small daily return adjustment.
        # Max effect: ±0.8% per day at |composite|=1, decaying exponentially.
        max_daily_nudge = 0.008     # 0.8% at full signal
        decay = np.exp(-np.log(2) / self.DECAY_HALFLIFE)
        nudge_per_day = [
            composite * max_daily_nudge * (decay ** step)
            for step in range(30)   # pre-compute up to 30 days
        ]

        return {
            "composite":     composite,
            "sub_scores":    signals,
            "nudge_per_day": nudge_per_day,
        }

    def apply(self, prices: list, sentiment_result: dict) -> list:
        """
        Apply daily sentiment nudges to a list of predicted prices.

        Parameters
        ----------
        prices           : base ML-ensemble predicted prices
        sentiment_result : output of self.score()

        Returns
        -------
        list of sentiment-adjusted prices
        """
        nudges = sentiment_result["nudge_per_day"]
        adjusted = []
        last = prices[0] if prices else 0.0
        for i, p in enumerate(prices):
            nudge  = nudges[i] if i < len(nudges) else 0.0
            adj_p  = p * (1.0 + nudge)
            adjusted.append(float(adj_p))
        return adjusted


# ══════════════════════════════════════════════════════════════════════════════
# Main Prediction Class
# ══════════════════════════════════════════════════════════════════════════════

class PricePrediction:
    """
    10-Day Price Prediction using pure NumPy ML models.

    Parameters
    ----------
    df      : OHLCV DataFrame
    horizon : int  — trading days to forecast (default 10)
    n_lags  : int  — lag features (default 10)
    """

    def __init__(self, df: pd.DataFrame, horizon: int = 10, n_lags: int = 10):
        self.df      = df.copy()
        self.horizon = horizon
        self.n_lags  = n_lags

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _next_bday():
        from pandas.tseries.offsets import BDay
        return BDay(1)

    def _future_dates(self):
        from pandas.tseries.offsets import BDay
        last = self.df.index[-1]
        return [last + BDay(i) for i in range(1, self.horizon + 1)]

    def _prepare(self):
        feat_df = _build_features(self.df, self.n_lags)
        ignore  = {"Open", "High", "Low", "Close", "Volume", "target"}
        fcols   = [c for c in feat_df.columns if c not in ignore]
        X = feat_df[fcols].values.astype(float)
        y = feat_df["target"].values.astype(float)
        return feat_df, X, y, fcols

    def _synthetic_bar(self, df_ext, price):
        next_idx = df_ext.index[-1] + self._next_bday()
        avg_vol  = float(df_ext["Volume"].iloc[-20:].mean())
        return pd.DataFrame({
            "Open":   [price * 0.999],
            "High":   [price * 1.005],
            "Low":    [price * 0.995],
            "Close":  [price],
            "Volume": [avg_vol],
        }, index=[next_idx])

    def _iterative_predict(self, model, feat_df, fcols, is_ridge: bool = False,
                            ridge_model=None) -> list:
        """
        Predict log-returns iteratively, convert to prices.
        Log-return target keeps predictions bounded.
        """
        df_ext = self.df.copy()
        prices = []
        last_p = float(self.df["Close"].iloc[-1])

        for step in range(self.horizon):
            tmp   = _build_features(df_ext, self.n_lags)
            if len(tmp) == 0:
                break
            x_row = tmp[fcols].values[-1:].astype(float)
            if is_ridge:
                log_ret = float(ridge_model.predict(x_row)[0])
            else:
                log_ret = float(model.predict(x_row)[0])

            # Clip log-return to ±5% per step to prevent runaway predictions
            log_ret = np.clip(log_ret, -0.05, 0.05)
            next_p  = last_p * np.exp(log_ret)
            prices.append(next_p)
            last_p = next_p
            df_ext = pd.concat([df_ext, self._synthetic_bar(df_ext, next_p)])

        return prices

    def _mape(self, y_true, y_pred):
        mask = y_true != 0
        if mask.sum() == 0:
            return 0.0
        return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask]))) * 100

    def _confidence_band(self, preds, sigma: float = 1.96):
        """ATR-derived CI that widens with forecast horizon."""
        atr_pct = (self.df["High"] - self.df["Low"]).rolling(14).mean().iloc[-1]
        atr_pct = atr_pct / max(self.df["Close"].iloc[-1], 1e-9)
        preds   = np.asarray(preds)
        width   = np.array([p * atr_pct * (1.0 + 0.12 * i) for i, p in enumerate(preds)])
        return (preds - sigma * width).tolist(), (preds + sigma * width).tolist()

    # ── Main ──────────────────────────────────────────────────────────────────

    def run(self, sentiment_weight: float = 0.20) -> dict:
        """
        Parameters
        ----------
        sentiment_weight : float in [0, 1]
            Fraction of the final ensemble drawn from the Sentiment Engine.
            The remaining (1 - sentiment_weight) is split among the three
            ML models.  Default = 0.20 (20%).

        Returns
        -------
        dict with keys:
            dates, linear, rf, holt, sentiment_adjusted, ensemble,
            lower_ci, upper_ci, last_price, metrics, feature_importance,
            sentiment
        """
        sentiment_weight = float(np.clip(sentiment_weight, 0.0, 1.0))
        ml_weight        = 1.0 - sentiment_weight

        feat_df, X, y, fcols = self._prepare()

        # ── 1. Ridge Regression ───────────────────────────────────────────────
        ridge  = _RidgeNumpy(alpha=10.0).fit(X, y)
        lin_preds = self._iterative_predict(None, feat_df, fcols,
                                             is_ridge=True, ridge_model=ridge)

        # ── 2. Random Forest ──────────────────────────────────────────────────
        rf = _RandomForestNumpy(n_estimators=80, max_depth=5,
                                max_features=0.7, random_state=42).fit(X, y)
        rf_preds = self._iterative_predict(rf, feat_df, fcols)

        # ── 3. Holt-Winters Exponential Smoothing ─────────────────────────────
        hw    = _HoltWinters(alpha=0.25, beta=0.08)
        close = self.df["Close"].values.astype(float)
        holt_preds = hw.fit_predict(close, self.horizon).tolist()

        # ── 4. ML sub-ensemble (Ridge 30% + RF 45% + Holt 25% of ml_weight) ──
        ml_ens = [
            0.30 * l + 0.45 * r + 0.25 * h
            for l, r, h in zip(lin_preds, rf_preds, holt_preds)
        ]

        # ── 5. Sentiment Engine ───────────────────────────────────────────────
        se      = SentimentEngine(self.df)
        sent    = se.score()
        sent_prices = se.apply(ml_ens, sent)  # sentiment-nudged version of ML ens

        # ── 6. Final Ensemble = (1-w)*ML + w*Sentiment ────────────────────────
        ens_preds = [
            ml_weight * m + sentiment_weight * s
            for m, s in zip(ml_ens, sent_prices)
        ]

        # ── Confidence band ───────────────────────────────────────────────────
        last_price = float(self.df["Close"].iloc[-1])
        lower_ci, upper_ci = self._confidence_band(ens_preds)

        # ── In-sample MAPE ────────────────────────────────────────────────────
        # In-sample: convert log-return predictions back to price for MAPE
        # True next-day prices from feat_df
        true_prices = feat_df["Close"].shift(-1).dropna().values
        n_common    = min(len(true_prices), len(X))
        base_prices = feat_df["Close"].values[:n_common]

        lin_in_prices  = base_prices * np.exp(np.clip(ridge.predict(X[:n_common]), -0.05, 0.05))
        rf_in_prices   = base_prices * np.exp(np.clip(rf.predict(X[:n_common]),    -0.05, 0.05))

        # Holt-Winters in-sample rolling 1-step-ahead
        hw_prices_pred = np.full(n_common, np.nan)
        min_warm = 20
        for i in range(min_warm, n_common):
            pred1 = hw.fit_predict(close[:i], 1)
            hw_prices_pred[i] = pred1[0]
        valid = ~np.isnan(hw_prices_pred)

        metrics = {
            "Ridge MAPE (%)":         round(self._mape(true_prices[:n_common], lin_in_prices), 2),
            "Random Forest MAPE (%)": round(self._mape(true_prices[:n_common], rf_in_prices),  2),
            "Holt-Winters MAPE (%)":  round(self._mape(true_prices[:n_common][valid],
                                                        hw_prices_pred[valid]), 2),
        }

        # ── Feature importance (RF) ───────────────────────────────────────────
        fi = pd.Series(rf.feature_importances(), index=fcols).sort_values(ascending=False)

        return {
            "dates":               self._future_dates(),
            "linear":              lin_preds,
            "rf":                  rf_preds,
            "holt":                holt_preds,
            "ml_ensemble":         ml_ens,
            "sentiment_adjusted":  sent_prices,
            "ensemble":            ens_preds,
            "lower_ci":            lower_ci,
            "upper_ci":            upper_ci,
            "last_price":          last_price,
            "sentiment_weight":    sentiment_weight,
            "sentiment":           sent,
            "metrics":            metrics,
            "feature_importance": fi,
        }
