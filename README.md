# 📈 Stock Analysis Tool

> AI-powered market intelligence platform — technical indicators, ML price prediction,
> sentiment engine, DCF valuation, portfolio risk, backtesting & screener.

[![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-red?logo=streamlit)](https://streamlit.io)
[![CI](https://github.com/giggler35/stock-analysisV1/actions/workflows/ci.yml/badge.svg)](https://github.com/giggler35/stock-analysisV1/actions)
[![GitHub Pages](https://img.shields.io/badge/GitHub%20Pages-Live-brightgreen?logo=github)](https://giggler35.github.io/stock-analysisV1/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

**[🌐 Project Page](https://giggler35.github.io/stock-analysisV1/) · [🚀 Live App](https://giggler35-stock-analysisv1.streamlit.app) · [📖 Docs](#️-configuration)**

---

## ✨ Features

| Tab | What you get |
|-----|-------------|
| 📊 **Technical** | Candlestick · SMA/EMA/VWAP · RSI · MACD · 43 indicators · Ichimoku Cloud · ADX · Signal matrix |
| 📋 **Fundamentals** | P/E · P/B · EV/EBITDA · Margins · ROE · Growth · DCF with margin-of-safety |
| 💼 **Portfolio & Risk** | Sharpe · Sortino · VaR · Drawdown analysis · Monte Carlo simulation · Stress test |
| 🏆 **Scoring & Signals** | Composite BUY / HOLD / SELL with configurable technical, fundamental & risk weights |
| ⏱️ **Backtesting** | SMA Cross · RSI Mean-Revert · MACD · Equity curve · Trade log · Strategy comparison |
| 🔍 **Screener** | Custom rule builder + preset screens (Oversold Value, High Quality, Growth Momentum) |
| 🔮 **Price Prediction** | 10-day ML forecast · Ridge · Random Forest · Holt-Winters · Sentiment Engine (configurable weight) |

---

## 🔮 Price Prediction & Sentiment Engine

The **🔮 Price Prediction** tab blends three ML models with a **Market Sentiment Engine**
that proxies news reactions and supply-chain shocks from pure OHLCV data — no external APIs needed.

```
Final Forecast = (1 − sentiment_weight) × ML Ensemble + sentiment_weight × Sentiment-Adjusted
```

| Model | Type | Default weight |
|---|---|---|
| Ridge Regression | Closed-form L2-regularised OLS | 30% of ML portion |
| Random Forest | Bootstrap-bagged NumPy trees | 45% of ML portion |
| Holt-Winters | Double exponential smoothing | 25% of ML portion |
| Sentiment Engine | 7 market-behaviour signals | Configurable 0–60% |

**Sentiment signals** (each scored −1 → +1):
`Abnormal Volume` · `Price Gap` · `RSI Emotion Spread` · `Volatility Regime` ·
`Supply-Chain Pressure` · `Momentum Acceleration` · `OBV Divergence`

> The sentiment weight slider in the UI lets you go from **0% (pure ML)** to **60% (sentiment-dominant)**.

---

## 📐 Technical Indicator Library (43 indicators)

**Standard:** SMA 20/50/200 · EMA 12/26 · VWAP · Parabolic SAR · RSI-14 · MACD · Stochastic · ROC · Bollinger Bands · ATR · Keltner Channels · OBV · CMF

**Advanced (new):** Williams %R · CCI-20 · ADX + DI± · MFI-14 · Ichimoku Cloud · VWAP Deviation · TSI · Ultimate Oscillator

All computed from raw OHLCV data — no TA-Lib or external library needed.

---

## 🚀 Deploy to Streamlit Cloud (Free · Recommended)

1. **Fork this repo** to your GitHub account
2. Go to **[share.streamlit.io](https://share.streamlit.io)** → New app → select repo → `app.py`
3. Click **Deploy** — live at `https://<your-app>.streamlit.app` in ~90 seconds

> No API keys required. Data is fetched live from Yahoo Finance.

---

## 💻 Run Locally

```bash
# 1. Clone
git clone https://github.com/giggler35/stock-analysisV1.git
cd stock-analysisV1

# 2. Install
pip install -r requirements.txt

# 3. Launch  →  http://localhost:8501
streamlit run app.py
```

---

## 🌐 GitHub Pages

The `docs/` folder contains a static landing page served via GitHub Pages.

**To enable it:**
1. Go to your repo → **Settings → Pages**
2. Set **Source** to `Deploy from a branch`
3. Set **Branch** to `main` (or `master`) and **Folder** to `/docs`
4. Save — your page is live at `https://giggler35.github.io/stock-analysisV1/`



---

## 🗂️ Project Structure

```
stock-analysisV1/
├── app.py                          # Streamlit web app (entry point)
├── main.py                         # CLI demo runner
├── requirements.txt
├── runtime.txt                     # Python version for Streamlit Cloud
├── .streamlit/config.toml          # Dark theme + server settings
├── docs/index.html                 # GitHub Pages landing page
├── .github/workflows/ci.yml        # GitHub Actions CI (lint + smoke test)
├── Stock_Analysis_Notebook.ipynb
└── stock_analysis/                 # Core Python package
    ├── config.py
    ├── prediction.py               # ML price prediction + sentiment engine
    ├── data/           fetch · cache (SQLite)
    ├── technical/      indicators (43) · matrix · signals
    ├── fundamental/    ratios · dcf · matrix
    ├── portfolio/      metrics · drawdown · montecarlo
    ├── scoring/        engine
    ├── screening/      screener · alerts
    ├── backtesting/    engine · strategies
    └── visualization/  charts · heatmaps
```

---

## 🛠️ Configuration

Edit `stock_analysis/config.py` to change defaults:

```python
# Scoring weights (must sum to 1.0)
SCORING_WEIGHTS = {
    "technical":    0.40,
    "fundamental":  0.35,
    "risk":         0.25,
}

# DCF defaults
DCF = {
    "projection_years": 5,
    "terminal_growth":  0.025,   # 2.5%
    "discount_rate":    0.10,    # 10%
    "margin_of_safety": 0.20,    # 20%
}
```

---

## ⚠️ Disclaimer

This tool is for **educational and informational purposes only**.
It does not constitute financial advice. Always do your own research before making investment decisions.

---

## 📄 License

[MIT](LICENSE) — free to use, modify, and distribute.
