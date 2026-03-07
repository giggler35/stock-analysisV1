"""
main.py — Stock Analysis Tool · Quick-start entry point.

Run this file directly for a full demo analysis:
    python main.py

Or import individual modules for custom workflows:
    from stock_analysis.data      import fetch_ohlcv
    from stock_analysis.technical import TechnicalIndicators
    ...
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
from stock_analysis.data         import fetch_multiple, get_close_matrix
from stock_analysis.technical    import TechnicalIndicators, TechnicalMatrix
from stock_analysis.fundamental  import FundamentalMatrix, DCFModel
from stock_analysis.portfolio    import PortfolioMetrics, MonteCarlo, DrawdownAnalysis
from stock_analysis.scoring      import ScoringEngine
from stock_analysis.screening    import Screener, AlertManager
from stock_analysis.backtesting  import Backtest, SMACrossStrategy, RSIMeanRevertStrategy, MACDStrategy
from stock_analysis.visualization import ChartBuilder, HeatmapBuilder, ReportExporter


# ── Configuration ─────────────────────────────────────────────────────────────

TICKERS  = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"]
PERIOD   = "2y"
WEIGHTS  = {"AAPL": 0.25, "MSFT": 0.25, "GOOGL": 0.20, "AMZN": 0.15, "NVDA": 0.15}


def run_analysis():
    print("=" * 65)
    print("  Stock Analysis Tool — Full Demo")
    print("=" * 65)

    # ── 1. Fetch data ──────────────────────────────────────────────────────
    print("\n[1/8] Fetching OHLCV data …")
    data        = fetch_multiple(TICKERS, period=PERIOD)
    close_mat   = get_close_matrix(TICKERS, period=PERIOD)
    print(f"      Loaded {len(data)} tickers  |  {len(close_mat)} trading days")

    # ── 2. Technical Analysis ──────────────────────────────────────────────
    print("\n[2/8] Running technical analysis …")
    tm          = TechnicalMatrix(data)
    tech_matrix = tm.signal_matrix()
    tech_summary= tm.summary()
    print(tech_summary.to_string())

    # ── 3. Fundamental Analysis ────────────────────────────────────────────
    print("\n[3/8] Fetching fundamental data …")
    fm          = FundamentalMatrix(TICKERS)
    val_matrix  = fm.valuation_matrix()
    dcf_table   = fm.dcf_comparison()
    print("\nValuation Matrix:")
    print(val_matrix.to_string())
    if not dcf_table.empty:
        print("\nDCF Comparison:")
        print(dcf_table.to_string())

    # ── 4. Portfolio Metrics ───────────────────────────────────────────────
    print("\n[4/8] Computing portfolio metrics …")
    pm          = PortfolioMetrics(close_mat, weights=WEIGHTS)
    port_summary= pm.summary()
    corr        = pm.correlation_matrix()
    print(port_summary.to_string())

    # ── 5. Monte Carlo ─────────────────────────────────────────────────────
    print("\n[5/8] Running Monte Carlo simulation (1,000 paths) …")
    mc     = MonteCarlo(pm.port_ret, initial_value=100_000)
    mc_res = mc.run()
    print(mc_res.summary().to_string())

    # ── 6. Scoring & Ranking ───────────────────────────────────────────────
    print("\n[6/8] Scoring & ranking tickers …")
    engine = ScoringEngine(data)
    scores = engine.score_all()
    print(scores.to_string())

    # ── 7. Backtesting ─────────────────────────────────────────────────────
    print("\n[7/8] Backtesting strategies on AAPL …")
    aapl_df = data["AAPL"]
    bt_results = Backtest.compare(
        aapl_df,
        strategies=[SMACrossStrategy(20, 50), RSIMeanRevertStrategy(), MACDStrategy()],
        ticker="AAPL",
    )
    print(bt_results.to_string())

    # ── 8. Export Reports ──────────────────────────────────────────────────
    print("\n[8/8] Exporting reports …")
    exp   = ReportExporter()
    excel = exp.full_report(
        scores            = scores,
        technical_matrix  = tech_summary,
        fundamental_matrix= val_matrix,
        dcf_table         = dcf_table,
        portfolio_summary = port_summary,
    )
    html  = exp.to_html({
        "Scores & Signals":    scores,
        "Technical Summary":   tech_summary,
        "Valuation Matrix":    val_matrix,
        "DCF Valuation":       dcf_table,
        "Backtest Comparison": bt_results,
    })

    print(f"\n  Excel → {excel}")
    print(f"  HTML  → {html}")
    print("\n  Charts: use ChartBuilder() in a Jupyter notebook for interactive charts.")
    print("\n" + "=" * 65)
    print("  Analysis complete!")
    print("=" * 65)


if __name__ == "__main__":
    run_analysis()
