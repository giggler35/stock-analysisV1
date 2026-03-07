"""
reports.py — Export analysis results to Excel (.xlsx) and HTML reports.
"""

import io
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict

from ..config import REPORT_DIR


class ReportExporter:
    """
    Export stock analysis results to structured Excel workbooks or HTML pages.

    Usage
    -----
    exp = ReportExporter()
    exp.to_excel({"Scores": scores_df, "Fundamentals": fund_df}, "analysis.xlsx")
    exp.to_html({"Scores": scores_df}, "report.html")
    """

    def __init__(self, output_dir: Path = REPORT_DIR):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ── Excel export ──────────────────────────────────────────────────────────

    def to_excel(
        self,
        sheets: Dict[str, pd.DataFrame],
        filename: Optional[str] = None,
        conditional_format: bool = True,
    ) -> Path:
        """
        Write multiple DataFrames to named Excel sheets.

        Parameters
        ----------
        sheets   : {sheet_name: DataFrame}
        filename : Output filename (auto-generated with timestamp if None)
        """
        if filename is None:
            ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"stock_analysis_{ts}.xlsx"

        path = self.output_dir / filename

        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            for sheet, df in sheets.items():
                if df is None or df.empty:
                    continue
                df.to_excel(writer, sheet_name=sheet[:31])   # Excel sheet name limit

                if conditional_format:
                    self._apply_excel_formatting(writer, sheet[:31], df)

        print(f"[ReportExporter] Excel saved → {path}")
        return path

    @staticmethod
    def _apply_excel_formatting(writer, sheet_name: str, df: pd.DataFrame):
        """Apply basic openpyxl formatting to the sheet."""
        try:
            from openpyxl.styles import PatternFill, Font, Alignment
            from openpyxl.utils import get_column_letter

            ws   = writer.sheets[sheet_name]
            grey = PatternFill("solid", fgColor="D9D9D9")
            bold = Font(bold=True)

            # Header row styling
            for cell in ws[1]:
                cell.font      = bold
                cell.fill      = grey
                cell.alignment = Alignment(horizontal="center")

            # Auto-size columns
            for col in ws.columns:
                max_len = max((len(str(c.value or "")) for c in col), default=10)
                ws.column_dimensions[col[0].column_letter].width = min(max_len + 4, 40)
        except Exception:
            pass   # non-fatal; formatting is nice-to-have

    # ── HTML report ───────────────────────────────────────────────────────────

    def to_html(
        self,
        sections: Dict[str, pd.DataFrame],
        filename: Optional[str] = None,
        title: str = "Stock Analysis Report",
    ) -> Path:
        """
        Generate a styled HTML report with multiple tables.

        Parameters
        ----------
        sections : {section_title: DataFrame}
        """
        if filename is None:
            ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"stock_report_{ts}.html"

        path = self.output_dir / filename
        now  = datetime.now().strftime("%B %d, %Y %H:%M")

        css = """
        <style>
        body  { font-family: 'Segoe UI', Arial, sans-serif; background: #1a1a2e; color: #eee; margin: 40px; }
        h1    { color: #00d4ff; border-bottom: 2px solid #00d4ff; padding-bottom: 8px; }
        h2    { color: #7fb3d3; margin-top: 40px; }
        table { border-collapse: collapse; width: 100%; margin-bottom: 24px; font-size: 13px; }
        th    { background: #16213e; color: #00d4ff; padding: 8px 12px; text-align: center; }
        td    { padding: 6px 12px; border-bottom: 1px solid #2a2a4a; text-align: right; }
        tr:hover td { background: #0f3460; }
        .buy  { color: #26a69a; font-weight: bold; }
        .sell { color: #ef5350; font-weight: bold; }
        .hold { color: #FFD700; }
        .footer { margin-top: 50px; color: #666; font-size: 11px; }
        </style>
        """

        def _df_to_html(df: pd.DataFrame) -> str:
            html = df.to_html(classes="data-table", border=0, justify="right")
            # Colour-code BUY / HOLD / SELL
            html = html.replace(">BUY<",  ' class="buy">BUY<')
            html = html.replace(">SELL<", ' class="sell">SELL<')
            html = html.replace(">HOLD<", ' class="hold">HOLD<')
            return html

        body = f"<h1>{title}</h1><p>Generated: {now}</p>\n"
        for sec_title, df in sections.items():
            if df is None or df.empty:
                continue
            body += f"<h2>{sec_title}</h2>\n{_df_to_html(df)}\n"

        body += '<p class="footer">Generated by Stock Analysis Tool · yfinance data</p>'

        html_doc = f"<!DOCTYPE html><html><head><meta charset='utf-8'>{css}</head><body>{body}</body></html>"
        path.write_text(html_doc, encoding="utf-8")
        print(f"[ReportExporter] HTML saved → {path}")
        return path

    # ── Plotly figures to HTML ────────────────────────────────────────────────

    @staticmethod
    def plotly_to_html(fig, filename: str, output_dir: Path = REPORT_DIR) -> Path:
        """Save a Plotly figure as a standalone interactive HTML file."""
        path = Path(output_dir) / filename
        fig.write_html(str(path))
        print(f"[ReportExporter] Plotly HTML saved → {path}")
        return path

    # ── Convenience: full analysis bundle ────────────────────────────────────

    def full_report(
        self,
        scores: Optional[pd.DataFrame] = None,
        technical_matrix: Optional[pd.DataFrame] = None,
        fundamental_matrix: Optional[pd.DataFrame] = None,
        dcf_table: Optional[pd.DataFrame] = None,
        portfolio_summary: Optional[pd.Series] = None,
    ) -> Path:
        """
        Bundle all analysis DataFrames into a single Excel workbook.
        """
        sheets = {}
        if scores             is not None: sheets["Scores & Signals"]    = scores
        if technical_matrix   is not None: sheets["Technical Matrix"]    = technical_matrix
        if fundamental_matrix is not None: sheets["Fundamental Matrix"]  = fundamental_matrix
        if dcf_table          is not None: sheets["DCF Valuation"]       = dcf_table
        if portfolio_summary  is not None: sheets["Portfolio Metrics"]   = portfolio_summary.to_frame()

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        return self.to_excel(sheets, filename=f"full_analysis_{ts}.xlsx")
