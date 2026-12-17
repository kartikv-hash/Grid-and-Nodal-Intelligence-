"""PDF report for the node profitability screen (fpdf2). All text is made Latin-1 safe,
which fixes the old crash on characters such as an em dash or the >= sign."""
from __future__ import annotations

from datetime import datetime

import pandas as pd
from fpdf import FPDF

RED = (200, 16, 46)
INK = (30, 30, 30)
GREY = (120, 120, 120)

_SUBS = {"—": "-", "–": "-", "≥": ">=", "≤": "<=", "→": "->", "·": "|", "±": "+/-", "’": "'", "“": '"', "”": '"'}


def _s(x) -> str:
    t = str(x)
    for a, b in _SUBS.items():
        t = t.replace(a, b)
    return t.encode("latin-1", "replace").decode("latin-1")


def _fmt(v):
    if isinstance(v, float):
        if pd.isna(v):
            return "-"
        return f"{v:,.1f}"
    return _s(v)


def screener_pdf(table: pd.DataFrame, inputs: dict, meta: dict) -> bytes:
    pdf = FPDF(orientation="L")
    pdf.set_auto_page_break(True, margin=15)
    pdf.add_page()
    pdf.set_fill_color(26, 26, 24); pdf.rect(0, 0, 297, 24, "F")
    pdf.set_xy(12, 6); pdf.set_font("Helvetica", "B", 15); pdf.set_text_color(*RED)
    pdf.cell(0, 8, "SUNSTRIPE  |  NODE PROFITABILITY SCREEN", new_x="LMARGIN", new_y="NEXT")
    pdf.set_x(12); pdf.set_font("Helvetica", "", 8); pdf.set_text_color(170, 170, 170)
    pdf.cell(0, 5, _s(f"Generated {datetime.now():%Y-%m-%d %H:%M}  |  Confidential  |  Screening estimate, not a dispatch model"))

    pdf.set_xy(12, 30); pdf.set_text_color(*INK); pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "Scope", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    for k, v in meta.items():
        pdf.cell(0, 5, _s(f"{k}: {v}"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2); pdf.set_font("Helvetica", "B", 11); pdf.cell(0, 7, "Project assumptions", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    pdf.multi_cell(0, 5, _s("  |  ".join(f"{k.replace('_', ' ')}: {v}" for k, v in inputs.items())))

    cols = ["Node", "Days", "TB2", "TB4", "2h Revenue $/kW-yr", "2h Break-even $/kW-yr",
            "4h Revenue $/kW-yr", "4h Break-even $/kW-yr", "Best Duration", "Best Margin %", "Score", "Verdict"]
    cols = [c for c in cols if c in table.columns]
    widths = [42, 12, 15, 15, 24, 26, 24, 26, 16, 20, 14, 30][: len(cols)]
    pdf.ln(3); pdf.set_font("Helvetica", "B", 11); pdf.cell(0, 7, "Ranked nodes", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "B", 7); pdf.set_fill_color(240, 240, 240)
    for c, w in zip(cols, widths):
        pdf.cell(w, 7, _s(c.replace(" $/kW-yr", " $/kW-yr")), border=1, fill=True)
    pdf.ln()
    pdf.set_font("Helvetica", "", 7)
    for _, r in table.head(40).iterrows():
        for c, w in zip(cols, widths):
            val = _fmt(r[c])
            if c == "Verdict":
                pdf.set_text_color(*({"Profitable": (26, 106, 26), "Marginal": (184, 134, 11)}.get(val, RED)))
            pdf.cell(w, 6, val[:28], border=1)
            pdf.set_text_color(*INK)
        pdf.ln()

    pdf.ln(4); pdf.set_font("Helvetica", "I", 8); pdf.set_text_color(*GREY)
    pdf.multi_cell(0, 4, _s(
        "Method: for each day the best single charge-then-discharge cycle is found for 2h and 4h blocks "
        "(round-trip efficiency applied), averaged over all days, annualised and scaled by the capture rate. "
        "Break-even = (capex $/kWh x hours + interconnection $/kW) x capital recovery factor + fixed O&M. "
        "Profitable = revenue more than the marginal band above break-even. Perfect-foresight arbitrage overstates "
        "real bidding, which is why the capture rate is applied. Ancillary and capacity revenue are user inputs."))
    return bytes(pdf.output())
