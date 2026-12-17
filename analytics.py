"""Node profitability engine for BESS projects.

Everything works on a tidy hourly table: node, datetime (hour beginning), price ($/MWh).

Main ideas (and the bugs they replace in the old code):
  * The battery strategy is solved FOR EACH DAY, then averaged. Averaging the 24-hour profile
    first flattens the peaks and valleys and understates the spread.
  * A 2-hour battery charges for 2 consecutive hours and discharges for 2 consecutive hours
    later the same day (the old "±1 hr" window was really 3 hours). Same for 4 hours.
  * Round-trip efficiency is applied: to deliver H MWh you buy H / efficiency MWh.
  * A node is "profitable" when expected revenue ($/kW-yr) beats the yearly cost of the project
    (capital recovery + fixed O&M), not when a spread crosses an arbitrary threshold.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd


# ════════════════════════════════════════════════════════════════════
# Inputs
# ════════════════════════════════════════════════════════════════════
@dataclass
class ProjectInputs:
    capex_per_kwh: float = 300.0        # all-in installed cost, $/kWh (user input, not a market figure)
    interconnection_per_kw: float = 0.0 # gen-tie + network upgrades, $/kW
    fixed_om_per_kw_yr: float = 10.0    # $/kW-yr
    discount_rate: float = 0.08
    life_years: int = 15
    efficiency: float = 0.85            # round-trip
    capture_rate: float = 0.75          # share of perfect-foresight arbitrage achieved in real bidding
    ancillary_per_kw_yr: float = 0.0    # AS revenue assumption, $/kW-yr
    capacity_per_kw_yr: float = 0.0     # capacity / RA revenue, $/kW-yr (ERCOT: 0, energy-only)
    marginal_band: float = 0.15         # ±15% around break-even = "Marginal"


SCORE_WEIGHTS = {            # editable defaults, sum to 100
    "margin": 40,            # revenue above break-even
    "stability": 15,         # bad-day (P10) daily revenue vs typical (P50)
    "concentration": 10,     # how much revenue comes from the top 10% of days
    "trend": 10,             # spread growing or shrinking
    "basis": 10,             # node vs hub stability
    "distance": 10,          # distance from the site (if known)
    "coverage": 5,           # how much price history we have
}


def crf(rate: float, years: int) -> float:
    if rate <= 0:
        return 1.0 / years
    return rate * (1 + rate) ** years / ((1 + rate) ** years - 1)


def required_revenue(hours: float, p: ProjectInputs) -> float:
    """Break-even revenue in $/kW-yr for a battery of `hours` duration."""
    capex_kw = p.capex_per_kwh * hours + p.interconnection_per_kw
    return capex_kw * crf(p.discount_rate, p.life_years) + p.fixed_om_per_kw_yr


# ════════════════════════════════════════════════════════════════════
# Daily matrix and dispatch
# ════════════════════════════════════════════════════════════════════
def daily_matrix(prices: pd.DataFrame) -> pd.DataFrame:
    """One node -> DataFrame (index=date, columns=hour 0..23). Days with fewer than 22 hours are
    dropped; small gaps (e.g. DST) are filled by interpolation."""
    d = prices.copy()
    d["date"] = d["datetime"].dt.date
    d["hour"] = d["datetime"].dt.hour
    m = d.pivot_table(index="date", columns="hour", values="price", aggfunc="mean")
    m = m.reindex(columns=range(24))
    m = m[m.notna().sum(axis=1) >= 22]
    m = m.interpolate(axis=1, limit_direction="both")
    return m


def best_daily_cycle(mat: np.ndarray, hours: int, eff: float):
    """Best single charge-then-discharge cycle per day.

    mat: (days, 24). Charge block = `hours` consecutive hours, discharge block = `hours`
    consecutive hours starting after charging ends. Value per MW of power:
        sum(discharge prices) - sum(charge prices) / eff
    Returns (value $/MW-day clipped at 0, charge start hour, discharge start hour)."""
    n_days = mat.shape[0]
    if n_days == 0 or hours * 2 > 24:
        return np.zeros(0), np.zeros(0, int), np.zeros(0, int)
    csum = np.concatenate([np.zeros((n_days, 1)), np.cumsum(mat, axis=1)], axis=1)
    block = csum[:, hours:] - csum[:, :-hours]                # (days, 25-hours): block starting at i
    n_starts = block.shape[1]
    run_min = np.minimum.accumulate(block, axis=1)
    run_arg = np.zeros_like(block, dtype=int)
    for i in range(1, n_starts):                                # index of running minimum
        better = block[:, i] < run_min[:, i - 1]
        run_arg[:, i] = np.where(better, i, run_arg[:, i - 1])
    best_val = np.full(n_days, -np.inf); best_c = np.zeros(n_days, int); best_d = np.zeros(n_days, int)
    for d in range(hours, n_starts):
        val = block[:, d] - run_min[:, d - hours] / eff
        upd = val > best_val
        best_val = np.where(upd, val, best_val)
        best_c = np.where(upd, run_arg[:, d - hours], best_c)
        best_d = np.where(upd, d, best_d)
    return np.clip(best_val, 0, None), best_c, best_d


def tb_spread(mat: np.ndarray, hours: int) -> np.ndarray:
    """TBx: mean of top x hours minus mean of bottom x hours, per day (order ignored)."""
    s = np.sort(mat, axis=1)
    return s[:, -hours:].mean(axis=1) - s[:, :hours].mean(axis=1)


# ════════════════════════════════════════════════════════════════════
# Node metrics
# ════════════════════════════════════════════════════════════════════
def node_metrics(prices: pd.DataFrame, p: ProjectInputs, hub_prices: pd.DataFrame | None = None,
                 durations=(2, 4)) -> dict:
    """All screening metrics for one node."""
    node = str(prices["node"].iloc[0]) if len(prices) else "?"
    mat_df = daily_matrix(prices)
    mat = mat_df.to_numpy(dtype=float)
    out = {"Node": node, "Days": int(len(mat_df))}
    if len(mat_df) == 0:
        return out

    allp = prices["price"]
    out.update({
        "Avg LMP": allp.mean(),
        "Price Std": allp.std(),
        "% Hours <= $0": (allp <= 0).mean() * 100,
        "Max LMP": allp.max(),
        "Min LMP": allp.min(),
    })
    span_days = (prices["datetime"].max() - prices["datetime"].min()).days + 1
    out["Coverage %"] = len(mat_df) / max(span_days, 1) * 100

    for h in durations:
        val, c, d = best_daily_cycle(mat, h, p.efficiency)
        tb = tb_spread(mat, h)
        mean_day = float(val.mean())
        kw_yr = mean_day * 365 * p.capture_rate / 1000
        out[f"TB{h}"] = float(tb.mean())
        out[f"{h}h $/MW-day"] = mean_day
        out[f"{h}h P50 $/MW-day"] = float(np.percentile(val, 50))
        out[f"{h}h P10 $/MW-day"] = float(np.percentile(val, 10))
        out[f"{h}h Arbitrage $/kW-yr"] = kw_yr
        out[f"{h}h Charge HE"] = int(pd.Series(c).mode().iloc[0]) + 1          # hour ending of first charge hour
        out[f"{h}h Discharge HE"] = int(pd.Series(d).mode().iloc[0]) + 1
        rev = kw_yr + p.ancillary_per_kw_yr + p.capacity_per_kw_yr
        req = required_revenue(h, p)
        out[f"{h}h Revenue $/kW-yr"] = rev
        out[f"{h}h Break-even $/kW-yr"] = req
        out[f"{h}h Margin %"] = (rev - req) / req * 100 if req else np.nan
        out[f"{h}h Net $/kW-yr"] = rev - req
        if len(val) and val.sum() > 0:
            top = np.sort(val)[-max(1, len(val) // 10):]
            out[f"{h}h Top-10% Day Share %"] = top.sum() / val.sum() * 100
        else:
            out[f"{h}h Top-10% Day Share %"] = np.nan
        out[f"_{h}h_daily"] = pd.Series(val, index=pd.to_datetime(mat_df.index))

    # value of hours 3-4 compared with the first 2
    if 2 in durations and 4 in durations:
        out["Hours 3-4 add $/MW-day"] = out["4h $/MW-day"] - out["2h $/MW-day"]

    # trend: slope of monthly mean daily 4h value, % per year
    h_trend = 4 if 4 in durations else durations[0]
    daily = out[f"_{h_trend}h_daily"]
    monthly = daily.resample("MS").mean().dropna()
    if len(monthly) >= 4 and monthly.mean() > 0:
        x = np.arange(len(monthly))
        slope = np.polyfit(x, monthly.to_numpy(), 1)[0]
        out["Spread Trend %/yr"] = slope * 12 / monthly.mean() * 100
    else:
        out["Spread Trend %/yr"] = np.nan

    # basis vs hub
    if hub_prices is not None and len(hub_prices):
        j = prices.merge(hub_prices[["datetime", "price"]].rename(columns={"price": "hub"}),
                         on="datetime", how="inner")
        if len(j):
            b = j["price"] - j["hub"]
            out["Basis Avg $/MWh"] = b.mean()
            out["Basis Std $/MWh"] = b.std()
            out["% Hours |Basis| > $10"] = (b.abs() > 10).mean() * 100

    # best duration
    best_h = max(durations, key=lambda h: out[f"{h}h Net $/kW-yr"])
    out["Best Duration"] = f"{best_h}h"
    out["Best Margin %"] = out[f"{best_h}h Margin %"]
    out["Verdict"] = verdict(out["Best Margin %"], p.marginal_band)
    return out


def verdict(margin_pct: float, band: float) -> str:
    if margin_pct is None or np.isnan(margin_pct):
        return "Insufficient data"
    if margin_pct > band * 100:
        return "Profitable"
    if margin_pct >= -band * 100:
        return "Marginal"
    return "Not profitable"


def _clip01(x):
    return float(min(1.0, max(0.0, x)))


def screening_score(m: dict, weights: dict = SCORE_WEIGHTS) -> float:
    """0-100. Components with no data are dropped and the weights renormalised."""
    parts = {}
    h = m.get("Best Duration", "4h")[:-1]
    if "Best Margin %" in m and not pd.isna(m["Best Margin %"]):
        parts["margin"] = _clip01((m["Best Margin %"] + 50) / 100)       # -50% -> 0, +50% -> 1
    p10, p50 = m.get(f"{h}h P10 $/MW-day"), m.get(f"{h}h P50 $/MW-day")
    if p50:
        parts["stability"] = _clip01(p10 / p50)
    share = m.get(f"{h}h Top-10% Day Share %")
    if share is not None and not pd.isna(share):
        parts["concentration"] = _clip01((60 - share) / 50)              # 10% share -> 1, 60% -> 0
    tr = m.get("Spread Trend %/yr")
    if tr is not None and not pd.isna(tr):
        parts["trend"] = _clip01((tr + 30) / 60)                         # -30%/yr -> 0, +30%/yr -> 1
    bs = m.get("Basis Std $/MWh")
    if bs is not None and not pd.isna(bs):
        parts["basis"] = _clip01(1 - bs / 40)
    dist = m.get("Distance mi")
    if dist is not None and not pd.isna(dist):
        parts["distance"] = _clip01(1 - dist / 25)
    days = m.get("Days", 0)
    parts["coverage"] = _clip01(days / 365)
    tot_w = sum(weights[k] for k in parts)
    if not tot_w:
        return 0.0
    return round(sum(parts[k] * weights[k] for k in parts) / tot_w * 100, 1)


def screen_nodes(prices: pd.DataFrame, p: ProjectInputs, hub: str | None = None,
                 min_days: int = 30, distances: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Run the screener over every node in `prices`. Returns (ranked table, {node: metrics})."""
    hub_df = prices[prices["node"] == hub] if hub else None
    rows, detail = [], {}
    for node, g in prices.groupby("node"):
        m = node_metrics(g, p, hub_df if (hub and node != hub) else None)
        if distances and node in distances:
            m["Distance mi"] = distances[node]
        if m.get("Days", 0) < min_days:
            m["Verdict"] = "Insufficient data"
        m["Score"] = screening_score(m) if m.get("Days", 0) else 0.0
        detail[node] = m
        rows.append({k: v for k, v in m.items() if not k.startswith("_")})
    table = pd.DataFrame(rows)
    if len(table):
        order = {"Profitable": 0, "Marginal": 1, "Not profitable": 2, "Insufficient data": 3}
        table["_o"] = table["Verdict"].map(order).fillna(4)
        table = table.sort_values(["_o", "Score"], ascending=[True, False]).drop(columns="_o")
    return table.reset_index(drop=True), detail


# ════════════════════════════════════════════════════════════════════
# Deep-dive modules (fixed versions of the old ones)
# ════════════════════════════════════════════════════════════════════
def congestion_vs_hub(prices: pd.DataFrame, hub: str, threshold: float = 10.0) -> pd.DataFrame:
    """Basis = node - hub. Negative basis: node sits on the export (generation) side of congestion."""
    pv = prices.pivot_table(index="datetime", columns="node", values="price", aggfunc="mean")
    if hub not in pv.columns:
        raise ValueError(f"Hub {hub} is not in the loaded prices. Load the hub too.")
    rows = []
    for node in pv.columns:
        if node == hub:
            continue
        b = (pv[node] - pv[hub]).dropna()
        if b.empty:
            continue
        css = b.abs().mean()
        rows.append({
            "Node": node, "Hub": hub, "Avg Basis $/MWh": b.mean(), "Mean |Basis| $/MWh": css,
            "Max |Basis| $/MWh": b.abs().max(), "% Congested Hours": (b.abs() > threshold).mean() * 100,
            "Hours Node < Hub": int((b < -threshold).sum()), "Hours Node > Hub": int((b > threshold).sum()),
            "Congestion Risk": "HIGH" if css > 10 else "MEDIUM" if css > 3 else "LOW",
        })
    return pd.DataFrame(rows).sort_values("Mean |Basis| $/MWh", ascending=False) if rows else pd.DataFrame()


def curtailment_risk(prices: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for node, g in prices.groupby("node"):
        p = g.sort_values("datetime")["price"]
        le0 = p <= 0
        events = int((le0 & ~le0.shift(fill_value=False)).sum())   # runs of consecutive <= $0 hours
        cpi = le0.mean() * 100
        rows.append({
            "Node": node, "Hours": len(p), "CPI % (LMP <= 0)": cpi,
            "Negative Hours": int((p < 0).sum()), "< -$20 Hours": int((p < -20).sum()),
            "<= $0 Events": events, "Avg LMP": p.mean(), "P5 LMP": p.quantile(0.05),
            "Avg Price When <= 0": p[le0].mean() if le0.any() else 0.0,
            "Curtailment Risk": "HIGH" if cpi > 20 else "MEDIUM" if cpi > 5 else "LOW",
        })
    return pd.DataFrame(rows).sort_values("CPI % (LMP <= 0)", ascending=False) if rows else pd.DataFrame()


def ftr_pairs(prices: pd.DataFrame, top: int = 50) -> pd.DataFrame:
    """Hourly value of a source -> sink path = sink price - source price (before auction cost)."""
    pv = prices.pivot_table(index="datetime", columns="node", values="price", aggfunc="mean")
    cols = list(pv.columns)
    rows = []
    for src in cols:
        for snk in cols:
            if src == snk:
                continue
            v = (pv[snk] - pv[src]).dropna()
            if v.empty:
                continue
            rows.append({"Source": src, "Sink": snk, "Avg Value $/MWh": v.mean(),
                         "P90 Value $/MWh": v.quantile(0.9), "Win Rate %": (v > 0).mean() * 100,
                         "Hours": len(v)})
    df = pd.DataFrame(rows)
    return df.sort_values("Avg Value $/MWh", ascending=False).head(top) if len(df) else df


def hourly_profile(prices: pd.DataFrame) -> pd.DataFrame:
    d = prices.copy()
    d["HE"] = d["datetime"].dt.hour + 1
    return d.groupby("HE")["price"].agg(["mean", "median", lambda s: s.quantile(0.1),
                                         lambda s: s.quantile(0.9)]).set_axis(
        ["Mean", "Median", "P10", "P90"], axis=1).reset_index()


def inputs_dict(p: ProjectInputs) -> dict:
    return asdict(p)
