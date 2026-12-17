"""SunStripe · Nodal Intelligence (standalone).

Flow: pick a site -> nearby substations -> click one -> its ERCOT nodes, prices and
2h / 4h BESS profitability appear straight away. Or screen every substation around the site at once.

Prices come from the ERCOT Public API. Credentials live in Streamlit secrets:
  ERCOT_USERNAME, ERCOT_PASSWORD, ERCOT_SUBSCRIPTION_KEY
"""
from __future__ import annotations

import glob
import io
import os
from datetime import date, timedelta

import folium
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit_folium import st_folium

import analytics as an
import grid_search as gs
from ercot_api import ENDPOINTS, ErcotAPIError, ErcotClient, ErcotCredentials, to_hourly_prices

st.set_page_config(page_title="SunStripe · Nodal Intelligence", page_icon="S",
                   layout="wide", initial_sidebar_state="expanded")

# ════════════════════════════════════════════════════════════════════
# Style
# ════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700&family=DM+Sans:wght@300;400;500;600&family=DM+Mono:wght@400;500&display=swap');
:root{--bg:#fff;--bg2:#f7f7f5;--bg3:#f0efec;--border:#e2e0db;--border2:#d0cdc6;--red:#c8102e;--red-light:#f5e6e9;
--red-mid:#e8b4bc;--red-dark:#8b0b1f;--ink:#1a1a18;--ink2:#3d3d38;--ink3:#6b6b64;--ink4:#9b9b92;--gold:#b8860b;--gold-lt:#f5f0e0;--green:#1a6a1a;}
html,body,[data-testid="stAppViewContainer"],[data-testid="stMain"]{background:var(--bg)!important;color:var(--ink)!important;font-family:'DM Sans',sans-serif!important;}
[data-testid="stSidebar"]{background:var(--ink)!important;border-right:3px solid var(--red)!important;}
[data-testid="stSidebar"] *{color:rgba(255,255,255,.85)!important;}
[data-testid="stSidebar"] input{color:#1a1a18!important;}
.page-header{border-bottom:2px solid var(--ink);padding-bottom:16px;margin-bottom:24px;position:relative;display:flex;align-items:flex-end;justify-content:space-between;}
.page-header::after{content:'';position:absolute;bottom:-2px;left:0;width:60px;height:2px;background:var(--red);}
.page-header .tag{font-family:'DM Mono',monospace;font-size:11px;color:var(--red);letter-spacing:.12em;text-transform:uppercase;margin-bottom:8px;font-weight:500;}
.page-header h1{font-family:'Playfair Display',serif;font-size:32px;font-weight:700;color:var(--ink);margin:0;line-height:1.1;}
.page-header h1 span{color:var(--red);}
.page-header .ph-right{font-family:'DM Mono',monospace;font-size:10px;color:var(--ink4);text-align:right;letter-spacing:.08em;text-transform:uppercase;}
.section-label{font-family:'DM Mono',monospace;font-size:10px;color:var(--ink3);letter-spacing:.18em;text-transform:uppercase;margin:24px 0 12px;display:flex;align-items:center;gap:12px;font-weight:500;}
.section-label::after{content:'';flex:1;height:1px;background:var(--border);}
.step-badge{display:inline-flex;align-items:center;justify-content:center;width:22px;height:22px;border-radius:50%;background:var(--red);color:#fff;font-size:11px;font-weight:600;}
.ercot-card{background:var(--bg2);border:1px solid var(--border);border-left:4px solid var(--ink);border-radius:2px;padding:16px 20px;margin-bottom:14px;}
.ercot-card h3{font-family:'Playfair Display',serif;font-size:16px;font-weight:600;color:var(--ink);margin:0 0 12px;}
.dg{display:flex;flex-wrap:wrap;gap:18px;margin-bottom:10px;}
.dl{font-family:'DM Mono',monospace;font-size:9px;color:var(--ink4);letter-spacing:.14em;text-transform:uppercase;}
.dv{font-size:13px;font-weight:500;color:var(--ink2);margin-top:3px;}
.tag-row{display:flex;flex-wrap:wrap;gap:5px;margin-top:6px;}
.tg{display:inline-block;padding:3px 9px;border-radius:2px;font-family:'DM Mono',monospace;font-size:10px;border:1px solid var(--border2);background:var(--bg3);color:var(--ink2);}
.tg-bus{background:var(--red-light);border-color:var(--red-mid);color:var(--red-dark);}
.tg-zone{background:#e8f0fe;border-color:#a8c0f0;color:#1a3a7a;}
.tg-hub{background:var(--gold-lt);border-color:#d4a820;color:var(--gold);font-weight:600;}
.kv{display:inline-block;padding:2px 9px;border-radius:2px;font-family:'DM Mono',monospace;font-size:11px;font-weight:600;margin-right:4px;}
.kv-345{color:var(--red-dark);background:var(--red-light);border:1px solid var(--red-mid);}
.kv-230{color:#7a5a00;background:var(--gold-lt);border:1px solid #d4a820;}
.kv-138{color:#1a4a1a;background:#e8f5e8;border:1px solid #90c890;}
.kv-115{color:#1a3a7a;background:#e8f0fe;border:1px solid #a8c0f0;}
.kv-69,.kv-34{color:var(--ink2);background:var(--bg3);border:1px solid var(--border2);}
.placeholder{text-align:center;padding:44px 20px;background:var(--bg2);border:1px solid var(--border);border-radius:2px;}
.placeholder .t{font-family:'Playfair Display',serif;font-size:16px;font-weight:600;color:var(--ink2);margin-bottom:6px;}
.placeholder .s{font-size:13px;color:var(--ink4);line-height:1.6;}
.note{background:var(--bg3);border-left:4px solid #1a3a7a;border-radius:2px;padding:10px 16px;margin:6px 0 14px;font-size:13px;color:var(--ink2);}
.verdict{display:inline-block;padding:3px 10px;border-radius:2px;font-family:'DM Mono',monospace;font-size:11px;font-weight:600;}
.v-p{background:#e8f5e8;color:#1a6a1a;border:1px solid #90c890;}
.v-m{background:var(--gold-lt);color:var(--gold);border:1px solid #d4a820;}
.v-n{background:var(--red-light);color:var(--red-dark);border:1px solid var(--red-mid);}
[data-testid="stMetric"]{background:var(--bg2)!important;border:1px solid var(--border)!important;border-top:3px solid var(--red)!important;border-radius:2px!important;padding:14px 16px!important;}
[data-testid="stMetricLabel"]{font-family:'DM Mono',monospace!important;font-size:10px!important;color:var(--ink4)!important;text-transform:uppercase!important;letter-spacing:.12em!important;}
[data-testid="stMetricValue"]{font-family:'Playfair Display',serif!important;color:var(--ink)!important;font-size:24px!important;font-weight:700!important;}
.stButton button,.stDownloadButton button{border-radius:2px!important;font-weight:500!important;}
button[kind="primary"]{background:var(--red)!important;border:1px solid var(--red)!important;color:#fff!important;}
button[kind="primary"]:hover{background:var(--red-dark)!important;}
.stTabs [aria-selected="true"]{color:var(--red)!important;border-bottom:2px solid var(--red)!important;}
</style>
""", unsafe_allow_html=True)

PLOT = dict(paper_bgcolor="#ffffff", plot_bgcolor="#f7f7f5",
            font=dict(family="DM Sans", color="#3d3d38", size=11),
            margin=dict(l=55, r=20, t=50, b=45),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
VERDICT_COLOR = {"Profitable": "#1a6a1a", "Marginal": "#b8860b", "Not profitable": "#c8102e",
                 "Insufficient data": "#9b9b92"}


def header(tag, title_html, right=""):
    st.markdown(f'<div class="page-header"><div><div class="tag">{tag}</div><h1>{title_html}</h1></div>'
                f'<div class="ph-right">{right}</div></div>', unsafe_allow_html=True)


def section(text):
    st.markdown(f'<div class="section-label">{text}</div>', unsafe_allow_html=True)


def placeholder(title, sub):
    st.markdown(f'<div class="placeholder"><div class="t">{title}</div><div class="s">{sub}</div></div>',
                unsafe_allow_html=True)


def kv_cls(kv):
    try:
        v = float(kv)
    except Exception:
        return "kv-34"
    for lim, c in [(345, "kv-345"), (230, "kv-230"), (138, "kv-138"), (115, "kv-115"), (69, "kv-69")]:
        if v >= lim:
            return c
    return "kv-34"


def csv_bytes(df):
    return df.to_csv(index=False).encode()


# ════════════════════════════════════════════════════════════════════
# ERCOT settlement points file
# ════════════════════════════════════════════════════════════════════
SP_RENAME = {"ELECTRICAL_BUS": "Bus", "NODE_NAME": "Node", "PSSE_BUS_NAME": "PSSE Name",
             "VOLTAGE_LEVEL": "kV", "SUBSTATION": "Substation", "SETTLEMENT_LOAD_ZONE": "Zone",
             "RESOURCE_NODE": "Resource Node", "HUB_BUS_NAME": "Hub Bus", "HUB": "Hub",
             "PSSE_BUS_NUMBER": "PSSE #"}


@st.cache_data(show_spinner="Loading ERCOT settlement points...")
def load_settlement_points(src) -> pd.DataFrame:
    d = pd.read_csv(io.BytesIO(src) if isinstance(src, bytes) else src, dtype=str).fillna("")
    d.columns = [c.strip() for c in d.columns]
    d = d.rename(columns=SP_RENAME)
    for c in SP_RENAME.values():
        if c not in d.columns:
            d[c] = ""
    for c in ["Bus", "Substation", "Resource Node", "Hub", "Zone"]:
        d[c] = d[c].str.strip()
    d["kV_num"] = pd.to_numeric(d["kV"], errors="coerce")
    return d


@st.cache_data(show_spinner=False)
def ercot_index(d: pd.DataFrame):
    return gs.build_index(d)


def get_sp():
    files = sorted(glob.glob("Settlement_Points_*.csv"), key=os.path.getmtime)
    if files:
        return load_settlement_points(files[-1]), os.path.basename(files[-1])
    up = st.session_state.get("sp_upload_bytes")
    if up:
        return load_settlement_points(up), "uploaded file"
    return None, None


# ════════════════════════════════════════════════════════════════════
# ERCOT API
# ════════════════════════════════════════════════════════════════════
def _secret(k):
    try:
        return str(st.secrets.get(k, "") or "")
    except Exception:
        return ""


def get_creds() -> ErcotCredentials:
    s = st.session_state
    return ErcotCredentials(
        username=s.get("ercot_user") or _secret("ERCOT_USERNAME"),
        password=s.get("ercot_pw") or _secret("ERCOT_PASSWORD"),
        subscription_key=s.get("ercot_key") or _secret("ERCOT_SUBSCRIPTION_KEY"),
    )


@st.cache_resource(show_spinner=False)
def get_client(username: str, password: str, key: str) -> ErcotClient:
    return ErcotClient(ErcotCredentials(username, password, key))


def client() -> ErcotClient:
    c = get_creds()
    return get_client(c.username, c.password, c.subscription_key)


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def fetch_node_prices(_client: ErcotClient, kind: str, node: str, d_from: str, d_to: str) -> pd.DataFrame:
    return to_hourly_prices(_client.fetch(kind, node, d_from, d_to), node)




# ════════════════════════════════════════════════════════════════════
# Session state
# ════════════════════════════════════════════════════════════════════
for k, v in {"search": None, "sel_osm": None, "area_screen": False,
             "lat_input": 31.5, "lon_input": -97.5}.items():
    st.session_state.setdefault(k, v)


def render_ercot_card(name: str, g: pd.DataFrame):
    kvs = sorted({k for k in g["kV"] if k}, key=lambda x: -float(x))
    zones = sorted(set(g["Zone"]) - {""})
    hubs = sorted(set(g["Hub"]) - {""})
    rns = sorted(set(g["Resource Node"]) - {""})
    buses = g["Bus"].tolist()
    t = lambda items, cls="": "".join(f'<span class="tg {cls}">{x}</span>' for x in items)
    st.markdown(f"""<div class="ercot-card"><h3>{name}</h3>
      <div class="dg">
        <div><div class="dl">Buses</div><div class="dv" style="color:#c8102e;font-weight:700">{len(buses)}</div></div>
        <div><div class="dl">Voltage</div><div class="dv">{''.join(f'<span class="kv {kv_cls(k)}">{k} kV</span>' for k in kvs)}</div></div>
        <div><div class="dl">Load zone</div><div class="dv">{t(zones, 'tg-zone') or '-'}</div></div>
        <div><div class="dl">Hub bus of</div><div class="dv">{t(hubs, 'tg-hub') or '-'}</div></div>
        <div><div class="dl">Resource nodes</div><div class="dv" style="color:#c8102e;font-weight:700">{len(rns)}</div></div>
      </div>
      <div class="dl">Resource nodes</div><div class="tag-row">{t(rns[:20]) or '<span class="dv">None: bus LMPs are used instead</span>'}</div>
      <div class="dl" style="margin-top:10px">Electrical buses</div><div class="tag-row">{t(buses[:30], 'tg-bus')}{' +' + str(len(buses) - 30) if len(buses) > 30 else ''}</div>
    </div>""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════
# Sidebar
# ════════════════════════════════════════════════════════════════════
sp, sp_name = get_sp()
with st.sidebar:
    st.markdown("""<div style="padding:20px 8px 8px">
      <div style="font-family:'DM Mono',monospace;font-size:9px;color:rgba(255,255,255,.4);letter-spacing:.18em;text-transform:uppercase;margin-bottom:8px">Energy Intelligence</div>
      <div style="font-family:'Playfair Display',serif;font-size:22px;font-weight:700;color:#fff">SunStripe</div>
      <div style="font-size:12px;color:rgba(255,255,255,.5)">Nodal Intelligence</div>
      <div style="margin-top:12px;height:1px;background:rgba(200,16,46,.6)"></div></div>""", unsafe_allow_html=True)

    page = st.radio("Page", ["Infrastructure Map", "Node & Hub Selector", "Live LMP Dashboard",
                             "Bus Lookup", "Substation Lookup", "Browse All"], label_visibility="collapsed")

    st.markdown("---")
    with st.expander("Project assumptions"):
        st.caption("Your project's numbers, used for break-even. Not market data.")
        capex = st.number_input("Installed capex ($/kWh)", 50.0, 2000.0, 300.0, 10.0, key="a_capex")
        ic = st.number_input("Interconnection ($/kW)", 0.0, 2000.0, 0.0, 10.0, key="a_ic")
        fom = st.number_input("Fixed O&M ($/kW-yr)", 0.0, 100.0, 10.0, 1.0, key="a_fom")
        rate = st.number_input("Discount rate (%)", 0.0, 25.0, 8.0, 0.5, key="a_rate") / 100
        life = st.number_input("Life (years)", 5, 40, 15, 1, key="a_life")
        eff = st.number_input("Round-trip efficiency (%)", 50.0, 100.0, 85.0, 1.0, key="a_eff") / 100
        capture = st.number_input("Capture rate (%)", 10.0, 100.0, 75.0, 5.0, key="a_cap") / 100
        as_rev = st.number_input("Ancillary revenue ($/kW-yr)", 0.0, 300.0, 0.0, 5.0, key="a_as")
        band = st.number_input("Marginal band (± %)", 0.0, 50.0, 15.0, 1.0, key="a_band") / 100
        months = st.selectbox("Price history", [3, 6, 12, 24], index=2, key="a_months",
                              format_func=lambda m: f"Last {m} months")
    P = an.ProjectInputs(capex, ic, fom, rate, int(life), eff, capture, as_rev, 0.0, band)

    creds = get_creds()
    st.markdown(f"**ERCOT API:** {'connected' if creds.complete else 'not configured'}")
    if not creds.complete:
        with st.expander("API credentials", expanded=True):
            st.caption("Best kept in Streamlit secrets. Values typed here last only for this session.")
            st.text_input("Username (API Explorer email)", key="ercot_user")
            st.text_input("Password", type="password", key="ercot_pw")
            st.text_input("Subscription key (Primary key)", type="password", key="ercot_key")
    if st.button("Test connection", use_container_width=True):
        try:
            st.success(client().test_connection())
        except ErcotAPIError as e:
            st.error(str(e))

    st.markdown("---")
    if sp is None:
        st.warning("No Settlement_Points_*.csv in the repo.")
        f = st.file_uploader("ERCOT Settlement Points CSV", type=["csv"])
        if f:
            st.session_state.sp_upload_bytes = f.getvalue()
            st.rerun()
    else:
        st.caption(f"Settlement points: {sp_name} · {len(sp):,} points · "
                   f"{sp['Substation'].nunique():,} substations")


def need_sp():
    if sp is None:
        placeholder("ERCOT settlement points file needed",
                    "Add Settlement_Points_*.csv to the repo next to app.py.")
        st.stop()


# ════════════════════════════════════════════════════════════════════
# Automatic price loading + analysis
# ════════════════════════════════════════════════════════════════════
def load_prices(points: list[dict], hub: str):
    """Fetch DAM prices for every point plus the hub. Cached, so revisiting a substation is instant."""
    if not get_creds().complete:
        st.warning("Add your ERCOT API credentials (Streamlit secrets or the sidebar) to load prices.")
        return None, []
    d_to = date.today()
    d_from = d_to - timedelta(days=int(30.4 * st.session_state.get("a_months", 12)))
    jobs = [(p["kind"], p["node"]) for p in points]
    if hub not in {n for _, n in jobs}:
        jobs.append(("dam_spp", hub))
    bar = st.progress(0.0, text="Loading prices from ERCOT...")
    frames, errors = [], []
    for i, (kind, node) in enumerate(jobs):
        bar.progress(i / len(jobs), text=f"Loading {node} ({i + 1}/{len(jobs)})")
        try:
            dfp = fetch_node_prices(client(), kind, node, str(d_from), str(d_to))
            if dfp.empty:
                errors.append(f"{node}: ERCOT returned no prices")
            else:
                frames.append(dfp)
        except ErcotAPIError as e:
            errors.append(f"{node}: {e}")
            if "403" in str(e) or "sign-in" in str(e).lower() or "missing" in str(e).lower():
                break
    bar.empty()
    return (pd.concat(frames, ignore_index=True) if frames else None), errors


def render_results(prices: pd.DataFrame, points: list[dict], hub: str, key: str, title: str):
    info = {p["node"]: p for p in points}
    dist = {n: p["distance_mi"] for n, p in info.items() if p.get("distance_mi") is not None}
    table, detail = an.screen_nodes(prices, P, hub=hub if hub in set(prices["node"]) else None,
                                    min_days=30, distances=dist)
    table.insert(1, "Substation", table["Node"].map(lambda n: info.get(n, {}).get("substation", "Reference hub" if n == hub else "")))
    table.insert(2, "Type", table["Node"].map(lambda n: info.get(n, {}).get("type", "Hub")))

    section(title)
    vc = table["Verdict"].value_counts()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Nodes", len(table))
    k2.metric("Profitable", int(vc.get("Profitable", 0)))
    k3.metric("Marginal", int(vc.get("Marginal", 0)))
    k4.metric("Not profitable", int(vc.get("Not profitable", 0)))

    show = ["Node", "Substation", "Type", "Verdict", "Score", "Best Duration", "Best Margin %",
            "2h Revenue $/kW-yr", "2h Break-even $/kW-yr", "4h Revenue $/kW-yr", "4h Break-even $/kW-yr",
            "TB2", "TB4", "4h Charge HE", "4h Discharge HE", "% Hours <= $0", "Basis Avg $/MWh",
            "Spread Trend %/yr", "Distance mi", "Days"]
    show = [c for c in show if c in table.columns]
    money = st.column_config.NumberColumn(format="$%.1f")
    pct = st.column_config.NumberColumn(format="%.1f%%")
    st.dataframe(table[show], use_container_width=True, hide_index=True, column_config={
        "Best Margin %": pct, "% Hours <= $0": pct, "Spread Trend %/yr": pct,
        "TB2": money, "TB4": money, "2h Revenue $/kW-yr": money, "4h Revenue $/kW-yr": money,
        "2h Break-even $/kW-yr": money, "4h Break-even $/kW-yr": money, "Basis Avg $/MWh": money,
        "Score": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f")})

    ok = table[table["Days"] > 0]
    if len(ok) > 1:
        fig = go.Figure()
        for h, col in [(2, "#1a3a7a"), (4, "#c8102e")]:
            fig.add_bar(x=ok["Node"], y=ok[f"{h}h Revenue $/kW-yr"], name=f"{h}h revenue", marker_color=col)
            fig.add_scatter(x=ok["Node"], y=ok[f"{h}h Break-even $/kW-yr"], mode="markers", name=f"{h}h break-even",
                            marker=dict(symbol="line-ew-open", size=26, color=col, line=dict(width=3)))
        fig.update_layout(**PLOT, barmode="group", height=360, yaxis_title="$/kW-yr",
                          title="Revenue vs break-even (bar above the tick = profitable)")
        st.plotly_chart(fig, use_container_width=True, key=f"{key}_bars")

    nodes_ok = [n for n in table["Node"] if detail[n].get("Days", 0) > 0]
    if not nodes_ok:
        return
    nsel = st.selectbox("Node detail", nodes_ok, key=f"{key}_node") if len(nodes_ok) > 1 else nodes_ok[0]
    m = detail[nsel]
    badge = {"Profitable": "v-p", "Marginal": "v-m"}.get(m["Verdict"], "v-n")
    st.markdown(f'<span class="verdict {badge}">{m["Verdict"].upper()}</span>&nbsp; <b>{nsel}</b> · best as '
                f'<b>{m["Best Duration"]}</b> · {m["Best Margin %"]:+.1f}% vs break-even · score {m["Score"]}',
                unsafe_allow_html=True)
    q1, q2, q3, q4, q5 = st.columns(5)
    q1.metric("2h revenue", f"${m['2h Revenue $/kW-yr']:.0f}/kW-yr", f"break-even ${m['2h Break-even $/kW-yr']:.0f}",
              delta_color="off")
    q2.metric("4h revenue", f"${m['4h Revenue $/kW-yr']:.0f}/kW-yr", f"break-even ${m['4h Break-even $/kW-yr']:.0f}",
              delta_color="off")
    q3.metric("4h spread (TB4)", f"${m['TB4']:.0f}/MWh")
    q4.metric("Hours 3-4 add", f"${m.get('Hours 3-4 add $/MW-day', 0):.0f}/MW-day")
    q5.metric("Hours ≤ $0", f"{m['% Hours <= $0']:.1f}%")

    dur = 4 if m["Best Duration"] == "4h" else 2
    g = prices[prices["node"] == nsel]
    prof = an.hourly_profile(g)
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        for lab, he, col in [("Charge", m[f"{dur}h Charge HE"], "rgba(26,106,26,.13)"),
                             ("Discharge", m[f"{dur}h Discharge HE"], "rgba(200,16,46,.11)")]:
            fig.add_vrect(x0=he - 0.5, x1=he + dur - 0.5, fillcolor=col, line_width=0,
                          annotation_text=f"{lab} {dur}h", annotation_position="top left")
        fig.add_scatter(x=prof["HE"], y=prof["P90"], line=dict(width=0), showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=prof["HE"], y=prof["P10"], fill="tonexty", fillcolor="rgba(26,58,122,.10)",
                        line=dict(width=0), name="P10 to P90")
        fig.add_scatter(x=prof["HE"], y=prof["Mean"], name="Average", line=dict(color="#c8102e", width=2.5))
        fig.update_layout(**PLOT, height=360, title=f"24-hour price profile · {dur}h strategy",
                          xaxis=dict(title="Hour ending", dtick=2, range=[0.5, 24.5]), yaxis_title="$/MWh")
        st.plotly_chart(fig, use_container_width=True, key=f"{key}_prof")
    with c2:
        daily = m[f"_{dur}h_daily"]
        mon = daily.resample("MS").mean()
        fig3 = go.Figure(go.Bar(x=mon.index.strftime("%b %y"), y=mon.values, marker_color="#1a3a7a"))
        fig3.update_layout(**PLOT, height=360, title=f"{dur}h arbitrage by month (avg $/MW-day)", yaxis_title="$/MW-day")
        st.plotly_chart(fig3, use_container_width=True, key=f"{key}_mon")

    with st.expander("Congestion vs hub · curtailment · how the verdict works"):
        if hub in set(prices["node"]) and prices["node"].nunique() > 1:
            st.markdown(f"**Basis vs {hub}** (node − hub; negative = export side of congestion)")
            st.dataframe(an.congestion_vs_hub(prices, hub), use_container_width=True, hide_index=True)
        st.markdown("**Curtailment risk** (share of hours at or below $0)")
        st.dataframe(an.curtailment_risk(prices), use_container_width=True, hide_index=True)
        st.markdown(f"""
Each day the best charge-then-discharge cycle is found for 2 and 4 consecutive hours, with
{P.efficiency:.0%} round-trip efficiency. Revenue = average daily value × 365 × {P.capture_rate:.0%} capture rate
+ ancillary. Break-even = (capex × hours + interconnection) × capital recovery factor + O&M.
Profitable if revenue beats break-even by more than {P.marginal_band:.0%}; Marginal within ±{P.marginal_band:.0%}.
Change the numbers under **Project assumptions** in the sidebar.""")

    d1, d2 = st.columns(2)
    d1.download_button("Download results (CSV)", csv_bytes(table), f"{key}_nodes.csv", "text/csv", key=f"{key}_csv")
    try:
        from pdf_report import screener_pdf
        meta = {"Scope": title, "Reference hub": hub,
                "Price period": f"{prices['datetime'].min():%Y-%m-%d} to {prices['datetime'].max():%Y-%m-%d}"}
        d2.download_button("Download PDF report", screener_pdf(table, an.inputs_dict(P), meta),
                           f"sunstripe_{key}_{date.today():%Y%m%d}.pdf", "application/pdf", key=f"{key}_pdf")
    except Exception as e:
        d2.caption(f"PDF unavailable: {e}")


def analyze(points: list[dict], key: str, title: str):
    if not points:
        st.info("No ERCOT pricing points found for this selection.")
        return
    zones = [p["zone"] for p in points if p.get("zone")]
    hub = gs.ZONE_TO_HUB.get(pd.Series(zones).mode().iloc[0], "HB_NORTH") if zones else "HB_NORTH"
    prices, errors = load_prices(points, hub)
    for e in errors:
        st.warning(e)
    if prices is not None:
        render_results(prices, points, hub, key, title)


# ════════════════════════════════════════════════════════════════════
# PAGE 1 · Infrastructure Map
# ════════════════════════════════════════════════════════════════════
if page == "Infrastructure Map":
    header("Infrastructure · OSM + ERCOT", "Substation <span>Search</span>",
           "Pick a site · click a substation<br>see its nodes and profitability")
    need_sp()

    c1, c2 = st.columns([5, 1])
    with c2:
        st.write("")
        locate = st.button("Locate", use_container_width=True)
    with c1:
        q = st.text_input("Address, city, county or 'lat, lon'", key="geo_q")
    if locate and q.strip():
        try:
            r = gs.geocode(q.strip())
            if r:
                st.session_state.lat_input, st.session_state.lon_input = r[0], r[1]
                st.success(f"Located: {r[2]}")
            else:
                st.warning("Location not found.")
        except Exception as e:
            st.warning(f"Geocoding error: {e}")

    a, b, c, d = st.columns(4)
    lat = a.number_input("Latitude", min_value=25.0, max_value=37.0, step=0.001, format="%.5f", key="lat_input")
    lon = b.number_input("Longitude", min_value=-107.0, max_value=-93.0, step=0.001, format="%.5f", key="lon_input")
    radius = c.selectbox("Radius (miles)", [5, 10, 15, 25, 35, 50], index=3)
    min_kv = d.selectbox("Minimum kV (unknown kept)", [0, 69, 115, 138, 230, 345], index=3)

    if st.button("Search substations", type="primary"):
        with st.spinner(f"Searching {radius} mi..."):
            els, err = gs.search_substations(lat, lon, radius)
        if err:
            st.error(err)
        st.session_state.search = {"els": els, "lat": lat, "lon": lon, "radius": radius}
        st.session_state.sel_osm = None
        st.session_state.area_screen = False

    res = st.session_state.search
    if not res:
        placeholder("No search yet", "Enter a site, set the radius and click Search substations.")
        st.stop()

    els = [e for e in res["els"] if e["volt_kv"] is None or e["volt_kv"] >= min_kv]
    sel_id = (st.session_state.sel_osm or {}).get("osm_id")
    m1, m2, m3 = st.columns(3)
    m1.metric("Substations", len(els))
    m2.metric("≥ 230 kV", sum(1 for e in els if (e["volt_kv"] or 0) >= 230))
    m3.metric("Nearest", f"{els[0]['dist_mi']:.1f} mi" if els else "-")

    fmap = folium.Map(location=[res["lat"], res["lon"]], zoom_start=10, tiles="CartoDB positron")
    for lyr in ("power_medium", "power_high"):
        folium.TileLayer(f"https://tiles.openinframap.org/{lyr}/{{z}}/{{x}}/{{y}}.png", attr="© OpenInfraMap",
                         name=lyr.replace("_", " ").title(), overlay=True, opacity=0.8).add_to(fmap)
    folium.Circle([res["lat"], res["lon"]], radius=res["radius"] * 1609.34, color="#c8102e",
                  weight=1, fill=False, dash_array="6 4").add_to(fmap)
    folium.Marker([res["lat"], res["lon"]], tooltip="Site", icon=folium.Icon(color="red", icon="star")).add_to(fmap)
    for e in els:
        v = e["volt_kv"]
        col = "#8b0b1f" if (v or 0) >= 345 else "#b8860b" if (v or 0) >= 230 else "#1a3a7a"
        is_sel = e["osm_id"] == sel_id
        folium.CircleMarker([e["lat"], e["lon"]], radius=11 if is_sel else 7, color="#00a86b" if is_sel else col,
                            weight=3 if is_sel else 1, fill=True, fill_color=col, fill_opacity=0.85,
                            tooltip=f"{e['name'] or 'Unnamed'} · {f'{v:.0f} kV' if v else '? kV'} · {e['dist_mi']:.1f} mi"
                            ).add_to(fmap)
    folium.LayerControl(collapsed=True).add_to(fmap)
    out = st_folium(fmap, key="map", use_container_width=True, height=470, returned_objects=["last_object_clicked"])
    st.caption("Click a substation on the map, or press Inspect in the list, to analyse it.")

    clicked = (out or {}).get("last_object_clicked") if isinstance(out, dict) else None
    if clicked and els:
        near = min(els, key=lambda e: (e["lat"] - clicked["lat"]) ** 2 + (e["lon"] - clicked["lng"]) ** 2)
        if (near["lat"] - clicked["lat"]) ** 2 + (near["lon"] - clicked["lng"]) ** 2 < 1e-6 and near["osm_id"] != sel_id:
            st.session_state.sel_osm = near
            st.session_state.area_screen = False
            st.rerun()

    # ---- screen every substation around the site
    if st.button("Screen all nearby substations for profitability", type="primary"):
        st.session_state.area_screen = True
        st.session_state.sel_osm = None

    if st.session_state.area_screen:
        idx = ercot_index(sp)
        points, seen = [], set()
        for e in [e for e in els if e["name"]]:
            mt = gs.match_to_ercot(idx, e["name"], e["volt_kv"], limit=1)
            if mt and mt[0]["confidence"] in ("HIGH", "MED") and mt[0]["substation"] not in seen:
                seen.add(mt[0]["substation"])
                pts = gs.candidates_for_substations(sp, [mt[0]["substation"]], e["name"], e["dist_mi"])
                points.extend(pts[:3])
            if len(seen) >= 12:
                break
        st.caption(f"Matched {len(seen)} nearby substations to ERCOT (nearest 12, HIGH/MED confidence): "
                   + ", ".join(sorted(seen)))
        analyze(points, "area", f"Screened nodes within {res['radius']} miles")
        st.stop()

    # ---- substation list with Inspect buttons
    section("Nearby substations")
    for e in els[:40]:
        v = e["volt_kv"]
        is_sel = e["osm_id"] == sel_id
        c1, c2, c3, c4 = st.columns([4, 1, 1, 1])
        c1.markdown(f"{'▶ ' if is_sel else ''}**{e['name'] or 'Unnamed'}**"
                    f"<span style='color:#9b9b92;font-size:12px'>  {e['operator']}</span>", unsafe_allow_html=True)
        c2.markdown(f'<span class="kv {kv_cls(v)}">{f"{v:.0f} kV" if v else "? kV"}</span>', unsafe_allow_html=True)
        c3.markdown(f"{e['dist_mi']:.1f} mi")
        if c4.button("Inspect", key=f"ins_{e['osm_id']}", use_container_width=True, disabled=not e["name"]):
            st.session_state.sel_osm = e
            st.rerun()

    sel = st.session_state.sel_osm
    if not sel:
        st.stop()
    st.markdown("---")
    v = sel["volt_kv"]
    st.markdown(f"### {sel['name']}  ·  {f'{v:.0f} kV' if v else '? kV'}  ·  {sel['dist_mi']:.1f} mi from site")
    matches = gs.match_to_ercot(ercot_index(sp), sel["name"], v)
    if not matches:
        st.warning(f"No ERCOT substation name looks like **{sel['name']}**. Try Substation Lookup.")
        st.stop()
    choice = st.selectbox("ERCOT match (by name and voltage; ERCOT publishes no coordinates)", matches,
                          format_func=lambda m: f"{m['substation']}  ·  confidence {m['confidence']}",
                          key=f"match_{sel['osm_id']}")
    g = sp[sp["Substation"] == choice["substation"]]
    render_ercot_card(choice["substation"], g)
    points = gs.candidates_for_substations(sp, [choice["substation"]], sel["name"], sel["dist_mi"])
    analyze(points, f"sub_{choice['substation']}", f"{choice['substation']} · price & profitability")


# ════════════════════════════════════════════════════════════════════
# PAGE 2 · Node & Hub Selector
# ════════════════════════════════════════════════════════════════════
elif page == "Node & Hub Selector":
    header("Settlement points", "Node & Hub <span>Selector</span>",
           "Pick substations<br>see their profitability")
    need_sp()
    c1, c2, c3 = st.columns([3, 1, 1])
    kv_sel = c2.selectbox("Voltage", ["All", "345", "230", "138", "115", "69"], index=0)
    zone_sel = c3.selectbox("Load zone", ["All"] + sorted(set(sp["Zone"]) - {""}))
    f = sp.copy()
    if kv_sel != "All":
        f = f[f["kV"] == kv_sel]
    if zone_sel != "All":
        f = f[f["Zone"] == zone_sel]
    subs = c1.multiselect("Substations", sorted(f["Substation"].unique()),
                          placeholder=f"Choose from {f['Substation'].nunique():,} substations")
    if not subs:
        placeholder("Select substations", "Their nodes, prices and 2h / 4h profitability load automatically.")
        st.stop()
    for s_ in subs:
        render_ercot_card(s_, sp[sp["Substation"] == s_])
    analyze(gs.candidates_for_substations(sp, subs, "Selector"), "selector", "Price & profitability")


# ════════════════════════════════════════════════════════════════════
# PAGE 3 · Live LMP Dashboard (existing file, if present)
# ════════════════════════════════════════════════════════════════════
elif page == "Live LMP Dashboard":
    try:
        from ercot_lmp_live import render_live_lmp_page
        render_live_lmp_page()
    except ModuleNotFoundError:
        header("Live", "Live LMP <span>Dashboard</span>")
        st.info("ercot_lmp_live.py is not in the repo. Keep your existing file beside app.py to use this page.")


# ════════════════════════════════════════════════════════════════════
# PAGES 4-6 · Lookups
# ════════════════════════════════════════════════════════════════════
elif page == "Bus Lookup":
    header("Electrical bus · PSSE", "Bus <span>Lookup</span>")
    need_sp()
    c1, c2 = st.columns([3, 1])
    qb = c1.text_input("Bus or PSSE name", placeholder="e.g. CAMPBELLSW, BUCKRA")
    zb = c2.selectbox("Zone", ["All"] + sorted(set(sp["Zone"]) - {""}))
    if qb.strip():
        qq = qb.strip().upper()
        mask = sp["Bus"].str.upper().str.contains(qq, regex=False) | sp["PSSE Name"].str.upper().str.contains(qq, regex=False)
        if zb != "All":
            mask &= sp["Zone"] == zb
        r = sp[mask]
        st.markdown(f"**{len(r):,}** results")
        cols = ["Bus", "PSSE Name", "kV", "Substation", "Zone", "Resource Node", "Hub", "PSSE #"]
        st.dataframe(r[cols], use_container_width=True, hide_index=True)
        if len(r):
            st.download_button("Download CSV", csv_bytes(r[cols]), f"bus_{qq}.csv", "text/csv")
    else:
        placeholder("Search a bus", "Type part of a bus or PSSE name.")

elif page == "Substation Lookup":
    header("ERCOT substation registry", "Substation <span>Lookup</span>")
    need_sp()
    qs = st.text_input("Substation name", placeholder="e.g. CAMPBELL, LOOKOUT")
    if qs.strip():
        qq = qs.strip().upper()
        r = sp[sp["Substation"].str.upper().str.contains(qq, regex=False)]
        names = list(r["Substation"].unique())
        st.markdown(f"**{len(names):,}** substations")
        if names:
            pick = st.selectbox("Substation", names)
            render_ercot_card(pick, sp[sp["Substation"] == pick])
            analyze(gs.candidates_for_substations(sp, [pick], "Lookup"), f"lk_{pick}", f"{pick} · price & profitability")
    else:
        placeholder("Search a substation", "Type part of a substation name.")

elif page == "Browse All":
    header(f"Full dataset · {len(sp) if sp is not None else 0:,} points", "Browse <span>All</span>")
    need_sp()
    c1, c2, c3, c4 = st.columns([3, 1, 1, 1])
    bq = c1.text_input("Search", placeholder="Bus, PSSE name, substation")
    bz = c2.selectbox("Zone", ["All"] + sorted(set(sp["Zone"]) - {""}))
    bk = c3.selectbox("kV", ["All"] + sorted({k for k in sp["kV"] if k}, key=lambda x: -float(x)))
    bt = c4.selectbox("Type", ["All", "Resource nodes", "Hub buses"])
    f = sp
    if bq.strip():
        qq = bq.strip().upper()
        f = f[f["Bus"].str.upper().str.contains(qq, regex=False) | f["PSSE Name"].str.upper().str.contains(qq, regex=False)
              | f["Substation"].str.upper().str.contains(qq, regex=False)]
    if bz != "All":
        f = f[f["Zone"] == bz]
    if bk != "All":
        f = f[f["kV"] == bk]
    if bt == "Resource nodes":
        f = f[f["Resource Node"] != ""]
    elif bt == "Hub buses":
        f = f[f["Hub"] != ""]
    m1, m2, m3 = st.columns(3)
    m1.metric("Records", f"{len(f):,}"); m2.metric("Substations", f"{f['Substation'].nunique():,}")
    m3.metric("Resource nodes", f"{(f['Resource Node'] != '').sum():,}")
    cols = ["Bus", "PSSE Name", "kV", "Substation", "Zone", "Resource Node", "Hub", "PSSE #"]
    st.dataframe(f[cols], use_container_width=True, hide_index=True, height=500)
    st.download_button("Download CSV", csv_bytes(f[cols]), "ercot_browse.csv", "text/csv")
