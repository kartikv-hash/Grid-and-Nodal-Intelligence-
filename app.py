"""SunStripe · Nodal Intelligence (standalone).

Pages
  1. Infrastructure Map       find substations near a site (OpenStreetMap), match them to ERCOT
  2. Node & Hub Selector      pick ERCOT substations and send their pricing points to the screener
  3. Node Profitability       fetch prices (ERCOT API or upload), run 2h / 4h BESS strategy per day,
                              compare with break-even, rank nodes: Profitable / Marginal / Not profitable
  4. Bus / Substation lookup, Browse All

ERCOT API credentials come from Streamlit secrets (see .streamlit/secrets.toml.example):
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
from lmp_io import read_any, tidy_prices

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
for k, v in {"cands": [], "screen_prices": None, "screen_result": None, "search": None,
             "lat_input": 31.5, "lon_input": -97.5}.items():
    st.session_state.setdefault(k, v)


def add_candidates(items: list[dict]) -> int:
    have = {c["node"] for c in st.session_state.cands}
    new = [c for c in items if c["node"] not in have]
    st.session_state.cands.extend(new)
    return len(new)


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
      <div class="dl">Resource nodes (settlement points)</div><div class="tag-row">{t(rns[:20]) or '<span class="dv">None, buses will be priced instead</span>'}</div>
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

    page = st.radio("Page", ["Infrastructure Map", "Node & Hub Selector", "Node Profitability Screener",
                             "Live LMP Dashboard", "Bus Lookup", "Substation Lookup", "Browse All"],
                    label_visibility="collapsed")

    st.markdown("---")
    creds = get_creds()
    st.markdown(f"**ERCOT API:** {'credentials set' if creds.complete else 'not configured'}")
    with st.expander("API credentials", expanded=not creds.complete):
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
        f = st.file_uploader("Upload ERCOT Settlement Points CSV", type=["csv"])
        if f:
            st.session_state.sp_upload_bytes = f.getvalue()
            st.rerun()
    else:
        st.caption(f"Settlement points: {sp_name}")
        st.markdown(f"Points **{len(sp):,}** · Substations **{sp['Substation'].nunique():,}** · "
                    f"Resource nodes **{(sp['Resource Node'] != '').sum():,}**")
    st.markdown(f"Screener queue: **{len(st.session_state.cands)}** points")


def need_sp():
    if sp is None:
        placeholder("ERCOT settlement points file needed",
                    "Add Settlement_Points_*.csv to the repo, or upload it in the sidebar.")
        st.stop()


# ════════════════════════════════════════════════════════════════════
# PAGE 1 · Infrastructure Map
# ════════════════════════════════════════════════════════════════════
if page == "Infrastructure Map":
    header("Infrastructure · OSM + ERCOT", "Substation <span>Search</span>",
           "Find substations near a site<br>and send them to the screener")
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

    res = st.session_state.search
    if not res:
        placeholder("No search yet", "Enter a location, set the radius and click Search substations.")
        st.stop()

    els = [e for e in res["els"] if e["volt_kv"] is None or e["volt_kv"] >= min_kv]
    m1, m2, m3 = st.columns(3)
    m1.metric("Substations", len(els))
    m2.metric("≥ 230 kV", sum(1 for e in els if (e["volt_kv"] or 0) >= 230))
    m3.metric("Nearest", f"{els[0]['dist_mi']:.1f} mi" if els else "-")

    fmap = folium.Map(location=[res["lat"], res["lon"]], zoom_start=10, tiles="CartoDB positron")
    for lyr in ("power_medium", "power_high"):      # same OpenInfraMap layers as the previous version
        folium.TileLayer(f"https://tiles.openinframap.org/{lyr}/{{z}}/{{x}}/{{y}}.png", attr="© OpenInfraMap",
                         name=lyr.replace("_", " ").title(), overlay=True, opacity=0.8).add_to(fmap)
    folium.Circle([res["lat"], res["lon"]], radius=res["radius"] * 1609.34, color="#c8102e",
                  weight=1, fill=False, dash_array="6 4").add_to(fmap)
    folium.Marker([res["lat"], res["lon"]], tooltip="Site",
                  icon=folium.Icon(color="red", icon="star")).add_to(fmap)
    for e in els:
        v = e["volt_kv"]
        col = "#8b0b1f" if (v or 0) >= 345 else "#b8860b" if (v or 0) >= 230 else "#1a3a7a"
        folium.CircleMarker([e["lat"], e["lon"]], radius=7, color=col, fill=True, fill_color=col,
                            fill_opacity=0.8,
                            tooltip=f"{e['name'] or 'Unnamed'} · {f'{v:.0f} kV' if v else '? kV'} · {e['dist_mi']:.1f} mi"
                            ).add_to(fmap)
    folium.LayerControl(collapsed=True).add_to(fmap)
    st_folium(fmap, key="map", use_container_width=True, height=470, returned_objects=[])

    section("Found substations")
    tbl = pd.DataFrame([{"Name": e["name"] or "Unnamed", "kV": e["volt_kv"], "Operator": e["operator"],
                         "Distance mi": e["dist_mi"], "Lat": e["lat"], "Lon": e["lon"]} for e in els])
    st.dataframe(tbl, use_container_width=True, height=min(320, 40 + 35 * len(tbl)))

    named = [e for e in els if e["name"]]
    if not named:
        st.info("None of the substations found have a name in OpenStreetMap, so they can't be matched to ERCOT. "
                "Use the Node & Hub Selector instead.")
        st.stop()

    section("Match to ERCOT")
    pick = st.selectbox("Substation to inspect", range(len(named)),
                        format_func=lambda i: f"{named[i]['name']} · "
                                              f"{(str(int(named[i]['volt_kv'])) + ' kV') if named[i]['volt_kv'] else '? kV'} · "
                                              f"{named[i]['dist_mi']:.1f} mi")
    sel = named[pick]
    matches = gs.match_to_ercot(ercot_index(sp), sel["name"], sel["volt_kv"])
    if not matches:
        st.warning(f"No ERCOT substation name looks like **{sel['name']}**. Try the Substation Lookup page.")
        st.stop()
    st.markdown('<div class="note">ERCOT\'s settlement point file has no coordinates, so the match is by name '
                'and voltage only. Check the match before relying on it.</div>', unsafe_allow_html=True)
    choice = st.selectbox("ERCOT match", matches,
                          format_func=lambda m: f"{m['substation']}  ·  confidence {m['confidence']} (score {m['score']})")
    g = sp[sp["Substation"] == choice["substation"]]
    render_ercot_card(choice["substation"], g)
    st.dataframe(g[["Bus", "kV", "Zone", "Resource Node", "Hub", "PSSE Name", "PSSE #"]]
                 .sort_values("kV", ascending=False), use_container_width=True, hide_index=True)
    items = gs.candidates_for_substations(sp, [choice["substation"]], f"Map: {sel['name']}", sel["dist_mi"])
    if st.button(f"Add {len(items)} pricing point(s) to the screener", type="primary"):
        n = add_candidates(items)
        st.success(f"Added {n} new point(s). Open Node Profitability Screener.")


# ════════════════════════════════════════════════════════════════════
# PAGE 2 · Node & Hub Selector
# ════════════════════════════════════════════════════════════════════
elif page == "Node & Hub Selector":
    header("Settlement points", "Node & Hub <span>Selector</span>",
           "Pick substations<br>and queue them for screening")
    need_sp()
    c1, c2, c3 = st.columns([3, 1, 1])
    kv_sel = c2.selectbox("Voltage", ["All", "345", "230", "138", "115", "69"], index=0)
    zones = ["All"] + sorted(set(sp["Zone"]) - {""})
    zone_sel = c3.selectbox("Load zone", zones)
    f = sp.copy()
    if kv_sel != "All":
        f = f[f["kV"] == kv_sel]
    if zone_sel != "All":
        f = f[f["Zone"] == zone_sel]
    subs = c1.multiselect("Substations", sorted(f["Substation"].unique()),
                          placeholder=f"Choose from {f['Substation'].nunique():,} substations")
    if not subs:
        placeholder("Select substations", "Their resource nodes (or buses) will be queued for the profitability screen.")
        st.stop()
    for s_ in subs:
        render_ercot_card(s_, sp[sp["Substation"] == s_])
    items = gs.candidates_for_substations(sp, subs, "Selector")
    st.dataframe(pd.DataFrame(items)[["node", "type", "substation", "zone"]], use_container_width=True, hide_index=True)
    if st.button(f"Add {len(items)} pricing point(s) to the screener", type="primary"):
        st.success(f"Added {add_candidates(items)} new point(s).")


# ════════════════════════════════════════════════════════════════════
# PAGE 3 · Node Profitability Screener
# ════════════════════════════════════════════════════════════════════
elif page == "Node Profitability Screener":
    header("BESS · 2h / 4h strategy · break-even", "Node Profitability <span>Screener</span>",
           "Which nodes make money<br>for this project?")

    # ---------------- Step 1: candidates
    st.markdown('<div class="section-label"><span class="step-badge">1</span> Nodes to screen</div>',
                unsafe_allow_html=True)
    c1, c2, c3 = st.columns([3, 2, 1])
    manual = c1.text_input("Add settlement points or buses (comma separated)",
                           placeholder="e.g. HB_WEST, LZ_WEST, a resource node name")
    kind_lbl = {k: v[2] for k, v in ENDPOINTS.items()}
    manual_kind = c2.selectbox("Price report", ["dam_spp", "dam_bus_lmp"], format_func=kind_lbl.get)
    c3.write("")
    if c3.button("Add", use_container_width=True) and manual.strip():
        names = [x.strip().upper() for x in manual.split(",") if x.strip()]
        add_candidates([{"node": n, "kind": manual_kind, "type": "Manual", "substation": "", "zone": "",
                         "source": "Manual", "distance_mi": None} for n in names])

    if st.session_state.cands:
        cdf = pd.DataFrame(st.session_state.cands)
        cdf.insert(0, "include", True)
        edited = st.data_editor(cdf[["include", "node", "kind", "type", "substation", "zone", "distance_mi", "source"]],
                                use_container_width=True, hide_index=True, key="cand_editor",
                                column_config={"kind": st.column_config.SelectboxColumn(
                                    "report", options=list(ENDPOINTS.keys()))},
                                disabled=["node", "type", "substation", "zone", "source"])
        b1, b2 = st.columns([1, 5])
        if b1.button("Clear list"):
            st.session_state.cands = []; st.session_state.screen_prices = None; st.session_state.screen_result = None
            st.rerun()
        selected = edited[edited["include"]].to_dict("records")
    else:
        selected = []
        st.caption("No nodes queued yet. Add them here, from the Infrastructure Map, or from the Node & Hub Selector. "
                   "You can also skip this and upload a price file below.")

    # reference hub
    zones_in = [c.get("zone") for c in selected if c.get("zone")]
    default_hub = gs.ZONE_TO_HUB.get(pd.Series(zones_in).mode().iloc[0], "HB_NORTH") if zones_in else "HB_NORTH"
    h1, h2 = st.columns([2, 3])
    hub = h1.selectbox("Reference hub (for basis / congestion)", gs.ERCOT_HUBS,
                       index=gs.ERCOT_HUBS.index(default_hub))
    add_hub = h2.checkbox("Also fetch the hub's prices", value=True)

    # ---------------- Step 2: prices
    st.markdown('<div class="section-label"><span class="step-badge">2</span> Price data</div>',
                unsafe_allow_html=True)
    src = st.radio("Source", ["ERCOT Public API", "Upload file (CSV / ZIP / Excel)"], horizontal=True)
    if src == "ERCOT Public API":
        d1, d2, d3 = st.columns(3)
        d_to = d1.date_input("To", value=date.today())
        d_from = d2.date_input("From", value=date.today() - timedelta(days=365))
        d3.markdown("<br>", unsafe_allow_html=True)
        d3.caption("Use 12 months or more: a few weeks can't show seasonality.")
        if st.button("Fetch prices from ERCOT", type="primary", disabled=not (selected or add_hub)):
            if not get_creds().complete:
                st.error("Add ERCOT credentials in the sidebar or in Streamlit secrets first.")
            else:
                jobs = [(c["kind"], c["node"]) for c in selected]
                if add_hub and hub not in {n for _, n in jobs}:
                    jobs.append(("dam_spp", hub))
                bar = st.progress(0.0, text="Starting...")
                frames, errors = [], []
                for i, (kind, node) in enumerate(jobs):
                    bar.progress(i / len(jobs), text=f"{node} ({i + 1}/{len(jobs)})")
                    try:
                        dfp = fetch_node_prices(client(), kind, node, str(d_from), str(d_to))
                        if dfp.empty:
                            errors.append(f"{node}: no data returned (check the name and the report type)")
                        else:
                            frames.append(dfp)
                    except ErcotAPIError as e:
                        errors.append(f"{node}: {e}")
                        if "403" in str(e) or "sign-in" in str(e).lower():
                            break   # credential problem: no point trying the rest
                bar.progress(1.0, text="Done")
                if frames:
                    st.session_state.screen_prices = pd.concat(frames, ignore_index=True)
                    st.session_state.screen_result = None
                    st.success(f"Loaded {sum(len(x) for x in frames):,} hourly prices for {len(frames)} node(s).")
                for e in errors:
                    st.warning(e)
    else:
        up = st.file_uploader("Price file", type=["csv", "zip", "xlsx", "xls"])
        if up is not None and st.button("Load file", type="primary"):
            try:
                raw, files = read_any(up)
                tidy, how = tidy_prices(raw)
                st.session_state.screen_prices = tidy
                st.session_state.screen_result = None
                st.success(f"{len(tidy):,} hourly prices, {tidy['node'].nunique()} node(s), from {len(files)} file(s). "
                           f"Columns read as: {how}")
            except Exception as e:
                st.error(str(e))

    prices = st.session_state.screen_prices
    if prices is None or prices.empty:
        placeholder("No prices loaded", "Fetch from the ERCOT API or upload a file to continue.")
        st.stop()
    cov = prices.groupby("node")["datetime"].agg(["min", "max", "count"]).reset_index()
    cov.columns = ["Node", "First hour", "Last hour", "Hours"]
    with st.expander(f"Loaded data: {prices['node'].nunique()} node(s), {len(prices):,} hourly prices"):
        st.dataframe(cov, use_container_width=True, hide_index=True)
        st.download_button("Download hourly prices CSV", csv_bytes(prices), "hourly_prices.csv", "text/csv")

    # ---------------- Step 3: project economics
    st.markdown('<div class="section-label"><span class="step-badge">3</span> Project economics</div>',
                unsafe_allow_html=True)
    st.caption("These are your project assumptions, not market data. Break-even = (capex × hours + "
               "interconnection) × capital recovery factor + fixed O&M.")
    e1, e2, e3, e4 = st.columns(4)
    capex = e1.number_input("Installed capex ($/kWh)", 50.0, 2000.0, 300.0, 10.0)
    ic = e2.number_input("Interconnection ($/kW)", 0.0, 2000.0, 0.0, 10.0)
    fom = e3.number_input("Fixed O&M ($/kW-yr)", 0.0, 100.0, 10.0, 1.0)
    rate = e4.number_input("Discount rate (%)", 0.0, 25.0, 8.0, 0.5) / 100
    e5, e6, e7, e8 = st.columns(4)
    life = e5.number_input("Life (years)", 5, 40, 15, 1)
    eff = e6.number_input("Round-trip efficiency (%)", 50.0, 100.0, 85.0, 1.0) / 100
    capture = e7.number_input("Capture rate (%)", 10.0, 100.0, 75.0, 5.0) / 100
    band = e8.number_input("Marginal band (± %)", 0.0, 50.0, 15.0, 1.0) / 100
    e9, e10, e11, _ = st.columns(4)
    as_rev = e9.number_input("Ancillary revenue ($/kW-yr)", 0.0, 300.0, 0.0, 5.0)
    cap_rev = e10.number_input("Capacity revenue ($/kW-yr)", 0.0, 300.0, 0.0, 5.0,
                               help="ERCOT is energy-only, so usually 0 there.")
    min_days = e11.number_input("Minimum days of data", 7, 730, 60, 1)
    p = an.ProjectInputs(capex, ic, fom, rate, int(life), eff, capture, as_rev, cap_rev, band)

    if st.button("Run profitability screen", type="primary"):
        dist = {c["node"]: c["distance_mi"] for c in st.session_state.cands if c.get("distance_mi") is not None}
        with st.spinner("Solving the 2h and 4h strategy for every day and node..."):
            table, detail = an.screen_nodes(prices, p, hub=hub if hub in set(prices["node"]) else None,
                                            min_days=int(min_days), distances=dist)
        st.session_state.screen_result = {"table": table, "detail": detail, "inputs": an.inputs_dict(p), "hub": hub}

    res = st.session_state.screen_result
    if not res:
        st.stop()
    table, detail = res["table"], res["detail"]

    # ---------------- Results
    section("Screened nodes")
    vc = table["Verdict"].value_counts()
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Nodes screened", len(table))
    k2.metric("Profitable", int(vc.get("Profitable", 0)))
    k3.metric("Marginal", int(vc.get("Marginal", 0)))
    k4.metric("Not profitable", int(vc.get("Not profitable", 0)))
    top = table.iloc[0]
    k5.metric("Top node", str(top["Node"]), f"{top.get('Best Margin %', 0):+.0f}% vs break-even")

    show = ["Node", "Verdict", "Score", "Best Duration", "Best Margin %", "Days",
            "TB2", "TB4", "2h Revenue $/kW-yr", "2h Break-even $/kW-yr", "4h Revenue $/kW-yr",
            "4h Break-even $/kW-yr", "Hours 3-4 add $/MW-day", "4h Charge HE", "4h Discharge HE",
            "% Hours <= $0", "Basis Avg $/MWh", "Basis Std $/MWh", "Spread Trend %/yr",
            "4h Top-10% Day Share %", "Distance mi", "Avg LMP"]
    show = [c for c in show if c in table.columns]
    money = st.column_config.NumberColumn(format="$%.1f")
    pct = st.column_config.NumberColumn(format="%.1f%%")
    st.dataframe(table[show], use_container_width=True, hide_index=True, column_config={
        "Best Margin %": pct, "% Hours <= $0": pct, "Spread Trend %/yr": pct, "4h Top-10% Day Share %": pct,
        "TB2": money, "TB4": money, "2h Revenue $/kW-yr": money, "4h Revenue $/kW-yr": money,
        "2h Break-even $/kW-yr": money, "4h Break-even $/kW-yr": money, "Hours 3-4 add $/MW-day": money,
        "Basis Avg $/MWh": money, "Basis Std $/MWh": money, "Avg LMP": money,
        "Score": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f"),
    })

    ok = table[table["Days"] > 0]
    if len(ok):
        fig = go.Figure()
        for h, col in [(2, "#1a3a7a"), (4, "#c8102e")]:
            fig.add_bar(x=ok["Node"], y=ok[f"{h}h Revenue $/kW-yr"], name=f"{h}h revenue", marker_color=col)
            fig.add_scatter(x=ok["Node"], y=ok[f"{h}h Break-even $/kW-yr"], mode="markers",
                            name=f"{h}h break-even", marker=dict(symbol="line-ew-open", size=28, color=col,
                                                                 line=dict(width=3)))
        fig.update_layout(**PLOT, barmode="group", height=380, yaxis_title="$/kW-yr",
                          title="Expected revenue vs break-even (bar above the tick = profitable)")
        st.plotly_chart(fig, use_container_width=True)

    with st.expander("How a node is judged"):
        st.markdown(f"""
**Daily strategy.** For every day the best single cycle is found: charge for *H* consecutive hours, then discharge
for *H* consecutive hours later that day. Value per MW = sum(discharge prices) − sum(charge prices) ÷ efficiency.
Days with no profitable cycle count as $0 (the battery stays idle).

**Revenue ($/kW-yr)** = average daily value × 365 × capture rate ÷ 1000 + ancillary + capacity.

**Break-even ($/kW-yr)** = (capex × H + interconnection) × CRF + fixed O&M, with CRF at
{rate:.1%} over {int(life)} years = {an.crf(rate, int(life)):.4f}.

**Verdict.** Profitable if revenue is more than {band:.0%} above break-even, Marginal within ±{band:.0%},
Not profitable below that. The better of 2h and 4h is reported.

**Score (0 to 100)** ranks nodes within a verdict: {', '.join(f'{k} {v}%' for k, v in an.SCORE_WEIGHTS.items())}.
Components without data (e.g. distance for a manually typed node) are left out and the rest re-weighted.

**Limits.** This is perfect-foresight arbitrage on historical prices, scaled by the capture rate. It is not a
dispatch model, and it does not account for battery degradation, future saturation, or ancillary price changes.
""")

    # ---------------- Drill-down
    section("Node drill-down")
    nodes_ok = [n for n in table["Node"] if detail[n].get("Days", 0) > 0]
    if nodes_ok:
        nsel = st.selectbox("Node", nodes_ok)
        m = detail[nsel]
        badge = {"Profitable": "v-p", "Marginal": "v-m"}.get(m["Verdict"], "v-n")
        st.markdown(f'<span class="verdict {badge}">{m["Verdict"].upper()}</span>&nbsp; best as '
                    f'<b>{m["Best Duration"]}</b>, {m["Best Margin %"]:+.1f}% vs break-even · score {m["Score"]}',
                    unsafe_allow_html=True)
        q1, q2, q3, q4, q5, q6 = st.columns(6)
        q1.metric("2h $/MW-day", f"${m['2h $/MW-day']:.0f}")
        q2.metric("4h $/MW-day", f"${m['4h $/MW-day']:.0f}")
        q3.metric("2h $/kW-yr", f"${m['2h Revenue $/kW-yr']:.1f}", f"BE ${m['2h Break-even $/kW-yr']:.0f}",
                  delta_color="off")
        q4.metric("4h $/kW-yr", f"${m['4h Revenue $/kW-yr']:.1f}", f"BE ${m['4h Break-even $/kW-yr']:.0f}",
                  delta_color="off")
        q5.metric("Hours 3-4 add", f"${m.get('Hours 3-4 add $/MW-day', 0):.0f}/MW-day")
        q6.metric("Hours ≤ $0", f"{m['% Hours <= $0']:.1f}%")

        dur = st.radio("Strategy shown", [2, 4], index=1 if m["Best Duration"] == "4h" else 0,
                       horizontal=True, format_func=lambda h: f"{h}-hour")
        g = prices[prices["node"] == nsel]
        prof = an.hourly_profile(g)
        fig = go.Figure()
        ch, dh = m[f"{dur}h Charge HE"], m[f"{dur}h Discharge HE"]
        fig.add_vrect(x0=ch - 0.5, x1=ch + dur - 0.5, fillcolor="rgba(26,106,26,.12)", line_width=0,
                      annotation_text="Charge", annotation_position="top left")
        fig.add_vrect(x0=dh - 0.5, x1=dh + dur - 0.5, fillcolor="rgba(200,16,46,.10)", line_width=0,
                      annotation_text="Discharge", annotation_position="top left")
        fig.add_scatter(x=prof["HE"], y=prof["P90"], line=dict(width=0), showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=prof["HE"], y=prof["P10"], fill="tonexty", fillcolor="rgba(26,58,122,.10)",
                        line=dict(width=0), name="P10 to P90")
        fig.add_scatter(x=prof["HE"], y=prof["Mean"], name="Mean", line=dict(color="#c8102e", width=2.5))
        fig.add_scatter(x=prof["HE"], y=prof["Median"], name="Median", line=dict(color="#1a3a7a", dash="dot"))
        fig.update_layout(**PLOT, height=400, title=f"Hourly price profile · most common {dur}h windows",
                          xaxis=dict(title="Hour ending", dtick=1, range=[0.5, 24.5]), yaxis_title="$/MWh")
        st.plotly_chart(fig, use_container_width=True)

        daily = m[f"_{dur}h_daily"]
        fig2 = go.Figure()
        fig2.add_bar(x=daily.index, y=daily.values, name="Daily value", marker_color="rgba(200,16,46,.35)")
        fig2.add_scatter(x=daily.index, y=daily.rolling(30, min_periods=5).mean(), name="30-day average",
                         line=dict(color="#1a1a18", width=2))
        fig2.update_layout(**PLOT, height=330, title=f"{dur}h arbitrage value per day ($/MW-day, before capture rate)",
                           yaxis_title="$/MW-day")
        st.plotly_chart(fig2, use_container_width=True)

        mon = daily.resample("MS").mean()
        fig3 = go.Figure(go.Bar(x=mon.index.strftime("%b %Y"), y=mon.values, marker_color="#1a3a7a"))
        fig3.update_layout(**PLOT, height=300, title="Average daily value by month", yaxis_title="$/MW-day")
        st.plotly_chart(fig3, use_container_width=True)

    # ---------------- Deep dives
    section("Deep-dive analysis")
    t1, t2, t3 = st.tabs(["Congestion vs hub", "Curtailment risk", "FTR / CRR paths"])
    with t1:
        if res["hub"] in set(prices["node"]):
            cg = an.congestion_vs_hub(prices, res["hub"])
            st.markdown(f'<div class="note"><b>Basis</b> = node price − {res["hub"]} price. Negative basis: the node '
                        'is on the export side of congestion (bad for generation, can be good for charging). '
                        '|basis| &gt; $10/MWh counts as a congested hour.</div>', unsafe_allow_html=True)
            st.dataframe(cg, use_container_width=True, hide_index=True)
            if len(cg):
                st.download_button("Download congestion CSV", csv_bytes(cg), "congestion.csv", "text/csv")
        else:
            st.info(f"Load {res['hub']} prices (tick 'Also fetch the hub's prices') to compare nodes with the hub.")
    with t2:
        cu = an.curtailment_risk(prices)
        st.markdown('<div class="note"><b>CPI</b> = share of hours with price ≤ $0. HIGH &gt; 20%, MEDIUM &gt; 5%. '
                    'An <b>event</b> is a run of consecutive hours at or below $0.</div>', unsafe_allow_html=True)
        st.dataframe(cu, use_container_width=True, hide_index=True)
    with t3:
        if prices["node"].nunique() < 2:
            st.info("Needs at least two nodes.")
        else:
            st.caption("Value of holding a source → sink path, before the auction price you'd pay for it.")
            st.dataframe(an.ftr_pairs(prices), use_container_width=True, hide_index=True)

    # ---------------- Export
    section("Export")
    x1, x2 = st.columns(2)
    x1.download_button("Download screen results (CSV)", csv_bytes(table), "node_screen.csv", "text/csv")
    try:
        from pdf_report import screener_pdf
        meta = {"Nodes": len(table), "Reference hub": res["hub"],
                "Price period": f"{prices['datetime'].min():%Y-%m-%d} to {prices['datetime'].max():%Y-%m-%d}"}
        x2.download_button("Download PDF report", screener_pdf(table, res["inputs"], meta),
                           f"sunstripe_node_screen_{date.today():%Y%m%d}.pdf", "application/pdf", type="primary")
    except Exception as e:
        x2.caption(f"PDF unavailable: {e}")


# ════════════════════════════════════════════════════════════════════
# PAGE 4 · Live LMP Dashboard (kept from the existing repo, if present)
# ════════════════════════════════════════════════════════════════════
elif page == "Live LMP Dashboard":
    try:
        from ercot_lmp_live import render_live_lmp_page
        render_live_lmp_page()
    except ModuleNotFoundError:
        header("Live", "Live LMP <span>Dashboard</span>")
        st.info("ercot_lmp_live.py is not in the repo. Keep your existing file beside app.py to use this page.")


# ════════════════════════════════════════════════════════════════════
# PAGE 5-7 · Lookups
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
        for s_ in list(r["Substation"].unique())[:5]:
            render_ercot_card(s_, sp[sp["Substation"] == s_])
        cols = ["Substation", "Bus", "kV", "Zone", "Resource Node", "Hub", "PSSE Name", "PSSE #"]
        st.dataframe(r[cols], use_container_width=True, hide_index=True)
        if r["Substation"].nunique():
            pick_subs = st.multiselect("Queue for screening", sorted(r["Substation"].unique()))
            if pick_subs and st.button("Add to screener", type="primary"):
                st.success(f"Added {add_candidates(gs.candidates_for_substations(sp, pick_subs, 'Lookup'))} point(s).")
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
