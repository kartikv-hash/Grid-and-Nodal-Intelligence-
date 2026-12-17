"""Substation search (OpenStreetMap via Overpass) and OSM -> ERCOT substation name matching."""
from __future__ import annotations

import math
import re

import pandas as pd
import requests

OVERPASS_MIRRORS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
]
UA = {"User-Agent": "SunStripe-Nodal/2.0"}
NAME_NOISE = r"\b(SUBSTATION|SWITCHING|SWITCHYARD|STATION|ELECTRIC|POWER|TRANS|SUB|SS|SW|TAP|KV|THE|OF|AND|CO|INC|LLC|ENERGY|PLANT)\b"

# ERCOT load zone -> usual reference trading hub (user can override in the app)
ZONE_TO_HUB = {
    "LZ_NORTH": "HB_NORTH", "LZ_SOUTH": "HB_SOUTH", "LZ_WEST": "HB_WEST", "LZ_HOUSTON": "HB_HOUSTON",
    "LZ_AEN": "HB_SOUTH", "LZ_CPS": "HB_SOUTH", "LZ_LCRA": "HB_SOUTH", "LZ_RAYBN": "HB_NORTH",
}
ERCOT_HUBS = ["HB_NORTH", "HB_SOUTH", "HB_WEST", "HB_HOUSTON", "HB_PAN", "HB_BUSAVG", "HB_HUBAVG"]


def haversine_mi(lat1, lon1, lat2, lon2):
    r = 3958.8
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def parse_kv(raw: str):
    try:
        v = float(re.sub(r"[^0-9.]", "", str(raw).split(";")[0]))
        return v / 1000 if v > 1000 else v
    except Exception:
        return None


def search_substations(lat: float, lon: float, radius_mi: float):
    """Return (list of substations sorted by distance, error message or None)."""
    radius_m = int(radius_mi * 1609.34)
    tmo = int(min(60, max(20, radius_mi)))
    q = f"""[out:json][timeout:{tmo}];
(
  node["power"="substation"](around:{radius_m},{lat},{lon});
  way["power"="substation"](around:{radius_m},{lat},{lon});
  relation["power"="substation"](around:{radius_m},{lat},{lon});
);
out center tags;"""
    last = "unknown error"
    for url in OVERPASS_MIRRORS:
        host = url.split("/")[2]
        try:
            r = requests.post(url, data={"data": q}, timeout=(10, tmo + 15), headers=UA)
            if r.status_code != 200:
                last = f"HTTP {r.status_code} on {host}"; continue
            els = []
            for el in r.json().get("elements", []):
                elat = el.get("lat") or (el.get("center") or {}).get("lat")
                elon = el.get("lon") or (el.get("center") or {}).get("lon")
                if elat is None or elon is None:
                    continue
                t = el.get("tags", {})
                els.append({
                    "osm_id": str(el.get("id", "")), "lat": elat, "lon": elon,
                    "name": t.get("name", ""), "operator": t.get("operator", ""),
                    "voltage": t.get("voltage", ""), "volt_kv": parse_kv(t.get("voltage", "")),
                    "dist_mi": round(haversine_mi(lat, lon, elat, elon), 2),
                })
            els.sort(key=lambda e: e["dist_mi"])
            return els, None
        except Exception as e:  # timeouts, bad JSON
            last = f"{host}: {str(e)[:80]}"
    return [], f"All Overpass servers failed ({last}). Try a smaller radius or retry in a minute."


def geocode(text: str):
    m = re.match(r"^\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*$", text or "")
    if m:
        return float(m.group(1)), float(m.group(2)), "coordinates"
    r = requests.get("https://nominatim.openstreetmap.org/search",
                     params={"q": text, "format": "json", "limit": 1, "countrycodes": "us"},
                     headers=UA, timeout=10).json()
    if not r:
        return None
    return float(r[0]["lat"]), float(r[0]["lon"]), r[0]["display_name"].split(",")[0]


def _tokens(name: str) -> list[str]:
    s = re.sub(r"[^A-Z0-9 ]", " ", str(name).upper())
    s = re.sub(NAME_NOISE, " ", s)
    return [t for t in s.split() if len(t) >= 3 and not t.isdigit()]


def build_index(sp: pd.DataFrame) -> list[dict]:
    recs = []
    for sub, g in sp.groupby("Substation"):
        toks = set()
        for pn in g["PSSE Name"].unique():
            c = re.sub(r"[^A-Z]", "", str(pn).upper().split("_")[0])[:12]
            if len(c) >= 3:
                toks.add(c)
        c = re.sub(r"[^A-Z]", "", str(sub).upper())
        if len(c) >= 3:
            toks.add(c)
        kvs = sorted({k for k in g["kV"] if k}, key=lambda x: -float(x))
        recs.append({"substation": sub, "tokens": toks, "kvs": kvs})
    return recs


def match_to_ercot(index: list[dict], osm_name: str, osm_kv=None, limit: int = 6):
    """Name-based match. ERCOT's file has no coordinates, so always confirm the match on a map."""
    toks = _tokens(osm_name)
    if not toks:
        return []
    out = []
    for rec in index:
        score = 0
        for ot in toks:
            for et in rec["tokens"]:
                if ot == et:
                    score += 20
                elif len(ot) >= 5 and ot in et:
                    score += 12
                elif len(et) >= 5 and et in ot:
                    score += 10
                elif len(ot) >= 5 and ot[:5] == et[:5]:
                    score += 8
        if score and osm_kv:
            if any(abs(float(k) - osm_kv) < 10 for k in rec["kvs"]):
                score += 15
        if score >= 8:
            conf = "HIGH" if score >= 30 else "MED" if score >= 15 else "LOW"
            out.append({"substation": rec["substation"], "score": score, "confidence": conf})
    out.sort(key=lambda x: -x["score"])
    return out[:limit]


def candidates_for_substations(sp: pd.DataFrame, subs: list[str], source: str, distance=None) -> list[dict]:
    """Pricing points to screen for the chosen ERCOT substations.

    Resource nodes are real settlement points (they have DAM settlement point prices). If a
    substation has none, its electrical buses are used (DAM hourly bus LMPs)."""
    out = []
    for sub in subs:
        g = sp[sp["Substation"] == sub]
        rns = sorted({r for r in g["Resource Node"] if r})
        if rns:
            for rn in rns:
                out.append({"node": rn, "kind": "dam_spp", "type": "Resource node", "substation": sub,
                            "zone": g["Zone"].iloc[0], "source": source, "distance_mi": distance})
        else:
            for bus in list(dict.fromkeys(g.sort_values("kV_num", ascending=False)["Bus"]))[:6]:   # highest kV first
                out.append({"node": bus, "kind": "dam_bus_lmp", "type": "Electrical bus", "substation": sub,
                            "zone": g["Zone"].iloc[0], "source": source, "distance_mi": distance})
    return out
