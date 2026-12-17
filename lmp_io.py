"""Read uploaded LMP / SPP files (CSV, ZIP of CSVs, Excel) into one tidy hourly table.

Output columns: node, datetime (hour beginning), price.

Fixes over the previous parser:
  * "Settlement Point Price" is no longer mistaken for the node column.
  * Hour Ending values like "01:00" or "24:00" are read correctly (they used to become hour 0).
  * 5/15-minute and SCED data are averaged to the hour instead of inventing hours from row numbers.
"""
from __future__ import annotations

import io
import re
import zipfile

import pandas as pd

PRICE_KEYS = ["SETTLEMENTPOINTPRICE", "LMP", "SPP", "PRICE", "RTLMP", "DAMLMP", "MCPRICE"]
NODE_KEYS = ["SETTLEMENTPOINTNAME", "SETTLEMENTPOINT", "SPNAME", "BUSNAME", "ELECTRICALBUS",
             "ELECBUS", "NODENAME", "PNODENAME", "NODE", "LOCATION", "BUS"]
TS_KEYS = ["SCEDTIMESTAMP", "TIMESTAMP", "INTERVALSTARTUTC", "INTERVALSTART",
           "INTERVALBEGINNING", "DATETIME", "INTERVALENDING", "INTERVALEND", "INTERVALTIME"]
DATE_KEYS = ["DELIVERYDATE", "TRADINGDATE", "OPERATINGDAY", "OPRDATE", "DATE"]
HOUR_KEYS = ["HOURENDING", "DELIVERYHOUR", "HE", "HOUR", "HOUROFDAY"]
INTERVAL_KEYS = ["DELIVERYINTERVAL", "INTERVAL"]


def _norm(c: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(c).upper())


def _find(cols: dict, keys: list[str], exclude: set) -> str | None:
    # exact match first, then "contains", both in priority order
    for k in keys:
        for n, orig in cols.items():
            if orig not in exclude and n == k:
                return orig
    for k in keys:
        if len(k) < 4:          # avoid "HE" matching "SCHEDULE" etc.
            continue
        for n, orig in cols.items():
            if orig not in exclude and k in n:
                return orig
    return None


def read_any(uploaded) -> tuple[pd.DataFrame, list[str]]:
    """Return (raw dataframe, list of source file names)."""
    name = getattr(uploaded, "name", "upload").lower()
    data = uploaded.read() if hasattr(uploaded, "read") else open(uploaded, "rb").read()
    frames, sources = [], []
    if name.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for fn in z.namelist():
                if fn.lower().endswith(".csv"):
                    try:
                        frames.append(pd.read_csv(z.open(fn), dtype=str)); sources.append(fn)
                    except Exception:
                        pass
    elif name.endswith((".xlsx", ".xls")):
        frames.append(pd.read_excel(io.BytesIO(data), dtype=str)); sources.append(name)
    else:
        frames.append(pd.read_csv(io.BytesIO(data), dtype=str)); sources.append(name)
    if not frames:
        raise ValueError("No readable CSV files found.")
    return pd.concat(frames, ignore_index=True), sources


def tidy_prices(raw: pd.DataFrame, default_node: str | None = None) -> tuple[pd.DataFrame, str]:
    """Detect columns and return (tidy hourly table, description of detected columns)."""
    raw = raw.copy()
    raw.columns = [str(c).strip() for c in raw.columns]
    cols = {_norm(c): c for c in raw.columns}
    used: set = set()

    price_c = _find(cols, PRICE_KEYS, used); used.add(price_c)
    node_c = _find(cols, NODE_KEYS, used); used.add(node_c)
    ts_c = _find(cols, TS_KEYS, used); used.add(ts_c)
    date_c = _find(cols, DATE_KEYS, used); used.add(date_c)
    hour_c = _find(cols, HOUR_KEYS, used); used.add(hour_c)
    int_c = _find(cols, INTERVAL_KEYS, used)

    if price_c is None:
        raise ValueError(f"No price column found. Columns: {list(raw.columns)}")
    if node_c is None and not default_node:
        raise ValueError(f"No node / settlement point column found. Columns: {list(raw.columns)}")

    price = pd.to_numeric(raw[price_c].astype(str).str.replace(",", ""), errors="coerce")

    if date_c and hour_c:
        he = raw[hour_c].astype(str).str.extract(r"(\d+)")[0].astype(float)
        dt = pd.to_datetime(raw[date_c], errors="coerce") + pd.to_timedelta(he - 1, unit="h")
        how = f"date={date_c}, hour ending={hour_c}"
        if int_c:
            how += f" (15-min '{int_c}' averaged to hour)"
    elif ts_c:
        s = raw[ts_c].astype(str).str.replace(r"[+-]\d{2}:?\d{2}$", "", regex=True)
        dt = pd.to_datetime(s, errors="coerce").dt.floor("h")
        how = f"timestamp={ts_c} (floored to the hour)"
    elif date_c:
        dt = pd.to_datetime(raw[date_c], errors="coerce").dt.floor("h")
        how = f"date/time={date_c}"
    else:
        raise ValueError("No date / hour / timestamp columns found, so hours can't be assigned.")

    node = raw[node_c].astype(str).str.strip().str.upper() if node_c else default_node.upper()
    out = pd.DataFrame({"node": node, "datetime": dt, "price": price}).dropna()
    out = out.groupby(["node", "datetime"], as_index=False)["price"].mean()
    desc = f"node={node_c or default_node}, price={price_c}, {how}"
    return out.sort_values(["node", "datetime"]).reset_index(drop=True), desc
