"""ERCOT Public API client (api.ercot.com).

Every call needs two credentials (see developer.ercot.com, "Registration and Authentication"):
  1. A subscription key  -> sent as the Ocp-Apim-Subscription-Key header.
     Copy it from apiexplorer.ercot.com > Products > Public API > Primary key.
  2. An ID token         -> sent as "Authorization: Bearer <id_token>".
     Requested with your API Explorer username + password; it expires after 1 hour,
     so this client requests a new one automatically.

The API allows about 30 requests per minute and blocks requests from outside the United States.

This module has no Streamlit dependency so it can be tested and reused on its own.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import date, datetime

import pandas as pd
import requests

TOKEN_URL = (
    "https://ercotb2c.b2clogin.com/ercotb2c.onmicrosoft.com/"
    "B2C_1_PUBAPI-ROPC-FLOW/oauth2/v2.0/token"
)
CLIENT_ID = "fec253ea-0d06-4272-a5e6-b478baeecd70"
BASE_URL = "https://api.ercot.com/api/public-reports"

# Report endpoints used by the app.
#   kind -> (path, name of the node filter parameter, human label)
ENDPOINTS = {
    "dam_spp": ("/np4-190-cd/dam_stlmnt_pnt_prices", "settlementPoint",
                "DAM Settlement Point Prices (resource nodes, hubs, load zones)"),
    "dam_bus_lmp": ("/np4-183-cd/dam_hourly_lmp", "busName",
                    "DAM Hourly LMPs by electrical bus"),
    "rt_spp": ("/np6-905-cd/spp_node_zone_hub", "settlementPoint",
               "Real-Time 15-min Settlement Point Prices"),
}

PAGE_SIZE = 50_000
MIN_SECONDS_BETWEEN_CALLS = 2.1   # stays under ~30 requests / minute


class ErcotAPIError(RuntimeError):
    """Raised with a plain-English message the UI can show directly."""


@dataclass
class ErcotCredentials:
    username: str = ""
    password: str = ""
    subscription_key: str = ""

    @property
    def complete(self) -> bool:
        return bool(self.username and self.password and self.subscription_key)


@dataclass
class ErcotClient:
    creds: ErcotCredentials
    timeout: int = 45
    max_retries: int = 4
    _token: str = field(default="", repr=False)
    _token_expiry: float = 0.0
    _last_call: float = 0.0

    # ---------------------------------------------------------------- auth
    def _get_token(self) -> str:
        if self._token and time.time() < self._token_expiry:
            return self._token
        if not self.creds.complete:
            raise ErcotAPIError(
                "ERCOT credentials are missing. Add ERCOT_USERNAME, ERCOT_PASSWORD and "
                "ERCOT_SUBSCRIPTION_KEY to Streamlit secrets (or enter them in the sidebar)."
            )
        data = {
            "username": self.creds.username,
            "password": self.creds.password,
            "grant_type": "password",
            "scope": f"openid {CLIENT_ID} offline_access",
            "client_id": CLIENT_ID,
            "response_type": "id_token",
        }
        try:
            r = requests.post(TOKEN_URL, data=data, timeout=self.timeout)
        except requests.RequestException as e:
            raise ErcotAPIError(f"Could not reach the ERCOT sign-in service: {e}") from e
        if r.status_code != 200:
            raise ErcotAPIError(
                "ERCOT sign-in failed "
                f"(HTTP {r.status_code}). Check ERCOT_USERNAME / ERCOT_PASSWORD; these are your "
                "apiexplorer.ercot.com login, not the subscription key."
            )
        payload = r.json()
        token = payload.get("id_token") or payload.get("access_token")
        if not token:
            raise ErcotAPIError("ERCOT sign-in returned no ID token.")
        expires = int(payload.get("expires_in", 3600) or 3600)
        self._token = token
        self._token_expiry = time.time() + max(60, expires - 300)  # renew 5 min early
        return token

    def test_connection(self) -> str:
        """Signs in and lists the public-report catalogue. Returns a short status line."""
        self._get_token()
        self._call(BASE_URL, {})
        return "Connected to ERCOT Public API"

    # ---------------------------------------------------------------- http
    def _call(self, url: str, params: dict) -> dict:
        delay = 3.0
        for attempt in range(self.max_retries + 1):
            wait = MIN_SECONDS_BETWEEN_CALLS - (time.time() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            headers = {
                "Ocp-Apim-Subscription-Key": self.creds.subscription_key,
                "Authorization": f"Bearer {self._get_token()}",
                "Accept": "application/json",
            }
            try:
                r = requests.get(url, params=params, headers=headers, timeout=self.timeout)
            except requests.RequestException as e:
                if attempt < self.max_retries:
                    time.sleep(delay); delay *= 2; continue
                raise ErcotAPIError(f"Network error calling ERCOT: {e}") from e
            finally:
                self._last_call = time.time()

            if r.status_code == 200:
                return r.json()
            if r.status_code == 401:
                self._token = ""          # token may have expired: retry once with a new one
                if attempt < self.max_retries:
                    continue
                raise ErcotAPIError("ERCOT rejected the ID token (HTTP 401). Check username/password.")
            if r.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                time.sleep(delay); delay *= 2; continue
            if r.status_code == 403:
                raise ErcotAPIError(
                    "ERCOT refused the request (HTTP 403). Usually the subscription key is wrong or "
                    "was regenerated, or the request came from outside the United States."
                )
            if r.status_code == 404:
                raise ErcotAPIError(f"ERCOT endpoint not found (HTTP 404): {url}")
            raise ErcotAPIError(f"ERCOT API error HTTP {r.status_code}: {r.text[:200]}")
        raise ErcotAPIError("ERCOT API did not respond after several retries.")

    # ---------------------------------------------------------------- data
    def fetch(self, kind: str, node: str, date_from: date | str, date_to: date | str) -> pd.DataFrame:
        """Download one node's prices for a date range, all pages, as a raw DataFrame."""
        if kind not in ENDPOINTS:
            raise ValueError(f"Unknown report kind {kind!r}")
        path, node_param, _ = ENDPOINTS[kind]
        params = {
            "deliveryDateFrom": _iso(date_from),
            "deliveryDateTo": _iso(date_to),
            node_param: node,
            "size": PAGE_SIZE,
            "page": 1,
        }
        rows, columns, page, total = [], None, 1, 1
        while page <= total:
            params["page"] = page
            payload = self._call(BASE_URL + path, params)
            cols, recs = parse_payload(payload)
            columns = columns or cols
            rows.extend(recs)
            total = int(((payload.get("_meta") or {}).get("totalPages")) or 1)
            page += 1
        if not rows:
            return pd.DataFrame()
        if isinstance(rows[0], dict):
            return pd.DataFrame(rows)
        return pd.DataFrame(rows, columns=columns)


def parse_payload(payload: dict) -> tuple[list[str] | None, list]:
    """ERCOT returns {"fields":[{"name":..}], "data":[[..],[..]], "_meta":{..}}.
    Some products return a list of dicts instead; both are handled."""
    fields = payload.get("fields") or []
    columns = [f.get("name") if isinstance(f, dict) else str(f) for f in fields] or None
    data = payload.get("data") or []
    return columns, data


def to_hourly_prices(raw: pd.DataFrame, node: str) -> pd.DataFrame:
    """Normalise any ERCOT price table to columns: node, datetime (hour beginning), price.

    Handles hourEnding as "01:00" / "24:00" / 1..24, the DST repeated hour (averaged),
    and 15-minute real-time intervals (averaged to the hour)."""
    if raw is None or raw.empty:
        return pd.DataFrame(columns=["node", "datetime", "price"])
    low = {c.lower().replace("_", "").replace(" ", ""): c for c in raw.columns}

    def pick(*names):
        for n in names:
            if n in low:
                return low[n]
        return None

    date_c = pick("deliverydate", "operatingday", "date")
    he_c = pick("hourending", "deliveryhour", "hour")
    price_c = pick("settlementpointprice", "lmp", "price", "spp")
    if not (date_c and he_c and price_c):
        raise ErcotAPIError(f"Unexpected ERCOT columns: {list(raw.columns)}")

    he = raw[he_c].astype(str).str.extract(r"(\d+)")[0].astype(float)
    dt = pd.to_datetime(raw[date_c], errors="coerce") + pd.to_timedelta(he - 1, unit="h")
    out = pd.DataFrame({
        "node": node,
        "datetime": dt,
        "price": pd.to_numeric(raw[price_c], errors="coerce"),
    }).dropna()
    # DST repeat hour and 15-min intervals collapse to one hourly mean
    out = out.groupby(["node", "datetime"], as_index=False)["price"].mean()
    return out.sort_values("datetime").reset_index(drop=True)


def _iso(d) -> str:
    if isinstance(d, (date, datetime)):
        return d.strftime("%Y-%m-%d")
    return str(d)[:10]
