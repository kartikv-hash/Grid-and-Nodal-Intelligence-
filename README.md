# SunStripe · Nodal Intelligence

Standalone Streamlit app: find substations near a site, match them to ERCOT settlement points,
pull day-ahead prices from the ERCOT Public API, and screen each node for BESS profitability
(2-hour and 4-hour strategy against your project's break-even).

## Files

| File | What it does |
|---|---|
| `app.py` | Streamlit pages and charts |
| `ercot_api.py` | ERCOT Public API client: sign-in token, subscription key, paging, retries |
| `analytics.py` | Daily 2h/4h dispatch, break-even, verdict, score, congestion, curtailment, FTR |
| `lmp_io.py` | Reads uploaded CSV / ZIP / Excel price files |
| `grid_search.py` | OpenStreetMap substation search and OSM to ERCOT name matching |
| `pdf_report.py` | PDF of the screen results |
| `Settlement_Points_*.csv` | ERCOT settlement point file (keep yours in the repo; newest one is used) |
| `ercot_lmp_live.py` | Optional: your existing Live LMP page, if you keep it |

## ERCOT API credentials

The API needs three values: your API Explorer **username** and **password** (used to get a
1-hour ID token, renewed automatically) and the **subscription key**.

1. Sign in at https://apiexplorer.ercot.com
2. Go to your profile / Products > Public API subscription and regenerate the **Primary key**, then copy it.
3. In Streamlit Cloud open the app > **Settings > Secrets** and paste:

```toml
ERCOT_USERNAME = "you@company.com"
ERCOT_PASSWORD = "..."
ERCOT_SUBSCRIPTION_KEY = "..."
```

4. Save, then use **Test connection** in the app sidebar.

The API allows about 30 requests a minute and blocks requests from outside the US.
The app spaces its calls and caches each node's prices for 6 hours.

## Which price report is used

* **Resource nodes, hubs, load zones** → NP4-190-CD DAM Settlement Point Prices
* **Electrical buses** (substations with no resource node) → NP4-183-CD DAM Hourly LMPs
* **Real-time 15-min** (selectable per node) → NP6-905-CD, averaged to the hour

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```
