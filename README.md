# GridLock Intelligence — Parking-Induced Congestion Detection

Flipkart Gridlock Hackathon 2.0 — Round 2 Prototype

## What this does
Detects illegal parking hotspots from police violation data using DBSCAN spatial
clustering, scores each hotspot's real-world traffic impact using a custom
**Congestion Impact Score (CIS)**, and forecasts next-week violation volume with
LightGBM — enabling proactive, prioritized enforcement instead of reactive patrols.

## Pipeline (run in order to regenerate from raw data)
1. `01_feature_engineering.py` — cleans raw CSV, parses violation tags, computes
   severity/vehicle weights, time buckets
2. `02_hotspot_clustering_cis.py` — DBSCAN clustering (eps=40m, min_samples=10)
   + Congestion Impact Score computation
3. `03_forecasting.py` — LightGBM 7-day-ahead violation forecaster per hotspot

Outputs from these scripts are already included as CSVs so the dashboard runs
immediately without re-processing the 298K-row raw file.

## Run the dashboard
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Congestion Impact Score (CIS) — methodology
CIS = Volume × Intensity Multiplier (scaled 0-100)

- **Volume**: log-scaled, robust-normalized violation rate per hotspot (the
  primary driver — chronic hotspots matter more than isolated severe incidents)
- **Intensity Multiplier** (0.5x–1.5x): combines violation severity (does it
  block a main road / junction / cause double parking?), vehicle footprint
  (a parked truck blocks more than a scooter), and peak-hour time concentration

Hotspots are tiered into Critical / High / Moderate / Low using data-driven
percentile cutoffs (top 10% / 70-90% / 40-70% / bottom 40%).

## Files
- `app.py` — Streamlit dashboard (map, patrol priority list, forecast, hotspot deep-dive)
- `dashboard_hotspots.csv` — 1,041 hotspots with CIS scores and component breakdown
- `dashboard_forecast.csv` — 7-day-ahead predicted violation volume per hotspot
- `dashboard_violations.csv` — cleaned violation-level data with cluster assignment
