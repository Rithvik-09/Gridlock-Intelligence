"""
Step 2: DBSCAN spatial clustering to find parking violation hotspots.
Step 3: Compute Congestion Impact Score (CIS) per hotspot.

Input : violations_clean.parquet
Output: hotspots.parquet (one row per hotspot, with CIS + components)
        violations_with_cluster.parquet (raw violations tagged with cluster_id)
"""
import pandas as pd
import numpy as np
from sklearn.cluster import DBSCAN

IN_PATH = '/home/claude/gridlock/violations_clean.parquet'
OUT_HOTSPOTS = '/home/claude/gridlock/hotspots.parquet'
OUT_VIOLATIONS = '/home/claude/gridlock/violations_with_cluster.parquet'

EARTH_RADIUS_M = 6371000
EPS_METERS = 40
MIN_SAMPLES = 10

# Study period length in days, used to normalize daily rate
STUDY_PERIOD_DAYS = 150  # ~5 months (Nov 2023 - Apr 2024)


def run_dbscan(df):
    coords = np.radians(df[['latitude', 'longitude']].values)
    eps_rad = EPS_METERS / EARTH_RADIUS_M
    db = DBSCAN(eps=eps_rad, min_samples=MIN_SAMPLES, metric='haversine', n_jobs=-1)
    labels = db.fit_predict(coords)
    df = df.copy()
    df['cluster_id'] = labels
    return df


def time_concentration_score(hour_series):
    """
    Measures how concentrated violations are in specific hours (peak-hour bias)
    vs. spread evenly across the day. Higher = more peak-hour concentrated =
    worse for live traffic flow (matters more during commute hours).
    Uses normalized entropy: low entropy (concentrated) -> high score.
    """
    counts = hour_series.value_counts(normalize=True)
    counts = counts[counts > 0]
    entropy = -(counts * np.log(counts)).sum()
    max_entropy = np.log(24)
    concentration = 1 - (entropy / max_entropy)  # 0 = spread evenly, 1 = single hour
    return concentration


def peak_hour_fraction(hour_series):
    """Fraction of violations occurring during commute peak windows (7-11, 16-20)."""
    is_peak = hour_series.between(7, 10) | hour_series.between(16, 19)
    return is_peak.mean()


def build_hotspots(df):
    clustered = df[df['cluster_id'] != -1].copy()

    rows = []
    for cid, g in clustered.groupby('cluster_id'):
        n_violations = len(g)
        days_active = g['date'].nunique()
        violation_rate_per_day = n_violations / STUDY_PERIOD_DAYS

        avg_severity = g['max_severity'].mean()
        total_severity_load = g['sum_severity'].sum()
        avg_vehicle_weight = g['vehicle_weight'].mean()

        time_conc = time_concentration_score(g['hour'])
        peak_frac = peak_hour_fraction(g['hour'])

        pct_at_junction = g['at_junction'].mean()
        pct_main_road = (g['primary_violation'] == 'PARKING IN A MAIN ROAD').mean()
        pct_double_parking = (g['primary_violation'] == 'DOUBLE PARKING').mean()

        dominant_station = g['police_station'].mode().iloc[0]
        dominant_junction = g['junction_name'].mode().iloc[0]
        dominant_vehicle = g['vehicle_type'].mode().iloc[0]
        dominant_violation = g['primary_violation'].mode().iloc[0]

        rows.append({
            'cluster_id': cid,
            'centroid_lat': g['latitude'].mean(),
            'centroid_lon': g['longitude'].mean(),
            'n_violations': n_violations,
            'days_active': days_active,
            'violation_rate_per_day': violation_rate_per_day,
            'avg_severity': avg_severity,
            'total_severity_load': total_severity_load,
            'avg_vehicle_weight': avg_vehicle_weight,
            'time_concentration': time_conc,
            'peak_hour_fraction': peak_frac,
            'pct_at_junction': pct_at_junction,
            'pct_main_road': pct_main_road,
            'pct_double_parking': pct_double_parking,
            'police_station': dominant_station,
            'junction_name': dominant_junction,
            'dominant_vehicle': dominant_vehicle,
            'dominant_violation': dominant_violation,
        })

    hotspots = pd.DataFrame(rows)
    return hotspots


def compute_cis(hotspots):
    """
    Congestion Impact Score (CIS): composite 0-100 score.

    Design principle: a hotspot's *scale* (how often illegal parking happens there)
    should be the dominant driver -- a spot with 50,000 violations is a bigger
    enforcement priority than a spot with 11, even if those 11 are individually
    severe. So CIS = Volume x Intensity, not a flat weighted average of unrelated
    components (which lets small high-severity clusters outrank chronic mega-hotspots).

      Volume    - log-scaled, robust-normalized violation rate (the base)
      Intensity - a multiplier in [0.5, 1.5] built from severity, vehicle
                  footprint, road context (junction/main-road/double-parking),
                  and peak-hour time concentration. A hotspot with average
                  intensity gets multiplier ~1.0 (no boost/penalty); a hotspot
                  with severe, peak-hour, main-road violations gets boosted up
                  to 1.5x; a hotspot with mild, off-peak, footpath-only
                  violations gets discounted down to 0.5x.

    This keeps volume as the backbone (matches enforcement intuition: chronic
    spots matter most) while still letting severity/context/timing meaningfully
    re-rank hotspots of similar size.
    """
    h = hotspots.copy()

    def norm(s, clip_pct=99):
        """
        Robust min-max normalization: clip at the given percentile before scaling,
        so a handful of extreme outlier hotspots don't compress the rest of the
        distribution toward zero. Values above the clip are capped at 1.0.
        """
        lo = s.min()
        hi = np.percentile(s, clip_pct)
        if hi == lo:
            return s * 0
        scaled = (s - lo) / (hi - lo)
        return scaled.clip(0, 1)

    # --- Volume: the primary driver ---
    vol_score = norm(np.log1p(h['violation_rate_per_day']))

    # --- Intensity components (each 0-1) ---
    severity_score = norm(h['avg_severity'])
    footprint_score = norm(h['avg_vehicle_weight'])
    road_context_score = norm(
        0.4 * h['pct_at_junction'] + 0.4 * h['pct_main_road'] + 0.2 * h['pct_double_parking']
    )
    time_risk_score = norm(0.5 * h['time_concentration'] + 0.5 * h['peak_hour_fraction'])

    h['volume_score'] = vol_score
    h['severity_score'] = severity_score
    h['footprint_score'] = footprint_score
    h['road_context_score'] = road_context_score
    h['time_risk_score'] = time_risk_score

    # Intensity sub-weights (sum to 1) -- severity & road context matter most
    # for *how disruptive* a violation is; footprint & timing are secondary modifiers.
    intensity_raw = (
        0.35 * severity_score +
        0.15 * footprint_score +
        0.30 * road_context_score +
        0.20 * time_risk_score
    )
    # Map intensity_raw [0,1] -> multiplier [0.5, 1.5]
    h['intensity_multiplier'] = 0.5 + intensity_raw

    # Volume is the backbone (scaled to 0-100), intensity re-ranks within that
    h['CIS'] = (100 * vol_score * h['intensity_multiplier']).clip(0, 100)

    h = h.sort_values('CIS', ascending=False).reset_index(drop=True)
    h['rank'] = h.index + 1

    p90 = np.percentile(h['CIS'], 90)
    p70 = np.percentile(h['CIS'], 70)
    p40 = np.percentile(h['CIS'], 40)

    def tier(score):
        if score >= p90: return 'Critical'
        if score >= p70: return 'High'
        if score >= p40: return 'Moderate'
        return 'Low'
    h['priority_tier'] = h['CIS'].apply(tier)

    return h


def main():
    df = pd.read_parquet(IN_PATH)
    print(f"Loaded {len(df):,} violations")

    print("Running DBSCAN...")
    df = run_dbscan(df)
    n_clusters = df[df.cluster_id != -1]['cluster_id'].nunique()
    n_noise = (df.cluster_id == -1).sum()
    print(f"Clusters: {n_clusters}, Noise points: {n_noise} ({n_noise/len(df)*100:.1f}%)")

    print("Building hotspot summaries...")
    hotspots = build_hotspots(df)

    print("Computing Congestion Impact Score...")
    hotspots = compute_cis(hotspots)

    print("\nTop 10 hotspots by CIS:")
    print(hotspots[['rank', 'cluster_id', 'junction_name', 'police_station', 'n_violations',
                     'CIS', 'priority_tier']].head(10).to_string(index=False))

    print("\nPriority tier distribution:")
    print(hotspots['priority_tier'].value_counts())

    hotspots.to_parquet(OUT_HOTSPOTS, index=False)
    df.to_parquet(OUT_VIOLATIONS, index=False)
    print(f"\nSaved hotspots -> {OUT_HOTSPOTS}")
    print(f"Saved violations w/ cluster -> {OUT_VIOLATIONS}")


if __name__ == '__main__':
    main()
