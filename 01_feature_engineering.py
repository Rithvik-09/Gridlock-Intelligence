"""
Step 1: Clean raw violation data and engineer features.
Input : jan_to_may_police_violation_anonymized.csv
Output: violations_clean.parquet
"""
import pandas as pd
import ast
import numpy as np

RAW_PATH = '/mnt/user-data/uploads/jan_to_may_police_violation_anonymized791b166__1_.csv'
OUT_PATH = '/home/claude/gridlock/violations_clean.parquet'

# ---- Severity weights: how much each violation type contributes to congestion ----
# Parking-congestion-relevant violations only. Non-parking violations (number plate,
# helmet, mobile phone, fare disputes) are excluded -- they don't block traffic flow.
SEVERITY_WEIGHTS = {
    "PARKING IN A MAIN ROAD": 5,
    "PARKING NEAR ROAD CROSSING": 5,
    "PARKING NEAR TRAFFIC LIGHT OR ZEBRA CROSS": 5,
    "DOUBLE PARKING": 4,
    "PARKING OPPOSITE TO ANOTHER PARKED VEHICLE": 4,
    "WRONG PARKING": 3,
    "PARKING NEAR BUSTOP/SCHOOL/HOSPITAL ETC": 3,
    "PARKING ON FOOTPATH": 2,
    "PARKING OTHER THAN BUS STOP": 2,
    "NO PARKING": 2,
    # non-congestion violations -> weight 0, will be excluded from impact scoring
    "DEFECTIVE NUMBER PLATE": 0,
    "USING BLACK FILM/OTHER MATERIALS": 0,
    "WITHOUT SIDE MIRROR": 0,
    "H T V PROHIBITED": 0,
    "REFUSE TO GO FOR HIRE": 0,
    "DEMANDING EXCESS FARE": 0,
    "OBSTRUCTING DRIVER": 0,
    "AGAINST ONE WAY/NO ENTRY": 0,
    "FAIL TO USE SAFETY BELTS": 0,
    "VIOLATING LANE DISIPLINE": 0,
    "RIDER NOT WEARING HELMET": 0,
    "2W/3W - USING MOBILE PHONE": 0,
    "OTHER - USING MOBILE PHONE": 0,
    "CARRYING LENGHTY MATERIAL": 0,
    "JUMPING TRAFFIC SIGNAL": 0,
    "U TURN PROHIBITED": 0,
    "STOPING ON WHITE/STOP LINE": 0,
}

# Vehicle footprint weight -- bigger vehicles block more road width/length
VEHICLE_WEIGHTS = {
    "SCOOTER": 1.0, "MOTOR CYCLE": 1.0, "MOPED": 1.0,
    "CAR": 2.0, "JEEP": 2.0, "VAN": 2.2,
    "PASSENGER AUTO": 1.5, "GOODS AUTO": 1.5,
    "MAXI-CAB": 2.5, "TEMPO": 2.5, "MINI LORRY": 3.0,
    "LGV": 3.0, "HGV": 4.0, "LORRY/GOODS VEHICLE": 4.0, "TANKER": 4.0,
    "PRIVATE BUS": 4.5, "BUS (BMTC/KSRTC)": 4.5, "TOURIST BUS": 4.5,
    "FACTORY BUS": 4.5, "SCHOOL VEHICLE": 4.0, "TRACTOR": 3.0,
    "OTHERS": 1.5,
}


def parse_list(s):
    try:
        v = ast.literal_eval(s)
        return v if isinstance(v, list) else [s]
    except Exception:
        return [str(s)]


def main():
    print("Loading raw CSV...")
    df = pd.read_csv(
        RAW_PATH, low_memory=False,
        usecols=['id', 'latitude', 'longitude', 'location', 'vehicle_type',
                  'violation_type', 'offence_code', 'created_datetime',
                  'police_station', 'junction_name', 'validation_status']
    )
    print(f"Raw rows: {len(df):,}")

    # --- Drop rows with missing/invalid coordinates ---
    df = df.dropna(subset=['latitude', 'longitude'])
    df = df[(df.latitude.between(12.7, 13.4)) & (df.longitude.between(77.3, 77.9))]  # Bengaluru bbox sanity filter

    # --- Parse datetime ---
    df['created_datetime'] = pd.to_datetime(df['created_datetime'], errors='coerce', utc=True)
    df = df.dropna(subset=['created_datetime'])
    df['created_datetime'] = df['created_datetime'].dt.tz_convert('Asia/Kolkata')

    df['hour'] = df['created_datetime'].dt.hour
    df['dow'] = df['created_datetime'].dt.dayofweek  # 0=Mon
    df['date'] = df['created_datetime'].dt.date
    df['week'] = df['created_datetime'].dt.isocalendar().week
    df['is_weekend'] = df['dow'].isin([5, 6])

    # time-of-day bucket (peak hour modeling)
    def tod_bucket(h):
        if 7 <= h < 11: return 'morning_peak'
        if 11 <= h < 16: return 'midday'
        if 16 <= h < 20: return 'evening_peak'
        if 20 <= h < 23: return 'night'
        return 'late_night'
    df['tod_bucket'] = df['hour'].apply(tod_bucket)

    # --- Parse violation tags & compute severity ---
    print("Parsing violation tags...")
    df['violation_list'] = df['violation_type'].apply(parse_list)
    df['n_tags'] = df['violation_list'].apply(len)
    df['max_severity'] = df['violation_list'].apply(
        lambda tags: max((SEVERITY_WEIGHTS.get(t, 0) for t in tags), default=0)
    )
    df['sum_severity'] = df['violation_list'].apply(
        lambda tags: sum(SEVERITY_WEIGHTS.get(t, 0) for t in tags)
    )
    df['primary_violation'] = df['violation_list'].apply(lambda tags: tags[0] if tags else 'UNKNOWN')

    # --- Vehicle footprint weight ---
    df['vehicle_weight'] = df['vehicle_type'].map(VEHICLE_WEIGHTS).fillna(1.5)

    # --- Drop non-congestion-relevant violations (severity 0) for impact scoring,
    #     but KEEP them tagged in case we want volume-only views ---
    df['is_congestion_relevant'] = df['max_severity'] > 0

    # --- Road context proxy from junction_name ---
    df['at_junction'] = df['junction_name'] != 'No Junction'

    # --- Validation status: treat rejected/duplicate as noise ---
    df['is_valid'] = ~df['validation_status'].isin(['rejected', 'duplicate'])

    print(f"Clean rows: {len(df):,}")
    print(f"Congestion-relevant rows: {df['is_congestion_relevant'].sum():,}")
    print(f"Date range: {df['created_datetime'].min()} to {df['created_datetime'].max()}")

    keep_cols = ['id', 'latitude', 'longitude', 'location', 'vehicle_type', 'vehicle_weight',
                 'primary_violation', 'n_tags', 'max_severity', 'sum_severity',
                 'is_congestion_relevant', 'police_station', 'junction_name', 'at_junction',
                 'created_datetime', 'hour', 'dow', 'date', 'week', 'is_weekend', 'tod_bucket',
                 'validation_status', 'is_valid']
    df_out = df[keep_cols].copy()
    df_out.to_parquet(OUT_PATH, index=False)
    print(f"Saved -> {OUT_PATH}  ({df_out.shape})")


if __name__ == '__main__':
    main()
