"""
Step 4: Forecast future violation volume per hotspot using LightGBM.

This turns the system from REACTIVE (looking at past violations) to PROACTIVE
(predicting which hotspots will spike next week, so patrols can be pre-positioned).

Input : violations_with_cluster.parquet, hotspots.parquet
Output: forecast_model.txt (LightGBM model)
        hotspot_forecast.parquet (next 7-day predicted volume per hotspot)
"""
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error, mean_squared_error

VIOL_PATH = '/home/claude/gridlock/violations_with_cluster.parquet'
HOTSPOT_PATH = '/home/claude/gridlock/hotspots.parquet'
MODEL_OUT = '/home/claude/gridlock/forecast_model.txt'
FORECAST_OUT = '/home/claude/gridlock/hotspot_forecast.parquet'

MIN_HOTSPOT_VIOLATIONS = 20  # only forecast hotspots with enough history to be meaningful


def build_daily_panel(df, hotspots):
    """Build a complete (cluster_id x date) panel, filling zero-violation days."""
    df = df[df.cluster_id != -1].copy()
    df['date'] = pd.to_datetime(df['date'])

    eligible_clusters = hotspots[hotspots.n_violations >= MIN_HOTSPOT_VIOLATIONS]['cluster_id'].values
    df = df[df.cluster_id.isin(eligible_clusters)]

    daily = df.groupby(['cluster_id', 'date']).agg(
        n_violations=('id', 'count'),
        avg_severity=('max_severity', 'mean'),
    ).reset_index()

    full_dates = pd.date_range(df['date'].min(), df['date'].max(), freq='D')
    panels = []
    for cid in eligible_clusters:
        sub = daily[daily.cluster_id == cid].set_index('date').reindex(full_dates)
        sub['cluster_id'] = cid
        sub['n_violations'] = sub['n_violations'].fillna(0)
        sub['avg_severity'] = sub['avg_severity'].fillna(0)
        sub = sub.reset_index().rename(columns={'index': 'date'})
        panels.append(sub)
    panel = pd.concat(panels, ignore_index=True)
    return panel


def engineer_panel_features(panel, hotspots):
    panel = panel.sort_values(['cluster_id', 'date']).reset_index(drop=True)

    # calendar features
    panel['dow'] = panel['date'].dt.dayofweek
    panel['is_weekend'] = panel['dow'].isin([5, 6]).astype(int)
    panel['day_of_month'] = panel['date'].dt.day
    panel['month'] = panel['date'].dt.month

    # lag + rolling features per cluster
    g = panel.groupby('cluster_id')['n_violations']
    panel['lag_1'] = g.shift(1)
    panel['lag_7'] = g.shift(7)
    panel['roll_mean_7'] = g.shift(1).rolling(7).mean().reset_index(level=0, drop=True)
    panel['roll_mean_14'] = g.shift(1).rolling(14).mean().reset_index(level=0, drop=True)
    panel['roll_std_7'] = g.shift(1).rolling(7).std().reset_index(level=0, drop=True)

    # static hotspot features (merge in)
    static_cols = ['cluster_id', 'avg_severity', 'avg_vehicle_weight', 'pct_at_junction',
                   'pct_main_road', 'pct_double_parking', 'CIS']
    panel = panel.merge(
        hotspots[static_cols].rename(columns={'avg_severity': 'hotspot_avg_severity'}),
        on='cluster_id', how='left'
    )

    panel = panel.dropna(subset=['lag_7', 'roll_mean_14'])  # need enough history
    return panel


def main():
    df = pd.read_parquet(VIOL_PATH)
    hotspots = pd.read_parquet(HOTSPOT_PATH)

    print("Building daily panel...")
    panel = build_daily_panel(df, hotspots)
    print(f"Panel shape: {panel.shape}, hotspots covered: {panel.cluster_id.nunique()}")

    print("Engineering features...")
    panel = engineer_panel_features(panel, hotspots)
    print(f"Panel after feature eng + dropna: {panel.shape}")

    feature_cols = [
        'dow', 'is_weekend', 'day_of_month', 'month',
        'lag_1', 'lag_7', 'roll_mean_7', 'roll_mean_14', 'roll_std_7',
        'hotspot_avg_severity', 'avg_vehicle_weight', 'pct_at_junction',
        'pct_main_road', 'pct_double_parking', 'CIS', 'cluster_id',
    ]
    target_col = 'n_violations'

    # time-based split: last 14 days as test
    split_date = panel['date'].max() - pd.Timedelta(days=14)
    train = panel[panel['date'] <= split_date]
    test = panel[panel['date'] > split_date]
    print(f"Train: {train.shape}, Test: {test.shape}, split date: {split_date.date()}")

    cat_features = ['cluster_id', 'dow', 'month']
    for c in cat_features:
        train[c] = train[c].astype('category')
        test[c] = test[c].astype('category')

    train_set = lgb.Dataset(train[feature_cols], label=train[target_col], categorical_feature=cat_features)
    val_set = lgb.Dataset(test[feature_cols], label=test[target_col], categorical_feature=cat_features, reference=train_set)

    params = {
        'objective': 'poisson',  # count data -> poisson objective fits better than plain regression
        'metric': 'mae',
        'learning_rate': 0.05,
        'num_leaves': 31,
        'min_data_in_leaf': 20,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'verbose': -1,
    }

    print("Training LightGBM...")
    model = lgb.train(
        params, train_set, num_boost_round=500,
        valid_sets=[val_set], callbacks=[lgb.early_stopping(30), lgb.log_evaluation(50)]
    )

    preds = model.predict(test[feature_cols], num_iteration=model.best_iteration)
    preds = np.clip(preds, 0, None)
    mae = mean_absolute_error(test[target_col], preds)
    rmse = np.sqrt(mean_squared_error(test[target_col], preds))
    print(f"\nTest MAE: {mae:.3f}  RMSE: {rmse:.3f}")
    print(f"Baseline (predict last value, lag_1) MAE: {mean_absolute_error(test[target_col], test['lag_1']):.3f}")

    importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': model.feature_importance(importance_type='gain')
    }).sort_values('importance', ascending=False)
    print("\nFeature importance:")
    print(importance.to_string(index=False))

    model.save_model(MODEL_OUT)

    # --- Generate next-7-day forecast per hotspot using latest available features ---
    latest = panel.sort_values('date').groupby('cluster_id').tail(1).copy()
    forecasts = []
    for horizon in range(1, 8):
        future_date = latest['date'].max() + pd.Timedelta(days=horizon)
        f = latest.copy()
        f['date'] = future_date
        f['dow'] = future_date.dayofweek
        f['is_weekend'] = int(future_date.dayofweek in [5, 6])
        f['day_of_month'] = future_date.day
        f['month'] = future_date.month
        for c in cat_features:
            f[c] = f[c].astype('category')
        f['predicted_violations'] = np.clip(model.predict(f[feature_cols], num_iteration=model.best_iteration), 0, None)
        forecasts.append(f[['cluster_id', 'date', 'predicted_violations']])

    forecast_df = pd.concat(forecasts, ignore_index=True)
    weekly_forecast = forecast_df.groupby('cluster_id')['predicted_violations'].sum().reset_index()
    weekly_forecast = weekly_forecast.rename(columns={'predicted_violations': 'predicted_next_7day_violations'})
    weekly_forecast = weekly_forecast.merge(
        hotspots[['cluster_id', 'junction_name', 'police_station', 'CIS', 'priority_tier', 'centroid_lat', 'centroid_lon']],
        on='cluster_id', how='left'
    )
    weekly_forecast = weekly_forecast.sort_values('predicted_next_7day_violations', ascending=False)

    weekly_forecast.to_parquet(FORECAST_OUT, index=False)
    print(f"\nSaved 7-day forecast -> {FORECAST_OUT}")
    print("\nTop 10 hotspots by predicted next-week volume:")
    print(weekly_forecast.head(10).to_string(index=False))


if __name__ == '__main__':
    main()
