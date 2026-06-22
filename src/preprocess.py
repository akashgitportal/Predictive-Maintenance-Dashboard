import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import joblib
import os

# ── Constants ──────────────────────────────────────────────────────────────────
DATA_PATH      = "data/train_FD001.txt"
ARTIFACTS_PATH = "artifacts/"
FAILURE_WINDOW = 30      # label = 1 if RUL <= 30 cycles
RUL_CAP        = 125     # cap very high RUL values (early healthy life)
WINDOW         = 30      # rolling window size for trend features

DEAD_SENSORS = ['s1', 's5', 's6', 's10', 's16', 's18', 's19']

COLS = (
    ['unit', 'cycle'] +
    [f'op_{i}' for i in range(1, 4)] +
    [f's{i}'  for i in range(1, 22)]
)


# ── Load raw data ──────────────────────────────────────────────────────────────
def load_data(path=DATA_PATH):
    df = pd.read_csv(path, sep=r'\s+', header=None)
    df = df.iloc[:, :26]
    df.columns = COLS
    print(f"[load]        shape={df.shape}  engines={df['unit'].nunique()}")
    return df


# ── Drop flat sensors ──────────────────────────────────────────────────────────
def drop_dead_sensors(df):
    df = df.drop(columns=DEAD_SENSORS)
    print(f"[drop_sensors] removed {DEAD_SENSORS}")
    return df


# ── Compute RUL and classification label ──────────────────────────────────────
def add_rul_and_label(df):
    df['RUL']   = df.groupby('unit')['cycle'].transform('max') - df['cycle']
    df['label'] = (df['RUL'] <= FAILURE_WINDOW).astype(int)
    pct = df['label'].mean() * 100
    print(f"[rul+label]   RUL range 0–{df['RUL'].max()}  |  near-failure rows: {pct:.1f}%")
    return df


# ── Rolling mean + std features ───────────────────────────────────────────────
def add_rolling_features(df):
    live_sensors = [c for c in df.columns if c.startswith('s')]
    for s in live_sensors:
        grp = df.groupby('unit')[s]
        df[f'{s}_mean'] = grp.transform(
            lambda x: x.rolling(WINDOW, min_periods=1).mean()
        )
        df[f'{s}_std'] = grp.transform(
            lambda x: x.rolling(WINDOW, min_periods=1).std().fillna(0)
        )
    print(f"[rolling]     added mean+std for {len(live_sensors)} sensors  (window={WINDOW})")
    return df


# ── Scale features to [0, 1] ──────────────────────────────────────────────────
def scale_features(df, save_scaler=True):
    feature_cols = [
        c for c in df.columns
        if c not in ['unit', 'cycle', 'RUL', 'label']
        and not c.startswith('op_')
    ]
    scaler = MinMaxScaler()
    df[feature_cols] = scaler.fit_transform(df[feature_cols])

    if save_scaler:
        os.makedirs(ARTIFACTS_PATH, exist_ok=True)
        joblib.dump(scaler,       ARTIFACTS_PATH + "scaler.pkl")
        joblib.dump(feature_cols, ARTIFACTS_PATH + "feature_cols.pkl")
        live = [c for c in df.columns if c.startswith('s') and '_' not in c]
        joblib.dump(live,         ARTIFACTS_PATH + "live_sensors.pkl")
        print(f"[scale]       scaler + feature list saved to {ARTIFACTS_PATH}")

    return df, feature_cols


# ── Master pipeline ───────────────────────────────────────────────────────────
def run_preprocessing():
    df = load_data()
    df = drop_dead_sensors(df)
    df = add_rul_and_label(df)
    df = add_rolling_features(df)
    df, feature_cols = scale_features(df)
    print(f"[done]        final shape={df.shape}  features={len(feature_cols)}")
    return df, feature_cols


# ── Run directly ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df, feature_cols = run_preprocessing()
    print("\nSample output (last 3 rows of engine 1):")
    cols_to_show = ['unit', 'cycle', 's3_mean', 's11_mean', 'RUL', 'label']
    print(df[df['unit'] == 1][cols_to_show].tail(3).to_string(index=False))