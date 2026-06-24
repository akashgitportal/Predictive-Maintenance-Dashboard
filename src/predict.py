import pandas as pd
import numpy as np
import joblib

# ── Constants ──────────────────────────────────────────────────────────────────
ARTIFACTS_PATH = "artifacts/"
WINDOW         = 30
FAILURE_WINDOW = 30

# ── Load saved artifacts once at startup ──────────────────────────────────────
model        = joblib.load(ARTIFACTS_PATH + "model.pkl")
scaler       = joblib.load(ARTIFACTS_PATH + "scaler.pkl")
feature_cols = joblib.load(ARTIFACTS_PATH + "feature_cols.pkl")
live_sensors = joblib.load(ARTIFACTS_PATH + "live_sensors.pkl")

print(f"[predict] model + scaler loaded  |  features={len(feature_cols)}")


# ── Build features from raw sensor readings ───────────────────────────────────
def build_features(sensor_history: list[dict]) -> pd.DataFrame:
    """
    sensor_history : list of dicts, each dict = one cycle's readings
                     e.g. [{'s2': 642.1, 's3': 1589.0, ...}, ...]
                     must have at least 1 entry, ideally 30+ for rolling to work

    Returns a single-row DataFrame with all 42 scaled features,
    ready to pass directly into model.predict()
    """
    df = pd.DataFrame(sensor_history)

    # add rolling mean + std for each sensor
    for s in live_sensors:
        if s in df.columns:
            df[f'{s}_mean'] = df[s].rolling(WINDOW, min_periods=1).mean()
            df[f'{s}_std']  = df[s].rolling(WINDOW, min_periods=1).std().fillna(0)

    # take only the latest row (most recent cycle)
    latest = df.tail(1).copy()

    # keep only the 42 feature columns the model was trained on
    for col in feature_cols:
        if col not in latest.columns:
            latest[col] = 0.0          # fill missing with 0 (safe default)

    latest = latest[feature_cols]

    # scale using the saved scaler
    latest_scaled = scaler.transform(latest)
    latest_df     = pd.DataFrame(latest_scaled, columns=feature_cols)

    return latest_df


# ── Core prediction function ──────────────────────────────────────────────────
def predict_health(sensor_history: list[dict]) -> dict:
    """
    Takes raw sensor history, returns prediction dict with:
      - risk_score     : float 0–1 (probability of near-failure)
      - status         : 'CRITICAL' | 'WARNING' | 'HEALTHY'
      - recommendation : plain English action
    """
    features    = build_features(sensor_history)
    risk_score  = float(model.predict_proba(features)[0][1])
    label       = int(model.predict(features)[0])

    # ── Risk thresholds ───────────────────────────────────────────────────────
    if risk_score >= 0.75:
        status         = "CRITICAL"
        recommendation = "Immediate maintenance required. Schedule shutdown now."
    elif risk_score >= 0.40:
        status         = "WARNING"
        recommendation = "Elevated risk detected. Plan maintenance within 10 cycles."
    else:
        status         = "HEALTHY"
        recommendation = "Engine operating normally. Continue scheduled monitoring."

    return {
        "risk_score"     : round(risk_score, 4),
        "status"         : status,
        "label"          : label,
        "recommendation" : recommendation,
        "cycles_of_data" : len(sensor_history)
    }


# ── Quick self-test ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    import pandas as pd
    from preprocess import load_data, drop_dead_sensors

    print("\n── Self-test: real engine data ──────────────────────────────")

    # load real data and test on engine 1
    df = load_data()
    df = drop_dead_sensors(df)
    engine1 = df[df['unit'] == 1]

    # test 1: first 30 cycles (engine should be healthy)
    early_cycles = engine1.head(30)[live_sensors].to_dict('records')
    result_early = predict_health(early_cycles)
    print(f"\nEngine 1 — first 30 cycles (should be HEALTHY):")
    print(f"  risk_score     : {result_early['risk_score']}")
    print(f"  status         : {result_early['status']}")
    print(f"  recommendation : {result_early['recommendation']}")

    # test 2: last 30 cycles (engine should be CRITICAL)
    late_cycles = engine1.tail(30)[live_sensors].to_dict('records')
    result_late = predict_health(late_cycles)
    print(f"\nEngine 1 — last 30 cycles (should be CRITICAL):")
    print(f"  risk_score     : {result_late['risk_score']}")
    print(f"  status         : {result_late['status']}")
    print(f"  recommendation : {result_late['recommendation']}")