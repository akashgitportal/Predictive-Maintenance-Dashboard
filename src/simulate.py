import pandas as pd
import numpy as np
import joblib
import os

ARTIFACTS_PATH = "artifacts/"
DATA_PATH      = "data/train_FD001.txt"

# ── Load real engine data once ─────────────────────────────────────────────────
def load_real_engines() -> pd.DataFrame:
    from src.preprocess import load_data, drop_dead_sensors
    df = load_data()
    df = drop_dead_sensors(df)
    return df

# ── Each dashboard engine maps to a REAL engine at a specific life stage ───────
#
#   real_unit  : which NASA engine (1–100) to pull data from
#   life_stage : 'early'  = first 30 cycles (healthy)
#                'middle' = middle 30 cycles (mild wear)
#                'late'   = last 30 cycles   (near failure)
#
FLEET_PROFILES = {
    'ENGINE-01': {'real_unit': 3,  'life_stage': 'early',   'window_pct': None },  # healthy
    'ENGINE-02': {'real_unit': 8,  'life_stage': 'early',   'window_pct': None },  # healthy
    'ENGINE-03': {'real_unit': 15, 'life_stage': 'early',   'window_pct': None },  # healthy
    'ENGINE-04': {'real_unit': 22, 'life_stage': 'late',    'window_pct': None },  # critical
    'ENGINE-05': {'real_unit': 35, 'life_stage': 'late',    'window_pct': None },  # critical
    'ENGINE-06': {'real_unit': 1,  'life_stage': 'window',  'window_pct': 0.65 },  # warning 0.66
    'ENGINE-07': {'real_unit': 56, 'life_stage': 'late',    'window_pct': None },  # critical
    'ENGINE-08': {'real_unit': 19, 'life_stage': 'window',  'window_pct': 0.60 },  # warning 0.67
    'ENGINE-09': {'real_unit': 54, 'life_stage': 'window',  'window_pct': 0.75 },  # warning 0.67
    'ENGINE-10': {'real_unit': 84, 'life_stage': 'window',  'window_pct': 0.75 },  # warning 0.46
}

_df_cache = None

def _get_df():
    global _df_cache
    if _df_cache is None:
        _df_cache = load_real_engines()
    return _df_cache


def get_engine_history(engine_id: str, cycles: int = 30) -> list[dict]:
    """
    Pull real sensor history for a named dashboard engine.
    Supports early, late, and percentage-based window stages.
    Small noise added each call to simulate live sensor jitter.
    """
    profile      = FLEET_PROFILES.get(
        engine_id,
        {'real_unit': 1, 'life_stage': 'early', 'window_pct': None}
    )

    df           = _get_df()
    live_sensors = joblib.load(ARTIFACTS_PATH + "live_sensors.pkl")
    unit_df      = df[df['unit'] == profile['real_unit']][live_sensors].copy()
    total        = len(unit_df)
    stage        = profile['life_stage']

    if stage == 'early':
        # first 30 cycles — fully healthy
        window = unit_df.head(cycles)

    elif stage == 'late':
        # last 30 cycles — about to fail
        window = unit_df.tail(cycles)

    elif stage == 'window':
        # exact percentage window found by diagnostic scan
        pct   = profile['window_pct']
        start = int(total * pct)
        end   = min(start + cycles, total)
        window = unit_df.iloc[start:end]

    else:
        window = unit_df.head(cycles)

    # add tiny noise (±5% of std) to simulate live sensor jitter
    noisy = window.copy()
    for col in live_sensors:
        col_std     = noisy[col].std()
        noise       = np.random.normal(0, col_std * 0.05, size=len(noisy))
        noisy[col]  = noisy[col] + noise

    return noisy.to_dict('records')


# ── Self test ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from predict import predict_health

    print("=" * 55)
    print("Real Engine Data — Fleet Prediction Test")
    print("=" * 55)

    for engine_id, profile in FLEET_PROFILES.items():
        history = get_engine_history(engine_id, cycles=30)
        result  = predict_health(history)
        stage   = profile['life_stage'].upper()
        unit    = profile['real_unit']
        print(f"\n{engine_id}  [real unit={unit:<3} stage={stage:<7}]")
        print(f"  risk_score : {result['risk_score']}")
        print(f"  status     : {result['status']}")