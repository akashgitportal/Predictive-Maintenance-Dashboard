import pandas as pd
import numpy as np
import joblib
import json
import os
from datetime import datetime

# ── Constants ──────────────────────────────────────────────────────────────────
ARTIFACTS_PATH   = "artifacts/"
DRIFT_LOG_PATH   = "artifacts/drift_log.json"
DRIFT_THRESHOLD  = 0.20   # if mean shifts by >20% of training range → drift
MIN_RANGE        = 0.5    # ignore sensors with range smaller than this (too sensitive)

# ── Load training reference stats (computed once from training data) ───────────
def compute_reference_stats(df: pd.DataFrame, live_sensors: list) -> dict:
    """
    Compute mean and std of each sensor from the TRAINING data.
    This becomes our baseline — what 'normal' looks like.
    Saved to artifacts so the API can load it without retraining.
    """
    stats = {}
    for s in live_sensors:
        if s in df.columns:
            stats[s] = {
                "mean" : round(float(df[s].mean()), 6),
                "std"  : round(float(df[s].std()),  6),
                "min"  : round(float(df[s].min()),  6),
                "max"  : round(float(df[s].max()),  6),
            }
    os.makedirs(ARTIFACTS_PATH, exist_ok=True)
    with open(ARTIFACTS_PATH + "reference_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(f"[monitor] reference stats saved for {len(stats)} sensors")
    return stats


# ── Load reference stats from disk ────────────────────────────────────────────
def load_reference_stats() -> dict:
    path = ARTIFACTS_PATH + "reference_stats.json"
    if not os.path.exists(path):
        raise FileNotFoundError(
            "reference_stats.json not found. Run monitor.py first to generate it."
        )
    with open(path) as f:
        return json.load(f)


# ── Check one batch of incoming data for drift ────────────────────────────────
def check_drift(incoming: list[dict]) -> dict:
    """
    Compare incoming sensor readings against training reference stats.

    For each sensor:
      - compute mean of incoming batch
      - compare to training mean
      - if shift > DRIFT_THRESHOLD * training range → flag as drifted

    Returns a drift report dict.
    """
    reference = load_reference_stats()
    df        = pd.DataFrame(incoming)

    drifted_sensors = []
    sensor_reports  = {}

    for sensor, ref in reference.items():
        if sensor not in df.columns:
            continue

        incoming_mean = float(df[sensor].mean())
        training_mean = ref["mean"]
        training_range= ref["max"] - ref["min"]

        if training_range < MIN_RANGE:
            # sensor range too tight — skip to avoid false alarms
            sensor_reports[sensor] = {
                "training_mean" : round(training_mean,  4),
                "incoming_mean" : round(incoming_mean,  4),
                "shift_pct"     : 0.0,
                "drifted"       : False,
                "note"          : "skipped — range too tight"
            }
            continue

        # shift as a fraction of the training range
        shift = abs(incoming_mean - training_mean) / training_range
        drifted = shift > DRIFT_THRESHOLD

        sensor_reports[sensor] = {
            "training_mean" : round(training_mean,  4),
            "incoming_mean" : round(incoming_mean,  4),
            "shift_pct"     : round(shift * 100,    2),
            "drifted"       : drifted
        }

        if drifted:
            drifted_sensors.append(sensor)

    overall_drift = len(drifted_sensors) > 0

    report = {
        "timestamp"       : datetime.now().isoformat(),
        "overall_drift"   : overall_drift,
        "drifted_sensors" : drifted_sensors,
        "total_sensors"   : len(sensor_reports),
        "drift_count"     : len(drifted_sensors),
        "threshold_used"  : DRIFT_THRESHOLD,
        "sensor_detail"   : sensor_reports
    }

    # append to drift log
    _append_drift_log(report)
    return report


# ── Append to running drift log ───────────────────────────────────────────────
def _append_drift_log(report: dict):
    log = []
    if os.path.exists(DRIFT_LOG_PATH):
        with open(DRIFT_LOG_PATH) as f:
            try:
                log = json.load(f)
            except json.JSONDecodeError:
                log = []
    log.append(report)
    log = log[-100:]   # keep last 100 checks
    with open(DRIFT_LOG_PATH, "w") as f:
        json.dump(log, f, indent=2)


# ── Get drift history ─────────────────────────────────────────────────────────
def get_drift_history() -> list:
    if not os.path.exists(DRIFT_LOG_PATH):
        return []
    with open(DRIFT_LOG_PATH) as f:
        try:
            return json.load(f)
        except json.JSONDecodeError:
            return []


# ── Run standalone: generate reference stats from training data ───────────────
if __name__ == "__main__":
    from preprocess import load_data, drop_dead_sensors

    print("=" * 55)
    print("Generating reference stats from training data...")
    print("=" * 55)

    df           = load_data()
    df           = drop_dead_sensors(df)
    live_sensors = [c for c in df.columns if c.startswith('s')]
    stats        = compute_reference_stats(df, live_sensors)

    print("\nSample reference stats:")
    for s in ['s2', 's3', 's4', 's11']:
        st = stats[s]
        print(f"  {s}: mean={st['mean']}  std={st['std']}  "
              f"range=[{st['min']}, {st['max']}]")

    print("\n── Simulating drift check (healthy data) ──────────────")
    healthy_sample = df[df['unit'] == 1].head(30)[live_sensors].to_dict('records')
    report = check_drift(healthy_sample)
    print(f"  Overall drift : {report['overall_drift']}")
    print(f"  Drifted sensors: {report['drifted_sensors']}")

    print("\n── Simulating drift check (artificially shifted data) ─")
    shifted = df[df['unit'] == 1].head(30)[live_sensors].copy()
    shifted['s3'] = shifted['s3'] * 1.4    # artificially inflate s3 by 40%
    shifted['s4'] = shifted['s4'] * 1.3    # inflate s4 by 30%
    report2 = check_drift(shifted.to_dict('records'))
    print(f"  Overall drift  : {report2['overall_drift']}")
    print(f"  Drifted sensors: {report2['drifted_sensors']}")
    print(f"  s3 shift       : {report2['sensor_detail']['s3']['shift_pct']}%")
    print(f"  s4 shift       : {report2['sensor_detail']['s4']['shift_pct']}%")

    print("\n✓ reference_stats.json and drift_log.json saved to artifacts/")