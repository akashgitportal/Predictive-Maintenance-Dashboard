from src.preprocess import load_data, drop_dead_sensors
from src.predict import predict_health, live_sensors
import joblib

df = load_data()
df = drop_dead_sensors(df)

print("Scanning all 100 engines for WARNING zone windows...")
print("=" * 60)

warning_engines = []

for unit in range(1, 101):
    unit_df = df[df['unit'] == unit][live_sensors]
    total   = len(unit_df)

    if total < 60:
        continue

    # scan the engine in 30-cycle windows from 70% of life onwards
    for pct in [0.5, 0.6, 0.65, 0.70, 0.75, 0.80]:
        start  = int(total * pct)
        window = unit_df.iloc[start : start + 30]
        if len(window) < 15:
            continue

        result = predict_health(window.to_dict('records'))
        score  = result['risk_score']

        if 0.35 <= score <= 0.80:
            warning_engines.append({
                'unit'  : unit,
                'pct'   : pct,
                'start' : start,
                'score' : round(score, 4),
                'status': result['status']
            })
            print(f"  unit={unit:<3}  window_start={pct*100:.0f}%  "
                  f"risk={score:.4f}  status={result['status']}")

print(f"\nTotal WARNING-zone windows found: {len(warning_engines)}")
print("\nBest candidates (0.45–0.75 range):")
best = [e for e in warning_engines if 0.45 <= e['score'] <= 0.75]
for e in best[:15]:
    print(f"  unit={e['unit']:<3}  start={e['pct']*100:.0f}%  "
          f"risk={e['score']}  → {e['status']}")