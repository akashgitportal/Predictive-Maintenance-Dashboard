from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import json
import os

from src.predict import predict_health, live_sensors
from src.monitor import check_drift, get_drift_history

# ── App setup ──────────────────────────────────────────────────────────────────
app = FastAPI(
    title       = "Predictive Maintenance API",
    description = "Real-time engine health prediction using NASA C-MAPSS data",
    version     = "1.0.0"
)

# allow browser dashboard to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins  = ["*"],
    allow_methods  = ["*"],
    allow_headers  = ["*"],
)

# serve dashboard folder as static files
app.mount("/static", StaticFiles(directory="dashboard"), name="static")


# ── Request / Response models ──────────────────────────────────────────────────
class SensorReading(BaseModel):
    """One cycle of sensor readings for one engine"""
    s2  : float = Field(..., example=642.0)
    s3  : float = Field(..., example=1589.0)
    s4  : float = Field(..., example=1400.0)
    s7  : float = Field(..., example=553.0)
    s8  : float = Field(..., example=2388.0)
    s9  : float = Field(..., example=9062.0)
    s11 : float = Field(..., example=47.2)
    s12 : float = Field(..., example=521.0)
    s13 : float = Field(..., example=2388.0)
    s14 : float = Field(..., example=8138.0)
    s15 : float = Field(..., example=8.4)
    s17 : float = Field(..., example=391.0)
    s20 : float = Field(..., example=38.8)
    s21 : float = Field(..., example=23.2)


class PredictRequest(BaseModel):
    """
    engine_id      : any string label e.g. 'ENGINE-01'
    sensor_history : list of recent cycle readings (ideally 30+)
    """
    engine_id      : str
    sensor_history : list[SensorReading]


class PredictResponse(BaseModel):
    engine_id      : str
    risk_score     : float
    status         : str
    label          : int
    recommendation : str
    cycles_of_data : int


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
def serve_dashboard():
    """Serve the dashboard UI"""
    return FileResponse("dashboard/index.html")


@app.get("/health")
def health_check():
    """Simple ping to confirm API is running"""
    return {"status": "ok", "message": "Predictive Maintenance API is running"}


@app.get("/sensors")
def get_sensor_list():
    """Return the list of sensors the model expects"""
    return {
        "sensors"      : live_sensors,
        "total"        : len(live_sensors),
        "description"  : "These are the 14 active sensors from NASA C-MAPSS FD001"
    }


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    """
    Main prediction endpoint.
    Send engine_id + a list of recent sensor readings.
    Returns risk score, status and recommendation.
    """
    if len(request.sensor_history) == 0:
        raise HTTPException(
            status_code = 400,
            detail      = "sensor_history must contain at least 1 reading"
        )

    # convert Pydantic models to plain dicts for predict_health()
    history_dicts = [reading.dict() for reading in request.sensor_history]

    try:
        result = predict_health(history_dicts)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return PredictResponse(
        engine_id      = request.engine_id,
        risk_score     = result["risk_score"],
        status         = result["status"],
        label          = result["label"],
        recommendation = result["recommendation"],
        cycles_of_data = result["cycles_of_data"]
    )


@app.get("/metrics")
def get_model_metrics():
    """Return saved training evaluation metrics"""
    metrics_path = "artifacts/metrics.json"
    if not os.path.exists(metrics_path):
        raise HTTPException(status_code=404, detail="metrics.json not found")
    with open(metrics_path) as f:
        return json.load(f)


@app.get("/demo/{engine_id}")
def demo_predict(engine_id: str, cycles: int = 30):
    """
    Demo endpoint — pulls real engine data from the dataset
    and runs a prediction. Use engine_id like 'early' or 'late'
    to simulate healthy vs critical states.

    Example:
      GET /demo/early?cycles=30  → healthy engine
      GET /demo/late?cycles=30   → near-failure engine
    """
    import pandas as pd
    from src.preprocess import load_data, drop_dead_sensors

    df = load_data()
    df = drop_dead_sensors(df)
    engine = df[df['unit'] == 1]

    if engine_id == "late":
        history = engine.tail(cycles)[live_sensors].to_dict('records')
    else:
        history = engine.head(cycles)[live_sensors].to_dict('records')

    result = predict_health(history)
    return {
        "engine_id" : engine_id,
        **result
    }
from src.monitor import check_drift, get_drift_history


@app.post("/drift")
def drift_check(request: PredictRequest):
    """
    Check incoming sensor data for distribution drift
    against the training data baseline.

    Send the same payload as /predict.
    Returns a drift report for each sensor.
    """
    if len(request.sensor_history) == 0:
        raise HTTPException(
            status_code=400,
            detail="sensor_history must contain at least 1 reading"
        )

    history_dicts = [reading.dict() for reading in request.sensor_history]

    try:
        report = check_drift(history_dicts)
    except FileNotFoundError as e:
        raise HTTPException(status_code=500, detail=str(e))

    return report


@app.get("/drift/history")
def drift_history():
    """
    Return the last 100 drift check results.
    Useful for the dashboard to show drift trends over time.
    """
    return get_drift_history()


@app.get("/drift/demo")
def drift_demo(scenario: str = "healthy"):
    """
    Demo drift check using real engine data.

    scenario options:
      healthy  → real data, expect no drift
      shifted  → artificially inflated sensors, expect drift
    """
    from src.preprocess import load_data, drop_dead_sensors
    from src.predict import live_sensors

    df = load_data()
    df = drop_dead_sensors(df)
    engine = df[df['unit'] == 1].head(30)[live_sensors].copy()

    if scenario == "shifted":
        engine['s3'] = engine['s3'] * 1.4
        engine['s4'] = engine['s4'] * 1.3

    report = check_drift(engine.to_dict('records'))
    return report