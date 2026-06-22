# Predictive Maintenance System
### NASA C-MAPSS Turbofan Engine Health Monitoring

A production-grade ML system that predicts engine failure risk from 
sensor data using the NASA C-MAPSS dataset.

## Features
- Real-time failure risk prediction (XGBoost, ROC-AUC 0.9968)
- 10-engine fleet monitoring dashboard
- Sensor drift detection against training baseline
- FastAPI REST API with auto-generated docs

## Project Structure
predictive-maintenance/

├── data/              # NASA C-MAPSS FD001 dataset

├── artifacts/         # trained model, scaler, metrics

├── src/

│   ├── preprocess.py  # data pipeline

│   ├── train.py       # model training

│   ├── predict.py     # prediction logic

│   └── monitor.py     # drift detection

├── api/

│   └── main.py        # FastAPI server

├── dashboard/

│   └── index.html     # monitoring UI

└── requirements.txt

## Quick Start
```bash
# Install dependencies
pip install -r requirements.txt

# Train the model
python src/train.py

# Generate drift reference stats
python src/monitor.py

# Start the API server
uvicorn api.main:app --reload --port 8000
```

## API Endpoints
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | /health | Server health check |
| GET | /sensors | List of active sensors |
| POST | /predict | Predict engine failure risk |
| GET | /metrics | Model evaluation metrics |
| GET | /demo/{engine_id} | Demo prediction |
| POST | /drift | Check data for drift |
| GET | /drift/history | Past drift checks |
| GET | /drift/demo | Demo drift detection |

## Model Performance
- ROC-AUC: 0.9968
- Near-Failure Recall: 93.7%
- Precision: 91.2%
- Dataset: NASA C-MAPSS FD001 (100 engines, 20,631 cycles)

## Tech Stack
Python · XGBoost · scikit-learn · FastAPI · Chart.js