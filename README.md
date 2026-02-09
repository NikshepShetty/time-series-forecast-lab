# TSF Web App

Production-style time series forecasting web app built with FastAPI + React. Upload a CSV or Excel file with a datetime column and a numeric target, train multiple models, compare metrics, and visualize forecasts.

## Architecture Overview
- **Backend (FastAPI)**: Handles CSV/Excel uploads, schema inference, validation, training, and forecasting. Uses SQLite for metadata storage and persists uploaded files to disk.
- **ML Pipeline**: pandas/numpy for data prep, statsmodels for SARIMA/ETS, scikit-learn for metrics and GBRT.
- **Frontend (React + Vite)**: Single-page workflow for upload → configure → train → results.
- **Storage**: SQLite tables for datasets and runs; uploaded files stored under `backend/data/uploads/`.

## Setup

### Local (recommended for dev)
Frontend API URL is read from `frontend/.env` (`VITE_API_URL`).

Backend:
```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Frontend:
```bash
cd frontend
npm install
npm run dev
```

Open: `http://localhost:5173`

### Docker
```bash
docker compose up --build
```
Frontend: `http://localhost:5173`  
Backend: `http://localhost:8000`

## How to Use
1. Upload a CSV or Excel file with a datetime column and numeric target.
2. Confirm/override inferred columns and frequency.
3. Choose a forecast horizon and optionally a model override.
4. Train models and review metrics + forecast plot.

## Example CSV Format
```
date,sales
2018-01-01,50.0
2018-02-01,54.0
...
```

## API Endpoints
- `POST /api/datasets/upload`
- `GET /api/datasets/{id}/preview`
- `POST /api/runs`
- `GET /api/runs/{run_id}`
- `GET /api/health`

## Notes
- Upload size limit: 10MB (default; configurable via `TSF_MAX_UPLOAD_MB`)
- Rate limiting: TODO stub in backend
- Forecast intervals available for SARIMA
