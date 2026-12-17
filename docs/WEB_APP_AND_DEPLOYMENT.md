# Phase 12 — Web Application, REST API & Deployment Guide

This guide documents the **FastAPI backend (`backend/`)** and **React + TypeScript + Vite + Tailwind CSS + Recharts frontend (`frontend/`)** extending the Day-Ahead Load Forecaster without modifying existing ML pipelines under `src/`.

---

## 1. Local Full-Stack Setup & Launch (macOS)

### Step 1 — Start the FastAPI Backend (`http://127.0.0.1:8000`)
```bash
cd day-ahead-load-forecaster

# Create or activate virtual environment
python3 -m venv .venv
source .venv/bin/activate
pip install -e . -r backend/requirements.txt

# Launch API server (OpenAPI docs available at http://127.0.0.1:8000/docs)
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

### Step 2 — Start the Frontend UI (`http://127.0.0.1:5173`)
In a second terminal:
```bash
cd day-ahead-load-forecaster/frontend
npm install
npm run dev
```
The Vite dev server proxies `/api/*` automatically to `http://127.0.0.1:8000`.

### Step 3 — Run Verification Checks
```bash
# Backend integration & leakage tests (from repository root)
python -m unittest backend.tests.test_api -v

# Frontend strict TypeScript & production Vite bundle check
cd frontend && npm run build
```

---

## 2. REST API Specification (`FastAPI`)

Interactive Swagger UI is served at `http://127.0.0.1:8000/docs`.

- `GET /api/health` — Returns service readiness, default loaded model (`tuned_gbr_trial24`), inferable count (`8`), artifact count (`9`), dataset row count (`26,304`), and history bounds.
- `GET /api/models` — Returns metadata for all `9` serialized `.joblib` files in `models/` (`8` predictive models + `phase04_train_scaler.joblib`), file sizes, target modes, runtime cache state, and hyperparameters (zero server filesystem paths exposed).
- `GET /api/metrics` — Returns verified `2025` Holdout (`8,745` observed hours) + `2024` Expanding CV (`8,774` hours) leaderboards, fit durations, and CV-to-test generalization shifts across all `15` evaluated models/baselines.
- `POST /api/forecast` — Request body:
  ```json
  {
    "forecast_date": "2026-01-01",
    "model_id": "tuned_gbr_trial24",
    "issue_hour": 23,
    "is_holiday": false
  }
  ```
  Truncates raw history strictly at `(D - 1, issue_hour)` via `ingest_and_validate_history` + `generate_operational_features`, runs model inference (`DailyMultiOutputForecaster.predict_hourly` or standard `.predict`), validates 24-hour physical completeness, saves CSV + JSON into `reports/forecasts/`, and returns hourly predictions & KPI summary.
- `GET /api/forecast/history` & `GET /api/forecast/history/{forecast_id}` — Lists and inspects persisted forecast runs safely by validated ID (`forecast_YYYY-MM-DD...`).
- `GET /api/analysis/errors?dataset=cv2024|test2025` — Returns verified hourly (`00–23`), horizon (`h+1..h+24`), weekday, seasonal/monthly, peak-regime breakdowns, extreme-error root-cause attribution (`58.09%` weather shocks), and worst forecast days case studies.

---

## 3. Resource Sizing & Hosting Architecture Analysis

Measured directly on macOS CPython `3.11.8` + `scikit-learn 1.9.1`:

- **Total Repository Disk Size:** `~128 MB` (`models/` = `78.8 MB` across `9` `.joblib` artifacts, `phase06_rf_global_ratio_ref.joblib` alone is `45.5 MB`; `data/raw/` CSV is `924 KB`; `reports/experiments/` JSON/CSVs are `564 KB`).
- **Memory & Cold-Start Behavior:**
  - Loading only default `phase07_best_tuned_model.joblib` (`1.13 MB`): **`168.2 MB` peak RSS**, `~3.3 s` cold Python/sklearn startup (`29 ms` warm `.joblib` load).
  - Eagerly loading all `9` `.joblib` files simultaneously: **`325.9 MB` peak RSS**, `5.34 s` total load time.
- **Architectural Mitigation:** The backend [`ModelRegistry`](../backend/app/services/model_registry.py) preloads **only** `tuned_gbr_trial24` at startup and lazy-loads + LRU-caches up to `3` models at a time (`MAX_LOADED_MODELS = 3`). Never expose `models/` or `data/` inside `frontend/public/`.

---

## 4. Cloud Deployment Preparation (Vercel + Render)

> **Important Status Note:** The configuration files below prepare the codebase for cloud hosting; neither Vercel nor Render has been live-deployed from this local session because cloud account authentication tokens are external to this workspace.

### A. Backend Deployment on Render ([`render.yaml`](../render.yaml))
1. Connect this repository to **Render -> Blueprint** (auto-detects `render.yaml`) or create a Python **Web Service**:
   - **Python Version:** `3.11.8` (pinned via root [`.python-version`](../.python-version) and `PYTHON_VERSION=3.11.8` so serialized `scikit-learn==1.9.1` `.joblib` artifacts load without `InconsistentVersionWarning` or tree `TypeError`)
   - **Build Command:** `python -m pip install -r backend/requirements.txt`
   - **Start Command:** `python -m uvicorn backend.app.main:app --host 0.0.0.0 --port $PORT --workers 1`
   - **Health Check Path:** `/api/health`
   - **Environment Variables:** `PYTHON_VERSION=3.11.8`, `PYTHONPATH=.`, `CORS_ORIGINS=https://<your-vercel-app>.vercel.app`, `CORS_ORIGIN_REGEX=^https://[a-zA-Z0-9-]+\.vercel\.app$`, `FORECAST_RATE_LIMIT_PER_MIN=25`, `MAX_CONCURRENT_INFERENCES=2`
   - **Dashboard Override Check:** If you created the service manually in Render instead of via Blueprint, verify in **Settings -> Build & Deploy** and **Environment** that no manual override sets a newer Python version (e.g. `3.14.x`) or custom build/start command.
   - **Security & Resource Protections:** Read-only analytics (`GET /api/*`) are publicly accessible for dashboard visitors; `POST /api/forecast` enforces per-client-IP sliding-window rate limiting (`HTTP 429` + `Retry-After`), bounded inference concurrency (`Semaphore(2)`), capped forecast file retention (`60` latest runs), strict Pydantic date/model allowlists, sanitized HTTP error messages (no host paths), and security response headers (`X-Content-Type-Options`, `X-Frame-Options`).
   - **Worker Sizing Note:** Keep `--workers 1` on `512 MB` Starter/Free instances so lazy model caching stays safely within RAM limits; upgrade to Standard (`2 GB` RAM) for multi-worker concurrency. Note that ephemeral container disks on Render Free reset persisted `reports/forecasts/` files on restart unless a persistent disk is attached.

### B. Frontend Deployment on Vercel ([`frontend/vercel.json`](../frontend/vercel.json))
1. Import the repository into **Vercel** with **Root Directory** set to `frontend`.
2. Vercel auto-detects `vite` from `frontend/vercel.json` (`npm run build` -> `dist/`, SPA fallback rewrite `/(.*) -> /index.html`).
3. Set Vercel environment variable:
   - `VITE_API_BASE_URL=https://<your-render-service>.onrender.com`
4. Deploy (`vercel --prod` if using the Vercel CLI/plugin, or via Git push).
