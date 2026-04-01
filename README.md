# AirSense — End-to-End MLOps Pipeline

> AI221 Machine Learning Semester Project  
> Ghulam Ishaq Khan Institute of Engineering Sciences and Technology, Topi  
> Domain: **Earth & Environmental Intelligence**

---

## Project Overview

AirSense is a full-stack Machine Learning Engineering system that predicts, forecasts, and analyzes air quality data using real-world datasets. It mirrors professional MLOps workflows used in industry-leading companies such as Netflix, Airbnb, and Google.

The system covers all 7 required ML tasks, orchestrated via Prefect, served through FastAPI, tested with DeepChecks, containerized with Docker, and deployed automatically via GitHub Actions CI/CD.

---

## Datasets

| Dataset | Source | Rows | Description |
|---|---|---|---|
| UCI Air Quality | UCI ML Repository | 9,471 | Hourly sensor readings from an Italian city |
| Global AQI | Kaggle | 16,695 | Multi-city world air quality index |
| Beijing Multi-site | UCI ML Repository | 420,768 | 12-station time series air quality data |

---

## ML Tasks Covered

| # | Task | Model | Dataset | Target |
|---|---|---|---|---|
| 1 | Classification | Random Forest | UCI | AQI Category |
| 2 | Regression | Random Forest | Beijing | PM2.5 value |
| 3 | Time Series Forecasting | ARIMA | Beijing | 7-day PM2.5 forecast |
| 4 | Clustering | KMeans | Global AQI | City pollution profiles |
| 5 | Dimensionality Reduction | PCA | Global AQI | Feature compression |
| 6 | Recommendation | Rule-based | Beijing | Best outdoor hours |
| 7 | Association Rules | Apriori / FP-Growth | Global AQI | Pollution pattern mining |

---

## System Architecture

```
Data Sources (UCI + Global AQI + Beijing)
        │
        ▼
Prefect Orchestration Pipeline
  ├── Data Ingestion       (@task, retries=3)
  ├── Feature Engineering  (@task, retries=2)
  ├── Model Training       (all 7 ML tasks)
  ├── Evaluation           (metrics logging)
  ├── Save & Version       (joblib + results.json)
  └── Notify               (Discord/Slack on fail)
        │
        ▼
ML Experiment Tracking
  ├── Baseline run   (default hyperparameters)
  └── Improved run   (tuned hyperparameters)
        │
        ▼
DeepChecks Test Gate
  ├── Data integrity check
  ├── Drift detection
  ├── Performance validation
  └── Block deploy on fail
        │
        ▼
FastAPI Service
  ├── POST /predict-aqi    (JSON input)
  ├── POST /upload-csv     (file upload)
  ├── GET  /forecast       (time series)
  ├── GET  /recommend      (best outdoor hours)
  ├── GET  /cluster-city   (city profile)
  └── GET  /health         (status check)
        │
        ▼
GitHub Actions CI/CD
  ├── Code checks (flake8)
  ├── Unit tests (pytest)
  ├── ML tests (DeepChecks)
  ├── Data validation
  ├── Training trigger
  ├── Docker build + push
  └── Auto deploy on green
        │
        ▼
Docker Infrastructure
  ├── Dockerfile           (FastAPI service)
  └── docker-compose.yml   (API + Prefect + DB)
```

---

## Project Structure

```
airsense/
├── app/
│   ├── main.py            # FastAPI endpoints
│   ├── schemas.py         # Pydantic input/output models
│   └── utils.py           # Model loading + logging
├── models/
│   ├── train.py           # Training scripts
│   ├── evaluate.py        # Metrics + comparison
│   └── saved/             # Trained model files (.joblib)
├── flows/
│   └── pipeline.py        # Prefect orchestration flow
├── tests/
│   ├── test_api.py        # FastAPI endpoint tests
│   └── test_ml.py         # DeepChecks ML tests
├── data/
│   ├── raw/               # Downloaded datasets (gitignored)
│   └── processed/         # Cleaned CSVs
├── notebooks/
│   └── eda.ipynb          # Exploratory data analysis
├── .github/
│   └── workflows/
│       └── ci.yml         # GitHub Actions pipeline
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env
├── .gitignore
└── README.md
```

---

## Setup & Installation

### Prerequisites
- Python 3.11+
- Docker Desktop
- Git

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/airsense.git
cd airsense
```

### 2. Create and activate virtual environment
```bash
python -m venv venv

# Windows PowerShell
venv\Scripts\Activate.ps1

# Mac / Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Add datasets
Place the following files in `data/raw/`:
- `AirQualityUCI.csv`
- `AQI and Lat Long of Countries.csv`
- `beijing/` folder containing all 12 PRSA CSV files

### 5. Run the Prefect pipeline
```bash
python flows/pipeline.py
```

### 6. Start the FastAPI server
```bash
uvicorn app.main:app --reload
```

API docs available at: `http://127.0.0.1:8000/docs`

### 7. Run tests
```bash
pytest tests/
```

### 8. Run with Docker
```bash
docker-compose up --build
```

---

## API Endpoints

| Method | Endpoint | Input | Description |
|---|---|---|---|
| POST | `/predict-aqi` | JSON | Predict AQI category |
| POST | `/upload-csv` | CSV file | Batch prediction from file |
| GET | `/forecast` | Query params | 7-day PM2.5 forecast |
| GET | `/recommend` | Query params | Best outdoor hours |
| GET | `/cluster-city` | Query params | City pollution profile |
| GET | `/health` | — | Service status |

---

## Prefect Pipeline Tasks

| Task | Retries | Description |
|---|---|---|
| Data Ingestion | 3 | Load all 3 cleaned datasets |
| Feature Engineering | 2 | Scaling, encoding, datetime parsing |
| Model Training | 2 | Train all 7 ML models |
| Evaluation | 0 | Log accuracy, RMSE, F1 scores |
| Save & Version | 0 | Save models to `models/saved/` |
| Notify | — | Discord/Slack webhook on failure |

---

## CI/CD Pipeline (GitHub Actions)

The `.github/workflows/ci.yml` file automates the following on every push:

1. **Code checks** — flake8 linting
2. **Unit tests** — pytest on API endpoints
3. **Data validation** — schema and integrity checks
4. **ML tests** — DeepChecks drift + performance gate
5. **Training trigger** — retrain on data change
6. **Docker build** — build and push image
7. **Deploy** — auto deploy if all checks pass

---

## Automated ML Testing (DeepChecks)

Tests run automatically inside CI/CD before every deployment:

- **Data integrity** — checks for nulls, outliers, type mismatches
- **Drift detection** — compares train vs production distribution
- **Performance validation** — enforces minimum F1 / RMSE thresholds
- **Gate** — deployment is blocked if any check fails

---

## Docker

### Build and run manually
```bash
docker build -t airsense .
docker run -p 8000:8000 airsense
```

### Run all services with Compose
```bash
docker-compose up --build
```

Services started by Compose:
- `api` — FastAPI on port 8000
- `prefect` — Prefect server on port 4200

---

## ML Experiment Results

| Model | Metric | Baseline | Improved |
|---|---|---|---|
| Classifier | Accuracy | — | 99.84% |
| Classifier | F1 Score | — | to be filled |
| Regressor | RMSE | — | to be filled |
| ARIMA | Forecast | — | 7-day output |
| KMeans | Inertia | — | to be filled |
| PCA | Variance explained | — | to be filled |

> Fill in baseline values after running with default hyperparameters, then compare with tuned run.

---

## Requirements

```
fastapi
uvicorn[standard]
python-multipart
scikit-learn
pandas
numpy
statsmodels
mlxtend
prefect
deepchecks
pytest
httpx
joblib
loguru
python-dotenv
```

---

## Observations

> To be filled after completing all experiments:
- Best-performing model
- Data quality issues found
- Overfitting / underfitting patterns
- Deployment speed improvements with CI/CD
- Reliability improvements via Prefect orchestration

---

## Limitations & Future Work

- Real-time data ingestion from live AQI APIs not yet implemented
- Deep learning models (LSTM for forecasting) could improve time series accuracy
- A front-end dashboard (Streamlit / Grafana) would improve interpretability
- Model retraining schedule could be automated with Prefect deployments

---

## Author

**Hamza**  
AI221 Machine Learning — Semester Project  
GIKI — Faculty of Computer Science and Engineering  
Instructor: Dr. Ali Imran Sandhu
