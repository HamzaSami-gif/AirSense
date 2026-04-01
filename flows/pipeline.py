from prefect import flow, task
from prefect.logging import get_run_logger
import pandas as pd
import numpy as np
import glob
import joblib
import os
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_squared_error, f1_score
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder
from statsmodels.tsa.arima.model import ARIMA
import warnings
warnings.filterwarnings("ignore")

os.makedirs("models/saved", exist_ok=True)

# ── TASK 1: Data Ingestion ────────────────────────────────────────
@task(retries=3, retry_delay_seconds=5, name="Data Ingestion")
def ingest_data():
    logger = get_run_logger()
    logger.info("Loading datasets...")
    uci = pd.read_csv("data/processed/uci_clean.csv")
    aqi = pd.read_csv("data/processed/aqi_clean.csv")
    beijing = pd.read_csv("data/processed/beijing_clean.csv")
    logger.info(f"UCI: {uci.shape}, AQI: {aqi.shape}, Beijing: {beijing.shape}")
    return uci, aqi, beijing

# ── TASK 2: Feature Engineering ──────────────────────────────────
@task(retries=2, name="Feature Engineering")
def feature_engineering(uci, aqi, beijing):
    logger = get_run_logger()
    logger.info("Engineering features...")

    # UCI - add AQI category based on CO column
    uci = uci.copy()
    uci["AQI_Category"] = pd.cut(
        uci["CO(GT)"],
        bins=[-np.inf, 1, 2, 4, 6, np.inf],
        labels=["Good", "Fair", "Moderate", "Poor", "VeryPoor"]
    )

    # Beijing - add pollution level
    beijing = beijing.copy()
    beijing["pollution_level"] = pd.cut(
        beijing["PM2.5"],
        bins=[-np.inf, 35, 75, 115, 150, np.inf],
        labels=[0, 1, 2, 3, 4]
    ).astype(float)

    # Scale numeric features for UCI
    scaler = StandardScaler()
    num_cols = uci.select_dtypes(include=np.number).columns.tolist()
    uci[num_cols] = scaler.fit_transform(uci[num_cols])
    joblib.dump(scaler, "models/saved/scaler.joblib")

    logger.info("Feature engineering complete")
    return uci, aqi, beijing

# ── TASK 3: Model Training (all 7 ML tasks) ───────────────────────
@task(retries=2, name="Model Training")
def train_models(uci, aqi, beijing):
    logger = get_run_logger()
    results = {}

    # 1. CLASSIFICATION - AQI Category from UCI
    logger.info("Training classifier...")
    uci_model = uci.dropna(subset=["AQI_Category"])
    num_cols = uci_model.select_dtypes(include=np.number).columns.tolist()
    X = uci_model[num_cols]
    le = LabelEncoder()
    y = le.fit_transform(uci_model["AQI_Category"])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    acc = accuracy_score(y_test, clf.predict(X_test))
    f1 = f1_score(y_test, clf.predict(X_test), average="weighted")
    results["classification"] = {"accuracy": round(acc, 4), "f1": round(f1, 4)}
    joblib.dump(clf, "models/saved/classifier.joblib")
    joblib.dump(le, "models/saved/label_encoder.joblib")
    logger.info(f"Classifier accuracy: {acc:.4f}")

    # 2. REGRESSION - PM2.5 prediction from Beijing
    logger.info("Training regressor...")
    bj = beijing.dropna(subset=["PM2.5", "pollution_level"])
    feature_cols = ["TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
    bj_clean = bj[feature_cols + ["PM2.5"]].dropna()
    X_r = bj_clean[feature_cols]
    y_r = bj_clean["PM2.5"]
    X_tr, X_te, y_tr, y_te = train_test_split(X_r, y_r, test_size=0.2, random_state=42)
    reg = RandomForestRegressor(n_estimators=100, random_state=42)
    reg.fit(X_tr, y_tr)
    rmse = float(np.sqrt(mean_squared_error(y_te, reg.predict(X_te))))
    results["regression"] = {"rmse": round(rmse, 4)}
    joblib.dump(reg, "models/saved/regressor.joblib")
    logger.info(f"Regressor RMSE: {rmse:.4f}")

    # 3. TIME SERIES FORECASTING - ARIMA on Beijing PM2.5
    logger.info("Training ARIMA forecaster...")
    ts = beijing.groupby("DateTime")["PM2.5"].mean().dropna().head(200)
    model_arima = ARIMA(ts, order=(1, 1, 1))
    arima_fit = model_arima.fit()
    forecast = arima_fit.forecast(steps=7)
    results["forecasting"] = {"next_7_days": forecast.tolist()}
    joblib.dump(arima_fit, "models/saved/arima.joblib")
    logger.info("ARIMA forecasting complete")

    # 4. CLUSTERING - City profiles from AQI
    logger.info("Training clustering model...")
    aqi_num = aqi.select_dtypes(include=np.number).dropna()
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    kmeans.fit(aqi_num)
    results["clustering"] = {"inertia": round(kmeans.inertia_, 2)}
    joblib.dump(kmeans, "models/saved/kmeans.joblib")
    logger.info("Clustering complete")

    # 5. DIMENSIONALITY REDUCTION - PCA on AQI
    logger.info("Running PCA...")
    pca = PCA(n_components=2)
    pca.fit(aqi_num)
    results["pca"] = {"variance_explained": pca.explained_variance_ratio_.tolist()}
    joblib.dump(pca, "models/saved/pca.joblib")
    logger.info("PCA complete")

    # 6. RECOMMENDATION - Best outdoor times from Beijing
    logger.info("Building recommendation logic...")
    beijing["hour"] = pd.to_datetime(beijing["DateTime"]).dt.hour
    hourly_avg = beijing.groupby("hour")["PM2.5"].mean()
    best_hours = hourly_avg.nsmallest(3).index.tolist()
    results["recommendation"] = {"best_outdoor_hours": best_hours}
    joblib.dump(best_hours, "models/saved/best_hours.joblib")
    logger.info(f"Best outdoor hours: {best_hours}")

    # 7. ASSOCIATION RULES - Pollution pattern mining
    logger.info("Mining association rules...")
    aqi_cat = aqi[["AQI Category", "CO AQI Category", "Ozone AQI Category", "NO2 AQI Category"]].dropna()
    aqi_cat = aqi_cat.astype(str)
    transactions = aqi_cat.values.tolist()
    te = TransactionEncoder()
    te_array = te.fit_transform(transactions)
    df_te = pd.DataFrame(te_array, columns=te.columns_)
    frequent = apriori(df_te, min_support=0.1, use_colnames=True)
    rules = association_rules(frequent, metric="confidence", min_threshold=0.5)
    results["association"] = {"num_rules": len(rules)}
    joblib.dump(rules, "models/saved/association_rules.joblib")
    logger.info(f"Association rules found: {len(rules)}")

    return results

# ── TASK 4: Evaluation ────────────────────────────────────────────
@task(name="Evaluation")
def evaluate_models(results):
    logger = get_run_logger()
    logger.info("=== Model Evaluation Results ===")
    for model, metrics in results.items():
        logger.info(f"{model}: {metrics}")
    return results

# ── TASK 5: Save & Version ────────────────────────────────────────
@task(name="Save and Version")
def save_and_version(results):
    logger = get_run_logger()
    import json
    with open("models/saved/results.json", "w") as f:
        json.dump(results, f, indent=2)
    logger.info("All models and results saved to models/saved/")

# ── MAIN FLOW ─────────────────────────────────────────────────────
@flow(name="AirSense ML Pipeline")
def airsense_pipeline():
    logger = get_run_logger()
    try:
        uci, aqi, beijing = ingest_data()
        uci, aqi, beijing = feature_engineering(uci, aqi, beijing)
        results = train_models(uci, aqi, beijing)
        results = evaluate_models(results)
        save_and_version(results)
        logger.info("Pipeline completed successfully!")
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        raise

if __name__ == "__main__":
    airsense_pipeline()