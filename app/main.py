from fastapi import FastAPI, UploadFile, File, HTTPException
from app.schemas import AQIInput, ForecastInput, RecommendInput, ClusterInput
from app.utils import load_model, get_logger
import pandas as pd
import numpy as np
import io

app = FastAPI(title="AirSense API", version="1.0.0")
logger = get_logger()

# Load models at startup
classifier = load_model("models/saved/classifier.joblib")
regressor  = load_model("models/saved/regressor.joblib")
scaler     = load_model("models/saved/scaler.joblib")
kmeans     = load_model("models/saved/kmeans.joblib")
pca        = load_model("models/saved/pca.joblib")
label_enc  = load_model("models/saved/label_encoder.joblib")
best_hours = load_model("models/saved/best_hours.joblib")
arima      = load_model("models/saved/arima.joblib")

@app.get("/health")
def health():
    logger.info("Health check called")
    return {"status": "ok", "version": "1.0.0"}

@app.post("/predict-aqi")
def predict_aqi(data: AQIInput):
    try:
        features = np.array([[
            data.CO, data.PT08_S1, data.NMHC, data.C6H6,
            data.PT08_S2, data.NOx, data.PT08_S3, data.NO2,
            data.PT08_S4, data.PT08_S5, data.T, data.RH, data.AH
        ]])
        features_scaled = scaler.transform(features)
        prediction = classifier.predict(features_scaled)
        label = label_enc.inverse_transform(prediction)[0]
        logger.info(f"Prediction: {label}")
        return {"aqi_category": label}
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/upload-csv")
async def upload_csv(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        df = pd.read_csv(io.StringIO(contents.decode("utf-8")))
        logger.info(f"Uploaded file: {file.filename}, rows: {len(df)}")
        return {
            "filename": file.filename,
            "rows": len(df),
            "columns": list(df.columns),
            "message": "File uploaded and read successfully"
        }
    except Exception as e:
        logger.error(f"Upload error: {e}")
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/forecast")
def forecast(steps: int = 7):
    try:
        result = arima.forecast(steps=steps)
        logger.info(f"Forecast for {steps} steps generated")
        return {"steps": steps, "forecast_pm25": result.tolist()}
    except Exception as e:
        logger.error(f"Forecast error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/recommend")
def recommend():
    try:
        logger.info("Recommendation requested")
        return {
            "best_outdoor_hours": best_hours,
            "message": "These hours have the lowest average PM2.5 levels"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/cluster-city")
def cluster_city(data: ClusterInput):
    try:
        features = np.array([[data.aqi_value, data.co_value,
                               data.ozone_value, data.no2_value]])
        cluster = int(kmeans.predict(features)[0])
        logger.info(f"City cluster: {cluster}")
        return {"cluster": cluster, "profile": f"Pollution profile group {cluster}"}
    except Exception as e:
        logger.error(f"Cluster error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    
import os

if os.getenv("TESTING") != "1":
    arima = load_model("models/saved/arima.joblib")    