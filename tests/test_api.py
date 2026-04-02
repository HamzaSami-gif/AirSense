import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

def test_forecast():
    response = client.get("/forecast?steps=3")
    assert response.status_code == 200
    assert "forecast_pm25" in response.json()
    assert len(response.json()["forecast_pm25"]) == 3

def test_recommend():
    response = client.get("/recommend")
    assert response.status_code == 200
    assert "best_outdoor_hours" in response.json()

def test_upload_csv():
    import io
    csv_content = b"CO,T,RH\n1.2,13.6,48.9\n2.1,14.0,50.0"
    response = client.post(
        "/upload-csv",
        files={"file": ("test.csv", io.BytesIO(csv_content), "text/csv")}
    )
    assert response.status_code == 200
    assert response.json()["rows"] == 2