from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from power_price_fr.api import app

pytestmark = pytest.mark.skipif(
    not (Path("mlflow.db").exists() and Path("data/features.csv").exists()),
    reason="needs a trained model and data/features.csv",
)

def test_health():
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_forecast_returns_24_hours():
    with TestClient(app) as client:
        response = client.get("/forecast", params={"day": "2025-06-10"})
    assert response.status_code == 200
    prices = response.json()["prices"]
    assert len(prices) == 24
    assert all(isinstance(p["forecast"], float) for p in prices)


def test_forecast_unknown_day_returns_404():
    with TestClient(app) as client:
        response = client.get("/forecast", params={"day": "2030-01-01"})
    assert response.status_code == 404