import logging
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

logger = logging.getLogger(__name__)

DATA_DIR = Path("data")
PARIS = "Europe/Paris"
MLFLOW_URI = "sqlite:///mlflow.db"
MODEL_URI = "models:/french-day-ahead-price-lgbm/latest"

state = {}


class HourlyForecast(BaseModel):
    hour_start: str
    forecast: float
    actual: float | None


class Forecast(BaseModel):
    date: date
    model_version: str
    prices: list[HourlyForecast]


def load_features() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "features.csv", index_col="ts_utc")
    df.index = pd.to_datetime(df.index, utc=True)
    return df


@asynccontextmanager
async def lifespan(app: FastAPI):
    mlflow.set_tracking_uri(MLFLOW_URI)
    state["model"] = mlflow.pyfunc.load_model(MODEL_URI)
    state["version"] = state["model"].metadata.run_id
    state["inputs"] = state["model"].metadata.get_input_schema().input_names()
    state["features"] = load_features()
    logger.info("model loaded from run %s", state["version"])
    yield
    state.clear()


app = FastAPI(title="French day-ahead power price forecast", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model_run_id": state["version"]}


@app.get("/forecast", response_model=Forecast)
def forecast(day: date) -> Forecast:
    features = state["features"]
    local_day = features.index.tz_convert(PARIS).date
    rows = features[local_day == day]
    if rows.empty:
        raise HTTPException(status_code=404, detail=f"no features for {day}")

    predictions = state["model"].predict(rows[state["inputs"]])
    local_hours = rows.index.tz_convert(PARIS)
    return Forecast(
        date=day,
        model_version=state["version"],
        prices=[
            HourlyForecast(
                hour_start=hour.isoformat(),
                forecast=round(float(pred), 2),
                actual=None if pd.isna(actual) else round(float(actual), 2),
            )
            for hour, pred, actual in zip(local_hours, predictions, rows["price"])
        ],
    )