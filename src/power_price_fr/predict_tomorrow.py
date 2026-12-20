import argparse
import logging
import os
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import mlflow
import pandas as pd
from dotenv import load_dotenv
from entsoe import EntsoePandasClient

from power_price_fr.download import COUNTRY, query_flows, to_utc_frame

logger = logging.getLogger(__name__)

PARIS = "Europe/Paris"
MLFLOW_URI = "sqlite:///mlflow.db"
MODEL_URI = "models:/french-day-ahead-price-lgbm/latest"
FORECAST_DIR = Path("data/forecasts")


def paris_day(day: date) -> tuple[pd.Timestamp, pd.Timestamp]:
    start = pd.Timestamp(day, tz=PARIS)
    return start, start + pd.DateOffset(days=1)


def hourly(df: pd.DataFrame) -> pd.DataFrame:
    return df.resample("h").mean()


def build_tomorrow_features(client: EntsoePandasClient, day: date, inputs: list[str]) -> pd.DataFrame:
    start, end = paris_day(day)
    hours = pd.date_range(start, end, freq="h", inclusive="left").tz_convert("UTC")

    load = hourly(to_utc_frame(client.query_load_forecast(COUNTRY, start=start, end=end)))
    renewables = hourly(to_utc_frame(client.query_wind_and_solar_forecast(COUNTRY, start=start, end=end)))
    prices = hourly(to_utc_frame(
        client.query_day_ahead_prices(COUNTRY, start=start - pd.Timedelta(days=8), end=start),
        "price",
    ))
    generation = hourly(to_utc_frame(client.query_generation(
        COUNTRY, start=start - pd.Timedelta(days=3), end=start - pd.Timedelta(days=1), nett=True
    )))

    df = pd.DataFrame(index=hours)
    df.index.name = "ts_utc"
    df["load_forecast"] = load["Forecasted Load"].reindex(hours)
    df["solar_forecast"] = renewables["Solar"].reindex(hours)
    wind_columns = [c for c in renewables.columns if c.startswith("Wind")]
    df["wind_forecast"] = renewables[wind_columns].sum(axis=1, min_count=1).reindex(hours)
    df["residual_load"] = df["load_forecast"] - df["wind_forecast"] - df["solar_forecast"]

    local = df.index.tz_convert(PARIS)
    df["hour"] = local.hour
    df["weekday"] = local.day_of_week
    df["month"] = local.month

    df["price_lag_1d"] = prices["price"].reindex(hours - pd.Timedelta(hours=24)).to_numpy()
    df["price_lag_7d"] = prices["price"].reindex(hours - pd.Timedelta(hours=24 * 7)).to_numpy()
    df["nuclear_lag_2d"] = generation["Nuclear"].reindex(hours - pd.Timedelta(hours=48)).to_numpy()

    if "net_imports_lag_2d" in inputs:
        flows = hourly(query_flows(client, start - pd.Timedelta(days=3), start - pd.Timedelta(days=1)))
        imports = flows[[c for c in flows.columns if c.endswith("_to_FR")]].sum(axis=1)
        exports = flows[[c for c in flows.columns if c.startswith("FR_to_")]].sum(axis=1)
        net = (imports - exports).reindex(hours - pd.Timedelta(hours=48)).to_numpy()
        df["net_imports_lag_2d"] = net

    lags = [c for c in df.columns if "_lag_" in c]
    df[lags] = df[lags].ffill(limit=1)

    missing = df[inputs].isna().sum()
    if missing.any():
        raise ValueError(f"missing inputs for {day}: {missing[missing > 0].to_dict()}")
    return df[inputs]


def main() -> None:
    parser = argparse.ArgumentParser(description="Forecast French day-ahead prices for one day")
    tomorrow = datetime.now(ZoneInfo(PARIS)).date() + timedelta(days=1)
    parser.add_argument("--day", type=date.fromisoformat, default=tomorrow)
    day = parser.parse_args().day

    load_dotenv()
    client = EntsoePandasClient(api_key=os.environ["ENTSOE_API_KEY"], timeout=120, retry_count=5)
    mlflow.set_tracking_uri(MLFLOW_URI)
    model = mlflow.pyfunc.load_model(MODEL_URI)
    inputs = model.metadata.get_input_schema().input_names()

    features = build_tomorrow_features(client, day, inputs)
    forecast = pd.DataFrame(
        {"forecast": model.predict(features).round(2)},
        index=features.index.tz_convert(PARIS).rename("hour_paris"),
    )

    FORECAST_DIR.mkdir(parents=True, exist_ok=True)
    path = FORECAST_DIR / f"{day}.csv"
    forecast.to_csv(path)
    logger.info("forecast for %s (model run %s):\n%s", day, model.metadata.run_id, forecast.to_string())
    logger.info("mean %.2f EUR/MWh, saved to %s", forecast["forecast"].mean(), path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    main()