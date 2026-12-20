import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

DATA_DIR = Path("data")
PARIS = "Europe/Paris"


def load_hourly(filename: str) -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / filename, index_col="ts_utc")
    df.index = pd.to_datetime(df.index, utc=True)
    return df.resample("h").mean()


def build_features() -> pd.DataFrame:
    prices = load_hourly("raw_prices.csv")
    load = load_hourly("load_forecast_raw.csv")
    renewables = load_hourly("wind_solar_forecast_raw.csv")
    generation = load_hourly("generation_raw.csv")

    df = pd.DataFrame(index=prices.index)
    df["price"] = prices["price"]

    df["load_forecast"] = load["Forecasted Load"]
    df["solar_forecast"] = renewables.get("Solar")
    wind_columns = [c for c in renewables.columns if c.startswith("Wind")]
    df["wind_forecast"] = renewables[wind_columns].sum(axis=1, min_count=1)
    df["residual_load"] = df["load_forecast"] - df["wind_forecast"] - df["solar_forecast"]

    local = df.index.tz_convert(PARIS)
    df["hour"] = local.hour
    df["weekday"] = local.weekday
    df["month"] = local.month

    df["price_lag_1d"] = df["price"].shift(24)
    df["price_lag_7d"] = df["price"].shift(24 * 7)

    df["nuclear_lag_2d"] = generation["Nuclear"].shift(48)

    if (DATA_DIR / "crossborder_flows_raw.csv").exists():
        flows = load_hourly("crossborder_flows_raw.csv")
        imports = flows[[c for c in flows.columns if c.endswith("_to_FR")]].sum(axis=1)
        exports = flows[[c for c in flows.columns if c.startswith("FR_to_")]].sum(axis=1)
        df["net_imports_lag_2d"] = (imports - exports).shift(48)
    else:
        logger.warning("no cross-border flows file, building features without them")

    return df.dropna()


def main() -> None:
    features = build_features()
    features.to_csv(DATA_DIR / "features.csv")
    logger.info(
        "saved %d rows, %d columns, from %s to %s",
        len(features), features.shape[1], features.index.min(), features.index.max(),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    main()