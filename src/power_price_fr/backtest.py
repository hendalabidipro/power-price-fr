import logging
from pathlib import Path

import lightgbm as lgb
import pandas as pd

logger = logging.getLogger(__name__)

DATA_DIR = Path("data")
TARGET = "price"
FEATURES = [
    "load_forecast", "solar_forecast", "wind_forecast", "residual_load",
    "hour", "weekday", "month", "price_lag_1d", "price_lag_7d",
    "nuclear_lag_2d", "net_imports_lag_2d",
]
FIRST_TEST_MONTH = "2025-01"
PARAMS = {"n_estimators": 500, "learning_rate": 0.05, "num_leaves": 31, "verbose": -1}


def load_features() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "features.csv", index_col="ts_utc")
    df.index = pd.to_datetime(df.index, utc=True)
    return df


def walk_forward(df: pd.DataFrame) -> pd.DataFrame:
    months = df.index.tz_convert("Europe/Paris").to_period("M")
    results = []
    for month in months.unique():
        if month < pd.Period(FIRST_TEST_MONTH, "M"):
            continue
        train = df[months < month]
        test = df[months == month]

        model = lgb.LGBMRegressor(**PARAMS)
        model.fit(train[FEATURES], train[TARGET])

        results.append(pd.DataFrame({
            "actual": test[TARGET],
            "lightgbm": model.predict(test[FEATURES]),
            "baseline_7d": test["price_lag_7d"],
        }, index=test.index))
        logger.info("%s: trained on %d hours, tested on %d", month, len(train), len(test))
    return pd.concat(results)


def report(results: pd.DataFrame) -> None:
    errors = results[["lightgbm", "baseline_7d"]].sub(results["actual"], axis=0).abs()
    logger.info("MAE lightgbm=%.2f baseline_7d=%.2f EUR/MWh", *errors.mean())
    monthly = errors.groupby(results.index.tz_convert("Europe/Paris").to_period("M")).mean()
    logger.info("MAE by month:\n%s", monthly.round(2).to_string())


def main() -> None:
    results = walk_forward(load_features())
    results.to_csv(DATA_DIR / "backtest_results.csv")
    report(results)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    main()