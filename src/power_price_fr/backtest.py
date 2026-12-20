import hashlib
import logging
import subprocess
from pathlib import Path

import lightgbm as lgb
import mlflow
import pandas as pd
from mlflow.models import infer_signature

logger = logging.getLogger(__name__)

DATA_DIR = Path("data")
TARGET = "price"
FEATURES = [
    "load_forecast", "solar_forecast", "wind_forecast", "residual_load",
    "hour", "weekday", "month", "price_lag_1d", "price_lag_7d",
    "nuclear_lag_2d", "net_imports_lag_2d",
]
FIRST_TEST_MONTH = "2025-01"
MLFLOW_URI = "sqlite:///mlflow.db"
EXPERIMENT = "french-day-ahead-price"
MODEL_NAME = "french-day-ahead-price-lgbm"
PARAMS = {"n_estimators": 500, "learning_rate": 0.05, "num_leaves": 31, "verbose": -1}


def load_features() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "features.csv", index_col="ts_utc")
    df.index = pd.to_datetime(df.index, utc=True)
    return df


def available_features(df: pd.DataFrame) -> list[str]:
    return [f for f in FEATURES if f in df.columns]


def walk_forward(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    months = df.index.tz_convert("Europe/Paris").to_period("M")
    results = []
    for month in months.unique():
        if month < pd.Period(FIRST_TEST_MONTH, "M"):
            continue
        train = df[months < month]
        test = df[months == month]

        model = lgb.LGBMRegressor(**PARAMS)
        model.fit(train[features], train[TARGET])

        results.append(pd.DataFrame({
            "actual": test[TARGET],
            "lightgbm": model.predict(test[features]),
            "baseline_7d": test["price_lag_7d"],
        }, index=test.index))
        logger.info("%s: trained on %d hours, tested on %d", month, len(train), len(test))
    return pd.concat(results)


def report(results: pd.DataFrame) -> tuple[dict[str, float], pd.DataFrame]:
    errors = results[["lightgbm", "baseline_7d"]].sub(results["actual"], axis=0).abs()
    mae = {f"mae_{name}": value for name, value in errors.mean().items()}
    logger.info("MAE lightgbm=%.2f baseline_7d=%.2f EUR/MWh", mae["mae_lightgbm"], mae["mae_baseline_7d"])
    monthly = errors.groupby(results.index.tz_convert("Europe/Paris").to_period("M")).mean()
    logger.info("MAE by month:\n%s", monthly.round(2).to_string())
    return mae, monthly


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def main() -> None:
    df = load_features()
    features = available_features(df)
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT)

    with mlflow.start_run():
        mlflow.log_params(PARAMS)
        mlflow.log_params({
            "features": ",".join(features),
            "first_test_month": FIRST_TEST_MONTH,
            "features_file_sha256": file_hash(DATA_DIR / "features.csv"),
            "git_commit": git_commit(),
        })

        results = walk_forward(df, features)
        results.to_csv(DATA_DIR / "backtest_results.csv")
        mae, monthly = report(results)
        mlflow.log_metrics(mae)
        mlflow.log_text(monthly.round(2).to_csv(), "mae_by_month.csv")

        final_model = lgb.LGBMRegressor(**PARAMS).fit(df[features], df[TARGET])
        mlflow.lightgbm.log_model(
            final_model,
            name="model",
            signature=infer_signature(df[features], final_model.predict(df[features])),
            registered_model_name=MODEL_NAME,
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    main()