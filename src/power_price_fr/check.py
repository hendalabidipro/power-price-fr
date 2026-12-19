import logging

import pandas as pd

logger = logging.getLogger(__name__)

PRICES_FILE = "src/power_price_fr/data/raw_prices.csv"
PARIS ="EUROPE/Paris"

def load_prices(path: str = PRICES_FILE) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True)
    return df.sort_values("ts_utc").reset_index(drop=True)

def check_integrity(df: pd.DataFrame) -> None:
    duplicates = df["ts_utc"].duplicated().sum()
    missing = df["price"].isna().sum()
    logger.info("rows=%d duplicates=%d missing_prices=%d", len(df), duplicates,missing)

def check_frequency(df: pd.DataFrame)  -> None:
    steps = df["ts_utc"].diff()
    first_quarter = df.loc[steps == pd.Timedelta(minutes=15), "ts_utc"].min()
    logger.info("15-minute prices start on %s", first_quarter.tz_convert(PARIS).date())

    normal = steps.isin([pd.Timedelta(minutes=15), pd.Timedelta(hours=1)])
    gaps = df.loc[~normal & steps.notna(), "ts_utc"]
    logger.info("gaps found: %d", len(gaps))
    for ts in gaps.head(10):
        logger.warning("gaps before %s",ts)

def to_hourly(df: pd.DataFrame) -> pd.Series:
    return df.set_index("ts_utc")["price"].resample("h").mean()

def check_clock_changes(hourly: pd.Series) -> None:
    paris_day = hourly.index.tz_convert(PARIS).date
    hours_per_day = hourly.groupby(paris_day).count()
    odd_days = hours_per_day[hours_per_day != 24]
    for day, hours in odd_days.items():
        logger.info("%s has %d hours", day, hours)

def check_price_stats(hourly: pd.Series) -> None:
    logger.info("price min=%.2f max=%.2f mean=%.2f negative_hours=%d", hourly.min(), hourly.max(), hourly.mean(),(hourly < 0).sum())


def main() -> None:
    df = load_prices()
    check_integrity(df)
    check_frequency(df)
    hourly = to_hourly(df)
    check_clock_changes(hourly)
    check_price_stats(hourly)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    main()