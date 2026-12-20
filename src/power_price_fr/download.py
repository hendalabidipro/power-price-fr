import logging
import os
import time
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv
from entsoe import EntsoePandasClient
from entsoe.exceptions import NoMatchingDataError

logger = logging.getLogger(__name__)

COUNTRY = "FR"
NEIGHBOURS = ["BE", "CH", "DE_LU", "ES", "GB", "IT_NORD"]
FIRST_DAY = pd.Timestamp("2024-01-01", tz="Europe/Paris")
LAST_DAY = pd.Timestamp("2026-12-17", tz="Europe/Paris")
DATA_DIR = Path("data")
PARTS_DIR = DATA_DIR / "parts"
MAX_ATTEMPTS = 5


def to_utc_frame(data: pd.Series | pd.DataFrame, name: str | None = None) -> pd.DataFrame:
    if isinstance(data, pd.Series):
        data = data.rename(name).to_frame()
    data.index = data.index.tz_convert("UTC")
    data.index.name = "ts_utc"
    return data


def query_flows(client: EntsoePandasClient, start, end) -> pd.DataFrame:
    flows = {}
    for neighbour in NEIGHBOURS:
        for origin, destination in ((neighbour, COUNTRY), (COUNTRY, neighbour)):
            try:
                flows[f"{origin}_to_{destination}"] = client.query_crossborder_flows(
                    origin, destination, start=start, end=end
                )
            except NoMatchingDataError:
                logger.warning("no flow data for %s -> %s", origin, destination)
    return to_utc_frame(pd.DataFrame(flows))


def query_with_retry(query, start, end) -> pd.DataFrame:
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return query(start, end)
        except requests.Timeout:
            if attempt == MAX_ATTEMPTS:
                raise
            logger.warning("timeout for %s, attempt %d/%d", start.date(), attempt, MAX_ATTEMPTS)
            time.sleep(30)


def download(query, filename: str) -> None:
    path = DATA_DIR / filename
    if path.exists():
        logger.info("%s already downloaded, skipping", path)
        return

    parts_dir = PARTS_DIR / path.stem
    parts_dir.mkdir(parents=True, exist_ok=True)
    month_starts = pd.date_range(FIRST_DAY, LAST_DAY, freq="MS")
    for start in month_starts:
        part = parts_dir / f"{start:%Y-%m}.csv"
        if part.exists():
            continue
        end = min(start + pd.offsets.MonthBegin(1), LAST_DAY)
        query_with_retry(query, start, end).to_csv(part)
        logger.info("%s: saved %s", filename, part.name)

    frames = [
        pd.read_csv(parts_dir / f"{start:%Y-%m}.csv", index_col="ts_utc")
        for start in month_starts
    ]
    data = pd.concat(frames)
    data = data[~data.index.duplicated()].sort_index()
    data.to_csv(path)
    logger.info("saved %d rows to %s", len(data), path)


def main() -> None:
    load_dotenv()
    client = EntsoePandasClient(
        api_key=os.environ["ENTSOE_API_KEY"], timeout=120, retry_count=5
    )
    download(
        lambda start, end: to_utc_frame(
            client.query_day_ahead_prices(COUNTRY, start=start, end=end), "price"
        ),
        "raw_prices.csv",
    )
    download(
        lambda start, end: to_utc_frame(
            client.query_load_forecast(COUNTRY, start=start, end=end)
        ),
        "load_forecast_raw.csv",
    )
    download(
        lambda start, end: to_utc_frame(
            client.query_wind_and_solar_forecast(COUNTRY, start=start, end=end)
        ),
        "wind_solar_forecast_raw.csv",
    )
    download(
        lambda start, end: to_utc_frame(client.query_load(COUNTRY, start=start, end=end)),
        "load_actual_raw.csv",
    )
    download(
        lambda start, end: to_utc_frame(
            client.query_generation(COUNTRY, start=start, end=end, nett=True)
        ),
        "generation_raw.csv",
    )
    download(
        lambda start, end: query_flows(client, start, end),
        "crossborder_flows_raw.csv",
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    main()