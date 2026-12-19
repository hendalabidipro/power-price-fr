import logging
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from entsoe import EntsoePandasClient
from entsoe.exceptions import NoMatchingDataError

logger = logging.getLogger(__name__)

COUNTRY = "FR"
NEIGHBOURS = ["BE", "CH", "DE_LU", "ES", "GB", "IT_NORD"]
FIRST_DAY = pd.Timestamp("2024-01-01", tz="Europe/Paris")
LAST_DAY = pd.Timestamp("2026-12-17", tz="Europe/Paris")
DATA_DIR = Path("data")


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


def download(query, filename: str) -> None:
    path = DATA_DIR / filename
    if path.exists():
        logger.info("%s already downloaded, skipping", path)
        return

    month_starts = pd.date_range(FIRST_DAY, LAST_DAY, freq="MS")
    frames = []
    for start in month_starts:
        end = min(start + pd.offsets.MonthBegin(1), LAST_DAY)
        frames.append(query(start, end))
    logger.info("%s: %d months downloaded", filename, len(frames))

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