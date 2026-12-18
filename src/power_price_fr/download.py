import os
import logging
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv
from entsoe import EntsoePandasClient

LAST_DAY = pd.Timestamp("2026-12-17", tz="Europe/Paris")
logger = logging.getLogger(__name__)

def fetch_prices(client:EntsoePandasClient, start,end) -> pd.DataFrame:
    prices = client.query_day_ahead_prices("FR",start=start,end=end)
    df = prices.rename("price").to_frame()
    df.index = df.index.tz_convert("UTC")
    df.index.name = "ts_utc"
    return df.reset_index()

def main() -> None:
    load_dotenv()
    client = EntsoePandasClient(api_key=os.environ["ENTSOE_API_KEY"])

    frames=[]
    for year in (2024, 2025, 2026):
        start = pd.Timestamp(f"{year}-01-01", tz="Europe/Paris")
        end = min(pd.Timestamp(f"{year + 1}-01-01", tz="Europe/Paris"), LAST_DAY)
        df = fetch_prices(client, start, end)
        logger.info("Download %s: %d rows", year, len(df))
        frames.append(df)

    Path("data").mkdir(exist_ok=True)
    prices = pd.concat(frames).drop_duplicates("ts_utc").sort_values("ts_utc")
    prices.to_csv("data/prices_raw.csv", index=False)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    main()
