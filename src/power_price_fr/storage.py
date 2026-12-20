import logging
import os
from pathlib import Path

import pandas as pd
import psycopg

logger = logging.getLogger(__name__)

DATA_DIR = Path("data")
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://power:power@localhost:5433/power")

SOURCES = {
    "prices": ("raw_prices.csv", "EUR/MWh"),
    "load_forecast": ("load_forecast_raw.csv", "MW"),
    "wind_solar_forecast": ("wind_solar_forecast_raw.csv", "MW"),
    "load_actual": ("load_actual_raw.csv", "MW"),
    "generation": ("generation_raw.csv", "MW"),
    "crossborder_flows": ("crossborder_flows_raw.csv", "MW"),
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS series (
    series_id SERIAL PRIMARY KEY,
    source    TEXT NOT NULL,
    name      TEXT NOT NULL,
    unit      TEXT NOT NULL,
    UNIQUE (source, name)
);

CREATE TABLE IF NOT EXISTS observations (
    series_id INTEGER NOT NULL REFERENCES series (series_id),
    ts_utc    TIMESTAMPTZ NOT NULL,
    value     DOUBLE PRECISION,
    PRIMARY KEY (series_id, ts_utc)
);
"""


def create_tables(conn: psycopg.Connection) -> None:
    conn.execute(SCHEMA)


def get_series_id(conn: psycopg.Connection, source: str, name: str, unit: str) -> int:
    row = conn.execute(
        """
        INSERT INTO series (source, name, unit) VALUES (%s, %s, %s)
        ON CONFLICT (source, name) DO UPDATE SET unit = EXCLUDED.unit
        RETURNING series_id
        """,
        (source, name, unit),
    ).fetchone()
    return row[0]


def load_source(conn: psycopg.Connection, source: str, filename: str, unit: str) -> None:
    df = pd.read_csv(DATA_DIR / filename, index_col="ts_utc")
    df.index = pd.to_datetime(df.index, utc=True)

    series_ids = {column: get_series_id(conn, source, column, unit) for column in df.columns}
    long = (
        df.rename(columns=series_ids)
        .rename_axis(columns="series_id")
        .stack()
        .rename("value")
        .reset_index()[["series_id", "ts_utc", "value"]]
    )

    conn.execute(
        "CREATE TEMP TABLE staging (series_id INTEGER, ts_utc TIMESTAMPTZ, value DOUBLE PRECISION)"
        " ON COMMIT DROP"
    )
    with conn.cursor().copy("COPY staging FROM STDIN WITH (FORMAT csv)") as copy:
        copy.write(long.to_csv(index=False, header=False))

    inserted = conn.execute(
        """
        INSERT INTO observations (series_id, ts_utc, value)
        SELECT series_id, ts_utc, value FROM staging
        ON CONFLICT (series_id, ts_utc) DO UPDATE SET value = EXCLUDED.value
        """
    ).rowcount
    logger.info("%s: %d series, %d observations upserted", source, len(df.columns), inserted)


def main() -> None:
    with psycopg.connect(DATABASE_URL) as conn:
        create_tables(conn)
        conn.commit()
        for source, (filename, unit) in SOURCES.items():
            if not (DATA_DIR / filename).exists():
                logger.warning("%s missing, skipping %s", filename, source)
                continue
            with conn.transaction():
                load_source(conn, source, filename, unit)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    main()