# French day-ahead power price forecasting

Every day before 12:00 Paris time, when the day-ahead auction closes, forecast the
French electricity price for each hour of the next day, in EUR/MWh.

## Results

Walk-forward backtest, January 2025 to December 2026, retrained every month:

| Model | MAE (EUR/MWh) |
|---|---|
| Baseline: same hour last week | 39.3 |
| LightGBM | **21.5** |

LightGBM cuts the error by 45% and beats the baseline in each of the 24 test months.
The error is highest in autumn 2026 (around 40 EUR/MWh), a much more volatile period.

Out-of-sample check on 20 December 2026, using only data available the day before:
MAE of 32 EUR/MWh. The daily shape was right, but the evening peak was
under-predicted by 60 to 80 EUR/MWh.

## Data

All inputs come from the [ENTSO-E Transparency Platform](https://transparency.entsoe.eu/)
for the French bidding zone, 2024 to 2026:

- day-ahead prices (hourly until September 2025, 15-minute since October 2025)
- load forecast and actual load
- wind and solar forecasts
- actual generation by fuel
- cross-border physical flows with the six neighbours

Timestamps are stored in UTC. Paris time is only used to define days and hours,
so 23- and 25-hour days around clock changes are handled correctly.

## Avoiding look-ahead bias

A feature may only use information published before the auction closes:

- forecasts for the next day (load, wind, solar) are allowed
- prices are lagged by 1 and 7 days, since today's prices are known since yesterday
- actual generation and flows are lagged by 2 days, since today's values are not
  all published by noon

Unit tests check these lags on synthetic data.

## Pipeline

| Step | Module | Output |
|---|---|---|
| Download | `download.py` | raw CSV files, restartable month by month with retries |
| Data checks | `check.py` | duplicates, gaps, frequency switch, clock-change days |
| Storage | `storage.py` | normalised PostgreSQL tables `series` and `observations` |
| Features | `features.py` | one row per hour: target and inputs |
| Backtest | `backtest.py` | walk-forward MAE, tracked in MLflow, model registered |
| Next-day forecast | `predict_tomorrow.py` | 24 hourly prices for tomorrow |
| API | `api.py` | FastAPI service loading the registered model |

## How to run

Requirements: [uv](https://docs.astral.sh/uv/), Docker, and an ENTSO-E API token
in a `.env` file:

```
ENTSOE_API_KEY=your_token
```

Then, from the project root:

```bash
uv sync
docker compose up -d
uv run python -m power_price_fr.download
uv run python -m power_price_fr.check
uv run python -m power_price_fr.storage
uv run python -m power_price_fr.features
uv run python -m power_price_fr.backtest
uv run python -m power_price_fr.predict_tomorrow
uv run uvicorn power_price_fr.api:app
```

MLflow runs and registered models:

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Tests and lint, also run by GitHub Actions on every push:

```bash
uv run ruff check .
uv run pytest -q
```

## Limitations and next steps

- Cross-border flows: the ENTSO-E endpoint is slow, so the flows feature is optional
  and the full history is still being downloaded.
- Wind and solar forecasts can be published up to 18:00 the day before, after the
  auction. In production, weather forecasts available before noon would replace them.
- Add gas prices and announced nuclear outages, which drive evening peaks in winter.
- Try a quantile loss to better capture price spikes.
- Share one feature function between training and serving to avoid training-serving skew.
- Schedule `predict_tomorrow.py` daily and monitor its error against published prices.
