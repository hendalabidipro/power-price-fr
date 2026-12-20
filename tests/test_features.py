import numpy as np
import pandas as pd
import pytest

from power_price_fr import features


def write_csv(path, index, columns):
    pd.DataFrame(columns, index=index.rename("ts_utc")).to_csv(path)


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    hours = pd.date_range("2025-03-01", "2025-04-15", freq="h", tz="Europe/Paris", inclusive="left")
    index = hours.tz_convert("UTC")
    n = len(index)
    write_csv(tmp_path / "raw_prices.csv", index, {"price": np.arange(n, dtype=float)})
    write_csv(tmp_path / "load_forecast_raw.csv", index, {"Forecasted Load": np.full(n, 60000.0)})
    write_csv(
        tmp_path / "wind_solar_forecast_raw.csv",
        index,
        {"Solar": np.full(n, 1000.0), "Wind Onshore": np.full(n, 8000.0), "Wind Offshore": np.full(n, 500.0)},
    )
    write_csv(tmp_path / "generation_raw.csv", index, {"Nuclear": 40000.0 + np.arange(n)})
    monkeypatch.setattr(features, "DATA_DIR", tmp_path)
    return tmp_path


def test_lags_use_only_past_values(data_dir):
    df = features.build_features()
    assert (df["price"] - df["price_lag_1d"] == 24).all()
    assert (df["price"] - df["price_lag_7d"] == 24 * 7).all()
    nuclear_now = df["price"] + 40000
    assert (nuclear_now - df["nuclear_lag_2d"] == 48).all()


def test_residual_load(data_dir):
    df = features.build_features()
    assert (df["residual_load"] == 60000 - 8500 - 1000).all()


def test_clock_change_day_has_23_hours(data_dir):
    df = features.build_features()
    local_days = pd.Series(df.index.tz_convert("Europe/Paris").date)
    assert local_days.value_counts()[pd.Timestamp("2025-03-30").date()] == 23


def test_flows_are_optional(data_dir):
    df = features.build_features()
    assert "net_imports_lag_2d" not in df.columns