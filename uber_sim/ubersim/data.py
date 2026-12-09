"""Streaming loader that yields cleaned Uber (HV0003) trips in batches.

Month files are large (tens of millions of rows), so we never load a whole file.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import FEE_COLS, PCT_FEE_COLS, UBER_LICENSE, N_ZONES

COLS = [
    "hvfhs_license_num", "request_datetime", "pickup_datetime",
    "PULocationID", "DOLocationID", "trip_miles", "trip_time",
    "base_passenger_fare", "driver_pay", "shared_request_flag", "shared_match_flag",
    *FEE_COLS, *PCT_FEE_COLS,
]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Keep ordinary solo Uber trips with sane values and add derived columns."""
    df = df[df["hvfhs_license_num"] == UBER_LICENSE]
    # Shared/pooled rides are priced differently; exclude them from the price model.
    df = df[(df["shared_request_flag"] != "Y") & (df["shared_match_flag"] != "Y")]
    df = df.copy()
    for c in (*FEE_COLS, *PCT_FEE_COLS):          # older files (e.g. no cbd_congestion_fee before 2025) lack some fee columns
        df[c] = df[c].fillna(0.0).astype(float) if c in df.columns else 0.0
    df["request_datetime"] = pd.to_datetime(df["request_datetime"])
    df["pickup_datetime"] = pd.to_datetime(df["pickup_datetime"])
    df["minutes"] = df["trip_time"] / 60.0
    df["wait_min"] = (df["pickup_datetime"] - df["request_datetime"]).dt.total_seconds() / 60.0
    ok = (
        df["PULocationID"].between(1, N_ZONES) & df["DOLocationID"].between(1, N_ZONES)
        & df["trip_miles"].between(0.3, 60) & df["minutes"].between(2, 180)
        & df["base_passenger_fare"].between(3, 400) & df["wait_min"].between(0, 45)
    )
    return df[ok].reset_index(drop=True)


def iter_trips(path: str, batch_rows: int = 2_000_000):
    """Yield cleaned DataFrames from a .parquet (preferred) or .csv trip file."""
    path = str(path)
    if path.endswith(".csv"):
        for chunk in pd.read_csv(path, usecols=lambda c: c in COLS, chunksize=batch_rows):
            yield clean(chunk)
        return
    import pyarrow.parquet as pq  # imported lazily so CSV-only use works without pyarrow

    pf = pq.ParquetFile(path)
    present = [c for c in COLS if c in pf.schema_arrow.names]
    for batch in pf.iter_batches(batch_size=batch_rows, columns=present):
        yield clean(batch.to_pandas())
