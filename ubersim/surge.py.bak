"""Implied surge from fares.

The TLC data has NO surge column, only base_passenger_fare, trip_miles, trip_time, zones
and timestamps. So we infer a *price index*:

  1. Fit a baseline fare  b0 + b_mile * miles + b_min * minutes  with a LOW quantile
     regression (default 20th percentile), i.e. roughly "what this trip costs when nothing
     is pushing the price up".
  2. implied_multiplier = fare / baseline_fare   (per trip)
  3. Average per (day type, zone, 15-min bin), then divide by a normalisation constant so
     that the calmest cells sit at 1.0 (see aggregate.Accumulator.finalize).

This is a proxy, not Uber's real multiplier: it also absorbs promos, route effects and
upfront-pricing noise. That is exactly why the simulator is calibrated to it afterwards.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def fit_baseline(sample: pd.DataFrame, quantile: float = 0.2, max_n: int = 50_000) -> dict:
    from sklearn.linear_model import QuantileRegressor

    s = sample.sample(min(len(sample), max_n), random_state=0)
    X = s[["trip_miles", "minutes"]].to_numpy()
    y = s["base_passenger_fare"].to_numpy()
    m = QuantileRegressor(quantile=quantile, alpha=0.0, solver="highs").fit(X, y)
    return {"b0": float(m.intercept_), "b_mile": float(m.coef_[0]), "b_min": float(m.coef_[1])}


def baseline_fare(c: dict, miles, minutes):
    return np.maximum(c["b0"] + c["b_mile"] * np.asarray(miles) + c["b_min"] * np.asarray(minutes), 1.0)
