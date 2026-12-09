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

from .config import FEE_COLS


def fit_baseline(sample: pd.DataFrame, quantile: float = 0.2, max_n: int = 50_000, fee_aware: bool = True) -> dict:
    """Baseline fare b0 + b_mile*miles + b_min*minutes (+ one coefficient per flat fee when fee_aware).

    TLC documents base_passenger_fare as excluding tolls and fees, so the fee coefficients should come out near 0.
    Including them makes the fit correct itself if a fee were ever folded into the base fare (coefficient near 1):
    the fee is then taken back out of the fare instead of being read as surge. Fees that never occur are dropped."""
    from sklearn.linear_model import QuantileRegressor

    s = sample.sample(min(len(sample), max_n), random_state=0)
    fees = [k for k in FEE_COLS if fee_aware and k in s.columns and s[k].std() > 0]
    X = s[["trip_miles", "minutes", *fees]].to_numpy()
    y = s["base_passenger_fare"].to_numpy()
    m = QuantileRegressor(quantile=quantile, alpha=0.0, solver="highs").fit(X, y)
    # a fee can only be folded into the fare by 0..100%; clip so noise on rare fees (airport) cannot do harm
    return {"b0": float(m.intercept_), "b_mile": float(m.coef_[0]), "b_min": float(m.coef_[1]),
            "fees": {k: float(np.clip(m.coef_[2 + i], 0.0, 1.0)) for i, k in enumerate(fees)}}


def baseline_fare(c: dict, miles, minutes):
    return np.maximum(c["b0"] + c["b_mile"] * np.asarray(miles) + c["b_min"] * np.asarray(minutes), 1.0)


def net_fare(c: dict, fare, fees: dict):
    """The fare with any fee that the fit found folded into it taken back out (no change when TLC's convention
    holds and the fee coefficients are ~0). The ratio net_fare / baseline_fare is therefore not diluted by flat fees."""
    out = np.asarray(fare, dtype=float).copy()
    for k, v in (c.get("fees") or {}).items():
        out = out - v * np.asarray(fees[k])
    return out
