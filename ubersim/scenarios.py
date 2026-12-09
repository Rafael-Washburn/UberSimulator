"""Compare the calibrated dynamic-surge day with uniform-price counterfactuals.

Uniform price means every zone and time is priced at one flat multiplier (default 1.0x of the baseline fare).
The result depends on two assumptions that the TLC data cannot pin down, so we report a sensitivity range:
  supply_elasticity = 0    drivers online are unchanged (best case for uniform pricing)
  supply_elasticity = 0.5  fewer drivers at times when real prices were high
  supply_elasticity = 1.0  drivers online fall one-for-one (in percent) with the observed price index
"""
from __future__ import annotations

import numpy as np

from .aggregate import Tables, hist_percentile, weighted_quantile
from .config import DAYTYPES
from .geo import Geo
from .simulator import Params, simulate

SUPPLY_ELASTICITIES = (0.0, 0.5, 1.0)


def summarize(out: dict) -> dict:
    trips, wait, req = out["trips"], out["wait"], out["requests"]
    n = max(float(trips.sum()), 1e-9)
    busy, idle = out["busy_total"], out["idle_total"]
    hours = float(((busy + idle) * 0.25).sum())                     # 15-minute bins
    pay = float(out["pay_total"].sum())
    if "wait_hist" in out:                                   # per-request percentiles (cross-zone engine)
        h = out["wait_hist"].sum((0, 2))
        pct = {"p50_wait_min": hist_percentile(h, 0.5), "p90_wait_min": hist_percentile(h, 0.9),
               "p95_wait_min": hist_percentile(h, 0.95),
               "cross_zone_share": float(out["xz_matched"].sum() / n)}
    else:                                                    # local engine: only a percentile of zone-bin means
        pct = {"p90_wait_min": float(weighted_quantile(wait.ravel(), np.maximum(trips.ravel(), 1e-12), 0.9))}
    return {
        "trips_per_day": float(trips.sum()),
        "requests_per_day": float(req.sum()),
        "unmet_per_day": float(out["abandoned"].sum()),
        "avg_wait_min": float((trips * wait).sum() / n),
        **pct,
        "avg_surge": float((out["surge"] * req).sum() / max(float(req.sum()), 1e-9)),
        "utilization": float(np.mean(busy / np.maximum(busy + idle, 1e-9))),
        "gross_fares": float((out["fare"] * trips).sum()),
        "driver_pay": pay,
        "pay_per_online_hour": pay / max(hours, 1e-9),
    }


def observed_summary(tb: Tables, day: str) -> dict:
    d = DAYTYPES.index(day)
    ho = tb.wait_hist[d].sum(0) if tb.wait_hist is not None else None
    n, wait, surge = tb.requests[d].astype(float), tb.wait[d].astype(float), tb.surge[d].astype(float)
    tot = max(float(n.sum()), 1e-9)
    return {
        "trips_per_day": float(n.sum()), "requests_per_day": None, "unmet_per_day": None,
        "avg_wait_min": float((n * wait).sum() / tot),
        **({"p50_wait_min": hist_percentile(ho, 0.5), "p90_wait_min": hist_percentile(ho, 0.9),
            "p95_wait_min": hist_percentile(ho, 0.95)} if ho is not None and ho.sum() > 0 else
           {"p90_wait_min": float(weighted_quantile(wait.ravel(), np.maximum(n.ravel(), 1e-12), 0.9))}),
        "avg_surge": float((n * surge).sum() / tot), "utilization": None,
        "gross_fares": float((tb.fare[d] * n).sum()), "driver_pay": float((tb.fare[d] * n * tb.take[d]).sum()),
        "pay_per_online_hour": None,
    }


def run_scenarios(tb: Tables, geo: Geo, p: Params, day: str, dt: int = 3, display_eta: float = 0.5,
                  flat_multiplier: float = 1.0, matching: str = "local"):
    """Returns (display_outputs, rows). display_outputs = {"dynamic": ..., "uniform": ...} for the map;
    rows = summary table: observed, dynamic, and uniform at each supply elasticity."""
    dyn = simulate(tb, day, geo, p, dt=dt, matching=matching)
    rows = [
        {"key": "observed", "label": "Observed (TLC, completed trips)", **observed_summary(tb, day)},
        {"key": "dynamic", "label": "Simulated, dynamic surge (calibrated)", **summarize(dyn)},
    ]
    display = {"dynamic": dyn}
    etas = sorted(set(SUPPLY_ELASTICITIES) | {display_eta})
    for eta in etas:
        uni = simulate(tb, day, geo, p, dt=dt, pricing="uniform", flat_multiplier=flat_multiplier, supply_elasticity=eta, matching=matching)
        if eta == display_eta:
            display["uniform"] = uni
        label = ("Uniform price, supply unchanged" if eta == 0 else f"Uniform price, supply elasticity {eta:g}")
        rows.append({"key": f"uniform_{eta:g}", "label": label, "supply_elasticity": eta, **summarize(uni)})
    return display, rows
