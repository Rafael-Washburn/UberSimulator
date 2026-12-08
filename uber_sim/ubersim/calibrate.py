"""Tune simulator parameters so simulated rides and prices match the TLC data.

Loss (all terms weighted by observed trip volume so busy zone-bins matter most):
  trips : (log((sim_trips+1)/(obs_trips+1)) / 0.3)^2
  surge : ((sim_surge - obs_implied_surge) / 0.25)^2
  wait  : ((sim_wait - obs_wait_minutes) / 2.0)^2
Search: random search in the unit cube, then Nelder-Mead polish from the best point.
"""
from __future__ import annotations

import json
import time
from dataclasses import replace

import numpy as np
from scipy.optimize import minimize

from .aggregate import Tables
from .config import DAYTYPES
from .geo import Geo
from .aggregate import hist_percentile
from .simulator import PARAM_SPECS, Params, simulate

# parameters that only one matching engine uses; the other engine ignores them, so they are held fixed
DEAD = {"local": ("pick_overhead", "pick_slow", "wait_cv"), "cross_zone": ("n0",)}

def seed_wait_params(tb: Tables, days):
    """Starting values for w0 and wait_cv from the observed request-to-pickup waits. When drivers are plentiful
    nearly every request is served by a driver in its own zone, so the wait is about w0 times a gamma variable:
    w0 ~ the observed mean wait, and wait_cv is whatever makes a gamma with that mean reproduce the observed
    p50, p90 and p95. Returns {} when the tables have no wait histogram."""
    from scipy.stats import gamma
    if tb.wait_hist is None:
        return {}
    ds = [DAYTYPES.index(d) for d in days]
    ho = tb.wait_hist[ds].sum((0, 1))
    if ho.sum() <= 0:
        return {}
    n = tb.requests[ds].astype(float)
    mean = float((n * tb.wait[ds]).sum() / max(n.sum(), 1e-9))
    obs = np.array([hist_percentile(ho, q) for q in (0.5, 0.9, 0.95)])
    best = None
    for cv in np.linspace(0.05, 1.5, 146):
        sh = 1.0 / cv ** 2
        err = float(((gamma.ppf([0.5, 0.9, 0.95], sh, scale=mean / sh) - obs) ** 2).sum())
        if best is None or err < best[0]:
            best = (err, cv)
    lo_w, hi_w = PARAM_SPECS["w0"][1:3]
    lo_c, hi_c = PARAM_SPECS["wait_cv"][1:3]
    return {"w0": float(np.clip(mean, lo_w, hi_w)), "wait_cv": float(np.clip(best[1], lo_c, hi_c))}

def sim_kwargs(matching):
    return {"matching": matching}

WEIGHTS = {"trips": 1.0, "surge": 1.5, "wait": 0.5, "wait_pct": 1.0}


def _terms(tb: Tables, day: str, sim: dict):
    d = DAYTYPES.index(day)
    obs_n = tb.requests[d].astype(float)
    w = obs_n / max(obs_n.sum(), 1e-9)
    t = float((w * (np.log((sim["trips"] + 1) / (obs_n + 1)) / 0.3) ** 2).sum())
    s = float((w * ((sim["surge"] - tb.surge[d]) / 0.25) ** 2).sum())
    wt = float((w * ((sim["wait"] - tb.wait[d]) / 2.0) ** 2).sum())
    out = {"trips": t, "surge": s, "wait": wt}
    if "wait_hist" in sim and tb.wait_hist is not None and tb.wait_hist[d].sum() > 0:
        # citywide per-request wait percentiles (p50, p90, p95) against the observed request-to-pickup times
        hs, ho = sim["wait_hist"].sum((0, 2)), tb.wait_hist[d].sum(0)
        out["wait_pct"] = float(np.mean([(hist_percentile(hs, q) - hist_percentile(ho, q)) ** 2 for q in (0.5, 0.9, 0.95)]))
    return out


def loss(u, tb, geo, days, dt, fixed=None, matching="local"):
    p = Params.from_unit(u)
    if fixed:
        p = replace(p, **fixed)
    total = 0.0
    for day in days:
        terms = _terms(tb, day, simulate(tb, day, geo, p, dt=dt, **sim_kwargs(matching)))
        total += sum(WEIGHTS[k] * v for k, v in terms.items())
    return total / len(days)


def report(tb: Tables, geo: Geo, p: Params, days, dt=3, matching="local") -> dict:
    out = {}
    for day in days:
        d = DAYTYPES.index(day)
        sim = simulate(tb, day, geo, p, dt=dt, **sim_kwargs(matching))
        obs_n = tb.requests[d].astype(float)
        w = obs_n / max(obs_n.sum(), 1e-9)
        hour_obs = obs_n.reshape(24, 4, -1).sum((1, 2))
        hour_sim = sim["trips"].reshape(24, 4, -1).sum((1, 2))
        busy = obs_n.reshape(-1) > 1
        out[day] = {
            "obs_trips_per_day": float(obs_n.sum()),
            "sim_trips_per_day": float(sim["trips"].sum()),
            "citywide_hourly_trip_MAPE_%": float(100 * np.mean(np.abs(hour_sim - hour_obs) / np.maximum(hour_obs, 1))),
            "zone_bin_trip_corr": float(np.corrcoef(sim["trips"].reshape(-1)[busy], obs_n.reshape(-1)[busy])[0, 1]),
            "surge_MAE_trip_weighted": float((w * np.abs(sim["surge"] - tb.surge[d])).sum()),
            "obs_mean_surge": float((w * tb.surge[d]).sum()),
            "sim_mean_surge": float((w * sim["surge"]).sum()),
            "wait_MAE_min_trip_weighted": float((w * np.abs(sim["wait"] - tb.wait[d])).sum()),
            "obs_mean_wait_min": float((w * tb.wait[d]).sum()),
            "sim_mean_wait_min": float((w * sim["wait"]).sum()),
            "fleet_size": float(sim["fleet_size"]),
        }
        if "wait_hist" in sim and tb.wait_hist is not None:
            hs = sim["wait_hist"].sum((0, 2))
            ho = tb.wait_hist[d].sum(0)
            for q in (0.5, 0.9, 0.95):
                out[day][f"obs_wait_p{int(q * 100)}_min"] = hist_percentile(ho, q)
                out[day][f"sim_wait_p{int(q * 100)}_min"] = hist_percentile(hs, q)
            out[day]["sim_cross_zone_share"] = float(sim["xz_matched"].sum() / max(sim["trips"].sum(), 1e-9))
    return out


def calibrate(tb: Tables, geo: Geo, days=("weekday", "saturday"), dt=5, n_random=120, n_polish=250,
              seed=0, log=print, fixed=None, start=None, matching="local"):
    """dt=5 min steps for the search (fast); final report uses dt=3.

    fixed: {name: value} parameters held constant during the search, e.g. {"eps": 1.0}. The search then
           runs only over the remaining parameters.
    start: Params to begin from (default: Params()). Warm-starting from an earlier fit needs far fewer evaluations."""
    fixed = dict(fixed or {})
    if matching == "cross_zone":
        seed_vals = seed_wait_params(tb, days)
        if seed_vals:
            start = replace(start or Params(), **seed_vals)
            log("start values from observed waits: " + ", ".join(f"{k}={v:.2f}" for k, v in seed_vals.items()))
            
    for k in DEAD[matching]:
        fixed.setdefault(k, getattr(start or Params(), k))      # unused by this engine: do not search them
    for k, v in fixed.items():
        if k not in PARAM_SPECS:
            raise ValueError(f"unknown parameter {k!r}")
        _, lo, hi, _ = PARAM_SPECS[k]
        if not lo <= v <= hi:
            raise ValueError(f"{k}={v} is outside the allowed range [{lo}, {hi}]")
    rng = np.random.default_rng(seed)
    t0 = time.time()
    u0 = replace(start or Params(), **fixed).to_unit()
    free = [i for i, n in enumerate(Params.names()) if n not in fixed]

    def full(x):
        u = u0.copy()
        u[free] = np.clip(x, 0.0, 1.0)
        return u

    def f(x):
        return loss(full(x), tb, geo, days, dt, fixed, matching)

    best_u = u0[free].copy()
    best_l = f(best_u)
    log(f"start loss {best_l:.3f}  ({len(free)} free parameters)")
    for i in range(n_random):
        u = np.clip(best_u + rng.normal(0, 0.25 if i < n_random // 2 else 0.1, best_u.size), 0, 1) if i % 3 else rng.random(best_u.size)
        l = f(u)
        if l < best_l:
            best_u, best_l = u, l
            log(f"  random {i:4d}  loss {best_l:.3f}")
    res = minimize(f, best_u, method="Nelder-Mead",
                   options={"maxfev": n_polish, "xatol": 1e-3, "fatol": 1e-3, "adaptive": True})
    if res.fun < best_l:
        best_u, best_l = np.clip(res.x, 0, 1), float(res.fun)
    log(f"final loss {best_l:.3f}  ({time.time() - t0:.0f}s)")
    return replace(Params.from_unit(full(best_u)), **fixed), best_l


def save_params(p: Params, path, rep=None, matching="local"):
    with open(path, "w") as f:
        json.dump({"params": p.__dict__, "matching": matching, "report": rep}, f, indent=2)


def load_params(path) -> Params:
    with open(path) as f:
        return Params(**json.load(f)["params"])


def load_matching(path) -> str:
    with open(path) as f:
        return json.load(f).get("matching", "local")      # params.json files from before this option are local
