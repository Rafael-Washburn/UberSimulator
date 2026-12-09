"""Zone-level supply / demand / surge simulator for one day.

Mechanics (per time step, default 3 simulated minutes; the step must divide 15):
  1. Drivers who finished a trip become idle in the trip's destination zone.
  2. Drivers go online/offline following a 24h profile (6 calibrated knots).
  3. Requests arrive in each zone. Latent demand at base price comes from the data
     (observed trips * observed_surge**eps); realised demand falls with the current price:
        requests = latent * surge**(-eps)
  4. Requests queue (some abandon); idle local drivers are matched to the queue.
     Wait = pickup travel time (shrinks with local idle drivers) + queueing delay.
  5. Matched trips pick a destination from the observed origin->destination mix;
     the driver is busy for pickup + observed trip duration, then reappears at the destination.
  6. Surge target = 1 + alpha * max(0, pressure - theta)**gamma, where
        pressure = (recent demand over ~5 min + queued) / (idle drivers + 1),
     smoothed in time (eta) and across neighbouring zones (nu), capped at SURGE_CAP.
  7. Idle drivers drift toward higher-surge neighbouring zones (rate `chase`).

The model runs in "fluid" (expected value) mode by default, which is deterministic and fast enough
for calibration (~0.3 s per simulated day). Set stochastic=True for Poisson request noise.

Known simplifications (deliberate; see README): no cross-zone matching, one fleet, no individual
driver behaviour, demand is only the *completed* trips in the TLC data (cancelled/unmet requests
are not recorded there).
"""
from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np

from .aggregate import Tables
from .config import BIN_MIN, DAYTYPES, H_WAIT, N_BINS, N_ZONES, PERIOD_H, SURGE_CAP
from .geo import Geo

Z = N_ZONES
KNOT_HOURS = np.array([0, 4, 8, 12, 16, 20, 24], dtype=float)

# --- cross-zone matching mode (matching="cross_zone") -------------------------------------------------
MAX_QUEUE_MIN = 30       # a request still unmatched after this many minutes gives up
MAX_PICKUP_MIN = 15.0    # drivers farther than this (pickup minutes) are not eligible
K_SUPPLIERS = 12         # at most this many nearby zones are searched, nearest first

# name: (default, low, high, log-scale search?)
PARAM_SPECS = {
    "eps":        (0.8, 0.1, 3.0, False),    # price elasticity of demand
    "theta":      (1.0, 0.2, 6.0, True),     # pressure level where surge starts
    "alpha":      (0.5, 0.05, 4.0, True),    # surge slope above theta
    "gamma":      (1.0, 0.5, 2.5, False),    # surge curvature
    "eta":        (0.3, 0.05, 0.9, False),   # surge smoothing speed
    "nu":         (0.2, 0.0, 0.7, False),    # spatial smoothing with neighbours
    "chase":      (0.5, 0.0, 5.0, False),    # driver repositioning toward surge
    "w0":         (4.0, 1.5, 9.0, False),    # base pickup minutes
    "n0":         (5.0, 0.5, 40.0, True),    # idle-driver density that halves pickup time
    "abandon":    (0.1, 0.005, 0.6, True),   # per-minute abandonment of queued requests
    "fleet_mult": (1.6, 1.05, 4.0, False),   # fleet size relative to peak busy drivers
    **{f"k{i}": (0.6, 0.1, 1.0, False) for i in range(6)},   # online fraction knots at 0,4,...,20h
    # cross-zone matching only (w0 then means the same-zone pickup minutes; n0 is unused):
    "pick_overhead": (1.0, 0.0, 3.0, False),   # dispatch overhead minutes added to any cross-zone pickup
    "pick_slow":     (1.0, 0.5, 2.0, False),   # multiplier on the fitted driving minutes per mile for pickups
    "wait_cv":       (0.5, 0.05, 1.5, False),  # spread of a request's pickup time (coefficient of variation, gamma shaped)
}


@dataclass
class Params:
    eps: float = 0.8
    theta: float = 1.0
    alpha: float = 0.5
    gamma: float = 1.0
    eta: float = 0.3
    nu: float = 0.2
    chase: float = 0.5
    w0: float = 4.0
    n0: float = 5.0
    abandon: float = 0.1
    fleet_mult: float = 1.6
    k0: float = 0.4
    k1: float = 0.3
    k2: float = 0.7
    k3: float = 0.8
    k4: float = 1.0
    k5: float = 0.8
    pick_overhead: float = 1.0
    pick_slow: float = 1.0
    wait_cv: float = 0.5

    @classmethod
    def names(cls):
        return [f.name for f in fields(cls)]

    def to_unit(self):
        out = []
        for n in self.names():
            _, lo, hi, lg = PARAM_SPECS[n]
            v = getattr(self, n)
            out.append((np.log(v) - np.log(lo)) / (np.log(hi) - np.log(lo)) if lg else (v - lo) / (hi - lo))
        return np.clip(np.array(out), 0.0, 1.0)

    @classmethod
    def from_unit(cls, u):
        kw = {}
        for n, x in zip(cls.names(), np.clip(u, 0.0, 1.0)):
            _, lo, hi, lg = PARAM_SPECS[n]
            kw[n] = float(np.exp(np.log(lo) + x * (np.log(hi) - np.log(lo)))) if lg else float(lo + x * (hi - lo))
        return cls(**kw)

    def knots(self):
        return np.array([self.k0, self.k1, self.k2, self.k3, self.k4, self.k5])


def simulate(tb: Tables, day: str, geo: Geo, p: Params, dt: int = 3, stochastic: bool = False,
             seed: int = 0, warmup_min: int = 90, pricing: str = "dynamic",
             flat_multiplier: float = 1.0, supply_elasticity: float = 0.0,
             uniform_chase_scale: float = 0.5, matching: str = "local") -> dict:
    """matching="local" (default): the original model, one wait value per zone and step.
    matching="cross_zone": age-bucketed queues, drivers matched from nearby zones with distance-based pickup
      times, and per-request wait histograms (see _simulate_cross_zone).

    pricing="dynamic": the calibrated surge rule (default, identical to the calibrated model).
    pricing="uniform": every zone and time is priced at `flat_multiplier`. Counterfactual assumptions:
      * latent demand, fleet size and the online-driver curve are kept from calibration;
      * `supply_elasticity` (>=0) scales the online fleet by (observed citywide price index)^-elasticity,
        i.e. drivers who were drawn online by surge pay no longer come (0 = supply unchanged);
      * drivers still reposition, but toward a price-free "shadow surge" (the surge the rule would have set
        from demand pressure), at `uniform_chase_scale` of the calibrated strength."""
    if pricing not in ("dynamic", "uniform"):
        raise ValueError("pricing must be 'dynamic' or 'uniform'")
    uniform = pricing == "uniform"
    if BIN_MIN % dt or 1440 % dt:
        raise ValueError(f"dt must divide {BIN_MIN} minutes evenly (use 1, 3, 5 or 15), got {dt}")
    if matching not in ("local", "cross_zone"):
        raise ValueError("matching must be 'local' or 'cross_zone'")
    if matching == "cross_zone":
        return _simulate_cross_zone(tb, day, geo, p, dt, stochastic, seed, warmup_min, pricing,
                                    flat_multiplier, supply_elasticity, uniform_chase_scale)
    d = DAYTYPES.index(day)
    spb = BIN_MIN // dt                      # steps per 15-min bin
    T = 1440 // dt
    W = warmup_min // dt
    nbr = geo.nbr
    rng = np.random.default_rng(seed)

    req_obs, s_obs = tb.requests[d].astype(float), tb.surge[d].astype(float)       # (B,Z)
    latent = req_obs * s_obs ** p.eps                                               # trips per bin at base price
    Pm, Dm = tb.P[d].astype(float), tb.mins[d].astype(float)                       # (PER,Z,Z)
    base = tb.coefs[0] + tb.coefs[1] * tb.miles[d] + tb.coefs[2] * tb.mins[d]
    fare0 = np.maximum((Pm * base).sum(-1), 1.0)                                   # (PER,Z) $ per trip at 1.0x
    dur_z = (Pm * Dm).sum(-1)                                                      # (PER,Z)

    per_of_bin = (np.arange(N_BINS) * BIN_MIN // 60) // PERIOD_H
    tot = max(req_obs.sum(), 1e-9)
    mean_min = float((req_obs * dur_z[per_of_bin]).sum() / tot)
    peak_hour_trips = float(req_obs.sum(1).max() * 60 / BIN_MIN)
    F = p.fleet_mult * peak_hour_trips * (mean_min + p.w0) / 60.0                  # fleet size

    take = tb.take[d].astype(float)                                                 # (B,Z) driver_pay / fare
    wsum = req_obs.sum(1)
    sbar = np.where(wsum > 0, (s_obs * req_obs).sum(1) / np.maximum(wsum, 1e-9), 1.0)   # citywide price index per bin

    share = latent / np.maximum(latent.sum(1, keepdims=True), 1e-9)                 # where new drivers appear
    share = np.where(latent.sum(1, keepdims=True) > 0, share, 1.0 / Z)
    knots = np.append(p.knots(), p.k0)

    Bn = 300 // dt                                                                 # ring buffer, 5 h of steps
    arr = np.zeros(Bn * Z)
    arr2 = arr.reshape(Bn, Z)
    rep = np.zeros(Bn * Z)                           # drivers on their way to another zone (repositioning)
    rep2 = rep.reshape(Bn, Z)
    Jgrid = np.tile(np.arange(Z), (Z, 1))

    idle = F * np.interp(-warmup_min / 60 % 24, KNOT_HOURS, knots) * share[-1]
    queue = np.zeros(Z)
    sh = np.ones(Z)          # dynamic surge; in uniform mode this is only a price-free "shadow" signal
    dd = latent[-1] / BIN_MIN                                                       # smoothed demand per minute

    rec = {k: np.zeros((T, Z)) for k in ("req", "match", "s_req", "wait_w", "rev", "idle", "queue", "aband")}
    busy_tot, idle_tot, pay_tot = np.zeros(T), np.zeros(T), np.zeros(T)
    chase_k = uniform_chase_scale if uniform else 1.0
    for step in range(-W, T):
        minute = (step * dt) % 1440
        b = minute // BIN_MIN
        per = minute // 60 // PERIOD_H

        slot = step % Bn
        idle = idle + arr2[slot] + rep2[slot]
        arr2[slot] = 0.0
        rep2[slot] = 0.0

        target = F * np.interp(minute / 60.0, KNOT_HOURS, knots)
        if uniform and supply_elasticity:
            target = target * sbar[b] ** (-supply_elasticity)
        diff = float(np.clip(target - (idle.sum() + arr.sum() + rep.sum()), -0.04 * F, 0.04 * F))
        if diff > 0:
            idle = idle + diff * share[b]
        elif idle.sum() > 1e-9:
            idle = idle * max(0.0, 1.0 + diff / idle.sum())

        price = np.full(Z, float(flat_multiplier)) if uniform else sh
        rate = latent[b] / spb
        newreq = rate * price ** (-p.eps)
        if stochastic:
            newreq = rng.poisson(newreq).astype(float)
        s_used = price.copy()
        queue = queue + newreq
        q_before = queue
        queue = queue * np.exp(-p.abandon * dt)
        aband = q_before - queue

        matched = np.minimum(queue, idle)
        pick = p.w0 / np.sqrt(1.0 + idle / p.n0)
        idle = idle - matched
        queue = queue - matched
        qdelay = np.where(queue > 1e-9, np.minimum(30.0, queue / np.maximum(matched / dt, 1e-3)), 0.0)
        wait = pick + qdelay

        flow = matched[:, None] * Pm[per]
        dur = np.clip(np.rint((Dm[per] + pick[:, None]) / dt), 1, Bn - 1).astype(int)
        idx = ((step + dur) % Bn) * Z + Jgrid
        arr += np.bincount(idx.ravel(), weights=flow.ravel(), minlength=Bn * Z)

        dd = dd + (1.0 - np.exp(-dt / 5.0)) * (newreq / dt - dd)
        pressure = (dd * 5.0 + queue) / (idle + 1.0)
        tgt = np.minimum(1.0 + p.alpha * np.maximum(0.0, pressure - p.theta) ** p.gamma, SURGE_CAP)
        tgt = (1.0 - p.nu) * tgt + p.nu * tgt[nbr].mean(1)
        sh = np.clip(sh + (1.0 - (1.0 - p.eta) ** (dt / 2.0)) * (tgt - sh), 1.0, SURGE_CAP)

        gain = np.maximum(0.0, sh[nbr] - sh[:, None])
        gsum = gain.sum(1)
        out = idle * (1.0 - np.exp(-p.chase * chase_k * gsum * dt))
        mv = out[:, None] * gain / np.maximum(gsum[:, None], 1e-12)
        idle = idle - out + np.bincount(nbr.ravel(), weights=mv.ravel(), minlength=Z)

        if step >= 0:
            rec["req"][step] = newreq
            rec["match"][step] = matched
            rec["s_req"][step] = s_used * newreq
            rec["wait_w"][step] = wait * matched
            rec["rev"][step] = matched * fare0[per] * s_used
            rec["idle"][step] = idle
            rec["queue"][step] = queue
            rec["aband"][step] = aband
            busy_tot[step] = arr.sum()                 # drivers on a pickup or a trip
            idle_tot[step] = idle.sum()
            pay_tot[step] = (matched * fare0[per] * s_used * take[b]).sum()

    def binned(a, how="sum"):
        r = a.reshape(N_BINS, spb, Z)
        return r.sum(1) if how == "sum" else r.mean(1)

    req, match = binned(rec["req"]), binned(rec["match"])
    out = {
        "requests": req,
        "trips": match,
        "surge": np.where(req > 1e-9, binned(rec["s_req"]) / np.maximum(req, 1e-9), 1.0),
        "wait": np.where(match > 1e-9, binned(rec["wait_w"]) / np.maximum(match, 1e-9), p.w0),
        "fare": np.where(match > 1e-9, binned(rec["rev"]) / np.maximum(match, 1e-9), 0.0),
        "idle": binned(rec["idle"], "mean"),
        "queue": binned(rec["queue"], "mean"),
        "abandoned": binned(rec["aband"]),                          # requests lost to abandonment per bin
        "busy_total": busy_tot.reshape(N_BINS, spb).mean(1),        # citywide, per bin
        "idle_total": idle_tot.reshape(N_BINS, spb).mean(1),
        "pay_total": pay_tot.reshape(N_BINS, spb).sum(1),           # estimated driver pay ($) per bin
        "fleet_size": F,
    }
    return out


# =====================================================================================================
# Cross-zone matching with age-bucketed queues (matching="cross_zone")
# =====================================================================================================
def _travel_fit(tb: Tables, geo: Geo, d: int):
    """Driving minutes per mile, fitted from the data: weighted least squares of the observed mean origin ->
    destination trip minutes on centroid distance (miles), over all zone pairs that really have trips.
    Returns (minutes_per_mile, dist) where dist is the (Z,Z) centroid distance in miles. Cached on the tables."""
    cache = tb.__dict__.setdefault("_travel_cache", {})
    key = (d, id(geo))                                   # a different geography must not reuse the cached distances
    if key in cache:
        return cache[key]
    lat0 = np.radians(geo.lat.mean())
    x = (geo.lon - geo.lon.mean()) * np.cos(lat0) * 69.17
    y = (geo.lat - geo.lat.mean()) * 69.0
    dist = np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :])
    per_of_bin = (np.arange(N_BINS) * BIN_MIN // 60) // PERIOD_H
    dem = np.zeros((tb.P.shape[1], Z))
    np.add.at(dem, per_of_bin, tb.requests[d].astype(float))                      # (PER,Z) trips by origin and period
    w = dem[:, :, None] * tb.P[d].astype(float)                                   # (PER,Z,Z) trip flow
    off = ~np.eye(Z, dtype=bool)
    ww = w[:, off].ravel()
    dd = np.broadcast_to(dist[off], w[:, off].shape).ravel()
    mm = tb.mins[d].astype(float)[:, off].ravel()
    sel = ww > 0
    sw = np.sqrt(ww[sel])
    A = np.column_stack([np.ones(sel.sum()), dd[sel]]) * sw[:, None]
    coef = np.linalg.lstsq(A, mm[sel] * sw, rcond=None)[0]
    b = float(max(coef[1], 0.5))
    cache[key] = (b, dist)
    return cache[key]


PICK_Q = 0.25                                         # pickup minutes are looked up on a 15-second grid


def _wait_kernel(cv: float, A: int, dt: int) -> np.ndarray:
    """K[i, a, k]: share of requests that waited in the queue for `a` steps and were then picked up after
    i*PICK_Q minutes on average, whose total wait falls in whole-minute bin k (last bin = H_WAIT-1 or more).
    The pickup time is the mean times a gamma variable with mean 1 and coefficient of variation `cv`,
    so the mean wait is unchanged but the tail is not."""
    from scipy.special import gammainc
    npq = int(MAX_PICKUP_MIN / PICK_Q) + 1
    ages = np.arange(A) * float(dt)
    edges = np.arange(H_WAIT, dtype=float)
    shape = 1.0 / cv ** 2
    K = np.zeros((npq, A, H_WAIT))
    for i in range(npq):
        pk = i * PICK_Q
        if pk <= 0:
            K[i, np.arange(A), np.minimum(ages.astype(int), H_WAIT - 1)] = 1.0
            continue
        x = (edges[None, :] - ages[:, None]) / pk
        cdf = np.where(x > 0, gammainc(shape, np.maximum(x, 0.0) * shape), 0.0)
        K[i, :, :-1] = cdf[:, 1:] - cdf[:, :-1]
        K[i, :, -1] = 1.0 - cdf[:, -1]
    return K

def _supplier_lists(PT: np.ndarray, k: int = K_SUPPLIERS, max_pick: float = MAX_PICKUP_MIN):
    """For every zone, the k nearest other zones by pickup minutes. valid[z, r] is False when that supplier is
    farther than max_pick (so isolated zones such as an airport across the river have no suppliers)."""
    P2 = PT.copy()
    np.fill_diagonal(P2, np.inf)
    order = np.argsort(P2, axis=1)[:, :k]
    ptk = np.take_along_axis(P2, order, 1)
    return order, ptk, ptk <= max_pick


def _simulate_cross_zone(tb, day, geo, p, dt, stochastic, seed, warmup_min, pricing, flat_multiplier,
                         supply_elasticity, uniform_chase_scale):
    """Same demand, fleet, surge and repositioning model as the local version, with three changes:

    1. Queues are kept by AGE (how many steps a request has waited), matched oldest first. A request's wait is
       its own time in the queue plus the pickup time of the driver it gets, so waits differ request to request
       and we record a wait histogram, not just a mean. (Requests are fractional expected-value groups.)
    2. Matching searches the home zone first (pickup minutes = w0), then nearby zones nearest first, up to
       K_SUPPLIERS zones and MAX_PICKUP_MIN minutes. Pickup minutes = pick_overhead + pick_slow * minutes_per_mile
       * centroid distance, with minutes_per_mile fitted from observed trips. When several zones want the same
       zone's idle drivers in a round, the drivers are shared out in proportion to each zone's claim.
    3. Repositioning takes time: drivers leaving a zone are unavailable until they reach the neighbour (pickup-minutes
       between the zone centroids), instead of appearing there instantly.
    4. Abandonment acts only on requests that are STILL waiting after a matching round: a request matched
       immediately can never abandon (the local version abandoned a share of all new requests before matching).
       Requests waiting longer than MAX_QUEUE_MIN give up outright.

    Surge neighbours and driver repositioning use the six nearest zones by pickup minutes (not centroids), and
    zones with no neighbour within MAX_PICKUP_MIN are isolated.
    """
    uniform = pricing == "uniform"
    d = DAYTYPES.index(day)
    spb = BIN_MIN // dt
    T = 1440 // dt
    W = warmup_min // dt
    rng = np.random.default_rng(seed)

    req_obs, s_obs = tb.requests[d].astype(float), tb.surge[d].astype(float)
    latent = req_obs * s_obs ** p.eps
    Pm, Dm = tb.P[d].astype(float), tb.mins[d].astype(float)
    base = tb.coefs[0] + tb.coefs[1] * tb.miles[d] + tb.coefs[2] * tb.mins[d]
    fare0 = np.maximum((Pm * base).sum(-1), 1.0)
    dur_z = (Pm * Dm).sum(-1)
    per_of_bin = (np.arange(N_BINS) * BIN_MIN // 60) // PERIOD_H
    tot = max(req_obs.sum(), 1e-9)
    mean_min = float((req_obs * dur_z[per_of_bin]).sum() / tot)
    peak_hour_trips = float(req_obs.sum(1).max() * 60 / BIN_MIN)
    F = p.fleet_mult * peak_hour_trips * (mean_min + p.w0) / 60.0
    take = tb.take[d].astype(float)
    wsum_b = req_obs.sum(1)
    sbar = np.where(wsum_b > 0, (s_obs * req_obs).sum(1) / np.maximum(wsum_b, 1e-9), 1.0)
    share = latent / np.maximum(latent.sum(1, keepdims=True), 1e-9)
    share = np.where(latent.sum(1, keepdims=True) > 0, share, 1.0 / Z)
    knots = np.append(p.knots(), p.k0)

    # pickup minutes between zones and the nearest-first supplier lists
    mpm, dist = _travel_fit(tb, geo, d)
    PT = p.pick_overhead + p.pick_slow * mpm * dist
    np.fill_diagonal(PT, p.w0)
    sup, ptk, valid = _supplier_lists(PT)
    nbr6, valid6 = sup[:, :6], valid[:, :6]
    n_valid6 = np.maximum(valid6.sum(1), 1)

    Bn = 300 // dt
    arr = np.zeros(Bn * Z)
    arr2 = arr.reshape(Bn, Z)
    rep = np.zeros(Bn * Z)                           # drivers on their way to another zone (repositioning)
    rep2 = rep.reshape(Bn, Z)
    A = MAX_QUEUE_MIN // dt + 1                       # queue ages 0..A-1 (steps waited)
    ages = (np.arange(A) * float(dt))[:, None]        # minutes spent in the queue, per age
    Q = np.zeros((A, Z))
    surv = float(np.exp(-p.abandon * dt))
    zr = np.arange(Z)

    KT = _wait_kernel(p.wait_cv, A, dt)
    npq = KT.shape[0]

    idle = F * np.interp(-warmup_min / 60 % 24, KNOT_HOURS, knots) * share[-1]
    sh = np.ones(Z)
    dd = latent[-1] / BIN_MIN

    rec = {k: np.zeros((T, Z)) for k in ("req", "match", "s_req", "wait_w", "rev", "idle", "queue", "aband", "xz")}
    busy_tot, idle_tot, pay_tot = np.zeros(T), np.zeros(T), np.zeros(T)
    wait_hist = np.zeros((N_BINS, H_WAIT, Z))
    chase_k = uniform_chase_scale if uniform else 1.0

    for step in range(-W, T):
        minute = (step * dt) % 1440
        b = minute // BIN_MIN
        per = minute // 60 // PERIOD_H
        Pper, Dper = Pm[per], Dm[per]

        slot = step % Bn
        idle = idle + arr2[slot] + rep2[slot]
        arr2[slot] = 0.0
        rep2[slot] = 0.0

        target = F * np.interp(minute / 60.0, KNOT_HOURS, knots)
        if uniform and supply_elasticity:
            target = target * sbar[b] ** (-supply_elasticity)
        diff = float(np.clip(target - (idle.sum() + arr.sum() + rep.sum()), -0.04 * F, 0.04 * F))
        if diff > 0:
            idle = idle + diff * share[b]
        elif idle.sum() > 1e-9:
            idle = idle * max(0.0, 1.0 + diff / idle.sum())

        price = np.full(Z, float(flat_multiplier)) if uniform else sh
        newreq = latent[b] / spb * price ** (-p.eps)
        if stochastic:
            newreq = rng.poisson(newreq).astype(float)
        s_used = price.copy()

        # age the queue: requests that waited another step may give up; the oldest bucket times out
        old = Q.copy()
        Q[1:] = old[:-1] * surv
        Q[0] = newreq
        gave_up = old[:-1].sum(0) * (1.0 - surv) + old[-1]

        step_hist = np.zeros(H_WAIT * Z)
        wsum, msum, xz = np.zeros(Z), np.zeros(Z), np.zeros(Z)

        def take_rows(zs, m, pick):
            """Match m (per receiving zone in zs) of the queued requests, oldest first, to drivers whose
            pickup takes `pick` minutes; record waits and send the drivers on their trips."""
            Qs = Q[:, zs]
            cum = np.cumsum(Qs[::-1], axis=0)
            took = np.clip(m[None, :] - (cum - Qs[::-1]), 0.0, Qs[::-1])[::-1]
            Q[:, zs] = Qs - took
            w = ages + pick[None, :]
            pi = np.minimum(np.rint(pick / PICK_Q).astype(np.int64), npq - 1)
            step_hist.reshape(H_WAIT, Z)[:, zs] += np.einsum("nah,an->hn", KT[pi], took)
            wsum[zs] += (took * w).sum(0)
            msum[zs] += took.sum(0)
            flow = m[:, None] * Pper[zs, :]
            dur = np.clip(np.rint((Dper[zs, :] + pick[:, None]) / dt), 1, Bn - 1).astype(np.int64)
            idx2 = ((step + dur) % Bn) * Z + zr[None, :]
            arr[:] += np.bincount(idx2.ravel(), weights=flow.ravel(), minlength=Bn * Z)

        # round 0: idle drivers in the request's own zone
        q_tot = Q.sum(0)
        m0 = np.minimum(q_tot, idle)
        zs0 = np.nonzero(m0 > 1e-12)[0]
        if zs0.size:
            idle = idle - m0
            take_rows(zs0, m0[zs0], np.full(zs0.size, p.w0))

        # rounds 1..K: nearby zones, nearest first; contested drivers are shared in proportion to each claim
        for r in range(K_SUPPLIERS):
            q_left = Q.sum(0)
            act = (q_left > 1e-9) & valid[:, r]
            if not act.any():
                if not (q_left > 1e-9).any() or not valid[(q_left > 1e-9), r].any():
                    break
                continue
            zs = np.nonzero(act)[0]
            js = sup[zs, r]
            claim = q_left[zs]
            total_claim = np.bincount(js, weights=claim, minlength=Z)
            grant = np.minimum(1.0, idle / np.maximum(total_claim, 1e-12))
            m = claim * grant[js]
            keep = m > 1e-12
            if not keep.any():
                continue
            zs, js, m = zs[keep], js[keep], m[keep]
            idle = np.maximum(idle - np.bincount(js, weights=m, minlength=Z), 0.0)
            take_rows(zs, m, ptk[zs, r])
            xz[zs] += m

        q_after = Q.sum(0)

        # surge update (neighbours = nearest zones by pickup minutes)
        dd = dd + (1.0 - np.exp(-dt / 5.0)) * (newreq / dt - dd)
        pressure = (dd * 5.0 + q_after) / (idle + 1.0)
        tgt = np.minimum(1.0 + p.alpha * np.maximum(0.0, pressure - p.theta) ** p.gamma, SURGE_CAP)
        nb_mean = np.where(valid6.any(1), np.where(valid6, tgt[nbr6], 0.0).sum(1) / n_valid6, tgt)
        tgt = (1.0 - p.nu) * tgt + p.nu * nb_mean
        sh = np.clip(sh + (1.0 - (1.0 - p.eta) ** (dt / 2.0)) * (tgt - sh), 1.0, SURGE_CAP)

        gain = np.where(valid6, np.maximum(0.0, sh[nbr6] - sh[:, None]), 0.0)
        gsum = gain.sum(1)
        out = idle * (1.0 - np.exp(-p.chase * chase_k * gsum * dt))
        mv = out[:, None] * gain / np.maximum(gsum[:, None], 1e-12)

        idle = idle - out
        # repositioning drivers are not available while driving: they reappear after the pickup-minutes to the neighbour
        dur_r = np.clip(np.rint(ptk[:, :6] / dt), 1, Bn - 1).astype(np.int64)
        rep += np.bincount((((step + dur_r) % Bn) * Z + nbr6).ravel(), weights=mv.ravel(), minlength=Bn * Z)

        if step >= 0:
            wait_hist[b] += step_hist.reshape(H_WAIT, Z)
            rec["req"][step] = newreq
            rec["match"][step] = msum
            rec["s_req"][step] = s_used * newreq
            rec["wait_w"][step] = wsum
            rec["rev"][step] = msum * fare0[per] * s_used
            rec["idle"][step] = idle
            rec["queue"][step] = q_after
            rec["aband"][step] = gave_up
            rec["xz"][step] = xz
            busy_tot[step] = arr.sum()
            idle_tot[step] = idle.sum()
            pay_tot[step] = (msum * fare0[per] * s_used * take[b]).sum()

    def binned(a, how="sum"):
        r = a.reshape(N_BINS, spb, Z)
        return r.sum(1) if how == "sum" else r.mean(1)

    req, match = binned(rec["req"]), binned(rec["match"])
    return {
        "requests": req,
        "trips": match,
        "surge": np.where(req > 1e-9, binned(rec["s_req"]) / np.maximum(req, 1e-9), 1.0),
        "wait": np.where(match > 1e-9, binned(rec["wait_w"]) / np.maximum(match, 1e-9), p.w0),
        "fare": np.where(match > 1e-9, binned(rec["rev"]) / np.maximum(match, 1e-9), 0.0),
        "idle": binned(rec["idle"], "mean"),
        "queue": binned(rec["queue"], "mean"),
        "abandoned": binned(rec["aband"]),
        "xz_matched": binned(rec["xz"]),                              # matches served by a driver from another zone
        "wait_hist": wait_hist,                                       # (bin, wait minute, zone): matched requests
        "busy_total": busy_tot.reshape(N_BINS, spb).mean(1),
        "idle_total": idle_tot.reshape(N_BINS, spb).mean(1),
        "pay_total": pay_tot.reshape(N_BINS, spb).sum(1),
        "fleet_size": F,
    }
