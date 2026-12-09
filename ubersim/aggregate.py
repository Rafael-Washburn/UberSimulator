"""Turn trips into the calibration tables the simulator consumes.

Everything is binned by REQUEST time (that is when the price is quoted) and keyed by
(day type, pickup zone, 15-minute bin). Sums are accumulated batch by batch so memory stays small.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import (BIN_MIN, DAYTYPES, DAYTYPE_BY_DOW, H_WAIT, N_BINS, N_PERIODS, N_ZONES,
                     PERIOD_H)
from .surge import baseline_fare, net_fare
from .config import FEE_COLS

Z, B, D, P = N_ZONES, N_BINS, len(DAYTYPES), N_PERIODS


@dataclass
class Tables:
    requests: np.ndarray   # (D,B,Z) mean completed trips per day, by request bin
    surge: np.ndarray      # (D,B,Z) implied multiplier (>=1)
    wait: np.ndarray       # (D,B,Z) mean wait in minutes (request -> pickup)
    fare: np.ndarray       # (D,B,Z) mean base passenger fare ($)
    take: np.ndarray       # (D,B,Z) mean driver_pay / base_passenger_fare
    n_days: np.ndarray     # (D,)    number of calendar days seen per day type
    P: np.ndarray          # (D,PERIODS,Z,Z) destination probabilities
    miles: np.ndarray      # (D,PERIODS,Z,Z) mean trip miles
    mins: np.ndarray       # (D,PERIODS,Z,Z) mean trip minutes
    coefs: np.ndarray      # (3,) baseline fare coefficients b0, b_mile, b_min
    norm_c: float          # normalisation constant for the price index
    wait_hist: np.ndarray = None   # (D,24,H_WAIT) observed counts of request->pickup waits by request hour (optional)
    fee_coefs: np.ndarray = None   # (len(FEE_COLS),) fee coefficients of the baseline fit (optional; 0 = fee not in base fare)

    def save(self, path):
        np.savez_compressed(path, **{k: getattr(self, k) for k in self.__dataclass_fields__
                                     if getattr(self, k) is not None})

    @classmethod
    def load(cls, path):
        z = np.load(path)
        kw = {k: z[k] for k in cls.__dataclass_fields__ if k in z.files}      # older files lack wait_hist
        kw["norm_c"] = float(kw["norm_c"])
        return cls(**kw)

    def coef_dict(self):
        d = {"b0": float(self.coefs[0]), "b_mile": float(self.coefs[1]), "b_min": float(self.coefs[2])}
        if self.fee_coefs is not None:
            d["fees"] = {k: float(v) for k, v in zip(FEE_COLS, self.fee_coefs)}
        return d


def hist_percentile(hist, q):
    """q-th percentile (0..1) of a wait histogram with 1-minute bins; the last bin means ">= H_WAIT-1 minutes"."""
    h = np.asarray(hist, dtype=float)
    tot = h.sum()
    if tot <= 0:
        return float("nan")
    cum = np.cumsum(h)
    k = int(np.searchsorted(cum, q * tot))
    k = min(k, len(h) - 1)
    before = cum[k] - h[k]
    frac = (q * tot - before) / h[k] if h[k] > 0 else 0.0
    return float(k + min(max(frac, 0.0), 1.0))


def weighted_quantile(values, weights, q):
    o = np.argsort(values)
    v, w = values[o], weights[o]
    cw = np.cumsum(w) / w.sum()
    return float(v[np.searchsorted(cw, q)])


class Accumulator:
    def __init__(self):
        n = D * B * Z
        self.n, self.ratio, self.wait, self.fare, self.take = (np.zeros(n) for _ in range(5))
        m = D * P * Z * Z
        self.od_n, self.od_mi, self.od_min = (np.zeros(m) for _ in range(3))
        self.wait_hist = np.zeros(D * 24 * H_WAIT)
        self.days = {d: set() for d in DAYTYPES}
        self.fs = {k: np.zeros(6) for k in FEE_COLS}      # per fee: trips, trips with fee, fee sum, ratio sum with / without

    def add(self, df, coefs: dict):
        if len(df) == 0:
            return
        req = df["request_datetime"]
        dtyp = DAYTYPE_BY_DOW[req.dt.dayofweek.to_numpy()]
        minute = (req.dt.hour * 60 + req.dt.minute).to_numpy()
        b = minute // BIN_MIN
        per = (minute // 60) // PERIOD_H
        z = df["PULocationID"].to_numpy() - 1
        j = df["DOLocationID"].to_numpy() - 1
        miles, mins = df["trip_miles"].to_numpy(), df["minutes"].to_numpy()
        fare = df["base_passenger_fare"].to_numpy()
        fees = {k: df[k].to_numpy() for k in FEE_COLS}
        ratio = np.clip(net_fare(coefs, fare, fees) / baseline_fare(coefs, miles, mins), 0.3, 6.0)
        for k, f in fees.items():                       # diagnostics: does the price ratio differ for trips that carry this fee?
            nz = f > 0
            self.fs[k] += [len(f), nz.sum(), f.sum(), ratio[nz].sum(), ratio[~nz].sum(), (~nz).sum()]

        idx = (dtyp * B + b) * Z + z
        size = self.n.size
        self.n += np.bincount(idx, minlength=size)
        self.ratio += np.bincount(idx, weights=ratio, minlength=size)
        self.wait += np.bincount(idx, weights=df["wait_min"].to_numpy(), minlength=size)
        self.fare += np.bincount(idx, weights=fare, minlength=size)
        self.take += np.bincount(idx, weights=df["driver_pay"].to_numpy() / fare, minlength=size)

        wb = np.minimum(df["wait_min"].to_numpy().astype(np.int64), H_WAIT - 1)
        self.wait_hist += np.bincount((dtyp * 24 + minute // 60) * H_WAIT + wb, minlength=self.wait_hist.size)

        od = ((dtyp * P + per) * Z + z) * Z + j
        m = self.od_n.size
        self.od_n += np.bincount(od, minlength=m)
        self.od_mi += np.bincount(od, weights=miles, minlength=m)
        self.od_min += np.bincount(od, weights=mins, minlength=m)

        day = req.dt.normalize().to_numpy().astype("datetime64[D]").astype(np.int64)
        for k, name in enumerate(DAYTYPES):
            self.days[name].update(np.unique(day[dtyp == k]).tolist())

    def fee_report(self, coefs: dict) -> str:
        """One line per flat fee: how common it is, its coefficient in the baseline fit, and the mean price ratio of
        trips with versus without it (a ratio far from 1.0 would mean the fee distorts the surge estimate)."""
        lines = []
        for k in FEE_COLS:
            n, nnz, fsum, r_nz, r_z, nz0 = self.fs[k]
            if n == 0:
                continue
            share = nnz / n
            lines.append(f"  {k:22s} on {100 * share:5.1f}% of trips, mean {fsum / max(nnz, 1):5.2f} when charged, "
                         f"baseline coef {(coefs.get('fees') or {}).get(k, 0.0):+.3f}, "
                         + (f"mean price ratio with / without: {r_nz / nnz:.3f} / {r_z / nz0:.3f}" if nnz and nz0 else "no contrast"))
        return "\n".join(lines)

    def finalize(self, coefs: dict, min_cell_trips: int = 50, norm_quantile: float = 0.2) -> Tables:
        n = self.n.reshape(D, B, Z)
        n_days = np.array([max(1, len(self.days[d])) for d in DAYTYPES], dtype=float)
        safe = np.maximum(n, 1)
        mean_ratio = np.where(n > 0, self.ratio.reshape(D, B, Z) / safe, np.nan)

        # Normalise so the calmest ~20% of busy-enough cells have price index 1.0.
        mask = (n >= min_cell_trips) & np.isfinite(mean_ratio)
        if mask.sum() == 0:
            mask = (n > 0) & np.isfinite(mean_ratio)
        c = weighted_quantile(mean_ratio[mask], n[mask], norm_quantile)
        surge = np.clip(np.nan_to_num(mean_ratio / c, nan=1.0), 1.0, 6.0)

        wait = np.where(n > 0, self.wait.reshape(D, B, Z) / safe, np.nan)
        wait = np.where(np.isfinite(wait), wait, np.nanmedian(wait))
        fare = np.where(n > 0, self.fare.reshape(D, B, Z) / safe, 0.0)
        take = np.where(n > 0, self.take.reshape(D, B, Z) / safe, np.nan)
        take = np.where(np.isfinite(take), take, np.nanmedian(take))

        odn = self.od_n.reshape(D, P, Z, Z)
        rows = odn.sum(-1, keepdims=True)
        Pm = np.where(rows > 0, odn / np.maximum(rows, 1), 0.0)
        empty = rows[..., 0] == 0                       # origins with no trips: send them to themselves
        for d_, p_, z_ in zip(*np.nonzero(empty)):
            Pm[d_, p_, z_, z_] = 1.0
        mi = np.where(odn > 0, self.od_mi.reshape(D, P, Z, Z) / np.maximum(odn, 1), np.nan)
        mn = np.where(odn > 0, self.od_min.reshape(D, P, Z, Z) / np.maximum(odn, 1), np.nan)
        mi = np.where(np.isfinite(mi), mi, np.nanmean(mi))
        mn = np.where(np.isfinite(mn), mn, np.nanmean(mn))

        return Tables(
            requests=(n / n_days[:, None, None]).astype(np.float32), surge=surge.astype(np.float32),
            wait=wait.astype(np.float32), fare=fare.astype(np.float32), take=take.astype(np.float32),
            n_days=n_days, P=Pm.astype(np.float32), miles=mi.astype(np.float32), mins=mn.astype(np.float32),
            coefs=np.array([coefs["b0"], coefs["b_mile"], coefs["b_min"]]), norm_c=float(c),
            fee_coefs=np.array([(coefs.get("fees") or {}).get(k, 0.0) for k in FEE_COLS]),
            wait_hist=self.wait_hist.reshape(D, 24, H_WAIT).astype(np.float32),
        )
