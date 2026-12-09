"""SYNTHETIC test data: NOT real TLC data and not real New York.

Generates a fake HVFHV-like trip CSV (same column names as the TLC file) on a made-up 17x16 grid of
263 "zones", with a built-in surge process, so the pipeline can be tested end to end without
network access. The generator's true fare formula is 2.5 + 1.3*miles + 0.45*minutes, multiplied by a
demand-driven surge, so we can check that baseline recovery and implied surge behave.

    python tests/make_synthetic.py <outdir> [n_days]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ubersim.geo import Geo, nearest_neighbors

Z = 263
rng = np.random.default_rng(7)
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
n_days = int(sys.argv[2]) if len(sys.argv) > 2 else 28

cols, rows = 16, 17
ids = np.arange(Z)
gx, gy = ids % cols, ids // cols
lon = -74.10 + gx * 0.02
lat = 40.55 + gy * 0.02
Geo(lon, lat, nearest_neighbors(lon, lat, 6)).save(out / "geo.npz")
feats = []
for i in ids:
    x0, y0 = lon[i] - 0.009, lat[i] - 0.009
    ring = [[x0, y0], [x0 + .018, y0], [x0 + .018, y0 + .018], [x0, y0 + .018], [x0, y0]]
    feats.append({"type": "Feature", "properties": {"LocationID": int(i + 1), "zone": f"Synthetic zone {i+1}", "borough": "SYNTHETIC"},
                  "geometry": {"type": "Polygon", "coordinates": [ring]}})
(out / "zones.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats}))

# zone popularity: strong centre, long tail
dist_c = np.hypot(gx - 8, gy - 8)
pop = np.exp(-dist_c / 4.0) * rng.lognormal(0, 0.5, Z)
pop /= pop.sum()
# destination choice: gravity, nearby more likely
dxy = np.hypot(gx[:, None] - gx[None, :], gy[:, None] - gy[None, :])
dest_p = np.exp(-dxy / 2.5) * pop[None, :]
dest_p /= dest_p.sum(1, keepdims=True)
dest_cdf = np.cumsum(dest_p, 1)


def profile(day_type, hour):
    h = np.asarray(hour, float)
    base = 0.25 + 0.55 * np.exp(-((h - 8.5) / 1.8) ** 2) + 0.9 * np.exp(-((h - 18) / 2.5) ** 2)
    if day_type >= 5:   # weekend: later, flatter, late-night bump
        base = 0.3 + 0.5 * np.exp(-((h - 14) / 4) ** 2) + 0.7 * np.exp(-((h - 23) / 2.2) ** 2) + 0.35 * np.exp(-((h - 1) / 2) ** 2)
    return base


frames = []
start = pd.Timestamp("2026-06-01")
for day in range(n_days):
    date = start + pd.Timedelta(days=day)
    dow = date.dayofweek
    scale = 7000 * rng.lognormal(0, 0.05)
    for b in range(96):
        hour = b / 4
        lam = scale * pop * profile(dow, hour) / 4 * (1.3 if dow >= 4 and hour >= 20 else 1.0)
        supply = 0.85 * pop * scale * 0.55 / 4 + 1.5          # a zone's "comfortable" demand level
        pressure = lam / supply
        s_true = np.clip(1 + 1.1 * np.maximum(0, pressure - 1.0) ** 1.0 + rng.normal(0, 0.04, Z), 1.0, 4.0)
        n = rng.poisson(lam * s_true ** -0.6)
        tot = int(n.sum())
        if tot == 0:
            continue
        pu = np.repeat(ids, n)
        du = (rng.random(tot)[:, None] < dest_cdf[pu]).argmax(1)
        miles = np.maximum(0.4, dxy[pu, du] * 0.8 * rng.lognormal(0, 0.15, tot) + rng.exponential(0.5, tot))
        minutes = np.maximum(3, miles * 4.8 * rng.lognormal(0, 0.18, tot) + 2)
        fare = (2.5 + 1.3 * miles + 0.45 * minutes) * np.repeat(s_true, n) * rng.lognormal(0, 0.06, tot)
        wait = np.clip(rng.gamma(3, 1.0, tot) + 1.2 * (np.repeat(s_true, n) - 1), 0.5, 40)
        req = date + pd.to_timedelta(b * 900 + rng.integers(0, 900, tot), unit="s")
        frames.append(pd.DataFrame({
            "hvfhs_license_num": np.where(rng.random(tot) < 0.75, "HV0003", "HV0005"),
            "request_datetime": req, "pickup_datetime": req + pd.to_timedelta(wait * 60, unit="s"),
            "PULocationID": pu + 1, "DOLocationID": du + 1, "trip_miles": miles, "trip_time": minutes * 60,
            "base_passenger_fare": fare, "driver_pay": fare * 0.72 * rng.lognormal(0, 0.05, tot),
            "shared_request_flag": "N", "shared_match_flag": "N", "_true_surge": np.repeat(s_true, n),
        }))
df = pd.concat(frames, ignore_index=True)
df.drop(columns="_true_surge").to_csv(out / "fhvhv_tripdata_synthetic.csv", index=False)
print(f"{len(df):,} synthetic rows ({(df.hvfhs_license_num == 'HV0003').sum():,} 'Uber') over {n_days} days -> {out}")
