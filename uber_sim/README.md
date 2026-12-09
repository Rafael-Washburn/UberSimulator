# NYC Uber surge simulator

Simulates a normal day of Uber rides in New York (by taxi zone, 15-minute resolution) and shows it on a map.
Calibrated to the TLC High Volume For-Hire Vehicle (HVFHV) trip records, Uber = license `HV0003`.

## How it works

1. **Implied surge from fares.** The TLC data has no surge column. We fit a baseline fare
   `b0 + b_mile*miles + b_min*minutes` with a 20th-percentile quantile regression, then
   `fare / baseline` per trip is the implied multiplier. It is averaged per (day type, pickup zone, 15-min bin of
   request time) and normalised so the calmest cells sit at 1.0. This is a **price index**, not Uber's internal number.
2. **Tables.** Same aggregation also gives completed trips per bin, mean wait (request to pickup), driver take rate,
   and origin-destination mix with trip miles/minutes, per day type (Mon-Thu, Fri, Sat, Sun) and 4-hour period.
3. **Simulator** (`ubersim/simulator.py`). Zone-level supply/demand: requests arrive (demand falls with price via an
   elasticity), queue, and are matched to idle local drivers; drivers carry riders to observed destinations and become
   idle there; a pressure rule `1 + alpha*max(0, pressure-theta)^gamma` sets each zone's surge, smoothed over time and
   across neighbouring zones; idle drivers drift toward higher-surge neighbours; the online fleet follows a calibrated
   24h profile.
4. **Calibration** (`ubersim/calibrate.py`). Random search + Nelder-Mead over 17 parameters to minimise the volume-weighted
   error between simulated and observed trips, implied surge and wait times.
5. **Map** (`viz/index.html`). Leaflet map with a time-of-day slider, play button, and toggles for
   simulated / observed / difference and surge / trips / wait.

## Run it on the real data

```bash
pip install -r requirements.txt
python -m ubersim.cli download                 # default months 2026-06..2026-09 + taxi_zones.zip (~2 GB)
python -m ubersim.cli build                    # baseline fare, implied surge, tables, zone geometry
python -m ubersim.cli calibrate                # ~10-20 min; prints a fit report per day type
python -m ubersim.cli simulate
python -m ubersim.cli export                   # writes viz/standalone.html, just open it in a browser
```

Pick other months with `download --months 2026-01 2026-02 ...` (same list is picked up by `build`).
Memory: files are streamed in 2M-row batches, so a 16 GB laptop is fine.

## Smoke test without any download (synthetic data, not New York)

```bash
python tests/make_synthetic.py /tmp/synth 28
mkdir -p /tmp/synth_out && cp /tmp/synth/geo.npz /tmp/synth/zones.geojson /tmp/synth_out/
python -m ubersim.cli build --raw /tmp/synth --out /tmp/synth_out --sample-frac 0.03
python -m ubersim.cli calibrate --out /tmp/synth_out
python -m ubersim.cli simulate --out /tmp/synth_out
python -m ubersim.cli export --out /tmp/synth_out
```

## Known limits (worth stating in your write-up)

- **Demand is completed trips only.** The TLC data has no unfulfilled or cancelled requests and no driver supply
  data (no driver IDs, no idle drivers). Supply is therefore inferred through calibration, so fleet size and
  elasticity are partly confounded. Treat them as fitted parameters, not measurements.
- **Implied surge is a proxy** and also absorbs promotions, upfront-pricing noise and route effects.
- No cross-zone matching and no individual drivers; shared rides are excluded; Lyft/Via/Juno are ignored.
- `dt` must divide 15 minutes (use 3 or 5).
- Calibration on synthetic data fit well overall but missed some peaks (e.g. the weekday morning peak). Expect to tune
  the loss weights, add parameters (per-borough fleets, airport handling), or run longer on real data.
- Congestion pricing (`cbd_congestion_fee`, from 2025) is not part of `base_passenger_fare`, so it does not enter the price index.
