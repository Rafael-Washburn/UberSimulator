"""Command line entry point:  python -m ubersim.cli <command> [options]

  download   fetch HVFHV parquet files + taxi zone shapefile
  build      trips -> baseline fare -> implied surge -> calibration tables (+ zone geometry)
  calibrate  tune simulator parameters against the tables
  simulate   run the calibrated simulator for every day type
  export     write the map data and a standalone viz/standalone.html
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from . import aggregate, calibrate as cal, data, geo as geomod, scenarios, sensitivity, surge
from .config import DATA_URL, DAYTYPES, DEFAULT_MONTHS, FEE_COLS, N_ZONES, ZONE_ZIP_URL
from .simulator import simulate


def _fetch(url, dest: Path):
    if dest.exists():
        print(f"have {dest.name}")
        return
    print(f"downloading {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(dest)


def cmd_download(a):
    raw = Path(a.raw); raw.mkdir(parents=True, exist_ok=True)
    _fetch(ZONE_ZIP_URL, raw / "taxi_zones.zip")
    for ym in a.months:
        _fetch(DATA_URL.format(ym=ym), raw / f"fhvhv_tripdata_{ym}.parquet")


def cmd_build(a):
    raw, out = Path(a.raw), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(p) for p in (a.files or [str(f) for f in raw.glob("fhvhv_tripdata_*.*") if f.suffix in (".parquet", ".csv")]))
    if not files:
        sys.exit(f"no trip files found in {raw}")
    print(f"pass 1/2: fitting baseline fare from {len(files)} file(s)")
    samples = []
    for f in files:
        for df in data.iter_trips(f):
            samples.append(df.sample(frac=min(1.0, a.sample_frac), random_state=0)[["trip_miles", "minutes", "base_passenger_fare", *FEE_COLS]])
    coefs = surge.fit_baseline(pd.concat(samples), quantile=a.quantile, fee_aware=not a.no_fee_aware)
    print("baseline fare:", {k: (round(v, 3) if not isinstance(v, dict) else {kk: round(vv, 3) for kk, vv in v.items()}) for k, v in coefs.items()})

    print("pass 2/2: aggregating")
    acc = aggregate.Accumulator()
    for f in files:
        n = 0
        for df in data.iter_trips(f):
            acc.add(df, coefs); n += len(df)
        print(f"  {f.name}: {n:,} Uber trips")
    tb = acc.finalize(coefs)
    print("flat fees (coefficient near 0 = already excluded from base_passenger_fare):\n" + acc.fee_report(coefs))
    tb.save(out / "tables.npz")
    print(f"saved tables.npz  (price-index normalisation constant {tb.norm_c:.3f}; days per type {dict((d, int(n)) for d, n in zip(DAYTYPES, tb.n_days))})")

    cmd_geo(a)


def cmd_geo(a):
    """Zone geometry only (centroids, neighbours, GeoJSON). Run on its own if `build` stopped here."""
    raw, out = Path(a.raw), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    shp = raw / "taxi_zones.zip"
    if not shp.exists():
        sys.exit("taxi_zones.zip not found: run `download` first")
    geomod.build_from_shapefile(str(shp), str(out / "geo.npz"), str(out / "zones.geojson"))
    print("saved geo.npz and zones.geojson")


def cmd_calibrate(a):
    out = Path(a.out)
    tb, g = aggregate.Tables.load(out / "tables.npz"), geomod.Geo.load(out / "geo.npz")
    days = tuple(a.days)
    p, l = cal.calibrate(tb, g, days=days, dt=a.dt, n_random=a.n_random, n_polish=a.n_polish, matching=a.matching,
                         fixed=({"eps": a.eps} if a.eps is not None else None))
    rep = cal.report(tb, g, p, DAYTYPES, matching=a.matching)
    cal.save_params(p, out / "params.json", rep, matching=a.matching)
    print(json.dumps(rep, indent=2))


def cmd_simulate(a):
    out = Path(a.out)
    tb, g, p = aggregate.Tables.load(out / "tables.npz"), geomod.Geo.load(out / "geo.npz"), cal.load_params(out / "params.json")
    matching = cal.load_matching(out / "params.json")
    scen = {"flat_multiplier": a.flat_multiplier, "display_supply_elasticity": a.supply_elasticity, "matching": matching, "days": {}}
    for day in DAYTYPES:
        display, rows = scenarios.run_scenarios(tb, g, p, day, dt=a.dt, display_eta=a.supply_elasticity,
                                                flat_multiplier=a.flat_multiplier, matching=matching)
        for name, res in display.items():
            fname = f"sim_{day}.npz" if name == "dynamic" else f"sim_uniform_{day}.npz"
            np.savez_compressed(out / fname, **{k: v for k, v in res.items() if k not in ("fleet_size", "wait_hist")})
        scen["days"][day] = rows
        dyn = next(r for r in rows if r["key"] == "dynamic")
        uni = next(r for r in rows if r.get("supply_elasticity") == a.supply_elasticity)
        print(f"{day:9s} dynamic: {dyn['trips_per_day']:>9,.0f} trips, wait {dyn['avg_wait_min']:.1f} min (p90 {dyn['p90_wait_min']:.1f}), "
              f"unmet {dyn['unmet_per_day']:,.0f}\n{'':9s} uniform: {uni['trips_per_day']:>9,.0f} trips, wait {uni['avg_wait_min']:.1f} min "
              f"(p90 {uni['p90_wait_min']:.1f}), unmet {uni['unmet_per_day']:,.0f}  [supply elasticity {a.supply_elasticity:g}]")
    (out / "scenarios.json").write_text(json.dumps(scen, indent=2))
    print("wrote scenarios.json, sim_<day>.npz and sim_uniform_<day>.npz")


def cmd_sensitivity(a):
    out = Path(a.out)
    tb, g, base = aggregate.Tables.load(out / "tables.npz"), geomod.Geo.load(out / "geo.npz"), cal.load_params(out / "params.json")
    days = tuple(a.days)
    matching = cal.load_matching(out / "params.json")
    entries = sensitivity.run_eps_sensitivity(tb, g, base, a.eps, cal_days=days, dt=a.dt, n_random=a.n_random,
                                              n_polish=a.n_polish, flat_multiplier=a.flat_multiplier, matching=matching)
    (out / "sensitivity.json").write_text(json.dumps(
        {"cal_days": list(days), "flat_multiplier": a.flat_multiplier, "entries": entries}, indent=2))
    print("\n" + sensitivity.format_table(entries, a.report_day, days))
    print(f"\nfull results (all day types, fit reports, parameters): {out / 'sensitivity.json'}")


def _pack(arr):
    return np.round(arr.astype(float), 2).tolist()


def cmd_export(a):
    out, viz = Path(a.out), Path(a.viz)
    (viz / "data").mkdir(parents=True, exist_ok=True)
    tb = aggregate.Tables.load(out / "tables.npz")
    payload = {"meta": {"daytypes": list(DAYTYPES), "n_zones": N_ZONES, "bin_minutes": 15}, "real": {}, "sim": {}}
    for i, day in enumerate(DAYTYPES):
        payload["real"][day] = {"surge": _pack(tb.surge[i]), "trips": _pack(tb.requests[i]), "wait": _pack(tb.wait[i])}
        sim = np.load(out / f"sim_{day}.npz")
        payload["sim"][day] = {"surge": _pack(sim["surge"]), "trips": _pack(sim["trips"]), "wait": _pack(sim["wait"])}
        uni_file, scen_file = out / f"sim_uniform_{day}.npz", out / "scenarios.json"
        if "abandoned" in sim.files and uni_file.exists() and scen_file.exists():
            uni = np.load(uni_file)
            payload["sim"][day]["unmet"] = _pack(sim["abandoned"])
            payload.setdefault("uniform", {})[day] = {"trips": _pack(uni["trips"]), "wait": _pack(uni["wait"]),
                                                      "unmet": _pack(uni["abandoned"])}
    if "uniform" in payload:
        scen = json.loads((out / "scenarios.json").read_text())
        payload["meta"]["uniform_multiplier"] = scen["flat_multiplier"]
        payload["meta"]["uniform_supply_elasticity"] = scen["display_supply_elasticity"]
        payload["meta"]["matching"] = scen.get("matching", "local")
        payload["scenarios"] = scen["days"]
    else:
        print("no uniform-price outputs found: run `simulate` again to enable the side-by-side view")
    geojson = (out / "zones.geojson").read_text()
    (viz / "data" / "zones.geojson").write_text(geojson)
    (viz / "data" / "sim_data.json").write_text(json.dumps(payload, separators=(",", ":")))
    html = (viz / "index.html").read_text()
    inline = f"<script>window.__GEO__={geojson};window.__DATA__={json.dumps(payload, separators=(',', ':'))};</script>"
    (viz / "standalone.html").write_text(html.replace("<!--INLINE_DATA-->", inline))
    print(f"wrote {viz}/standalone.html (open it in a browser) and {viz}/data/*")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ubersim")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("download"); s.add_argument("--raw", default="data_raw"); s.add_argument("--months", nargs="+", default=DEFAULT_MONTHS); s.set_defaults(f=cmd_download)
    s = sub.add_parser("build"); s.add_argument("--raw", default="data_raw"); s.add_argument("--out", default="outputs"); s.add_argument("--files", nargs="*")
    s.add_argument("--sample-frac", type=float, default=0.005); s.add_argument("--quantile", type=float, default=0.2)
    s.add_argument("--no-fee-aware", action="store_true", help="fit the baseline fare on miles and minutes only (ignore the fee columns)")
    s.set_defaults(f=cmd_build)
    s = sub.add_parser("geo"); s.add_argument("--raw", default="data_raw"); s.add_argument("--out", default="outputs"); s.set_defaults(f=cmd_geo)
    s = sub.add_parser("calibrate"); s.add_argument("--out", default="outputs"); s.add_argument("--days", nargs="+", default=["weekday", "saturday"])
    s.add_argument("--dt", type=int, default=5); s.add_argument("--n-random", type=int, default=120); s.add_argument("--n-polish", type=int, default=250)
    s.add_argument("--matching", choices=["local", "cross_zone"], default="local",
                   help="local: idle drivers in the request's own zone only. cross_zone: nearby zones, per-request waits, abandonment after matching")
    s.add_argument("--eps", type=float, default=None,
                   help="hold the demand price elasticity at this value instead of fitting it (the data barely pins it down; try 0.5 to 1.0)")
    s.set_defaults(f=cmd_calibrate)
    s = sub.add_parser("simulate"); s.add_argument("--out", default="outputs"); s.add_argument("--dt", type=int, default=3)
    s.add_argument("--flat-multiplier", type=float, default=1.0, help="price multiplier in the uniform-price scenario")
    s.add_argument("--supply-elasticity", type=float, default=0.5, help="supply elasticity for the uniform scenario shown on the map (table shows 0, 0.5, 1)")
    s.set_defaults(f=cmd_simulate)
    s = sub.add_parser("sensitivity", help="fix demand elasticity at several values, recalibrate, compare uniform-price results")
    s.add_argument("--out", default="outputs"); s.add_argument("--eps", type=float, nargs="+", default=[0.5, 1.0, 1.5])
    s.add_argument("--days", nargs="+", default=["weekday", "saturday"]); s.add_argument("--dt", type=int, default=5)
    s.add_argument("--n-random", type=int, default=60); s.add_argument("--n-polish", type=int, default=150)
    s.add_argument("--flat-multiplier", type=float, default=1.0); s.add_argument("--report-day", default="weekday", choices=list(DAYTYPES))
    s.set_defaults(f=cmd_sensitivity)
    s = sub.add_parser("export"); s.add_argument("--out", default="outputs"); s.add_argument("--viz", default="viz"); s.set_defaults(f=cmd_export)
    a = ap.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
