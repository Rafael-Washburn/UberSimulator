"""How much does the uniform-price conclusion depend on the demand elasticity `eps`?

eps is weakly identified from the TLC data (prices are high where demand is high). So instead of trusting one
fitted value, we fix eps at several values, RE-CALIBRATE every other parameter each time so the surge-priced fit
stays as good as it can be, and then rerun the uniform-price scenarios for each fit. If the conclusion barely moves,
it is robust to eps; if the fit loss also stays flat across eps, the data cannot tell the values apart.
"""
from __future__ import annotations

from dataclasses import replace

from . import calibrate as cal
from .aggregate import Tables
from .config import DAYTYPES
from .geo import Geo
from .scenarios import run_scenarios
from .simulator import Params


def run_eps_sensitivity(tb: Tables, geo: Geo, base: Params, eps_values, cal_days=("weekday", "saturday"), dt=5,
                        n_random=60, n_polish=150, flat_multiplier=1.0, log=print, matching="local"):
    def entry_for(label, p, loss_value, refit):
        fit = cal.report(tb, geo, p, DAYTYPES, matching=matching)
        scen = {}
        for day in DAYTYPES:
            _, rows = run_scenarios(tb, geo, p, day, dt=3, display_eta=0.5, flat_multiplier=flat_multiplier, matching=matching)
            scen[day] = rows
        return {"label": label, "eps": p.eps, "refit": refit, "loss": loss_value, "params": p.__dict__,
                "fit": fit, "scenarios": scen}

    entries = [entry_for(f"calibrated (eps {base.eps:.2f})", base, cal.loss(base.to_unit(), tb, geo, cal_days, dt, matching=matching), False)]
    for eps in eps_values:
        log(f"--- eps fixed at {eps:g}: recalibrating the other {len(Params.names()) - 1} parameters")
        p, l = cal.calibrate(tb, geo, days=cal_days, dt=dt, n_random=n_random, n_polish=n_polish,
                             fixed={"eps": eps}, start=replace(base, eps=eps), log=log, matching=matching)
        entries.append(entry_for(f"eps fixed {eps:g}", p, l, True))
    return entries


def format_table(entries, day="weekday", cal_days=("weekday", "saturday")) -> str:
    held = [d for d in DAYTYPES if d not in cal_days]
    held_label = "/".join(d[:3] for d in held) or "-"
    head = (f"{'run':24s} {'fit loss':>8s} {'MAPE% ' + held_label:>14s} {'demand':>7s} | "
            f"{'avg wait (min): dynamic -> uniform @ elasticity 0 / 0.5 / 1':^58s} | unmet requests per day (same order)")
    lines = [f"Day type: {day}.  fit loss = calibration loss (lower is better; fitted days: {', '.join(cal_days)}).",
             f"MAPE% = held-out citywide hourly trip error on {', '.join(held) or 'n/a'}.  demand = extra requests under uniform price.",
             "", head, "-" * len(head)]
    for e in entries:
        rows = {r["key"]: r for r in e["scenarios"][day]}
        dyn, u0, u5, u1 = rows["dynamic"], rows["uniform_0"], rows["uniform_0.5"], rows["uniform_1"]
        uplift = 100 * (u0["requests_per_day"] / max(dyn["requests_per_day"], 1e-9) - 1)
        mape = " / ".join(f"{e['fit'][d]['citywide_hourly_trip_MAPE_%']:.1f}" for d in held) or "-"
        wait = f"{dyn['avg_wait_min']:5.1f} -> {u0['avg_wait_min']:5.1f} / {u5['avg_wait_min']:5.1f} / {u1['avg_wait_min']:5.1f}"
        unmet = (f"{dyn['unmet_per_day']:>7,.0f} -> {u0['unmet_per_day']:>7,.0f} / {u5['unmet_per_day']:>7,.0f} / "
                 f"{u1['unmet_per_day']:>7,.0f}")
        lines.append(f"{e['label']:24s} {e['loss']:8.2f} {mape:>14s} {uplift:+6.0f}% | {wait:^58s} | {unmet}")
    return "\n".join(lines)
