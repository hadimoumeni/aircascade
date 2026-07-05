"""Build the compact scenario bundle the visualization plays back.

Geometry (airports, leg endpoints) is stored once; each scenario stores only the
per-leg realized [dep, arr, delay, cancelled] aligned to the shared leg list, so
the payload stays small even with several scenarios.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from .data import Network, DATA_DIR
from .schedule import Schedule
from .engine import propagate, inject_airport_shock
from . import analysis


def _scenario_series(sched: Schedule, shock: Dict[int, float]) -> Dict:
    r = propagate(sched, shock=shock)
    by = sched.by_id()
    series = []
    for l in sched.legs:                      # aligned to leg id order
        if l.id in r.dep:
            series.append([round(r.dep[l.id]), round(r.arr[l.id]),
                           round(r.arr_delay[l.id]), 0])
        else:                                  # cancelled
            series.append([round(l.sched_dep), round(l.sched_dep), 0, 1])
    injected = sum(shock.values())
    react = max(0.0, r.total_arr_delay - injected)
    return dict(
        s=series,
        summary=dict(totalDelay=round(r.total_arr_delay),
                     reactionary=round(react),
                     delayed=r.n_delayed(),
                     cancelled=r.n_cancelled,
                     score=round(r.disruption_score())),
        recovery=_recovery_payload(sched, shock),
        hist=analysis.delay_histogram(sched, shock),
    )


def _recovery_payload(sched: Schedule, shock: Dict[int, float]) -> Dict:
    rc = analysis.recovery_curve(sched, shock)
    return dict(times=rc["times"], delay=rc["total_delay"], count=rc["delayed_count"],
                recoveryMin=rc["recovery_minutes"], peak=rc["peak_delay"])


def build_bundle(
    net: Network,
    sched: Schedule,
    n_hub_scenarios: int = 6,
    hub_shock: float = 90.0,
    severe_shock: float = 300.0,   # a multi-hour shutdown that overwhelms buffers
) -> Dict:                          # and times crews out (the FAR117 cliff -> cancellations)
    ap_index = {a: i for i, a in enumerate(net.airports)}
    airports = [
        dict(iata=a, city=net.airports[a].city,
             lat=round(net.airports[a].lat, 4), lon=round(net.airports[a].lon, 4),
             deg=net.airports[a].degree)
        for a in net.airports
    ]
    legs = [[ap_index[l.orig], ap_index[l.dest]] for l in sched.legs]

    lev = analysis.leverage_ranking(sched, minutes=hub_shock)
    top_hubs = [row["airport"] for row in lev if row["n_shocked"] > 0][:n_hub_scenarios]

    scenarios: Dict[str, Dict] = {}
    scenarios["baseline"] = dict(
        label="Baseline — no disruption",
        desc="A normal operating day. Every flight runs on schedule.",
        shockAirport=None, shockMin=0, **_scenario_series(sched, {}),
    )
    for hub in top_hubs:
        shock = inject_airport_shock(sched, hub, minutes=hub_shock)
        scenarios[f"hub_{hub}"] = dict(
            label=f"{hub} morning ground stop (+{int(hub_shock)} min)",
            desc=f"A {int(hub_shock)}-minute weather ground stop hits {net.airports[hub].city} "
                 f"({hub}) early morning departures. Watch the cascade.",
            shockAirport=hub, shockMin=hub_shock, **_scenario_series(sched, shock),
        )
    # severe scenario at the single highest-leverage hub -> crew-duty cliff
    sev_hub = top_hubs[0]
    sev_shock = inject_airport_shock(sched, sev_hub, minutes=severe_shock)
    scenarios[f"severe_{sev_hub}"] = dict(
        label=f"{sev_hub} SEVERE ground stop (+{int(severe_shock)} min)",
        desc=f"A multi-hour shutdown at {net.airports[sev_hub].city} ({sev_hub}). "
             f"Buffers are overwhelmed and crews time out under FAR117 — cancellations begin.",
        shockAirport=sev_hub, shockMin=severe_shock, **_scenario_series(sched, sev_shock),
    )

    # escalation curve at the top hub: the non-linear signature
    escalation = {"mins": [], "delay": [], "cancelled": []}
    for m in [0, 30, 60, 90, 120, 150, 180, 210, 240, 300, 360]:
        sh = inject_airport_shock(sched, sev_hub, minutes=m) if m else {}
        r = propagate(sched, shock=sh)
        escalation["mins"].append(m)
        escalation["delay"].append(round(r.total_arr_delay))
        escalation["cancelled"].append(r.n_cancelled)

    vuln = analysis.vulnerable_routes(sched)[:12]

    coast_path = DATA_DIR / "europe_coast.json"
    coast = json.loads(coast_path.read_text()) if coast_path.exists() else []

    return dict(
        meta=dict(
            airports=len(airports), legs=len(legs),
            aircraft=len(sched.tail_chains), crews=len(sched.crew_chains),
            dayStart=300, dayEnd=1440,
            escalationHub=sev_hub,
        ),
        airports=airports,
        legs=legs,
        scenarios=scenarios,
        leverage=[
            dict(airport=r["airport"], score=r["score"], totalDelay=r["total_delay"],
                 delayed=r["n_delayed"], cancelled=r["n_cancelled"])
            for r in lev[:15] if r["n_shocked"] > 0
        ],
        vulnerable=[
            dict(o=r["orig"], d=r["dest"], delay=r["carried_delay"],
                 flights=r["delayed_flights"], cxl=r["cancellations"])
            for r in vuln
        ],
        escalation=escalation,
        coast=coast,
    )


def write_bundle(bundle: Dict, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(bundle, separators=(",", ":")))
    return path
