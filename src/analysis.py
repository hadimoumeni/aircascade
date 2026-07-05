"""Turn the propagation engine into the three headline outputs.

  1. LEVERAGE  -- sweep the same standardized shock across every airport and
                  rank by system-wide disruption. This is a *dynamics-defined*
                  centrality: importance measured by what a delay here actually
                  does, not by static degree.
  2. VULNERABILITY -- aggregate reactionary delay carried by each route across
                  all hub-seeded scenarios; the routes that soak up the most
                  propagated delay are the fragile arteries.
  3. RECOVERY  -- for one scenario, the system delay-vs-time curve and the
                  arrival-delay distribution; how long the network takes to heal.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from .engine import propagate, inject_airport_shock, DELAY_THRESHOLD
from .schedule import Schedule, DAY_START, DAY_END

SHOCK_MIN = 90.0
SHOCK_WINDOW = (300.0, 540.0)     # 05:00-09:00 morning bank


# --------------------------------------------------------------------------
def leverage_ranking(
    sched: Schedule,
    minutes: float = SHOCK_MIN,
    window: Tuple[float, float] = SHOCK_WINDOW,
) -> List[Dict]:
    """For every airport: inject a standardized morning ground stop and measure
    the system-wide reactionary disruption it causes. Ranked most-leveraged first.
    """
    rows: List[Dict] = []
    for ap in sched.net.airports:
        shock = inject_airport_shock(sched, ap, minutes=minutes, window=window)
        if not shock:
            rows.append(dict(airport=ap, n_shocked=0, total_delay=0.0,
                             reactionary=0.0, n_delayed=0, n_cancelled=0, score=0.0))
            continue
        r = propagate(sched, shock=shock)
        injected = minutes * len(shock)                      # delay we put in by hand
        reactionary = max(0.0, r.total_arr_delay - injected)  # delay the network created
        rows.append(dict(
            airport=ap,
            n_shocked=len(shock),
            total_delay=round(r.total_arr_delay, 1),
            reactionary=round(reactionary, 1),
            n_delayed=r.n_delayed(),
            n_cancelled=r.n_cancelled,
            score=round(r.disruption_score(), 1),
        ))
    rows.sort(key=lambda d: d["score"], reverse=True)
    return rows


# --------------------------------------------------------------------------
def vulnerable_routes(
    sched: Schedule,
    seed_airports: Optional[List[str]] = None,
    minutes: float = SHOCK_MIN,
    window: Tuple[float, float] = SHOCK_WINDOW,
    top_seeds: int = 10,
) -> List[Dict]:
    """Rank directed routes by how much reactionary delay they carry across all
    hub-seeded shock scenarios -- the network's most fragile arteries.
    """
    if seed_airports is None:
        seed_airports = sched.net.hubs_by_degree(top_seeds)

    carried: Dict[Tuple[str, str], float] = defaultdict(float)
    hits: Dict[Tuple[str, str], int] = defaultdict(int)
    cancels: Dict[Tuple[str, str], int] = defaultdict(int)
    by = sched.by_id()

    for seed in seed_airports:
        shock = inject_airport_shock(sched, seed, minutes=minutes, window=window)
        if not shock:
            continue
        r = propagate(sched, shock=shock)
        for lid, d in r.arr_delay.items():
            if lid in shock:              # count only *reactionary* (not the injected) delay
                d = max(0.0, d - minutes)
            if d > DELAY_THRESHOLD:
                leg = by[lid]
                carried[(leg.orig, leg.dest)] += d
                hits[(leg.orig, leg.dest)] += 1
        for lid in r.cancelled:
            leg = by[lid]
            cancels[(leg.orig, leg.dest)] += 1

    rows = [
        dict(orig=o, dest=d, carried_delay=round(v, 1),
             delayed_flights=hits[(o, d)], cancellations=cancels[(o, d)])
        for (o, d), v in carried.items()
    ]
    # fold in routes that only ever cancelled (no measurable delay)
    for (o, d), c in cancels.items():
        if (o, d) not in carried:
            rows.append(dict(orig=o, dest=d, carried_delay=0.0,
                             delayed_flights=0, cancellations=c))
    rows.sort(key=lambda r: (r["carried_delay"] + 300 * r["cancellations"]), reverse=True)
    return rows


# --------------------------------------------------------------------------
def recovery_curve(
    sched: Schedule,
    shock: Dict[int, float],
    bucket: float = 15.0,
) -> Dict:
    """System delay as a function of time-of-day for one scenario, plus a
    recovery time. Delay is bucketed by each leg's *scheduled* arrival slot so
    the curve shows delay building after the shock and decaying as buffers
    absorb it.
    """
    r = propagate(sched, shock=shock)
    by = sched.by_id()

    buckets: Dict[int, float] = defaultdict(float)
    counts: Dict[int, int] = defaultdict(int)
    for lid, d in r.arr_delay.items():
        b = int(by[lid].sched_arr // bucket) * int(bucket)
        buckets[b] += d
        if d > DELAY_THRESHOLD:
            counts[b] += 1

    lo = int(DAY_START // bucket) * int(bucket)
    hi = int(DAY_END // bucket) * int(bucket)
    times = list(range(lo, hi + int(bucket), int(bucket)))
    total_delay = [round(buckets.get(t, 0.0), 1) for t in times]
    delayed_ct = [counts.get(t, 0) for t in times]

    # recovery time: last bucket whose delayed-flight count exceeds a small floor
    shock_end = SHOCK_WINDOW[1]
    recovered_at = shock_end
    for t, c in zip(times, delayed_ct):
        if c > 1 and t >= shock_end:
            recovered_at = t + bucket
    return dict(
        times=times,
        total_delay=total_delay,
        delayed_count=delayed_ct,
        peak_delay=max(total_delay) if total_delay else 0.0,
        recovery_minutes=round(recovered_at - shock_end, 1),
        recovered_at=recovered_at,
        n_cancelled=r.n_cancelled,
    )


def delay_histogram(sched: Schedule, shock: Dict[int, float],
                    edges: Optional[List[float]] = None) -> Dict:
    """Distribution of arrival delays across all flights for one scenario."""
    if edges is None:
        edges = [0, 15, 30, 45, 60, 90, 120, 180, 240, 1e9]
    r = propagate(sched, shock=shock)
    labels = []
    for i in range(len(edges) - 1):
        hi = edges[i + 1]
        labels.append(f"{int(edges[i])}+" if hi >= 1e9 else f"{int(edges[i])}-{int(hi)}")
    counts = [0] * (len(edges) - 1)
    for d in r.arr_delay.values():
        for i in range(len(edges) - 1):
            if edges[i] <= d < edges[i + 1]:
                counts[i] += 1
                break
    return dict(labels=labels, counts=counts, cancelled=r.n_cancelled)
