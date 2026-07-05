"""The propagation engine: delay cascades as longest-path on a dependency DAG.

The key modelling idea: a flight leg cannot depart until *all* of its
operational predecessors are satisfied ::

    actual_dep(f) = max( scheduled_dep(f) + shock(f),          # intrinsic
                         actual_arr(tail_pred) + MTT,           # aircraft rotation
                         actual_arr(crew_pred) + CREW_SIT,      # crew pairing
                         actual_dep(gate_pred) + MTT )          # gate conflict

That `max` is exactly a longest-path relaxation over the DAG whose nodes are
legs and whose edges are the three operational coupling channels. The
threshold non-linearity of *buffer absorption* falls out for free: if the
predecessor's contribution is below the scheduled departure, the delay is
absorbed (output 0); only the excess over the schedule buffer propagates.

Two effects are genuinely non-linear and handled explicitly:
  * enroute recovery -- crews claw back a little delay in the air (schedule pad),
  * the crew-duty cliff -- once accumulated delay pushes a crew past the FAR117
    duty limit, the crew times out and the rest of its trip CANCELS. Cancellations
    then cascade down aircraft and crew chains. This is resolved to a fixed point.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Optional, Set, Tuple

from .graph import DiGraph
from .schedule import Schedule, CREW_REPORT, MIN_CREW_SIT

CREW_SIT = MIN_CREW_SIT       # min crew connection used as the propagation gap
FAR117_MAX_DUTY = 840.0       # 14h hard duty cap -> crew times out past this
RECOVERY_FRACTION = 0.40      # fraction of departure delay a crew can make up airborne
RECOVERY_CAP = 12.0           # ...but no more than this many minutes
CANCEL_PENALTY = 300.0        # disruption-minute equivalent of one cancellation (for scoring)
DELAY_THRESHOLD = 15.0        # DOT definition of a "delayed" flight


@dataclass
class Result:
    dep: Dict[int, float]
    arr: Dict[int, float]
    dep_delay: Dict[int, float]
    arr_delay: Dict[int, float]
    cancelled: Set[int]
    sched: Schedule = field(repr=False, default=None)

    @property
    def n_cancelled(self) -> int:
        return len(self.cancelled)

    @property
    def total_arr_delay(self) -> float:
        return sum(self.arr_delay.values())

    def n_delayed(self, threshold: float = DELAY_THRESHOLD) -> int:
        return sum(1 for d in self.arr_delay.values() if d > threshold)

    def disruption_score(self) -> float:
        """Single scalar of total disruption: reactionary delay + cancellation cost."""
        return self.total_arr_delay + CANCEL_PENALTY * self.n_cancelled


def propagate(
    sched: Schedule,
    shock: Optional[Dict[int, float]] = None,
    enroute_recovery: bool = True,
    allow_cancellations: bool = True,
    cancel_threshold: float = FAR117_MAX_DUTY,
) -> Result:
    """Propagate an initial shock (per-leg extra departure minutes) through the
    operational dependency graph, returning realized times and disruption.
    """
    shock = shock or {}
    by = sched.by_id()

    def base_dep(l) -> float:
        # a shock never lets a flight leave *earlier* than scheduled
        return l.sched_dep + max(0.0, shock.get(l.id, 0.0))

    report_time = {
        crew: by[chain[0]].sched_dep - CREW_REPORT
        for crew, chain in sched.crew_chains.items()
    }

    cancelled: Set[int] = set()
    while True:
        dep, arr = _forward_pass(sched, by, base_dep, cancelled, enroute_recovery)
        if not allow_cancellations:
            break
        newly = _detect_cancellations(sched, arr, report_time, cancelled, cancel_threshold)
        if not newly:
            break
        cancelled |= newly

    dep_delay = {lid: dep[lid] - by[lid].sched_dep for lid in dep}
    arr_delay = {lid: arr[lid] - by[lid].sched_arr for lid in arr}
    return Result(dep=dep, arr=arr, dep_delay=dep_delay, arr_delay=arr_delay,
                  cancelled=cancelled, sched=sched)


def _forward_pass(
    sched: Schedule,
    by: Dict[int, "Leg"],
    base_dep: Callable,
    cancelled: Set[int],
    enroute_recovery: bool,
) -> Tuple[Dict[int, float], Dict[int, float]]:
    """One longest-path relaxation over the surviving (non-cancelled) legs."""
    g = DiGraph()
    for l in sched.legs:
        if l.id in cancelled:
            continue
        g.add_node(l.id)
        # aircraft rotation: dep(f) >= arr(tail_pred) + MTT(origin)
        if l.tail_pred is not None and l.tail_pred not in cancelled:
            g.add_edge(l.tail_pred, l.id, ("tail", sched.mtt[l.orig]))
        # crew pairing: dep(f) >= arr(crew_pred) + crew connection
        if l.crew_pred is not None and l.crew_pred not in cancelled:
            g.add_edge(l.crew_pred, l.id, ("crew", CREW_SIT))
        # gate conflict: dep(f) >= dep(gate_pred) [gate frees] + MTT(origin) [dock+turn]
        if l.gate_pred is not None and l.gate_pred not in cancelled:
            g.add_edge(l.gate_pred, l.id, ("gate", sched.mtt[l.orig]))

    dep: Dict[int, float] = {}
    arr: Dict[int, float] = {}
    for lid in g.topological_order():          # from-scratch Kahn's algorithm
        l = by[lid]
        best = base_dep(l)
        for u, (kind, gap) in g.predecessors(lid):
            cand = (dep[u] + gap) if kind == "gate" else (arr[u] + gap)
            if cand > best:
                best = cand
        dep[lid] = best
        block = l.block
        if enroute_recovery:
            ddelay = best - l.sched_dep
            block -= min(RECOVERY_CAP, RECOVERY_FRACTION * max(0.0, ddelay))
        arr[lid] = best + block
    return dep, arr


def _detect_cancellations(
    sched: Schedule,
    arr: Dict[int, float],
    report_time: Dict[int, float],
    cancelled: Set[int],
    cancel_threshold: float,
) -> Set[int]:
    """Find legs that must cancel this round: crew duty timeouts, plus legs whose
    aircraft or crew predecessor has already cancelled.
    """
    newly: Set[int] = set()

    # crew-duty cliff: first leg that blows the duty cap times out the rest of the trip
    for crew, chain in sched.crew_chains.items():
        rt = report_time[crew]
        for idx, lid in enumerate(chain):
            if lid in cancelled:
                continue
            if arr.get(lid, rt) - rt > cancel_threshold:
                for j in chain[idx:]:
                    if j not in cancelled:
                        newly.add(j)
                break

    # a leg cannot operate without its aircraft or its crew
    for l in sched.legs:
        if l.id in cancelled or l.id in newly:
            continue
        tp, cp = l.tail_pred, l.crew_pred
        if (tp is not None and (tp in cancelled or tp in newly)) or \
           (cp is not None and (cp in cancelled or cp in newly)):
            newly.add(l.id)

    return newly


def inject_airport_shock(
    sched: Schedule,
    airport: str,
    minutes: float = 90.0,
    window: Tuple[float, float] = (300.0, 480.0),
) -> Dict[int, float]:
    """Build a shock dict: every departure from `airport` inside the time
    `window` gets `minutes` of initial delay -- a morning weather event / ground
    stop localized to one airport. This is the standard, comparable shock used
    to measure an airport's network leverage.
    """
    lo, hi = window
    return {
        l.id: minutes
        for l in sched.legs
        if l.orig == airport and lo <= l.sched_dep <= hi
    }
