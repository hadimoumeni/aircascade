"""Synthesize an operationally-realistic daily schedule on the real network.

The OpenFlights network gives us *real* airports and *real* routes but no
schedule. To simulate delay cascades we need the operational structure that
actually couples flights together:

  * aircraft rotations  -- one tail flies a *string* of legs A->B->C...,
  * crew pairings        -- crews fly *trips* that HOP BETWEEN AIRCRAFT at hubs,
                            giving a propagation channel distinct from the tail,
  * gate occupancy       -- each ground stop holds a finite gate at its airport.

Everything here is deterministic given a seed. Times are in minutes past
midnight on a single operational day. This is a *modeled* schedule (clearly
labelled as such) built to be operationally plausible, not a real timetable.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .data import Network

# ---- operational constants (minutes) --------------------------------------
DAY_START = 300           # 05:00 first pushbacks
DAY_END = 1440            # 24:00 end of ops day
CRUISE_KMH = 740.0        # typical narrowbody cruise incl. winds
TAXI_OVERHEAD = 25.0      # taxi-out + climb/descent + taxi-in fixed cost
MIN_BLOCK = 40.0

MTT_HUB = 40.0            # min turnaround at a congested hub
MTT_SPOKE = 27.0         # min turnaround at a spoke
BUFFER_MIN, BUFFER_MAX = 5.0, 35.0

MIN_CREW_SIT = 30.0       # min crew connection between two legs
MAX_CREW_SIT = 160.0      # crews don't sit idle forever in a pairing
CREW_REPORT = 60.0        # crew reports this long before first departure
MAX_SCHED_DUTY = 690.0    # 11.5h scheduled duty when *building* pairings (legal w/ margin)
MAX_LEGS_CREW = 6

MAX_ROT_LEGS = 8          # legs per aircraft rotation
GATE_SLACK = 1.15         # gate headroom above scheduled peak overlap

HUB_RANK = 15             # top-N airports treated as "hubs" for routing bias


@dataclass
class Leg:
    id: int
    tail: int
    orig: str
    dest: str
    sched_dep: float
    block: float
    crew: int = -1
    gate: Tuple[str, int] = ("", -1)   # (airport, gate index) used at ORIGIN before dep
    tail_pred: Optional[int] = None    # prev leg of same aircraft
    crew_pred: Optional[int] = None    # prev leg of same crew
    gate_pred: Optional[int] = None    # leg whose departure frees this leg's origin gate

    @property
    def sched_arr(self) -> float:
        return self.sched_dep + self.block


@dataclass
class Schedule:
    legs: List[Leg]
    mtt: Dict[str, float]                      # min turnaround by airport
    gate_count: Dict[str, int]                 # gates available by airport
    tail_chains: Dict[int, List[int]]
    crew_chains: Dict[int, List[int]]
    net: Network = field(repr=False, default=None)

    def by_id(self) -> Dict[int, Leg]:
        return {l.id: l for l in self.legs}

    def stats(self) -> str:
        return (f"{len(self.legs)} legs, {len(self.tail_chains)} aircraft, "
                f"{len(self.crew_chains)} crews, "
                f"{sum(self.gate_count.values())} gates across "
                f"{len(self.gate_count)} airports")


def block_minutes(net: Network, a: str, b: str) -> float:
    dist = net.distance_km(a, b)
    return max(MIN_BLOCK, round((TAXI_OVERHEAD + 60.0 * dist / CRUISE_KMH) / 5.0) * 5.0)


def build_schedule(
    net: Network,
    fleet_size: int = 240,
    seed: int = 7,
) -> Schedule:
    rng = random.Random(seed)
    airports = list(net.airports)
    degree = {a: net.airports[a].degree for a in airports}
    hubs = set(sorted(airports, key=lambda a: degree[a], reverse=True)[:HUB_RANK])
    mtt = {a: (MTT_HUB if a in hubs else MTT_SPOKE) for a in airports}

    # weight aircraft bases toward hubs (that's where fleets overnight)
    base_weights = [degree[a] ** 1.5 for a in airports]

    legs: List[Leg] = []
    tail_chains: Dict[int, List[int]] = {}
    leg_id = 0

    for tail in range(fleet_size):
        cur = _weighted_choice(rng, airports, base_weights)
        t = DAY_START + rng.uniform(0, 200)
        chain: List[int] = []
        prev_leg: Optional[Leg] = None
        for _ in range(MAX_ROT_LEGS):
            if t > DAY_END - 120:
                break
            nbrs = sorted(net.airports[cur].out_neighbors)  # sort: set order is not
            if not nbrs:                                     # stable across processes
                break
            dest = _pick_dest(rng, cur, nbrs, hubs, degree, avoid=(prev_leg.orig if prev_leg else None))
            blk = block_minutes(net, cur, dest)
            leg = Leg(id=leg_id, tail=tail, orig=cur, dest=dest, sched_dep=round(t), block=blk)
            legs.append(leg)
            chain.append(leg_id)
            if prev_leg is not None:
                leg.tail_pred = prev_leg.id
            leg_id += 1
            # advance clock: fly + turn around at destination
            buf = rng.uniform(BUFFER_MIN, BUFFER_MAX) * (1.2 if dest not in hubs else 0.85)
            t = leg.sched_arr + mtt[dest] + buf
            cur, prev_leg = dest, leg
        if chain:
            tail_chains[tail] = chain

    _assign_crews(legs)
    gate_count = _assign_gates(legs, tail_chains, rng)
    crew_chains = _chains_by(legs, key=lambda l: l.crew)

    sched = Schedule(
        legs=legs, mtt=mtt, gate_count=gate_count,
        tail_chains=tail_chains, crew_chains=crew_chains, net=net,
    )
    return sched


# --------------------------------------------------------------------------
def _weighted_choice(rng: random.Random, items: List[str], weights: List[float]) -> str:
    return rng.choices(items, weights=weights, k=1)[0]


def _pick_dest(rng, cur, nbrs, hubs, degree, avoid=None):
    """Hub-and-spoke routing bias: spokes fan out to hubs, hubs feed spokes."""
    cur_is_hub = cur in hubs
    weights = []
    for d in nbrs:
        d_is_hub = d in hubs
        if cur_is_hub:
            w = 1.0 if not d_is_hub else 0.35     # hub -> prefer spokes (fan out)
        else:
            w = 3.0 if d_is_hub else 0.5          # spoke -> prefer hubs (feed the bank)
        if d == avoid:
            w *= 0.4                               # mild anti-backtrack
        weights.append(w)
    return rng.choices(nbrs, weights=weights, k=1)[0]


def _assign_crews(legs: List[Leg]) -> None:
    """Greedily build crew pairings over all legs in departure order.

    Because a crew simply picks up the next departure available at the airport
    it is currently sitting in, pairings naturally HOP BETWEEN AIRCRAFT at hubs
    -- exactly the real structure that makes crew propagation distinct from
    aircraft rotation.
    """
    order = sorted(legs, key=lambda l: (l.sched_dep, l.id))
    # crew state: [location, free_at, duty_start, legs_flown, prev_leg_id]
    crews: List[List] = []
    next_crew = 0
    for leg in order:
        best = None
        best_sit = None
        for cid, st in enumerate(crews):
            loc, free_at, duty_start, nlegs, _prev = st
            if loc != leg.orig or nlegs >= MAX_LEGS_CREW:
                continue
            sit = leg.sched_dep - free_at
            if sit < MIN_CREW_SIT or sit > MAX_CREW_SIT:
                continue
            if (leg.sched_arr - duty_start) > MAX_SCHED_DUTY:
                continue
            if best is None or sit < best_sit:   # tightest legal connection
                best, best_sit = cid, sit
        if best is None:
            crews.append([leg.dest, leg.sched_arr, leg.sched_dep - CREW_REPORT, 1, leg.id])
            leg.crew = next_crew
            next_crew += 1
        else:
            st = crews[best]
            leg.crew = best
            leg.crew_pred = st[4]
            st[0], st[1], st[3], st[4] = leg.dest, leg.sched_arr, st[3] + 1, leg.id


def _assign_gates(legs: List[Leg], tail_chains: Dict[int, List[int]],
                  rng: random.Random) -> Dict[str, int]:
    """Assign each ground stop to a gate via first-fit interval coloring.

    A "ground stop" is the interval a tail sits at an airport between its
    inbound arrival and its next departure. Gate count per airport is set to
    the scheduled peak overlap plus a little headroom, so gates only become a
    *binding* constraint once delays stretch occupancy.
    """
    by_id = {l.id: l for l in legs}
    # stops: (airport, start, end, outbound_leg_id)  -- we only need stops that
    # end in a departure (outbound), since only those constrain a later leg.
    stops_by_airport: Dict[str, List[Tuple[float, float, int]]] = {}
    for chain in tail_chains.values():
        prev_arr = DAY_START - 30      # aircraft parked from before ops start
        for i, lid in enumerate(chain):
            leg = by_id[lid]
            start = prev_arr
            stops_by_airport.setdefault(leg.orig, []).append((start, leg.sched_dep, lid))
            prev_arr = leg.sched_arr

    gate_count: Dict[str, int] = {}
    for airport, stops in stops_by_airport.items():
        stops.sort()                                  # by start time
        gate_free: List[float] = []                   # gate_free[g] = time gate g frees
        gate_last_out: List[int] = []                 # last outbound leg on gate g
        peak = 0
        active_ends: List[float] = []
        for start, end, lid in stops:
            # first-fit: reuse a gate that is free by `start`
            chosen = -1
            for g in range(len(gate_free)):
                if gate_free[g] <= start:
                    chosen = g
                    break
            if chosen == -1:
                chosen = len(gate_free)
                gate_free.append(-1e9)
                gate_last_out.append(-1)
            # link gate predecessor (previous occupant's departure frees the gate)
            if gate_last_out[chosen] >= 0:
                by_id[lid].gate_pred = gate_last_out[chosen]
            by_id[lid].gate = (airport, chosen)
            gate_free[chosen] = end
            gate_last_out[chosen] = lid
            # track peak concurrency for gate sizing
            active_ends = [e for e in active_ends if e > start]
            active_ends.append(end)
            peak = max(peak, len(active_ends))
        gate_count[airport] = max(2, math.ceil(peak * GATE_SLACK) + 1)

    return gate_count


def _chains_by(legs, key):
    groups: Dict[int, List[Tuple[float, int]]] = {}
    for l in legs:
        groups.setdefault(key(l), []).append((l.sched_dep, l.id))
    return {k: [lid for _, lid in sorted(v)] for k, v in groups.items()}
