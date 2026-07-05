"""Behavioral tests for the propagation engine.

Each test uses a tiny, hand-built schedule so the expected arithmetic can be
checked by hand. These pin the operational dynamics the whole project rests on:
buffer absorption (the core threshold non-linearity), the three coupling
channels (aircraft / crew / gate), and the crew-duty cliff.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.schedule import Leg, Schedule  # noqa: E402
from src import engine  # noqa: E402


def make_sched(legs, mtt=None, gate_count=None):
    """Assemble a Schedule from hand-built legs, deriving chains from ids/tails/crews."""
    mtt = mtt or {}
    airports = {l.orig for l in legs} | {l.dest for l in legs}
    for a in airports:
        mtt.setdefault(a, 30.0)
    by = lambda keyf: _chains(legs, keyf)
    return Schedule(
        legs=legs,
        mtt=mtt,
        gate_count=gate_count or {a: 99 for a in airports},
        tail_chains=by(lambda l: l.tail),
        crew_chains=by(lambda l: l.crew),
        net=None,
    )


def _chains(legs, keyf):
    groups = {}
    for l in legs:
        groups.setdefault(keyf(l), []).append((l.sched_dep, l.id))
    return {k: [i for _, i in sorted(v)] for k, v in groups.items()}


# --------------------------------------------------------------------------
def test_no_shock_baseline_is_on_time():
    legs = [
        Leg(0, tail=0, orig="A", dest="B", sched_dep=100, block=60, crew=0),
        Leg(1, tail=0, orig="B", dest="C", sched_dep=210, block=60, crew=0, tail_pred=0, crew_pred=0),
    ]
    sched = make_sched(legs)
    r = engine.propagate(sched)
    assert r.dep[0] == 100 and r.arr[0] == 160
    assert r.dep[1] == 210 and r.arr[1] == 270
    assert r.total_arr_delay == 0
    assert r.n_cancelled == 0


def test_departure_never_earlier_than_scheduled():
    legs = [Leg(0, tail=0, orig="A", dest="B", sched_dep=100, block=60, crew=0)]
    sched = make_sched(legs)
    r = engine.propagate(sched, shock={0: -50})  # a negative shock must not pull earlier
    assert r.dep[0] == 100


def test_buffer_absorbs_small_delay():
    # slack = sched_dep(1) - (sched_arr(0) + mtt) = 210 - (160+30) = 20
    legs = [
        Leg(0, tail=0, orig="A", dest="B", sched_dep=100, block=60, crew=0),
        Leg(1, tail=0, orig="B", dest="C", sched_dep=210, block=60, crew=1, tail_pred=0),
    ]
    sched = make_sched(legs)
    r = engine.propagate(sched, shock={0: 15}, enroute_recovery=False)  # 15 < 20 buffer
    assert r.dep_delay[0] == 15
    assert r.dep_delay[1] == 0        # fully absorbed by the ground buffer


def test_buffer_overflow_propagates_only_the_excess():
    legs = [
        Leg(0, tail=0, orig="A", dest="B", sched_dep=100, block=60, crew=0),
        Leg(1, tail=0, orig="B", dest="C", sched_dep=210, block=60, crew=1, tail_pred=0),
    ]
    sched = make_sched(legs)
    r = engine.propagate(sched, shock={0: 50}, enroute_recovery=False)  # 50 > 20 buffer
    assert r.dep_delay[0] == 50
    # arr(0)=160+50=210; +mtt 30 = 240; sched_dep(1)=210 -> pushed to 240 => 30 delay
    assert r.dep_delay[1] == 30       # exactly the 30 min that overflowed the buffer


def test_monotonic_in_shock():
    legs = [
        Leg(0, tail=0, orig="A", dest="B", sched_dep=100, block=60, crew=0),
        Leg(1, tail=0, orig="B", dest="C", sched_dep=210, block=60, crew=1, tail_pred=0),
    ]
    sched = make_sched(legs)
    prev = -1
    for s in (0, 10, 20, 40, 80, 160):
        r = engine.propagate(sched, shock={0: s}, enroute_recovery=False)
        assert r.dep_delay[1] >= prev
        prev = r.dep_delay[1]


def test_crew_channel_propagates_independently_of_aircraft():
    # leg2's AIRCRAFT (tail 9) is fresh & on time, but its CREW came off a
    # delayed leg on a different aircraft -> crew coupling must still delay it.
    legs = [
        Leg(0, tail=0, orig="A", dest="B", sched_dep=100, block=60, crew=5),        # crew 5, tail 0
        Leg(1, tail=9, orig="X", dest="B", sched_dep=120, block=60, crew=7),        # fills tail 9 to B, unrelated crew
        Leg(2, tail=9, orig="B", dest="C", sched_dep=210, block=60, crew=5,          # crew 5 again, now on tail 9
            tail_pred=1, crew_pred=0),
    ]
    sched = make_sched(legs)
    r = engine.propagate(sched, shock={0: 90}, enroute_recovery=False)
    # crew 5 arrives B at 100+90+60=250; +crew sit 30 = 280 > sched_dep 210 -> delayed to 280
    assert r.dep_delay[2] == 70


def test_gate_conflict_holds_the_next_aircraft():
    # leg2 needs a gate at B whose previous occupant (leg0) pushes back late.
    legs = [
        Leg(0, tail=0, orig="Z", dest="B", sched_dep=100, block=30, crew=0),  # occupies gate, departs B on leg? no
        Leg(1, tail=0, orig="B", dest="Q", sched_dep=200, block=60, crew=0, tail_pred=0),  # frees gate at 200
        Leg(2, tail=3, orig="B", dest="C", sched_dep=260, block=60, crew=2, gate_pred=1),  # same gate
    ]
    sched = make_sched(legs, mtt={"B": 30})
    r = engine.propagate(sched, shock={0: 120}, enroute_recovery=False)
    # leg1 (frees gate) pushed: arr(0)=130+120=250; +mtt30=280 -> dep(1)=280
    # leg2 can't dock until gate free at 280, then +mtt30 = 310 > sched_dep 260 -> 50 delay
    assert r.dep_delay[1] == 80
    assert r.dep_delay[2] == 50


def test_enroute_recovery_reduces_arrival_delay():
    legs = [Leg(0, tail=0, orig="A", dest="B", sched_dep=100, block=120, crew=0)]
    sched = make_sched(legs)
    r_on = engine.propagate(sched, shock={0: 60}, enroute_recovery=True)
    r_off = engine.propagate(sched, shock={0: 60}, enroute_recovery=False)
    assert r_off.arr_delay[0] == 60
    assert 0 < r_on.arr_delay[0] < 60          # some, but not all, made up in the air


def test_crew_duty_cliff_cancels_timed_out_legs():
    # a long crew pairing pushed over the FAR117 duty cap must time out and
    # cancel the offending leg (and the rest of that crew's day).
    base = 300
    legs = []
    t = base
    for i in range(6):
        legs.append(Leg(i, tail=0, orig=chr(65 + i), dest=chr(66 + i),
                        sched_dep=t, block=90, crew=0,
                        tail_pred=(i - 1 if i else None),
                        crew_pred=(i - 1 if i else None)))
        t += 90 + 35  # block + ground
    sched = make_sched(legs)
    # huge morning shock guarantees the pairing blows through the duty cap
    r = engine.propagate(sched, shock={0: 300})
    assert r.n_cancelled >= 1
    # cancellations are contiguous at the end of the crew's day
    cancelled = sorted(r.cancelled)
    assert cancelled == list(range(cancelled[0], 6))


def test_result_is_order_independent():
    legs_a = [
        Leg(0, tail=0, orig="A", dest="B", sched_dep=100, block=60, crew=0),
        Leg(1, tail=0, orig="B", dest="C", sched_dep=210, block=60, crew=1, tail_pred=0),
    ]
    legs_b = list(reversed(legs_a))
    r1 = engine.propagate(make_sched(legs_a), shock={0: 50}, enroute_recovery=False)
    r2 = engine.propagate(make_sched(legs_b), shock={0: 50}, enroute_recovery=False)
    assert r1.dep == r2.dep and r1.arr == r2.arr
