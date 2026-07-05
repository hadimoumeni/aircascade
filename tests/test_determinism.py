"""Regression test: the synthesized schedule must be identical regardless of
Python's per-process string-hash seed.

Sets of IATA strings iterate in a hash-seed-dependent order, so any RNG draw
over a set must be sorted first. This guards that fix by building the schedule
in two subprocesses with different PYTHONHASHSEED values and comparing.
"""

import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_SNIPPET = (
    "from src.data import load_network;"
    "from src.schedule import build_schedule;"
    "net=load_network(top_airports=40);"
    "s=build_schedule(net, fleet_size=80, seed=3);"
    "print('|'.join(f'{l.id},{l.tail},{l.orig},{l.dest},{l.sched_dep},{l.crew}' for l in s.legs))"
)


def _run(hashseed: str) -> str:
    env = dict(os.environ, PYTHONHASHSEED=hashseed)
    out = subprocess.check_output([sys.executable, "-c", _SNIPPET], cwd=ROOT, env=env)
    return out.decode()


def test_schedule_is_hashseed_independent():
    a = _run("1")
    b = _run("12345")
    assert a == b and len(a) > 0
