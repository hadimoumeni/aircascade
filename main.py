"""Flight Delay Cascade Simulator — end-to-end run.

Builds the real network, synthesizes a day of operations, runs the leverage
sweep / vulnerability / recovery analyses, prints a report, and writes the
scenario bundle consumed by the visualization.

    python main.py [--airports N] [--fleet N] [--seed N]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.data import load_network
from src.schedule import build_schedule
from src import analysis, engine
from src.export import build_bundle, write_bundle

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--airports", type=int, default=70)
    ap.add_argument("--fleet", type=int, default=240)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    print("Loading real OpenFlights network (continental US)…")
    net = load_network(top_airports=args.airports)
    print("  " + net.summary())

    print("Synthesizing operational schedule…")
    sched = build_schedule(net, fleet_size=args.fleet, seed=args.seed)
    print("  " + sched.stats())

    print("\n=== HIGHEST-LEVERAGE AIRPORTS "
          "(system disruption from a +90 min morning ground stop) ===")
    lev = analysis.leverage_ranking(sched)
    print(f"  {'rank':<5}{'apt':<5}{'delay(min)':>11}{'reactionary':>13}"
          f"{'delayed':>9}{'cxl':>5}{'score':>9}")
    for i, r in enumerate([x for x in lev if x['n_shocked'] > 0][:12], 1):
        print(f"  {i:<5}{r['airport']:<5}{r['total_delay']:>11.0f}{r['reactionary']:>13.0f}"
              f"{r['n_delayed']:>9}{r['n_cancelled']:>5}{r['score']:>9.0f}")

    print("\n=== MOST VULNERABLE ROUTES (reactionary delay carried across hub scenarios) ===")
    for r in analysis.vulnerable_routes(sched)[:10]:
        print(f"  {r['orig']}->{r['dest']:<4} {r['carried_delay']:>7.0f} min "
              f"over {r['delayed_flights']} flights   cxl={r['cancellations']}")

    top = [x for x in lev if x['n_shocked'] > 0][0]['airport']
    sh = engine.inject_airport_shock(sched, top)
    rc = analysis.recovery_curve(sched, sh)
    print(f"\n=== RECOVERY after {top} ground stop ===")
    print(f"  peak system delay {rc['peak_delay']:.0f} min; "
          f"network recovers ~{rc['recovery_minutes']:.0f} min after the event ends; "
          f"cancellations {rc['n_cancelled']}")

    print("\nBuilding scenario bundle for the visualization…")
    bundle = build_bundle(net, sched)
    out = write_bundle(bundle, OUT / "scenarios.json")
    kb = out.stat().st_size / 1024
    print(f"  wrote {out}  ({kb:.0f} KB, {len(bundle['scenarios'])} scenarios)")


if __name__ == "__main__":
    main()
