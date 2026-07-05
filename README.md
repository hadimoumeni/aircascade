# Flight Delay Cascade Simulator

A **system-dynamics model** of how a single delay at one airport propagates
through an entire flight network — implemented as a network-propagation model
from scratch in **pure Python** (no NetworkX, no numpy; just graph theory and
the standard library).

This is deliberately **not a prediction model**. It doesn't learn from history
to guess tomorrow's delays. It's a *mechanistic* model of the operational logic
that makes delays spread: aircraft waiting on aircraft, crews timing out, gates
gridlocking. You inject a shock and watch the machine react.

## The core idea

A flight leg cannot push back until **every** operational predecessor is
satisfied:

```
actual_dep(f) = max( scheduled_dep(f) + shock(f),      # intrinsic / injected delay
                     actual_arr(tail_pred) + MTT,        # aircraft rotation
                     actual_arr(crew_pred) + CREW_SIT,   # crew pairing
                     actual_dep(gate_pred) + MTT )        # gate conflict
```

That `max` is exactly a **longest-path relaxation** over a directed acyclic
graph whose nodes are flight legs and whose edges are three real operational
coupling channels. So *the delay cascade is a longest-path problem on the
operational dependency graph* — which is why the whole thing is built on a
hand-written `DiGraph`, Kahn topological sort, and a forward critical-path
relaxation (`src/graph.py`).

### Why delays compound non-linearly

- **Buffer absorption (a threshold non-linearity).** Schedules carry slack. If a
  predecessor's delay is smaller than the scheduled ground buffer, `max()`
  returns the scheduled time and the delay is *absorbed* (output 0). Only the
  excess over the buffer propagates. Small shocks vanish; large ones compound.
- **Enroute recovery.** Crews claw back a little delay in the air (schedule pad),
  so arrival delay is slightly less than departure delay — this is what lets the
  network heal.
- **The crew-duty cliff.** Once accumulated delay pushes a crew past the FAR-117
  duty limit, the crew *times out* and the rest of its trip **cancels**.
  Cancellations then cascade down aircraft and crew chains. This is a genuine
  discontinuity: past a threshold the network stops *delaying* flights and starts
  *cancelling* them. It's resolved to a fixed point (`src/engine.py`).

The three coupling channels are distinct graphs over the same flights. Crew
pairings deliberately **hop between aircraft at hubs**, so crew delay spreads on
a different graph than the metal — which is exactly what makes real IROPS
(irregular operations) so hard to recover from.

## The three headline outputs

1. **Highest-leverage airports.** Inject the *same* standardized morning ground
   stop at every airport in turn and rank by system-wide reactionary disruption.
   This is a **dynamics-defined centrality** — importance measured by what a delay
   here actually *does*, not by static degree.
2. **Most vulnerable routes.** Aggregate the reactionary delay each directed route
   carries across all hub-seeded scenarios — the network's fragile arteries.
3. **Recovery.** The system delay-vs-time curve for a scenario, how long the
   network takes to heal, and the arrival-delay distribution.

## Data provenance (read this)

The **network is real**: 70 European airports with their real coordinates
and the real directed routes between them, from the public
[OpenFlights](https://openflights.org/data.html) dataset (`data/airports.dat`,
`data/routes.dat`).

The **daily schedule is synthesized** — deterministically, from a seed. Airlines'
tail-level schedules (which aircraft flies which legs, crew pairings, gate
assignments) aren't openly available, so fleet rotations, crew pairings and gate
occupancy are *modeled* on top of the real topology using realistic operational
parameters (block times from great-circle distance, minimum turnarounds, FAR-117
duty limits, first-fit gate coloring). It is operationally plausible, not a real
timetable, and the model says so everywhere it matters. The propagation *engine*
is the real contribution; the schedule is a credible substrate to run it on.

## Example results (default run, seed 7)

```
Highest-leverage airports   : BRU, DUB, FRA, AMS, GVA, LGW, BCN, MUC, MAD, CDG …
Most vulnerable routes      : NAP→HAJ, ALC→CPH, MUC→SAW, CDG→FAO, ALC→LBA …
Recovery after BRU +90 min  : peaks ~234 delay-min, heals ~6 h after the event
The non-linear signature (shock injected at BRU):
   +30 min → ~0.2k delay-min                        (absorbed)
   +120    → ~4.7k delay-min                         (buffers overwhelmed)
   +180    → ~15k  delay-min                         (compounding)
   +240    → ~36k  delay-min + first cancellations   (crew-duty cliff begins)
   +300    → ~52k  delay-min + 52 cancellations
   +360    → 133 cancellations as crews time out across the network
```

The leverage ranking recovers the real European hub structure (BRU/DUB/FRA/AMS/CDG/…)
from the dynamics alone.

## Run it

```bash
# 1. run the simulation + analysis, write the scenario bundle
python3 main.py                      # options: --airports N --fleet N --seed N

# 2. build the interactive visualization (splices the bundle into the template)
python3 build_viz.py                 # writes viz/cascade.html

# 3. open viz/cascade.html in a browser
#    (a live, animated radar map of the cascade + all analysis panels)

# tests
python3 -m pytest tests/ -q
```

No dependencies beyond the Python standard library (`pytest` only for tests).

## The visualization

`viz/cascade.html` is a single self-contained page: a dark radar "instrument"
map animating the day's flights across the real European geography, colored by delay
severity (on-time → amber → orange → red, with ✕ marks for cancellations), a
transport bar to play/scrub/scrub time, live counters, and five analysis panels
(leverage, recovery synced to the playhead, the non-linear escalation cliff,
delay histogram, vulnerable routes). Pick a scenario — a hub ground stop, or the
severe multi-hour shutdown that triggers cancellations — and watch it cascade.

## Project layout

```
src/graph.py      from-scratch DiGraph, Kahn topological sort, longest-path relaxation
src/data.py       load & scope the real OpenFlights network; haversine distances
src/schedule.py   synthesize fleet rotations, crew pairings, gate occupancy (deterministic)
src/engine.py     the propagation engine: longest-path + buffer absorption + crew-duty cliff
src/analysis.py   leverage sweep, vulnerable routes, recovery curves
src/export.py     build the compact scenario bundle for the visualization
main.py           end-to-end run + printed report
build_viz.py      splice the bundle into the HTML template
viz/              cascade.template.html (source) → cascade.html (built artifact)
tests/            engine dynamics, graph primitives, cross-process determinism
```

## Modeling choices & limitations

- One operational day, a single "network minutes" clock (timezones are not
  simulated — the schedule is synthetic).
- Passenger misconnects and ATC flow programs are out of scope; the three
  coupling channels named in the brief (aircraft rotation, crew rest, gate
  conflicts) are modeled explicitly.
- Cancellations are modeled as crew-timeout / no-aircraft; there's no reserve-crew
  or aircraft-swap recovery (real airlines do both), so severe scenarios are an
  upper bound on disruption.
- Everything is deterministic given `--seed`, so results are reproducible.
