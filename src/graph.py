"""Graph theory, from scratch. No NetworkX.

This module implements exactly the graph machinery the delay-cascade model
needs and nothing more:

  * a directed graph with weighted edges (adjacency lists),
  * Kahn's algorithm for topological ordering + cycle detection,
  * a longest-path / critical-path forward relaxation over a DAG.

The propagation engine (engine.py) is fundamentally a longest-path computation
on the operational dependency DAG, so these primitives are its backbone.
"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Callable, Dict, Hashable, Iterable, List, Tuple


class DiGraph:
    """Minimal directed graph with weighted edges, backed by adjacency lists."""

    def __init__(self) -> None:
        self._succ: Dict[Hashable, List[Tuple[Hashable, float]]] = defaultdict(list)
        self._pred: Dict[Hashable, List[Tuple[Hashable, float]]] = defaultdict(list)
        self._nodes: set = set()

    # -- construction ------------------------------------------------------
    def add_node(self, n: Hashable) -> None:
        self._nodes.add(n)
        # touch the dicts so isolated nodes are still tracked
        _ = self._succ[n]
        _ = self._pred[n]

    def add_edge(self, u: Hashable, v: Hashable, weight: float = 0.0) -> None:
        """Add edge u -> v meaning "v depends on u" with a minimum gap `weight`."""
        self.add_node(u)
        self.add_node(v)
        self._succ[u].append((v, weight))
        self._pred[v].append((u, weight))

    # -- inspection --------------------------------------------------------
    @property
    def nodes(self) -> Iterable[Hashable]:
        return iter(self._nodes)

    def __len__(self) -> int:
        return len(self._nodes)

    def successors(self, u: Hashable) -> List[Tuple[Hashable, float]]:
        return self._succ[u]

    def predecessors(self, v: Hashable) -> List[Tuple[Hashable, float]]:
        return self._pred[v]

    def in_degree(self, v: Hashable) -> int:
        return len(self._pred[v])

    def out_degree(self, u: Hashable) -> int:
        return len(self._succ[u])

    def edge_count(self) -> int:
        return sum(len(v) for v in self._succ.values())

    # -- algorithms --------------------------------------------------------
    def topological_order(self) -> List[Hashable]:
        """Kahn's algorithm. Raises ValueError if the graph has a cycle.

        A stable tie-break (sorted frontier) makes the order deterministic,
        which matters for reproducible simulations.
        """
        indeg = {n: self.in_degree(n) for n in self._nodes}
        frontier = deque(sorted((n for n, d in indeg.items() if d == 0),
                                key=_sort_key))
        order: List[Hashable] = []
        while frontier:
            u = frontier.popleft()
            order.append(u)
            newly_ready = []
            for v, _w in self._succ[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    newly_ready.append(v)
            # keep determinism without an O(n log n) sort of the whole frontier
            for v in sorted(newly_ready, key=_sort_key):
                frontier.append(v)
        if len(order) != len(self._nodes):
            raise ValueError(
                f"graph has a cycle: ordered {len(order)} of {len(self._nodes)} nodes"
            )
        return order

    def longest_path_relax(
        self,
        base: Dict[Hashable, float],
        combine: Callable[[Hashable, float, Hashable, float], float] | None = None,
    ) -> Dict[Hashable, float]:
        """Forward critical-path relaxation over the DAG.

        For each node in topological order::

            value[v] = max( base[v],
                            max over preds u of combine(u, value[u], v, weight_uv) )

        `base[v]` is the node's intrinsic earliest value (e.g. scheduled
        departure). `combine` defaults to ``value[u] + weight`` (classic
        longest path). Supplying a custom `combine` lets the engine model
        buffer absorption and other non-linear couplings while still reusing
        the single correct traversal.
        """
        if combine is None:
            def combine(u, val_u, v, w):  # noqa: ANN001
                return val_u + w

        value: Dict[Hashable, float] = {}
        for v in self.topological_order():
            best = base.get(v, 0.0)
            for u, w in self._pred[v]:
                cand = combine(u, value[u], v, w)
                if cand > best:
                    best = cand
            value[v] = best
        return value


def _sort_key(n: Hashable):
    """Deterministic ordering key usable for heterogeneous hashables."""
    return (str(type(n)), repr(n))
