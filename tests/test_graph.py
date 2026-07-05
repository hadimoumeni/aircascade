"""Tests for the from-scratch graph primitives (no NetworkX)."""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.graph import DiGraph  # noqa: E402


def test_topological_order_respects_dependencies():
    g = DiGraph()
    for u, v in [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4)]:
        g.add_edge(u, v)
    order = g.topological_order()
    pos = {n: i for i, n in enumerate(order)}
    for u, v in [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4)]:
        assert pos[u] < pos[v]
    assert len(order) == 5


def test_cycle_is_detected():
    g = DiGraph()
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    g.add_edge(2, 0)
    with pytest.raises(ValueError):
        g.topological_order()


def test_topological_order_is_deterministic():
    g = DiGraph()
    for u, v in [(5, 3), (5, 1), (1, 2), (3, 2), (2, 9), (7, 9)]:
        g.add_edge(u, v)
    assert g.topological_order() == g.topological_order()


def test_longest_path_relax_classic():
    # DAG with two paths to the sink; the longer (by weight) must win.
    #   A -3-> B -4-> D   (7)
    #   A -10-> C -1-> D  (11)  <- longest
    g = DiGraph()
    g.add_edge("A", "B", 3)
    g.add_edge("B", "D", 4)
    g.add_edge("A", "C", 10)
    g.add_edge("C", "D", 1)
    val = g.longest_path_relax(base={"A": 0})
    assert val["A"] == 0
    assert val["B"] == 3
    assert val["C"] == 10
    assert val["D"] == 11        # via A->C->D, not A->B->D


def test_longest_path_relax_honors_base_values():
    g = DiGraph()
    g.add_edge("x", "y", 5)
    # y's intrinsic earliest (20) exceeds the path contribution (0+5=5)
    val = g.longest_path_relax(base={"x": 0, "y": 20})
    assert val["y"] == 20
