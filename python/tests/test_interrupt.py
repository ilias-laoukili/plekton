# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ilias Laoukili
"""Ctrl+C must end every long native call, and no repeat count may be absurd."""

from __future__ import annotations

import _thread
import json
import os
import signal
import subprocess
import sys
import threading
import time
from typing import TYPE_CHECKING

import numpy as np
import plekton
import pytest
from plekton import fit, metrics, null, sparsify
from plekton._plekton import temporal as _temporal

if TYPE_CHECKING:
    from collections.abc import Callable

_CTRL_C_AFTER = 0.3
_MUST_END_WITHIN = 5.0  # a stopped call ends at about 0.35 s, an unstopped one after 9 s or more

_GRAPH = plekton.generate_sbm(2000, 4, 0.02, 0.005, seed=1)
_DEGREES = np.bincount(_GRAPH.edges.ravel())
_PATH = plekton.Graph(
    np.column_stack([np.arange(99_999), np.arange(1, 100_000)]),
    n_nodes=100_000,
)
_HUBS = plekton.generate_ba(30_000, m=10, seed=1)
_DISTANCES = np.random.default_rng(1).random(_HUBS.n_edges)
_DEGREE_COUNTS = {**dict.fromkeys(range(3_999), 1), 1_999: 2}  # BTER solves a weight per degree
_MIXING = {"nodes": 50_000, "mean_degree": 20.0, "clustering": 0.1, "seed": 1}
_TIMES = np.arange(4e6)
_BURSTS = np.repeat(np.random.default_rng(1).integers(1_000, size=1_000_000), 4)

# The counts are finite on purpose: a regression fails instead of hanging.
_LONG_CALLS: dict[str, Callable[[], object]] = {
    "rewire": lambda: null.rewire_degree_preserving(_GRAPH, n_swaps=10**8, seed=1),
    "configuration model": lambda: null.configuration_model_simple(
        _DEGREES,
        n_swaps=10**8,
        seed=1,
    ),
    "null, named metric": lambda: null.null_distribution(
        _GRAPH,
        "assortativity",
        n_samples=4,
        n_swaps=10**8,
        seed=1,
    ),
    "null, callable metric": lambda: null.null_distribution(
        _GRAPH,
        metrics.assortativity,
        n_samples=4,
        n_swaps=10**8,
        seed=1,
    ),
    "overlapping communities": lambda: fit.overlapping_communities(_GRAPH, rounds=50_000, seed=1),
    "label propagation": lambda: fit.label_propagation(_PATH, max_rounds=10**6, seed=1),
    "fit, detected labels": lambda: fit.fit_blockmodel(
        _PATH,
        labels="detect",
        max_rounds=10**6,
        seed=1,
    ),
    "effective resistance": lambda: sparsify.approx_effective_resistance(
        _GRAPH,
        epsilon=0.03,
        seed=1,
    ),
    "spectral": lambda: sparsify.spectral_sparsify(_GRAPH, 0.5, epsilon=0.03, seed=1),
    "metric backbone": lambda: sparsify.metric_backbone_mask(_HUBS, _DISTANCES),
    "bter": lambda: plekton.generate_bter(_DEGREE_COUNTS, {}, seed=1),
    "mixing": lambda: plekton.mixing_graph(50_000, mean_degree=20.0, clustering=0.1, seed=1),
    "hawkes fit": lambda: _temporal.fit_hawkes_params(1_001, _BURSTS, _TIMES, 4e6),
    "hawkes fit, undirected": lambda: _temporal.fit_hawkes_params_undirected(
        1_001,
        _BURSTS,
        _BURSTS + 1,
        _TIMES,
        4e6,
    ),
    "mixing, JSON": lambda: plekton.generate_mixing_graph_json(json.dumps(_MIXING)),
}


@pytest.mark.parametrize("name", list(_LONG_CALLS))
def test_ctrl_c_ends_a_long_native_call(name: str) -> None:
    """KeyboardInterrupt used to come only once the call was over."""
    # SIGINT may be ignored here (a shell's background job); then interrupt_main does nothing.
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    ctrl_c = threading.Timer(_CTRL_C_AFTER, _thread.interrupt_main)
    start = time.perf_counter()
    ctrl_c.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            _LONG_CALLS[name]()
    finally:
        ctrl_c.cancel()
        ctrl_c.join()
        signal.signal(signal.SIGINT, previous)
    assert time.perf_counter() - start < _MUST_END_WITHIN


def test_a_call_off_the_main_thread_still_returns_its_result() -> None:
    """Signals reach the main thread only: elsewhere the call runs as it always did."""
    results: list[plekton.Graph] = []
    worker = threading.Thread(
        target=lambda: results.append(null.rewire_degree_preserving(_GRAPH, seed=7)),
    )
    worker.start()
    worker.join()
    here = null.rewire_degree_preserving(_GRAPH, seed=7)
    np.testing.assert_array_equal(results[0].edges, here.edges)


def _output_of(script: str) -> str:
    """Return what a new interpreter prints for ``script``, run after a first native call."""
    first_call = """
import builtins, os
from plekton import Graph, null
pairs = Graph([[0, 1], [2, 3]], n_nodes=4)
null.rewire_degree_preserving(pairs, seed=1)
"""
    run = subprocess.run(  # noqa: S603 - our own interpreter and script
        [sys.executable, "-c", first_call + script],
        capture_output=True,
        check=False,
        text=True,
        timeout=60,
    )
    assert run.returncode == 0, run.stderr
    return run.stdout


@pytest.mark.skipif(not hasattr(os, "fork"), reason="this system has no fork")
def test_a_call_works_in_a_forked_process() -> None:
    """On macOS, waiting on a Rust channel killed the second process."""
    script = """
child = os.fork()
edges = null.rewire_degree_preserving(pairs, seed=1).n_edges
if child == 0:
    os._exit(edges)
print(os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]))
"""
    assert _output_of(script) == "2\n"


def test_a_call_works_while_python_shuts_down() -> None:
    """``threading`` cannot be imported at that point, so the call runs without a watch."""
    script = """
class Last:
    rewire = staticmethod(null.rewire_degree_preserving)
    pairs = pairs

    def __del__(self):
        print(self.rewire(self.pairs, seed=1).n_edges)

builtins.last = Last()
"""
    assert _output_of(script) == "2\n"


@pytest.mark.parametrize("n_swaps", [10**8 + 1, 2**63])
def test_n_swaps_above_the_ceiling_is_refused(n_swaps: int) -> None:
    """A small graph accepts 10**8 swap attempts at most, in every null model."""
    pairs = plekton.Graph([[0, 1], [2, 3]], n_nodes=4)
    calls: list[Callable[[], object]] = [
        lambda: null.rewire_degree_preserving(pairs, n_swaps=n_swaps),
        lambda: null.configuration_model_simple([1, 1, 1, 1], n_swaps=n_swaps),
        lambda: null.null_distribution(pairs, "assortativity", n_samples=2, n_swaps=n_swaps),
        lambda: null.null_distribution(pairs, metrics.assortativity, n_samples=2, n_swaps=n_swaps),
    ]
    for call in calls:
        with pytest.raises(ValueError, match="n_swaps must be <= 100000000 "):
            call()


def test_the_ceilings_themselves_are_accepted() -> None:
    """One edge has nothing to swap with, so the largest count returns at once."""
    edge = plekton.Graph([[0, 1]], n_nodes=2)
    assert null.rewire_degree_preserving(edge, n_swaps=10**8, seed=1).edges.tolist() == [[0, 1]]
    with pytest.raises(ValueError, match="rounds must be <= 1000000, got 1000001"):
        fit.overlapping_communities(edge, rounds=1_000_001)
