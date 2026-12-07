# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ilias Laoukili
"""Tests for ``plekton.temporal`` — SignalGraph, EventGraph, SnapshotGraph, generators, and .npz."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import plekton
import pytest
from plekton import temporal

if TYPE_CHECKING:
    from pathlib import Path


def test_signal_graph_without_edges_and_npz_roundtrip(tmp_path: Path) -> None:
    """SignalGraph supports zero-copy without_edges(), time slicing, and signed .npz round-trip."""
    g = plekton.generate_sbm(20, 2, 0.3, 0.02, seed=5)
    sg = temporal.generate_coupled_signals(
        g,
        n_steps=15,
        n_dims=3,
        coupling=0.25,
        persistence=0.7,
        noise_std=0.1,
        seed=42,
    )
    assert sg.signals.shape == (20, 15, 3)
    assert sg.times.shape == (15,)
    assert not sg.signals.flags.writeable

    broken = sg.without_edges()
    assert broken.n_edges == 0
    assert broken.n_nodes == sg.n_nodes
    assert np.shares_memory(sg.signals, broken.signals)
    np.testing.assert_array_equal(sg.signals, broken.signals)

    sliced = sg.slice_time(3.0, 10.0)
    assert sliced.n_steps == 8
    assert np.shares_memory(sg.signals, sliced.signals)

    p1 = tmp_path / "sig1.npz"
    p2 = tmp_path / "sig2.npz"
    sg.save_npz(p1)
    sg.save_npz(p2)
    assert p1.read_bytes() == p2.read_bytes(), "SignalGraph .npz must be byte-deterministic"

    loaded = temporal.SignalGraph.from_npz(p1)
    np.testing.assert_array_equal(loaded.signals, sg.signals)
    np.testing.assert_array_equal(loaded.times, sg.times)
    np.testing.assert_array_equal(loaded.graph.edges, sg.graph.edges)
    with np.load(p1, allow_pickle=False) as raw:
        assert str(raw["plekton_schema"].item()) == temporal.SIGNAL_GRAPH_SCHEMA
        assert str(raw["plekton_version"].item()) == plekton.__version__


def test_event_graph_persistent_ids_conversions_and_npz_roundtrip(tmp_path: Path) -> None:
    """EventGraph preserves event_ids across slice_time, converts, and round-trips .npz."""
    eg = temporal.generate_temporal_events(
        30,
        2,
        10.0,
        rate=1.5,
        homophily=0.85,
        burstiness=0.3,
        activity_exponent=2.6,
        hawkes_decay=8.0,
        seed=7,
    )
    assert eg.n_events > 0
    assert eg.metadata["activity_exponent"] == 2.6
    assert eg.metadata["hawkes_decay"] == 8.0
    assert np.all(np.diff(eg.timestamps) >= 0.0)
    assert np.unique(eg.event_ids).shape[0] == eg.n_events

    with pytest.raises(ValueError, match="activity_exponent"):
        temporal.generate_temporal_events(10, 2, 5.0, activity_exponent=2.0, seed=1)
    with pytest.raises(ValueError, match="hawkes_decay"):
        temporal.generate_temporal_events(10, 2, 5.0, hawkes_decay=0.0, seed=1)

    sub = eg.slice_time(2.0, 6.0)
    assert sub.n_events > 0
    # Event IDs remain exact original identifiers (not re-indexed to 0..sub.n_events).
    in_window = (eg.timestamps >= 2.0) & (eg.timestamps <= 6.0)
    np.testing.assert_array_equal(sub.event_ids, eg.event_ids[in_window])

    static = eg.to_static_graph(aggregate="count")
    assert static.weights is not None
    assert float(static.weights.sum()) == pytest.approx(float(eg.n_events))

    snaps = eg.to_snapshot_graph(window_size=2.5)
    assert snaps.n_steps == 4
    assert snaps.weights is not None
    assert float(snaps.weights.sum()) == pytest.approx(float(eg.n_events))

    out = tmp_path / "events.npz"
    eg.save_npz(out)
    loaded = temporal.EventGraph.from_npz(out)
    np.testing.assert_array_equal(loaded.event_ids, eg.event_ids)
    np.testing.assert_array_equal(loaded.edges, eg.edges)
    np.testing.assert_allclose(loaded.timestamps, eg.timestamps)


def test_snapshot_graph_lazy_zero_copy_to_event_graph_and_npz(tmp_path: Path) -> None:
    """SnapshotGraph yields zero-copy Graphs, converts to EventGraph, and round-trips .npz."""
    sg = temporal.generate_temporal_snapshots(
        25,
        2,
        8,
        p_in=0.35,
        p_out=0.05,
        p_stay=0.85,
        label_switch_prob=0.05,
        seed=11,
    )
    assert len(sg) == 8
    g0 = sg.snapshots[0]
    g_last = sg[-1]
    assert isinstance(g0, plekton.Graph)
    assert g0.n_nodes == 25
    assert g0.labels is not None
    if g0.n_edges > 0:
        assert np.shares_memory(sg.edges, g0.edges)
    assert g_last.metadata["step"] == 7

    eg = sg.to_event_graph()
    assert eg.n_events == sg.total_edges
    assert np.all(np.diff(eg.timestamps) >= 0.0)

    out = tmp_path / "snaps.npz"
    sg.save_npz(out)
    loaded = temporal.SnapshotGraph.from_npz(out)
    np.testing.assert_array_equal(loaded.edges, sg.edges)
    np.testing.assert_array_equal(loaded.offsets, sg.offsets)
    np.testing.assert_array_equal(loaded.times, sg.times)
    assert loaded.node_labels is not None
    assert sg.node_labels is not None
    np.testing.assert_array_equal(loaded.node_labels, sg.node_labels)

    # Regression checks for tumbling float boundary drift, t_end capping, NaN bounds, and overflow.
    ts = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    eg_dec = temporal.EventGraph([[0, 1]] * len(ts), ts, n_nodes=2)
    sn_dec = eg_dec.to_snapshot_graph(window_size=0.1, aggregate="count")
    assert sn_dec.weights is not None
    assert float(sn_dec.weights.sum()) == pytest.approx(float(len(ts)))

    eg_bound = temporal.EventGraph([[0, 1], [1, 2]], [5.0, 6.0], n_nodes=3)
    sn_bound = eg_bound.to_snapshot_graph(window_size=1.0, t_start=4.0, t_end=4.5)
    assert sn_bound.total_edges == 0

    with pytest.raises(ValueError, match="finite"):
        eg_bound.slice_time(0.0, float("nan"))
    with pytest.raises(ValueError, match="diverged"):
        temporal.generate_coupled_signals(
            plekton.Graph([[0, 1]], n_nodes=2),
            400,
            persistence=10.0,
            coupling=0.0,
            noise_std=1.0,
            seed=1,
        )
