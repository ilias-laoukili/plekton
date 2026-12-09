# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ilias Laoukili
"""Tests for ``plekton.temporal`` — SignalGraph, EventGraph, SnapshotGraph, generators, and .npz."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import numpy as np
import plekton
import pytest
from plekton import temporal

if TYPE_CHECKING:
    from collections.abc import Callable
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


def test_temporal_npz_load_save_cycle_is_byte_identical(tmp_path: Path) -> None:
    """Loading a temporal ``.npz`` keeps its metadata as written, so re-saving it is identical."""
    containers = [
        temporal.SignalGraph(
            plekton.Graph([[0, 1]], n_nodes=2, metadata={"g": 1}),
            np.zeros((2, 3, 1)),
            metadata={"src": "s"},
        ),
        temporal.EventGraph(
            np.array([[0, 1], [1, 2]]),
            [0.0, 1.0],
            n_nodes=3,
            metadata={"src": "e"},
        ),
        temporal.SnapshotGraph(
            np.array([[0, 1], [1, 2]]),
            [0, 1, 2],
            [0.0, 1.0],
            n_nodes=3,
            metadata={"src": "n"},
        ),
    ]
    for container in containers:
        first, second = tmp_path / "first.npz", tmp_path / "second.npz"
        container.save_npz(first)
        back = type(container).from_npz(first)
        assert dict(back.metadata) == dict(container.metadata)
        back.save_npz(second)
        assert first.read_bytes() == second.read_bytes()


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

    with pytest.warns(UserWarning, match="node_labels"):  # labels drift: label_switch_prob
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


def test_temporal_fit_and_regenerate_all_three_views() -> None:
    """fit_* -> generate_*_from_fit recovers parameters on all three temporal views."""
    # 1. SignalGraph OLS recovery
    g = plekton.generate_sbm(40, 2, 0.3, 0.02, seed=5)
    sg = temporal.generate_coupled_signals(
        g,
        n_steps=40,
        n_dims=4,
        coupling=0.35,
        persistence=0.55,
        noise_std=0.12,
        seed=11,
    )
    fit_sig = temporal.fit_coupled_signals(sg)
    assert fit_sig["persistence"] == pytest.approx(0.55, abs=0.05)
    assert fit_sig["coupling"] == pytest.approx(0.35, abs=0.08)
    assert fit_sig["noise_std"] == pytest.approx(0.12, abs=0.03)
    sg_syn = temporal.generate_coupled_signals_from_fit(fit_sig, g, seed=12)
    assert sg_syn.signals.shape == sg.signals.shape

    # 2. EventGraph ADN + Hawkes recovery (directed)
    eg = temporal.generate_temporal_events(
        80,
        2,
        30.0,
        rate=1.5,
        homophily=0.85,
        burstiness=0.5,
        hawkes_decay=12.0,
        directed=True,
        seed=7,
    )
    fit_ev = temporal.fit_temporal_events(eg)
    assert fit_ev["rate"] == pytest.approx(1.5, abs=0.25)
    assert fit_ev["homophily"] == pytest.approx(0.85, abs=0.06)
    assert fit_ev["burstiness"] == pytest.approx(0.5, abs=0.12)
    assert fit_ev["hawkes_decay"] is not None
    eg_syn = temporal.generate_temporal_events_from_fit(fit_ev, seed=8)
    assert eg_syn.n_nodes == eg.n_nodes
    assert eg_syn.directed is True
    assert eg_syn.n_events > 0

    # 3. SnapshotGraph exact method-of-moments recovery (stationary + drifting labels)
    sn = temporal.generate_temporal_snapshots(
        40,
        2,
        15,
        p_in=0.4,
        p_out=0.05,
        p_stay=0.8,
        label_switch_prob=0.0,
        seed=19,
    )
    fit_sn = temporal.fit_temporal_snapshots(sn)
    assert fit_sn["p_in"] == pytest.approx(0.4, abs=0.06)
    assert fit_sn["p_out"] == pytest.approx(0.05, abs=0.03)
    assert fit_sn["p_stay"] == pytest.approx(0.8, abs=0.06)
    assert fit_sn["label_switch_prob"] == 0.0
    sn_syn = temporal.generate_temporal_snapshots_from_fit(fit_sn, seed=20)
    assert sn_syn.n_nodes == sn.n_nodes
    assert sn_syn.n_steps == sn.n_steps

    sn_drift = temporal.generate_temporal_snapshots(
        40,
        2,
        20,
        p_in=0.4,
        p_out=0.05,
        p_stay=0.7,
        label_switch_prob=0.08,
        seed=21,
    )
    fit_drift = temporal.fit_temporal_snapshots(sn_drift)
    assert fit_drift["label_switch_prob"] == pytest.approx(0.08, abs=0.03)


_HUGE = 10**15  # above MAX_NODES: allocating per node or per step used to abort (B1)
_TWO_EVENTS = np.array([[0, 1], [0, 1]], dtype=np.int64)
_OVERSIZED: dict[str, tuple[Callable[[], object], str]] = {
    "generate_coupled_signals n_steps": (
        lambda: temporal.generate_coupled_signals(plekton.Graph([[0, 1]], n_nodes=10), _HUGE),
        "MAX_NODES",
    ),
    "generate_temporal_snapshots n_steps": (
        lambda: temporal.generate_temporal_snapshots(10, 1, _HUGE, p_in=0.1, p_out=0.1),
        "MAX_SNAPSHOTS",
    ),
    "generate_temporal_events n_nodes": (
        lambda: temporal.generate_temporal_events(_HUGE, 1, 1.0, rate=1e-30),
        "MAX_NODES",
    ),
    # B9: 3 dense snapshots of 4000 nodes project 24 M edges, above MAX_TEMPORAL_EVENTS.
    "generate_temporal_snapshots edges": (
        lambda: temporal.generate_temporal_snapshots(4000, 1, 3, p_in=1.0, p_out=0.0, seed=1),
        "MAX_TEMPORAL_EVENTS",
    ),
    # B9: two events 1e7 apart with a unit window would build 1e7 windows.
    "EventGraph.to_snapshot_graph windows": (
        lambda: temporal.EventGraph(_TWO_EVENTS, [0.0, 1e7], n_nodes=2).to_snapshot_graph(1.0),
        "MAX_SNAPSHOTS",
    ),
}


@pytest.mark.parametrize("request_name", list(_OVERSIZED))
def test_oversized_temporal_requests_are_refused_before_allocating(request_name: str) -> None:
    """Huge sizes raise ValueError up front instead of aborting the interpreter (B1, B9)."""
    build, match = _OVERSIZED[request_name]
    with pytest.raises(ValueError, match=match):
        build()


@pytest.mark.parametrize("burstiness", [0.4, 0.8])
def test_undirected_event_fit_recovers_burstiness(burstiness: float) -> None:
    """B4: undirected streams were fitted at 0.48 for 0.4 and capped at 0.95 for 0.8."""
    events = temporal.generate_temporal_events(
        200,
        2,
        300.0,
        rate=0.5,
        burstiness=burstiness,
        directed=False,
        seed=3,
    )
    fitted = temporal.fit_temporal_events(events)["burstiness"]
    assert fitted == pytest.approx(burstiness, abs=0.05)


def _block_densities(snapshots: temporal.SnapshotGraph, n_communities: int) -> tuple[float, float]:
    labels = np.asarray(snapshots.node_labels)
    n = snapshots.n_nodes
    p_in, p_out = [], []
    for t in range(5, snapshots.n_steps):
        edges, lab = snapshots[t].edges, labels[t]
        same = lab[edges[:, 0]] == lab[edges[:, 1]]
        sizes = np.bincount(lab, minlength=n_communities)
        intra_pairs = float((sizes * (sizes - 1) / 2).sum())
        p_in.append(same.sum() / intra_pairs)
        p_out.append((~same).sum() / (n * (n - 1) / 2 - intra_pairs))
    return float(np.mean(p_in)), float(np.mean(p_out))


def test_snapshot_densities_stay_stationary_under_community_drift() -> None:
    """B5: with label_switch_prob=0.1, p_in drifted to 0.039 and p_out to 0.011."""
    snapshots = temporal.generate_temporal_snapshots(
        600,
        3,
        40,
        p_in=0.05,
        p_out=0.005,
        p_stay=0.7,
        label_switch_prob=0.1,
        seed=4,
    )
    p_in, p_out = _block_densities(snapshots, 3)
    assert p_in == pytest.approx(0.05, abs=0.003)
    assert p_out == pytest.approx(0.005, abs=0.0005)
    # Persistence is measured on edges whose ends keep their community, so a
    # fit -> generate round trip does not drift p_stay either.
    assert temporal.fit_temporal_snapshots(snapshots)["p_stay"] == pytest.approx(0.7, abs=0.03)


def test_snapshot_fit_accepts_static_labels() -> None:
    """Labels of shape (n_nodes,) hold at every step (they raised IndexError)."""
    snapshots = temporal.generate_temporal_snapshots(30, 2, 5, p_in=0.3, p_out=0.05, seed=1)
    static = temporal.SnapshotGraph(
        snapshots.edges,
        snapshots.offsets,
        snapshots.times,
        n_nodes=30,
        node_labels=np.asarray(snapshots.node_labels)[0],
    )
    fitted = temporal.fit_temporal_snapshots(static)
    assert fitted["labels_provenance"] == "declared"
    assert fitted["label_switch_prob"] == 0.0


def test_to_event_graph_warns_about_what_it_drops() -> None:
    """B11: node_x and labels that change over time vanished without a word."""
    edges, offsets, times = np.array([[0, 1], [1, 2]]), [0, 1, 2], [0.0, 1.0]
    varying = temporal.SnapshotGraph(
        edges,
        offsets,
        times,
        n_nodes=3,
        node_x=np.ones((2, 3, 2), np.float32),
        node_labels=[[0, 1, 1], [0, 0, 1]],
    )
    with pytest.warns(UserWarning, match="drops node_x and node_labels"):
        assert varying.to_event_graph().node_labels is None

    steady = temporal.SnapshotGraph(edges, offsets, times, n_nodes=3, node_labels=[0, 1, 1])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert steady.to_event_graph().node_labels is not None
