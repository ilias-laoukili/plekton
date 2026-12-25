# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ilias Laoukili
"""Temporal parameter estimation and fit-to-generate bridges."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from plekton import fit as _fit
from plekton._plekton import temporal as _ext
from plekton._seed import resolve_seed
from plekton._validate import check_int
from plekton.temporal._events import EventGraph, _generate_events
from plekton.temporal._signals import SignalGraph, generate_coupled_signals
from plekton.temporal._snapshots import SnapshotGraph, _generate_snapshots

if TYPE_CHECKING:  # pragma: no cover - typing only
    from plekton._graph import Graph

_MIN_STEPS_FOR_DYNAMICS = 2
_MIN_NODES_TEMPORAL = 2
_MIN_EVENTS_FOR_ADN = 20
_OLS_DET_EPS = 1e-12
_LOG_TAIL_EPS = 1e-6
_ADN_MAX_GAMMA = 8.0
_EDGE_DTYPE = np.dtype([("u", "<i8"), ("v", "<i8")])


def _step_neighbor_means(
    n_nodes: int,
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
    inv_deg: np.ndarray,
    *,
    directed: bool,
    x_t: np.ndarray,
) -> np.ndarray:
    """Compute weighted incoming neighbour averages ``M(t)`` for one ``(N, d)`` slice.

    Uses ``np.bincount`` per feature column so memory stays ``O(N * d + E)`` rather
    than materialising an ``O(E * T * d)`` 3-D tensor.
    """
    n_dims = int(x_t.shape[1])
    out = np.zeros((n_nodes, n_dims), dtype=np.float64)
    if u.size == 0:
        return out
    for f in range(n_dims):
        col = x_t[:, f]
        acc = np.bincount(v, weights=w * col[u], minlength=n_nodes).astype(np.float64, copy=False)
        if not directed:
            acc += np.bincount(u, weights=w * col[v], minlength=n_nodes)
        out[:, f] = acc * inv_deg
    return out


def _edge_weights_and_inv_deg(g: Graph) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(u, v, scaled_weights, inv_deg)`` with scale-invariant edge weights."""
    u = g.edges[:, 0]
    v = g.edges[:, 1]
    w = (
        np.ones(g.n_edges, dtype=np.float64)
        if g.weights is None
        else np.asarray(g.weights, dtype=np.float64)
    )
    if w.size > 0:
        w_max = float(np.max(w))
        if w_max > 0.0:
            w = w / w_max
    deg = np.bincount(v, weights=w, minlength=g.n_nodes).astype(np.float64, copy=False)
    if not g.directed:
        deg = deg + np.bincount(u, weights=w, minlength=g.n_nodes)
    inv_deg = np.divide(1.0, deg, out=np.zeros_like(deg), where=deg > 0.0)
    return u, v, w, inv_deg


def fit_coupled_signals(signal_graph: SignalGraph) -> dict[str, Any]:
    """Estimate graph-coupled AR parameters ``(persistence, coupling, noise_std)`` via OLS.

    Fits ``X(t+1) = persistence * X(t) + coupling * M(t) + noise_std * eps`` in
    closed form on ``signal_graph`` in ``O(N * d + E)`` working memory. Pass the
    returned dictionary to :func:`generate_coupled_signals_from_fit` to synthesise
    a matching :class:`SignalGraph`.
    """
    if not isinstance(signal_graph, SignalGraph):
        msg = f"fit_coupled_signals expects a SignalGraph, got {type(signal_graph).__name__}"
        raise TypeError(msg)
    if signal_graph.n_steps < _MIN_STEPS_FOR_DYNAMICS:
        msg = f"fit_coupled_signals requires n_steps >= 2, got {signal_graph.n_steps}"
        raise ValueError(msg)

    g = signal_graph.graph
    n_nodes = g.n_nodes
    u, v, w, inv_deg = _edge_weights_and_inv_deg(g)

    # Accumulate normal-equation sufficient statistics one step at a time (no (E, T, d) spike).
    s11 = s12 = s22 = r1 = r2 = sum_y = sum_y2 = 0.0
    n_obs = 0
    sigs = signal_graph.signals
    for t in range(signal_graph.n_steps - 1):
        x_t = np.asarray(sigs[:, t, :], dtype=np.float64)
        y_t = np.asarray(sigs[:, t + 1, :], dtype=np.float64)
        m_t = _step_neighbor_means(n_nodes, u, v, w, inv_deg, directed=g.directed, x_t=x_t)

        a1 = x_t.ravel()
        a2 = m_t.ravel()
        y = y_t.ravel()
        s11 += float(np.dot(a1, a1))
        s12 += float(np.dot(a1, a2))
        s22 += float(np.dot(a2, a2))
        r1 += float(np.dot(a1, y))
        r2 += float(np.dot(a2, y))
        sum_y += float(np.sum(y))
        sum_y2 += float(np.dot(y, y))
        n_obs += int(y.size)

    det = s11 * s22 - s12 * s12
    if s11 > 0.0 and s22 > 0.0 and det > _OLS_DET_EPS * s11 * s22:
        persistence = (s22 * r1 - s12 * r2) / det
        coupling = (-s12 * r1 + s11 * r2) / det
    elif s11 > 0.0:
        persistence = r1 / s11
        coupling = 0.0
    else:
        persistence = 0.0
        coupling = 0.0

    # Exact residual sum of squares from normal equations (clipped at 0 for float rounding).
    rss = max(
        0.0,
        sum_y2
        + persistence * persistence * s11
        + coupling * coupling * s22
        + 2.0 * persistence * coupling * s12
        - 2.0 * persistence * r1
        - 2.0 * coupling * r2,
    )
    noise_std = float(math.sqrt(rss / n_obs)) if n_obs > 0 else 0.0
    mean_y = sum_y / n_obs if n_obs > 0 else 0.0
    ss_tot = max(0.0, sum_y2 - n_obs * mean_y * mean_y)
    r2_score: float | None = float(1.0 - rss / ss_tot) if ss_tot > _OLS_DET_EPS * sum_y2 else None

    return {
        "n_nodes": signal_graph.n_nodes,
        "n_steps": signal_graph.n_steps,
        "n_dims": signal_graph.n_dims,
        "persistence": float(persistence),
        "coupling": float(coupling),
        "noise_std": noise_std,
        "r2": r2_score,
    }


def generate_coupled_signals_from_fit(
    fitted: Mapping[str, Any],
    graph: Graph,
    *,
    n_steps: int | None = None,
    seed: int | None = None,
) -> SignalGraph:
    """Generate a synthetic :class:`SignalGraph` from :func:`fit_coupled_signals` output.

    ``graph`` may be the original static graph or a synthetic structural clone
    (for example from :func:`plekton.generate_bter_from_fit` or
    :func:`plekton.generate_sbm_from_fit`).
    """
    if not isinstance(fitted, Mapping):
        msg = (
            "generate_coupled_signals_from_fit expects a mapping from fit_coupled_signals, "
            f"got {type(fitted).__name__}"
        )
        raise TypeError(msg)
    for key in ("n_steps", "n_dims", "persistence", "coupling", "noise_std"):
        if key not in fitted:
            msg = f"fitted coupled-signals dict missing required key {key!r}"
            raise ValueError(msg)
    steps = fitted["n_steps"] if n_steps is None else n_steps
    return generate_coupled_signals(
        graph,
        steps,
        n_dims=fitted["n_dims"],
        coupling=fitted["coupling"],
        persistence=fitted["persistence"],
        noise_std=fitted["noise_std"],
        seed=seed,
    )


def _mean_group_sizes(labels: np.ndarray) -> list[int]:
    """Mean nodes per community over the steps, in label order, summing to the node count.

    Rounding may leave out a community that averages less than one node.
    """
    n_steps = labels.size // labels.shape[-1]
    _, totals = np.unique(labels, return_counts=True)
    ends = np.rint(np.cumsum(totals) / n_steps).astype(np.int64)
    sizes: list[int] = np.diff(ends, prepend=0).tolist()
    return [size for size in sizes if size > 0]


def _fitted_block_sizes(fitted: Mapping[str, Any]) -> list[int] | None:
    """Check the group sizes of a fitted dict; ``None`` (equal groups) when it holds none."""
    if fitted.get("block_sizes") is None:
        return None
    sizes = [check_int("block_sizes", size, minimum=1) for size in fitted["block_sizes"]]
    if sum(sizes) != fitted["n_nodes"] or len(sizes) != fitted["n_communities"]:
        msg = (
            f"block_sizes holds {len(sizes)} groups and {sum(sizes)} nodes, but n_communities is "
            f"{fitted['n_communities']} and n_nodes is {fitted['n_nodes']}; change them together, "
            "or drop block_sizes for equal groups"
        )
        raise ValueError(msg)
    return sizes


def _estimate_adn_exponent(counts: np.ndarray, *, burstiness: float) -> float | None:
    """Estimate Perra ADN Pareto exponent ``gamma > 2`` when node rates are overdispersed."""
    result: float | None = None
    if counts.size >= _MIN_NODES_TEMPORAL and float(counts.sum()) >= _MIN_EVENTS_FOR_ADN:
        mean_c = float(np.mean(counts))
        hawkes_fano = 1.0 / max(1e-4, (1.0 - burstiness) ** 2)
        if mean_c > 0.0 and float(np.var(counts, ddof=1)) > 2.2 * mean_c * hawkes_fano:
            pos = counts[counts > 0.0]
            if pos.size >= _MIN_NODES_TEMPORAL:
                xmin = max(1.0, float(np.median(pos)))
                tail = pos[pos >= xmin]
                mean_log = (
                    float(np.mean(np.log(tail / xmin))) if tail.size >= _MIN_NODES_TEMPORAL else 0.0
                )
                if mean_log > _LOG_TAIL_EPS:
                    gamma_hat = 1.0 + 1.0 / mean_log
                    if math.isfinite(gamma_hat) and gamma_hat <= _ADN_MAX_GAMMA:
                        result = float(np.clip(gamma_hat, 2.05, _ADN_MAX_GAMMA))
    return result


def _resolve_event_labels(
    event_graph: EventGraph,
    seed: int,
) -> tuple[np.ndarray, str, int | None]:
    """Return ``(node_labels, provenance, used_seed_or_none)`` for ``fit_temporal_events``."""
    if event_graph.node_labels is not None:
        return np.asarray(event_graph.node_labels, dtype=np.int64), "declared", None
    if event_graph.n_events == 0:
        return np.zeros(event_graph.n_nodes, dtype=np.int64), "detected", seed
    u = event_graph.edges[:, 0]
    v = event_graph.edges[:, 1]
    undir_pairs = np.column_stack([np.minimum(u, v), np.maximum(u, v)])
    undir_unique = np.unique(undir_pairs, axis=0)
    detected, _ = _fit.label_propagation(undir_unique, n_nodes=event_graph.n_nodes, seed=seed)
    return np.asarray(detected, dtype=np.int64), "detected", seed


def fit_temporal_events(
    event_graph: EventGraph,
    *,
    seed: int | None = None,
) -> dict[str, Any]:
    """Estimate ADN + Hawkes event-stream parameters from an observed :class:`EventGraph`.

    Estimates ``duration``, global ``rate``, community ``homophily`` (using
    ``node_labels`` if present, else seeded label propagation on the aggregated
    graph), Hawkes ``(burstiness, hawkes_decay)`` via ``O(M)`` Ogata likelihood
    for a stationary stream, adjusted for the node rates estimated from the same
    events, with BIC selection against Poisson, and Perra ADN
    ``activity_exponent`` when per-node activity is overdispersed.
    ``block_sizes`` holds the number of nodes of each community.

    Burstiness stays underestimated when the stream covers only a few relaxation
    times ``1 / (hawkes_decay * (1 - burstiness))``: 0.8 is estimated at 0.65 to
    0.77 over five of them, 0.4 to 0.7 over two, and 0 over a third of one, lower
    with fewer events per node. The estimates do not depend on the time unit:
    ``rate`` and ``hawkes_decay`` are per unit of ``timestamps``.

    In an undirected stream, bursts started by quiet nodes towards a few busy ones are
    underestimated, down to 0: pass a directed graph when the sources are known.

    Several events at one instant mean rounded times. They are then spread at
    random, always the same way, over the step between two instants:
    ``burstiness`` holds, but bursts shorter than the step seem to last about as
    long as it.
    """
    if not isinstance(event_graph, EventGraph):
        msg = f"fit_temporal_events expects an EventGraph, got {type(event_graph).__name__}"
        raise TypeError(msg)
    if event_graph.n_nodes < _MIN_NODES_TEMPORAL:
        msg = f"fit_temporal_events requires n_nodes >= 2, got {event_graph.n_nodes}"
        raise ValueError(msg)

    resolved_seed = resolve_seed(seed)
    labels, provenance, used_seed = _resolve_event_labels(event_graph, resolved_seed)
    block_sizes = _mean_group_sizes(labels)

    if event_graph.n_events == 0:
        return {
            "n_nodes": event_graph.n_nodes,
            "n_communities": len(block_sizes),
            "block_sizes": block_sizes,
            "duration": 1.0,
            "rate": 0.0,
            "homophily": 0.5,
            "burstiness": 0.0,
            "activity_exponent": None,
            "hawkes_decay": None,
            "directed": event_graph.directed,
            "labels_provenance": provenance,
            "seed": used_seed,
        }

    ts = np.asarray(event_graph.timestamps, dtype=np.float64)
    span = float(ts[-1] - ts[0])
    duration = span if span > 0.0 else 1.0
    rate = float(event_graph.n_events) / float(event_graph.n_nodes) / duration
    if not math.isfinite(rate):
        msg = (
            f"timestamps span {duration}, too short for a finite event rate; "
            "use a smaller time unit"
        )
        raise ValueError(msg)

    u = event_graph.edges[:, 0]
    v = event_graph.edges[:, 1]
    homophily = float(np.mean(labels[u] == labels[v]))

    if event_graph.directed:
        sources = np.ascontiguousarray(u, dtype=np.int64)
        burstiness, hawkes_decay = _ext.fit_hawkes_params(
            event_graph.n_nodes,
            sources,
            np.ascontiguousarray(ts, dtype=np.float64),
            duration,
        )
        node_counts = np.bincount(sources, minlength=event_graph.n_nodes).astype(np.float64)
    else:
        burstiness, hawkes_decay = _ext.fit_hawkes_params_undirected(
            event_graph.n_nodes,
            np.ascontiguousarray(u, dtype=np.int64),
            np.ascontiguousarray(v, dtype=np.int64),
            np.ascontiguousarray(ts, dtype=np.float64),
            duration,
        )
        inc_counts = np.bincount(
            np.concatenate((u, v)),
            minlength=event_graph.n_nodes,
        ).astype(np.float64)
        node_counts = np.maximum(
            0.0,
            inc_counts - float(event_graph.n_events) / event_graph.n_nodes,
        )

    activity_exponent = _estimate_adn_exponent(node_counts, burstiness=burstiness)

    return {
        "n_nodes": event_graph.n_nodes,
        "n_communities": len(block_sizes),
        "block_sizes": block_sizes,
        "duration": duration,
        "rate": rate,
        "homophily": homophily,
        "burstiness": float(burstiness),
        "activity_exponent": activity_exponent,
        "hawkes_decay": None if hawkes_decay is None else float(hawkes_decay),
        "directed": event_graph.directed,
        "labels_provenance": provenance,
        "seed": used_seed,
    }


def generate_temporal_events_from_fit(
    fitted: Mapping[str, Any],
    *,
    duration: float | None = None,
    seed: int | None = None,
) -> EventGraph:
    """Generate a synthetic :class:`EventGraph` from :func:`fit_temporal_events` output.

    Groups have the fitted ``block_sizes``; a dict without that key gets equal
    groups. A node alone in its community only starts events towards other
    communities, so many one-node communities lower the homophily.
    """
    if not isinstance(fitted, Mapping):
        msg = (
            "generate_temporal_events_from_fit expects a mapping from fit_temporal_events, "
            f"got {type(fitted).__name__}"
        )
        raise TypeError(msg)
    for key in ("n_nodes", "n_communities", "duration", "rate", "homophily", "burstiness"):
        if key not in fitted:
            msg = f"fitted temporal-events dict missing required key {key!r}"
            raise ValueError(msg)
    dur = fitted["duration"] if duration is None else duration
    return _generate_events(
        fitted["n_nodes"],
        fitted["n_communities"],
        dur,
        rate=fitted["rate"],
        homophily=fitted["homophily"],
        burstiness=fitted["burstiness"],
        activity_exponent=fitted.get("activity_exponent"),
        hawkes_decay=fitted.get("hawkes_decay"),
        directed=bool(fitted.get("directed", False)),
        seed=seed,
        block_sizes=_fitted_block_sizes(fitted),
    )


def _snapshot_edge_view(rows: np.ndarray) -> np.ndarray:
    """View a C-contiguous ``(E, 2)`` int64 edge slice as 1-D structured keys (zero Python objs)."""
    if rows.shape[0] == 0:
        return np.empty(0, dtype=_EDGE_DTYPE)
    c_rows = np.ascontiguousarray(rows, dtype="<i8")
    return c_rows.view(_EDGE_DTYPE).ravel()


def _resolve_snapshot_labels(
    snapshot_graph: SnapshotGraph,
    seed: int | None,
) -> tuple[np.ndarray, str, int | None]:
    """Return 1-D ``(N,)`` static or 2-D ``(T, N)`` dynamic labels without ``(T, N)`` copying."""
    n = snapshot_graph.n_nodes
    if snapshot_graph.node_labels is not None:
        return np.asarray(snapshot_graph.node_labels, dtype=np.int64), "declared", None
    used_seed = resolve_seed(seed)
    if snapshot_graph.total_edges > 0:
        union_edges = np.unique(snapshot_graph.edges, axis=0)
        detected, _ = _fit.label_propagation(union_edges, n_nodes=n, seed=used_seed)
        base_labels = np.asarray(detected, dtype=np.int64)
    else:
        base_labels = np.zeros(n, dtype=np.int64)
    return base_labels, "detected", used_seed


def _snapshot_block_densities(
    snapshot_graph: SnapshotGraph,
    labels: np.ndarray,
) -> tuple[float, float]:
    n = snapshot_graph.n_nodes
    total_pairs_per_step = n * (n - 1) // 2
    is_dynamic = labels.ndim == _MIN_STEPS_FOR_DYNAMICS
    static_intra_pairs = 0
    if not is_dynamic:
        _, counts = np.unique(labels, return_counts=True)
        static_intra_pairs = int(np.sum(counts * (counts - 1) // 2))

    intra_edges = 0
    inter_edges = 0
    intra_pairs = 0
    inter_pairs = 0
    for t in range(snapshot_graph.n_steps):
        lbl = labels[t] if is_dynamic else labels
        if is_dynamic:
            _, counts = np.unique(lbl, return_counts=True)
            step_intra_pairs = int(np.sum(counts * (counts - 1) // 2))
        else:
            step_intra_pairs = static_intra_pairs
        intra_pairs += step_intra_pairs
        inter_pairs += total_pairs_per_step - step_intra_pairs

        s = int(snapshot_graph.offsets[t])
        e = int(snapshot_graph.offsets[t + 1])
        if e > s:
            rows = snapshot_graph.edges[s:e]
            same = int(np.sum(lbl[rows[:, 0]] == lbl[rows[:, 1]]))
            intra_edges += same
            inter_edges += (e - s) - same

    p_in = float(intra_edges / intra_pairs) if intra_pairs > 0 else 0.0
    p_out = float(inter_edges / inter_pairs) if inter_pairs > 0 else 0.0
    return float(np.clip(p_in, 0.0, 1.0)), float(np.clip(p_out, 0.0, 1.0))


def fit_temporal_snapshots(
    snapshot_graph: SnapshotGraph,
    *,
    seed: int | None = None,
) -> dict[str, Any]:
    """Estimate dynamic SBM parameters from an observed undirected :class:`SnapshotGraph`.

    Measures stationary block densities ``(p_in, p_out)``, exact empirical edge
    persistence ``p_stay = |E_t ∩ E_{t+1}| / |E_t|``, and community drift
    ``label_switch_prob``. Persistence counts only edges whose two ends keep
    their community from ``t`` to ``t + 1``: a switch re-couples the other edges
    to their new block density. ``block_sizes`` holds the mean number of nodes of
    each community over the steps. When ``node_labels`` is absent, detects a
    partition on the aggregated union graph via seeded label propagation.
    """
    if not isinstance(snapshot_graph, SnapshotGraph):
        msg = f"fit_temporal_snapshots expects a SnapshotGraph, got {type(snapshot_graph).__name__}"
        raise TypeError(msg)
    if snapshot_graph.directed:
        msg = "fit_temporal_snapshots only supports undirected SnapshotGraph instances"
        raise ValueError(msg)
    if snapshot_graph.n_nodes < _MIN_NODES_TEMPORAL:
        msg = f"fit_temporal_snapshots requires n_nodes >= 2, got {snapshot_graph.n_nodes}"
        raise ValueError(msg)
    if snapshot_graph.n_steps < 1:
        msg = "fit_temporal_snapshots requires at least one snapshot (n_steps >= 1)"
        raise ValueError(msg)

    n = snapshot_graph.n_nodes
    t_steps = snapshot_graph.n_steps
    labels, provenance, used_seed = _resolve_snapshot_labels(snapshot_graph, seed)
    is_dynamic = labels.ndim == _MIN_STEPS_FOR_DYNAMICS
    block_sizes = _mean_group_sizes(labels)
    p_in, p_out = _snapshot_block_densities(snapshot_graph, labels)

    kept_total = 0
    prev_total = 0
    if t_steps >= _MIN_STEPS_FOR_DYNAMICS:
        prev_rows = snapshot_graph.edges[
            int(snapshot_graph.offsets[0]) : int(snapshot_graph.offsets[1])
        ]
        prev_keys = _snapshot_edge_view(prev_rows)
        for t in range(1, t_steps):
            curr_rows = snapshot_graph.edges[
                int(snapshot_graph.offsets[t]) : int(snapshot_graph.offsets[t + 1])
            ]
            curr_keys = _snapshot_edge_view(curr_rows)
            if is_dynamic and prev_rows.shape[0] > 0:
                stays = labels[t - 1] == labels[t]
                settled_mask = stays[prev_rows[:, 0]] & stays[prev_rows[:, 1]]
                settled_keys = prev_keys[settled_mask]
            else:
                settled_keys = prev_keys
            if settled_keys.size > 0 and curr_keys.size > 0:
                kept_total += int(np.intersect1d(settled_keys, curr_keys, assume_unique=True).size)
            prev_total += int(settled_keys.size)
            prev_rows = curr_rows
            prev_keys = curr_keys
    p_stay = float(np.clip(kept_total / prev_total, 0.0, 1.0)) if prev_total > 0 else 0.0

    if t_steps >= _MIN_STEPS_FOR_DYNAMICS and is_dynamic:
        switches = int(np.sum(labels[1:] != labels[:-1]))
        label_switch_prob = float(np.clip(switches / ((t_steps - 1) * n), 0.0, 1.0))
    else:
        label_switch_prob = 0.0

    return {
        "n_nodes": n,
        "n_communities": len(block_sizes),
        "block_sizes": block_sizes,
        "n_steps": t_steps,
        "p_in": p_in,
        "p_out": p_out,
        "p_stay": p_stay,
        "label_switch_prob": label_switch_prob,
        "labels_provenance": provenance,
        "seed": used_seed,
    }


def generate_temporal_snapshots_from_fit(
    fitted: Mapping[str, Any],
    *,
    n_steps: int | None = None,
    seed: int | None = None,
) -> SnapshotGraph:
    """Generate a synthetic :class:`SnapshotGraph` from :func:`fit_temporal_snapshots` output.

    Groups have the fitted ``block_sizes``, which stay the same on average when
    labels drift; a dict without that key gets equal groups. A
    ``label_switch_prob`` too high for this drift model and these sizes raises
    :class:`ValueError`.
    """
    if not isinstance(fitted, Mapping):
        msg = (
            "generate_temporal_snapshots_from_fit expects a mapping from fit_temporal_snapshots, "
            f"got {type(fitted).__name__}"
        )
        raise TypeError(msg)
    for key in ("n_nodes", "n_communities", "n_steps", "p_in", "p_out", "p_stay"):
        if key not in fitted:
            msg = f"fitted temporal-snapshots dict missing required key {key!r}"
            raise ValueError(msg)
    steps = fitted["n_steps"] if n_steps is None else n_steps
    return _generate_snapshots(
        fitted["n_nodes"],
        fitted["n_communities"],
        steps,
        p_in=fitted["p_in"],
        p_out=fitted["p_out"],
        p_stay=fitted["p_stay"],
        label_switch_prob=float(fitted.get("label_switch_prob", 0.0)),
        seed=seed,
        block_sizes=_fitted_block_sizes(fitted),
    )
