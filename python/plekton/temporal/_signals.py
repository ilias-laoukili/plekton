# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ilias Laoukili
"""View 1: :class:`SignalGraph` and :func:`generate_coupled_signals`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from plekton._generators import HOMOPHILY_WITHOUT_EDGES
from plekton._graph import Graph, freeze_metadata, thaw_metadata, trusted_graph
from plekton._npz import read_npz_schema, write_npz
from plekton._plekton import temporal as _ext
from plekton._seed import resolve_seed
from plekton._validate import (
    PKG_VERSION,
    check_float,
    check_int,
    decode_metadata_json,
    read_npz_bool_scalar,
    read_npz_int_scalar,
    read_npz_required,
    readonly_view,
)
from plekton.temporal._common import (
    NDIM_3,
    SIGNAL_GRAPH_SCHEMA,
    check_real_array,
    check_slice_bound,
    check_times,
    reject_mutation,
    ro_store,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Mapping

    import numpy.typing as npt
    from numpy.typing import NDArray


class SignalGraph:
    """Fixed :class:`~plekton.Graph` carrying multivariate node signals ``(N, T, d)``.

    All arrays are stored read-only. :meth:`without_edges` creates the
    "broken links" control view (``E = 0``) sharing the exact same signal buffer
    with zero copy.
    """

    __slots__ = ("_graph", "_metadata", "_signals", "_times")

    _graph: Graph
    _signals: np.ndarray
    _times: NDArray[np.float64]
    _metadata: Mapping[str, Any]

    def __init__(
        self,
        graph: Graph,
        signals: npt.ArrayLike,
        *,
        times: npt.ArrayLike | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        """Create a :class:`SignalGraph` from a static ``graph`` and ``(N, T, d)`` signals."""
        if not isinstance(graph, Graph):
            msg = f"SignalGraph expects a plekton.Graph, got {type(graph).__name__}"
            raise TypeError(msg)
        raw = check_real_array("signals", signals)
        if raw.ndim != NDIM_3:
            msg = f"signals must have shape (N, T, d), got {raw.shape}"
            raise ValueError(msg)
        if raw.shape[0] != graph.n_nodes:
            msg = f"signals has {raw.shape[0]} nodes, but graph has {graph.n_nodes}"
            raise ValueError(msg)
        if raw.shape[2] == 0:
            msg = "signals feature dimension d must be >= 1"
            raise ValueError(msg)
        dtype = np.float32 if raw.dtype == np.float32 else np.float64
        sig = np.ascontiguousarray(raw, dtype=dtype)
        if not np.isfinite(sig).all():
            msg = "signals must contain only finite values (no NaN or Inf)"
            raise ValueError(msg)
        t_arr = check_times(times, int(sig.shape[1]), strictly_increasing=True)
        sig_ro = ro_store(sig, signals)
        t_ro = ro_store(t_arr, times)
        object.__setattr__(self, "_graph", graph)
        object.__setattr__(self, "_signals", sig_ro)
        object.__setattr__(self, "_times", t_ro)
        object.__setattr__(self, "_metadata", freeze_metadata(metadata))

    def __setattr__(self, name: str, value: object) -> None:
        """Refuse attribute assignment on immutable :class:`SignalGraph`."""
        reject_mutation("SignalGraph", name)

    def __delattr__(self, name: str) -> None:
        """Refuse attribute deletion on immutable :class:`SignalGraph`."""
        reject_mutation("SignalGraph", name)

    @property
    def graph(self) -> Graph:
        """Underlying fixed :class:`~plekton.Graph`."""
        return self._graph

    @property
    def signals(self) -> np.ndarray:
        """Read-only ``(N, T, d)`` node time-series tensor."""
        return self._signals

    @property
    def times(self) -> NDArray[np.float64]:
        """Read-only strictly increasing ``(T,)`` observation timestamps."""
        return self._times

    @property
    def metadata(self) -> Mapping[str, Any]:
        """Read-only metadata dictionary."""
        return self._metadata

    @property
    def n_nodes(self) -> int:
        """Number of nodes ``N``."""
        return self._graph.n_nodes

    @property
    def n_edges(self) -> int:
        """Number of edges ``E`` on the underlying graph."""
        return self._graph.n_edges

    @property
    def n_steps(self) -> int:
        """Number of time steps ``T``."""
        return int(self._signals.shape[1])

    @property
    def n_dims(self) -> int:
        """Signal dimension ``d`` per node and step."""
        return int(self._signals.shape[2])

    def without_edges(self) -> SignalGraph:
        """Return the zero-edge ('broken links') control view sharing ``signals`` without copy.

        Its graph metadata leaves out what was measured on the removed edges.
        """
        measured = ("mean_degree", "unmet_degrees", "mixing", "clustering")
        metadata = {k: v for k, v in self._graph.metadata.items() if k not in measured}
        if metadata.get("homophily") is not None:
            metadata["homophily"] = None
            metadata["metrics_skipped"] = [
                *metadata.get("metrics_skipped", ()),
                {"metric": "homophily", "reason": HOMOPHILY_WITHOUT_EDGES},
            ]
        empty_graph = trusted_graph(
            np.empty((0, 2), dtype=np.int64),
            self._graph.n_nodes,
            labels=self._graph.labels,
            x=self._graph.x,
            directed=self._graph.directed,
            metadata=metadata,
        )
        return _trusted_signal_graph(empty_graph, self._signals, self._times, self._metadata)

    def slice_time(
        self,
        t_start: float | None = None,
        t_end: float | None = None,
    ) -> SignalGraph:
        """Return a zero-copy time-sliced :class:`SignalGraph` over ``[t_start, t_end]``."""
        start_val = check_slice_bound("t_start", t_start)
        end_val = check_slice_bound("t_end", t_end)
        lo = 0 if start_val is None else int(np.searchsorted(self._times, start_val, side="left"))
        hi = (
            self.n_steps
            if end_val is None
            else int(np.searchsorted(self._times, end_val, side="right"))
        )
        hi = max(hi, lo)
        return _trusted_signal_graph(
            self._graph,
            self._signals[:, lo:hi, :],
            self._times[lo:hi],
            self._metadata,
        )

    def save_npz(self, path: str | Path, *, compressed: bool = True) -> Path:
        """Save to a deterministic ``.npz`` archive (``plekton.signal-graph/v1``)."""
        g = self._graph
        arrays: dict[str, np.ndarray] = {
            "n_nodes": np.asarray(g.n_nodes, dtype=np.int64),
            "directed": np.asarray(g.directed, dtype=np.bool_),
            "edges": g.edges,
            "signals": self._signals,
            "times": self._times,
        }
        if g.labels is not None:
            arrays["labels"] = g.labels
        if g.x is not None:
            arrays["x"] = g.x
        if g.weights is not None:
            arrays["weights"] = g.weights
        for name, values in g.edge_attrs.items():
            arrays[f"edge_attr__{name}"] = values
        g_meta = thaw_metadata(g.metadata)
        if g_meta:
            arrays["graph_metadata_json"] = np.asarray(
                json.dumps(g_meta, sort_keys=True, allow_nan=False),
                dtype=str,
            )
        meta = thaw_metadata(self._metadata)
        if meta:
            arrays["metadata_json"] = np.asarray(
                json.dumps(meta, sort_keys=True, allow_nan=False),
                dtype=str,
            )
        return write_npz(
            path,
            arrays,
            schema=SIGNAL_GRAPH_SCHEMA,
            version=PKG_VERSION,
            compressed=compressed,
        )

    @classmethod
    def from_npz(cls, path: str | Path) -> SignalGraph:
        """Load a ``plekton.signal-graph/v1`` ``.npz`` archive."""
        with np.load(Path(path), allow_pickle=False) as archive:
            read_npz_schema(archive, SIGNAL_GRAPH_SCHEMA)
            n_nodes = read_npz_int_scalar(archive, "n_nodes")
            directed = read_npz_bool_scalar(archive, "directed")
            edges = read_npz_required(archive, "edges")
            labels = np.asarray(archive["labels"]) if "labels" in archive else None
            x = np.asarray(archive["x"]) if "x" in archive else None
            weights = np.asarray(archive["weights"]) if "weights" in archive else None
            edge_attrs = {
                k.removeprefix("edge_attr__"): np.asarray(archive[k])
                for k in archive.files
                if k.startswith("edge_attr__")
            }
            g_meta = decode_metadata_json(archive, "graph_metadata_json")
            meta = decode_metadata_json(archive, "metadata_json")
            signals = read_npz_required(archive, "signals")
            times = read_npz_required(archive, "times")
        graph = Graph(
            edges,
            n_nodes=n_nodes,
            labels=labels,
            x=x,
            weights=weights,
            directed=directed,
            metadata=g_meta,
            edge_attrs=edge_attrs or None,
        )
        return cls(graph, signals, times=times, metadata=meta)

    def __repr__(self) -> str:
        """Return a compact summary of this :class:`SignalGraph`."""
        return (
            f"SignalGraph(n_nodes={self.n_nodes}, n_edges={self.n_edges}, "
            f"n_steps={self.n_steps}, n_dims={self.n_dims})"
        )


def _trusted_signal_graph(
    graph: Graph,
    signals: np.ndarray,
    times: NDArray[np.float64],
    metadata: Mapping[str, Any] | None,
) -> SignalGraph:
    obj = SignalGraph.__new__(SignalGraph)
    object.__setattr__(obj, "_graph", graph)
    object.__setattr__(obj, "_signals", readonly_view(signals))
    object.__setattr__(obj, "_times", readonly_view(times))
    object.__setattr__(obj, "_metadata", freeze_metadata(metadata))
    return obj


def generate_coupled_signals(
    graph: Graph,
    n_steps: int,
    *,
    n_dims: int = 1,
    coupling: float = 0.2,
    persistence: float = 0.8,
    noise_std: float = 0.1,
    seed: int | None = None,
) -> SignalGraph:
    """Generate a graph-coupled autoregressive signal process on ``graph``.

    Evolves ``X_u(t+1) = persistence * X_u(t) + coupling * M_u(t) + noise_std * eps``
    where ``M_u(t)`` is the (weighted) neighbour average of ``X(t)`` (``0`` for
    isolated nodes or zero-edge control graphs). Deterministic per ``seed``.
    """
    if not isinstance(graph, Graph):
        msg = f"generate_coupled_signals expects a plekton.Graph, got {type(graph).__name__}"
        raise TypeError(msg)
    steps = check_int("n_steps", n_steps, minimum=1)
    d = check_int("n_dims", n_dims, minimum=1)
    c_val = check_float("coupling", coupling)
    p_val = check_float("persistence", persistence)
    n_val = check_float("noise_std", noise_std)
    resolved = resolve_seed(seed)
    signals, times = _ext.generate_coupled_signals(
        graph.n_nodes,
        graph.edges,
        graph.weights,
        graph.directed,
        steps,
        d,
        c_val,
        p_val,
        n_val,
        resolved,
    )
    return _trusted_signal_graph(
        graph,
        signals,
        times,
        {
            "model": "coupled_signals",
            "coupling": c_val,
            "persistence": p_val,
            "noise_std": n_val,
            "seed": resolved,
        },
    )
