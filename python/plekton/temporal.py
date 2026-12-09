# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ilias Laoukili
"""Temporal relational graph views, generators, inter-view conversions, and signed ``.npz`` I/O.

Implements three domain-agnostic temporal graph representations:

1. :class:`SignalGraph` — a fixed static :class:`~plekton.Graph` carrying
   multivariate node time series ``signals`` of shape ``(N, T, d)``, plus
   zero-copy :meth:`SignalGraph.without_edges` ("broken links" control) and
   :func:`generate_coupled_signals`.
2. :class:`EventGraph` — a continuous-time stream of timestamped interactions
   with unique persistent ``event_ids``, :meth:`EventGraph.slice_time`,
   :meth:`EventGraph.to_snapshot_graph`, :meth:`EventGraph.to_static_graph`, and
   :func:`generate_temporal_events`.
3. :class:`SnapshotGraph` — a compact zero-copy CSR sequence of discrete
   snapshots (``edges`` + ``offsets``) with lazy :attr:`SnapshotGraph.snapshots`,
   :meth:`SnapshotGraph.to_event_graph`, and :func:`generate_temporal_snapshots`.

Every view supports deterministic ``save_npz`` / ``from_npz`` persistence stamped
with ``plekton_schema`` and ``plekton_version`` (provenance only).
"""

from __future__ import annotations

import json
import math
import warnings
from collections.abc import Iterator, Mapping, Sequence
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np

from plekton import fit as _fit
from plekton._graph import (
    Graph,
    check_weights,
    freeze_metadata,
    thaw_metadata,
    trusted_graph,
)
from plekton._npz import read_npz_schema, write_npz
from plekton._plekton import MAX_SNAPSHOTS
from plekton._plekton import temporal as _ext
from plekton._seed import resolve_seed

if TYPE_CHECKING:  # pragma: no cover - typing only
    import numpy.typing as npt
    from numpy.typing import NDArray

__all__ = [
    "EVENT_GRAPH_SCHEMA",
    "SIGNAL_GRAPH_SCHEMA",
    "SNAPSHOT_GRAPH_SCHEMA",
    "EventGraph",
    "SignalGraph",
    "SnapshotGraph",
    "fit_coupled_signals",
    "fit_temporal_events",
    "fit_temporal_snapshots",
    "generate_coupled_signals",
    "generate_coupled_signals_from_fit",
    "generate_temporal_events",
    "generate_temporal_events_from_fit",
    "generate_temporal_snapshots",
    "generate_temporal_snapshots_from_fit",
]

SIGNAL_GRAPH_SCHEMA = "plekton.signal-graph/v1"
EVENT_GRAPH_SCHEMA = "plekton.event-graph/v1"
SNAPSHOT_GRAPH_SCHEMA = "plekton.snapshot-graph/v1"

_NDIM_2 = 2
_NDIM_3 = 3

try:
    _PKG_VERSION: str = version("plekton")
except PackageNotFoundError:  # pragma: no cover - editable source tree
    _PKG_VERSION = "0.0.0+unknown"


def _ro(arr: np.ndarray) -> np.ndarray:
    """Return a read-only view of ``arr`` without modifying caller-owned buffers."""
    out = arr.copy() if arr.flags.writeable else arr
    out.setflags(write=False)
    return out


def _ro_view(arr: np.ndarray) -> np.ndarray:
    """Mark a fresh view read-only without copying (for zero-copy slicing)."""
    view = arr.view()
    view.setflags(write=False)
    return view


def _check_int_param(name: str, value: int, *, minimum: int = 0) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        msg = f"{name} must be an integer, got {type(value).__name__}"
        raise TypeError(msg)
    val = int(value)
    if val < minimum:
        msg = f"{name} must be >= {minimum}, got {val}"
        raise ValueError(msg)
    return val


def _check_float_param(name: str, value: float, *, allow_inf: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (int, float, np.integer, np.floating),
    ):
        msg = f"{name} must be a real number, got {type(value).__name__}"
        raise TypeError(msg)
    val = float(value)
    if math.isnan(val) or (not allow_inf and not math.isfinite(val)):
        msg = f"{name} must be finite, got {value}"
        raise ValueError(msg)
    return val


def _check_slice_bound(name: str, value: float | None) -> float | None:
    if value is None:
        return None
    return _check_float_param(name, value, allow_inf=True)


def _check_real_array(name: str, values: npt.ArrayLike) -> np.ndarray:
    arr = np.asarray(values)
    if arr.dtype == np.bool_ or not (
        np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)
    ):
        msg = f"{name} must hold real numeric values, got dtype {arr.dtype}"
        raise TypeError(msg)
    return arr


def _check_times(
    times: npt.ArrayLike | None,
    length: int,
    *,
    strictly_increasing: bool,
    name: str = "times",
) -> NDArray[np.float64]:
    if times is None:
        return np.arange(length, dtype=np.float64)
    raw = _check_real_array(name, times)
    if raw.ndim != 1 or raw.shape[0] != length:
        msg = f"{name} must have shape ({length},), got {raw.shape}"
        raise ValueError(msg)
    out: NDArray[np.float64] = np.ascontiguousarray(raw, dtype=np.float64)
    if not np.isfinite(out).all():
        msg = f"{name} must contain only finite values"
        raise ValueError(msg)
    if length >= _NDIM_2:
        diffs = np.diff(out)
        bad = bool((diffs <= 0.0).any()) if strictly_increasing else bool((diffs < 0.0).any())
        if bad:
            order = "strictly increasing" if strictly_increasing else "non-decreasing"
            msg = f"{name} must be {order}"
            raise ValueError(msg)
    return out


def _check_node_labels_1d(
    labels: npt.ArrayLike | None,
    n_nodes: int,
) -> NDArray[np.int64] | None:
    if labels is None:
        return None
    arr = np.asarray(labels)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        msg = f"node_labels must hold integer values, got dtype {arr.dtype}"
        raise TypeError(msg)
    if arr.shape != (n_nodes,):
        msg = f"node_labels must have shape ({n_nodes},), got {arr.shape}"
        raise ValueError(msg)
    out: NDArray[np.int64] = np.ascontiguousarray(arr, dtype=np.int64)
    if n_nodes and int(out.min()) < 0:
        msg = "node_labels must be non-negative"
        raise ValueError(msg)
    return out


def _check_event_edges(
    edges: npt.ArrayLike,
    n_nodes: int,
    *,
    directed: bool,
) -> NDArray[np.int64]:
    raw = np.asarray(edges)
    if raw.ndim == 1 and raw.size == 0 and not isinstance(edges, np.ndarray):
        return np.empty((0, 2), dtype=np.int64)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer):
        msg = f"edges must hold integer node ids, got dtype {raw.dtype}"
        raise TypeError(msg)
    if raw.ndim != _NDIM_2 or raw.shape[1] != _NDIM_2:
        msg = f"edges must have shape (M, 2), got {raw.shape}"
        raise ValueError(msg)
    out: NDArray[np.int64] = np.ascontiguousarray(raw, dtype=np.int64)
    if out.shape[0] == 0:
        return out
    if int(out.min()) < 0 or int(out.max()) >= n_nodes:
        msg = f"edge endpoints must be in 0..{n_nodes}"
        raise IndexError(msg)
    if bool((out[:, 0] == out[:, 1]).any()):
        msg = "self-loops are not allowed in temporal edges"
        raise ValueError(msg)
    if not directed:
        swap = out[:, 0] > out[:, 1]
        if bool(swap.any()):
            out = out.copy()
            out[swap] = out[swap, ::-1]
    return out


def _decode_metadata_json(
    archive: Mapping[str, np.ndarray],
    key: str = "metadata_json",
) -> dict[str, Any]:
    if key not in archive:
        return {}
    raw = json.loads(str(archive[key].item()))
    if not isinstance(raw, dict):
        msg = f"{key} must decode to a dict, got {type(raw).__name__}"
        raise TypeError(msg)
    return raw


def _aggregate_edges(
    edges: NDArray[np.int64],
    *,
    aggregate: Literal["count", "binary", "sum_weight"],
    weights_per_event: NDArray[np.float64] | None,
) -> tuple[NDArray[np.int64], NDArray[np.float64] | None]:
    """Deduplicate timestamped edges into canonical unique edges + optional weights."""
    if edges.shape[0] == 0:
        empty_e: NDArray[np.int64] = np.empty((0, 2), dtype=np.int64)
        empty_w: NDArray[np.float64] | None = (
            None if aggregate == "binary" else np.empty(0, dtype=np.float64)
        )
        return empty_e, empty_w

    order = np.lexsort((edges[:, 1], edges[:, 0]))
    sorted_e = edges[order]
    change = np.empty(sorted_e.shape[0], dtype=np.bool_)
    change[0] = True
    change[1:] = (sorted_e[1:] != sorted_e[:-1]).any(axis=1)
    starts = np.flatnonzero(change)
    unique_edges: NDArray[np.int64] = np.ascontiguousarray(sorted_e[starts], dtype=np.int64)

    if aggregate == "binary":
        return unique_edges, None
    if aggregate == "count":
        counts = np.diff(np.append(starts, sorted_e.shape[0])).astype(np.float64)
        return unique_edges, np.ascontiguousarray(counts, dtype=np.float64)
    if weights_per_event is None:  # pragma: no cover - validated by caller
        msg = "sum_weight requires event weights"
        raise ValueError(msg)
    sorted_w = weights_per_event[order]
    summed: NDArray[np.float64] = np.ascontiguousarray(
        np.add.reduceat(sorted_w, starts),
        dtype=np.float64,
    )
    return unique_edges, summed


# ─── View 1: SignalGraph ──────────────────────────────────────────────────────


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
        raw = _check_real_array("signals", signals)
        if raw.ndim != _NDIM_3:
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
        t_arr = _check_times(times, int(sig.shape[1]), strictly_increasing=True)
        object.__setattr__(self, "_graph", graph)
        object.__setattr__(self, "_signals", _ro(sig))
        object.__setattr__(self, "_times", _ro(t_arr))
        object.__setattr__(self, "_metadata", freeze_metadata(metadata))

    @classmethod
    def _from_trusted(
        cls,
        graph: Graph,
        signals: np.ndarray,
        times: NDArray[np.float64],
        metadata: Mapping[str, Any] | None,
    ) -> SignalGraph:
        obj = cls.__new__(cls)
        object.__setattr__(obj, "_graph", graph)
        object.__setattr__(obj, "_signals", _ro_view(signals))
        object.__setattr__(obj, "_times", _ro_view(times))
        object.__setattr__(obj, "_metadata", freeze_metadata(metadata))
        return obj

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
        """Return the zero-edge ('broken links') control view sharing ``signals`` without copy."""
        empty_graph = trusted_graph(
            np.empty((0, 2), dtype=np.int64),
            self._graph.n_nodes,
            labels=self._graph.labels,
            x=self._graph.x,
            directed=self._graph.directed,
            metadata=self._graph.metadata,
        )
        return _trusted_signal_graph(empty_graph, self._signals, self._times, self._metadata)

    def slice_time(
        self,
        t_start: float | None = None,
        t_end: float | None = None,
    ) -> SignalGraph:
        """Return a zero-copy time-sliced :class:`SignalGraph` over ``[t_start, t_end]``."""
        start_val = _check_slice_bound("t_start", t_start)
        end_val = _check_slice_bound("t_end", t_end)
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
            version=_PKG_VERSION,
            compressed=compressed,
        )

    @classmethod
    def from_npz(cls, path: str | Path) -> SignalGraph:
        """Load a ``plekton.signal-graph/v1`` ``.npz`` archive."""
        with np.load(Path(path), allow_pickle=False) as archive:
            read_npz_schema(archive, SIGNAL_GRAPH_SCHEMA)
            n_nodes = int(archive["n_nodes"].item())
            directed = bool(archive["directed"].item())
            edges = np.asarray(archive["edges"], dtype=np.int64)
            labels = np.asarray(archive["labels"], dtype=np.int64) if "labels" in archive else None
            x = np.asarray(archive["x"]) if "x" in archive else None
            weights = (
                np.asarray(archive["weights"], dtype=np.float64) if "weights" in archive else None
            )
            edge_attrs = {
                k.removeprefix("edge_attr__"): np.asarray(archive[k])
                for k in archive.files
                if k.startswith("edge_attr__")
            }
            g_meta = _decode_metadata_json(archive, "graph_metadata_json")
            meta = _decode_metadata_json(archive, "metadata_json")
            signals = np.asarray(archive["signals"])
            times = np.asarray(archive["times"], dtype=np.float64)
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
    object.__setattr__(obj, "_signals", _ro_view(signals))
    object.__setattr__(obj, "_times", _ro_view(times))
    object.__setattr__(obj, "_metadata", freeze_metadata(metadata))
    return obj


def _check_event_ids(event_ids: npt.ArrayLike | None, n_events: int) -> NDArray[np.int64]:
    if event_ids is None:
        return np.arange(n_events, dtype=np.int64)
    raw_ids = np.asarray(event_ids)
    if raw_ids.ndim == 1 and raw_ids.size == 0 and not isinstance(event_ids, np.ndarray):
        return np.empty(0, dtype=np.int64)
    if raw_ids.dtype == np.bool_ or not np.issubdtype(raw_ids.dtype, np.integer):
        msg = f"event_ids must hold integer values, got dtype {raw_ids.dtype}"
        raise TypeError(msg)
    if raw_ids.shape != (n_events,):
        msg = f"event_ids must have shape ({n_events},), got {raw_ids.shape}"
        raise ValueError(msg)
    eid_arr: NDArray[np.int64] = np.ascontiguousarray(raw_ids, dtype=np.int64)
    if n_events >= _NDIM_2 and np.unique(eid_arr).shape[0] != n_events:
        msg = "event_ids must be unique"
        raise ValueError(msg)
    return eid_arr


def _check_event_attrs(
    event_attrs: Mapping[str, npt.ArrayLike] | None,
    n_events: int,
) -> dict[str, np.ndarray]:
    attrs: dict[str, np.ndarray] = {}
    if event_attrs is None:
        return attrs
    for key, val in event_attrs.items():
        if not isinstance(key, str):
            msg = f"event_attrs keys must be strings, got {key!r}"
            raise TypeError(msg)
        a = np.ascontiguousarray(val)
        if a.ndim == 0 or a.shape[0] != n_events:
            msg = f"event_attrs[{key!r}] must have leading dim {n_events}, got {a.shape}"
            raise ValueError(msg)
        attrs[key] = _ro(a)
    return attrs


# ─── View 2: EventGraph ───────────────────────────────────────────────────────


class EventGraph:
    """Continuous-time stream of timestamped edges with persistent unique ``event_ids``."""

    __slots__ = (
        "_directed",
        "_edges",
        "_event_attrs",
        "_event_ids",
        "_metadata",
        "_n_nodes",
        "_node_labels",
        "_timestamps",
    )

    _n_nodes: int
    _event_ids: NDArray[np.int64]
    _edges: NDArray[np.int64]
    _timestamps: NDArray[np.float64]
    _event_attrs: Mapping[str, np.ndarray]
    _directed: bool
    _node_labels: NDArray[np.int64] | None
    _metadata: Mapping[str, Any]

    def __init__(
        self,
        edges: npt.ArrayLike,
        timestamps: npt.ArrayLike,
        *,
        n_nodes: int,
        event_ids: npt.ArrayLike | None = None,
        event_attrs: Mapping[str, npt.ArrayLike] | None = None,
        directed: bool = False,
        node_labels: npt.ArrayLike | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        """Create an :class:`EventGraph` with validated non-decreasing timestamps and unique ids."""
        n = _check_int_param("n_nodes", n_nodes, minimum=0)
        if not isinstance(directed, bool):
            msg = f"directed must be a bool, got {type(directed).__name__}"
            raise TypeError(msg)
        edge_arr = _check_event_edges(edges, n, directed=directed)
        n_events = int(edge_arr.shape[0])
        ts_arr = _check_times(timestamps, n_events, strictly_increasing=False, name="timestamps")
        eid_arr = _check_event_ids(event_ids, n_events)
        attrs = _check_event_attrs(event_attrs, n_events)
        lbl_arr = _check_node_labels_1d(node_labels, n)

        object.__setattr__(self, "_n_nodes", n)
        object.__setattr__(self, "_event_ids", _ro(eid_arr))
        object.__setattr__(self, "_edges", _ro(edge_arr))
        object.__setattr__(self, "_timestamps", _ro(ts_arr))
        object.__setattr__(self, "_event_attrs", freeze_metadata(attrs))
        object.__setattr__(self, "_directed", directed)
        object.__setattr__(self, "_node_labels", None if lbl_arr is None else _ro(lbl_arr))
        object.__setattr__(self, "_metadata", freeze_metadata(metadata))

    @property
    def n_nodes(self) -> int:
        """Number of nodes ``N``."""
        return self._n_nodes

    @property
    def n_events(self) -> int:
        """Number of timestamped interaction events ``M``."""
        return int(self._edges.shape[0])

    @property
    def event_ids(self) -> NDArray[np.int64]:
        """Read-only unique persistent ``(M,)`` event identifiers."""
        return self._event_ids

    @property
    def edges(self) -> NDArray[np.int64]:
        """Read-only ``(M, 2)`` timestamped edge endpoints."""
        return self._edges

    @property
    def timestamps(self) -> NDArray[np.float64]:
        """Read-only non-decreasing ``(M,)`` event timestamps."""
        return self._timestamps

    @property
    def event_attrs(self) -> Mapping[str, np.ndarray]:
        """Read-only mapping of per-event attribute arrays aligned with :attr:`edges`."""
        return self._event_attrs

    @property
    def directed(self) -> bool:
        """Whether events are directed arcs."""
        return self._directed

    @property
    def node_labels(self) -> NDArray[np.int64] | None:
        """Optional read-only ``(N,)`` static node community labels."""
        return self._node_labels

    @property
    def metadata(self) -> Mapping[str, Any]:
        """Read-only metadata mapping."""
        return self._metadata

    def slice_time(
        self,
        t_start: float | None = None,
        t_end: float | None = None,
    ) -> EventGraph:
        """Return events with timestamps in ``[t_start, t_end]``, preserving ``event_ids``."""
        start_val = _check_slice_bound("t_start", t_start)
        end_val = _check_slice_bound("t_end", t_end)
        lo = (
            0
            if start_val is None
            else int(np.searchsorted(self._timestamps, start_val, side="left"))
        )
        hi = (
            self.n_events
            if end_val is None
            else int(np.searchsorted(self._timestamps, end_val, side="right"))
        )
        hi = max(hi, lo)
        return _trusted_event_graph(
            n_nodes=self._n_nodes,
            event_ids=self._event_ids[lo:hi],
            edges=self._edges[lo:hi],
            timestamps=self._timestamps[lo:hi],
            event_attrs={k: v[lo:hi] for k, v in self._event_attrs.items()},
            directed=self._directed,
            node_labels=self._node_labels,
            metadata=self._metadata,
        )

    def _resolve_event_weights(
        self,
        aggregate: Literal["count", "binary", "sum_weight"],
        weight_attr: str | None,
    ) -> NDArray[np.float64] | None:
        if aggregate not in {"count", "binary", "sum_weight"}:
            msg = f"unknown aggregate {aggregate!r}; expected 'count', 'binary', or 'sum_weight'"
            raise ValueError(msg)
        if aggregate != "sum_weight":
            return None
        if weight_attr is None:
            msg = "aggregate='sum_weight' requires weight_attr=..."
            raise ValueError(msg)
        if weight_attr not in self._event_attrs:
            msg = f"event_attrs has no attribute {weight_attr!r}"
            raise KeyError(msg)
        return check_weights(self._event_attrs[weight_attr], self.n_events)

    def to_static_graph(
        self,
        *,
        aggregate: Literal["count", "binary", "sum_weight"] = "count",
        weight_attr: str | None = None,
    ) -> Graph:
        """Collapse the event stream into a static simple :class:`~plekton.Graph`."""
        w_ev = self._resolve_event_weights(aggregate, weight_attr)
        unique_edges, weights = _aggregate_edges(
            self._edges,
            aggregate=aggregate,
            weights_per_event=w_ev,
        )
        return trusted_graph(
            unique_edges,
            self._n_nodes,
            labels=self._node_labels,
            weights=weights,
            directed=self._directed,
        )

    def _window_range(
        self,
        stride: float,
        t_start: float | None,
        t_end: float | None,
    ) -> tuple[float, float]:
        """Return the checked ``[t0, t1]`` range, refused above ``MAX_SNAPSHOTS`` windows."""
        t0 = (
            float(self._timestamps[0])
            if t_start is None
            else _check_float_param("t_start", t_start)
        )
        t1 = float(self._timestamps[-1]) if t_end is None else _check_float_param("t_end", t_end)
        if t1 < t0:
            msg = f"invalid window range [{t0}, {t1}]"
            raise ValueError(msg)
        span = (t1 - t0) / stride
        if span > MAX_SNAPSHOTS:
            msg = (
                f"[{t0}, {t1}] holds about {span:.0f} windows of step {stride}, more than "
                f"MAX_SNAPSHOTS ({MAX_SNAPSHOTS}); use a larger step or a narrower t_start/t_end"
            )
            raise ValueError(msg)
        return t0, t1

    def to_snapshot_graph(
        self,
        window_size: float,
        *,
        step: float | None = None,
        aggregate: Literal["count", "binary", "sum_weight"] = "count",
        weight_attr: str | None = None,
        t_start: float | None = None,
        t_end: float | None = None,
    ) -> SnapshotGraph:
        """Aggregate events into sliding/tumbling windows as a :class:`SnapshotGraph`.

        At most ``MAX_SNAPSHOTS`` (1 000 000) windows: a longer range raises
        :class:`ValueError` before any window is built.
        """
        win = _check_float_param("window_size", window_size)
        if win <= 0.0:
            msg = f"window_size must be finite and > 0, got {window_size}"
            raise ValueError(msg)
        stride = win if step is None else _check_float_param("step", step)
        if stride <= 0.0:
            msg = f"step must be finite and > 0, got {step}"
            raise ValueError(msg)
        w_ev = self._resolve_event_weights(aggregate, weight_attr)

        if self.n_events == 0 and (t_start is None or t_end is None):
            return SnapshotGraph(
                np.empty((0, 2), dtype=np.int64),
                np.zeros(1, dtype=np.int64),
                np.empty(0, dtype=np.float64),
                n_nodes=self._n_nodes,
                weights=None if aggregate == "binary" else np.empty(0, dtype=np.float64),
                node_labels=self._node_labels,
                directed=self._directed,
            )

        t0, t1 = self._window_range(stride, t_start, t_end)

        tumbling = stride == win
        starts_t: list[float] = []
        edge_chunks: list[NDArray[np.int64]] = []
        weight_chunks: list[NDArray[np.float64]] = []
        offsets: list[int] = [0]

        k = 0
        while True:
            w_lo = t0 + k * stride
            if k > 0 and w_lo >= t1:
                break
            # For tumbling windows use exact next-window start `t0 + (k + 1) * stride`
            # so consecutive windows share bit-identical boundaries without float drift.
            next_lo = t0 + (k + 1) * stride
            w_hi = next_lo if tumbling else (w_lo + win)
            is_last = next_lo >= t1
            lo_idx = int(np.searchsorted(self._timestamps, w_lo, side="left"))
            if is_last and w_hi >= t1:
                # Cap at t1 so explicit t_end never leaks later events, while keeping t == t1.
                hi_idx = int(np.searchsorted(self._timestamps, t1, side="right"))
            else:
                hi_bound = min(w_hi, t1) if t_end is not None else w_hi
                hi_side: Literal["left", "right"] = (
                    "right" if (t_end is not None and w_hi >= t1) else "left"
                )
                hi_idx = int(np.searchsorted(self._timestamps, hi_bound, side=hi_side))
            hi_idx = max(hi_idx, lo_idx)
            sub_e = self._edges[lo_idx:hi_idx]
            sub_w = None if w_ev is None else w_ev[lo_idx:hi_idx]
            uniq_e, agg_w = _aggregate_edges(sub_e, aggregate=aggregate, weights_per_event=sub_w)
            starts_t.append(w_lo)
            edge_chunks.append(uniq_e)
            if agg_w is not None:
                weight_chunks.append(agg_w)
            offsets.append(offsets[-1] + int(uniq_e.shape[0]))
            k += 1

        all_edges = (
            np.concatenate(edge_chunks, axis=0) if edge_chunks else np.empty((0, 2), dtype=np.int64)
        )
        all_weights = (
            None
            if aggregate == "binary"
            else (
                np.concatenate(weight_chunks, axis=0)
                if weight_chunks
                else np.empty(0, dtype=np.float64)
            )
        )
        weights_out = (
            None if all_weights is None else np.ascontiguousarray(all_weights, dtype=np.float64)
        )
        return _trusted_snapshot_graph(
            n_nodes=self._n_nodes,
            edges=np.ascontiguousarray(all_edges, dtype=np.int64),
            offsets=np.asarray(offsets, dtype=np.int64),
            times=np.asarray(starts_t, dtype=np.float64),
            weights=weights_out,
            node_x=None,
            node_labels=self._node_labels,
            directed=self._directed,
            metadata={"window_size": win, "step": stride, "aggregate": aggregate},
        )

    def save_npz(self, path: str | Path, *, compressed: bool = True) -> Path:
        """Save to a deterministic ``.npz`` archive (``plekton.event-graph/v1``)."""
        arrays: dict[str, np.ndarray] = {
            "n_nodes": np.asarray(self._n_nodes, dtype=np.int64),
            "directed": np.asarray(self._directed, dtype=np.bool_),
            "event_ids": self._event_ids,
            "edges": self._edges,
            "timestamps": self._timestamps,
        }
        if self._node_labels is not None:
            arrays["node_labels"] = self._node_labels
        for key, val in self._event_attrs.items():
            arrays[f"event_attr__{key}"] = val
        meta = thaw_metadata(self._metadata)
        if meta:
            arrays["metadata_json"] = np.asarray(
                json.dumps(meta, sort_keys=True, allow_nan=False),
                dtype=str,
            )
        return write_npz(
            path,
            arrays,
            schema=EVENT_GRAPH_SCHEMA,
            version=_PKG_VERSION,
            compressed=compressed,
        )

    @classmethod
    def from_npz(cls, path: str | Path) -> EventGraph:
        """Load a ``plekton.event-graph/v1`` ``.npz`` archive."""
        with np.load(Path(path), allow_pickle=False) as archive:
            read_npz_schema(archive, EVENT_GRAPH_SCHEMA)
            n_nodes = int(archive["n_nodes"].item())
            directed = bool(archive["directed"].item())
            event_ids = np.asarray(archive["event_ids"], dtype=np.int64)
            edges = np.asarray(archive["edges"], dtype=np.int64)
            timestamps = np.asarray(archive["timestamps"], dtype=np.float64)
            node_labels = (
                np.asarray(archive["node_labels"], dtype=np.int64)
                if "node_labels" in archive
                else None
            )
            event_attrs = {
                k.removeprefix("event_attr__"): np.asarray(archive[k])
                for k in archive.files
                if k.startswith("event_attr__")
            }
            meta = _decode_metadata_json(archive, "metadata_json")
        return cls(
            edges,
            timestamps,
            n_nodes=n_nodes,
            event_ids=event_ids,
            event_attrs=event_attrs or None,
            directed=directed,
            node_labels=node_labels,
            metadata=meta,
        )

    def __repr__(self) -> str:
        """Return a compact summary of this :class:`EventGraph`."""
        return (
            f"EventGraph(n_nodes={self._n_nodes}, n_events={self.n_events}, "
            f"directed={self._directed})"
        )


def _trusted_event_graph(
    *,
    n_nodes: int,
    event_ids: NDArray[np.int64],
    edges: NDArray[np.int64],
    timestamps: NDArray[np.float64],
    event_attrs: Mapping[str, np.ndarray],
    directed: bool,
    node_labels: NDArray[np.int64] | None,
    metadata: Mapping[str, Any] | None,
) -> EventGraph:
    obj = EventGraph.__new__(EventGraph)
    object.__setattr__(obj, "_n_nodes", n_nodes)
    object.__setattr__(obj, "_event_ids", _ro_view(event_ids))
    object.__setattr__(obj, "_edges", _ro_view(edges))
    object.__setattr__(obj, "_timestamps", _ro_view(timestamps))
    object.__setattr__(
        obj,
        "_event_attrs",
        freeze_metadata({k: _ro_view(v) for k, v in event_attrs.items()}),
    )
    object.__setattr__(obj, "_directed", directed)
    object.__setattr__(
        obj,
        "_node_labels",
        None if node_labels is None else _ro_view(node_labels),
    )
    object.__setattr__(obj, "_metadata", freeze_metadata(metadata))
    return obj


# ─── View 3: SnapshotGraph ────────────────────────────────────────────────────


class _SnapshotSequence(Sequence[Graph]):
    """Lazy zero-copy sequence of per-step :class:`~plekton.Graph` views."""

    __slots__ = ("_owner",)

    def __init__(self, owner: SnapshotGraph) -> None:
        self._owner = owner

    def __len__(self) -> int:
        return self._owner.n_steps

    @overload
    def __getitem__(self, index: int) -> Graph: ...

    @overload
    def __getitem__(self, index: slice) -> list[Graph]: ...

    def __getitem__(self, index: int | slice) -> Graph | list[Graph]:
        if isinstance(index, slice):
            return [self._owner._snapshot_at(i) for i in range(*index.indices(len(self)))]  # noqa: SLF001 - tight helper pair
        return self._owner._snapshot_at(index)  # noqa: SLF001 - tight helper pair

    def __iter__(self) -> Iterator[Graph]:
        for i in range(len(self)):
            yield self._owner._snapshot_at(i)  # noqa: SLF001 - tight helper pair


def _validate_snapshot_slices(
    edges: NDArray[np.int64],
    offsets: NDArray[np.int64],
) -> None:
    """Verify every snapshot slice contains no duplicate edges."""
    for t in range(int(offsets.shape[0]) - 1):
        lo = int(offsets[t])
        hi = int(offsets[t + 1])
        if hi - lo < _NDIM_2:
            continue
        sub = edges[lo:hi]
        order = np.lexsort((sub[:, 1], sub[:, 0]))
        ordered = sub[order]
        if bool((ordered[1:] == ordered[:-1]).all(axis=1).any()):
            msg = f"snapshot {t} contains duplicate edges"
            raise ValueError(msg)


def _check_snapshot_node_x(
    node_x: npt.ArrayLike | None,
    n_steps: int,
    n_nodes: int,
) -> np.ndarray | None:
    if node_x is None:
        return None
    raw = _check_real_array("node_x", node_x)
    if raw.ndim != _NDIM_3 or raw.shape[0] != n_steps or raw.shape[1] != n_nodes:
        msg = f"node_x must have shape ({n_steps}, {n_nodes}, F), got {raw.shape}"
        raise ValueError(msg)
    if raw.shape[2] == 0:
        msg = "node_x feature dimension F must be >= 1"
        raise ValueError(msg)
    dtype = np.float32 if raw.dtype == np.float32 else np.float64
    out = np.ascontiguousarray(raw, dtype=dtype)
    if not np.isfinite(out).all():
        msg = "node_x must contain only finite values (no NaN or Inf)"
        raise ValueError(msg)
    return out


def _check_snapshot_labels(
    node_labels: npt.ArrayLike | None,
    n_steps: int,
    n_nodes: int,
) -> NDArray[np.int64] | None:
    if node_labels is None:
        return None
    arr = np.asarray(node_labels)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        msg = f"node_labels must hold integer values, got dtype {arr.dtype}"
        raise TypeError(msg)
    if arr.shape not in {(n_nodes,), (n_steps, n_nodes)}:
        msg = f"node_labels must have shape ({n_nodes},) or ({n_steps}, {n_nodes}), got {arr.shape}"
        raise ValueError(msg)
    out: NDArray[np.int64] = np.ascontiguousarray(arr, dtype=np.int64)
    if out.size and int(out.min()) < 0:
        msg = "node_labels must be non-negative"
        raise ValueError(msg)
    return out


class SnapshotGraph:
    """Compact zero-copy sequence of discrete graph snapshots (``edges`` + ``offsets``).

    Snapshot ``t`` slices ``edges[offsets[t]:offsets[t+1]]`` without copying via
    ``sg.snapshots[t]`` or ``sg[t]``.
    """

    __slots__ = (
        "_directed",
        "_edges",
        "_metadata",
        "_n_nodes",
        "_node_labels",
        "_node_x",
        "_offsets",
        "_times",
        "_weights",
    )

    _n_nodes: int
    _edges: NDArray[np.int64]
    _offsets: NDArray[np.int64]
    _times: NDArray[np.float64]
    _weights: NDArray[np.float64] | None
    _node_x: np.ndarray | None
    _node_labels: NDArray[np.int64] | None
    _directed: bool
    _metadata: Mapping[str, Any]

    def __init__(  # noqa: PLR0913 - compact CSR snapshot fields
        self,
        edges: npt.ArrayLike,
        offsets: npt.ArrayLike,
        times: npt.ArrayLike | None = None,
        *,
        n_nodes: int,
        weights: npt.ArrayLike | None = None,
        node_x: npt.ArrayLike | None = None,
        node_labels: npt.ArrayLike | None = None,
        directed: bool = False,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        """Create a :class:`SnapshotGraph` from CSR-packed ``edges``, ``offsets``, and ``times``."""
        n = _check_int_param("n_nodes", n_nodes, minimum=0)
        if not isinstance(directed, bool):
            msg = f"directed must be a bool, got {type(directed).__name__}"
            raise TypeError(msg)

        raw_off = np.asarray(offsets)
        if raw_off.dtype == np.bool_ or not np.issubdtype(raw_off.dtype, np.integer):
            msg = f"offsets must hold integer values, got dtype {raw_off.dtype}"
            raise TypeError(msg)
        if raw_off.ndim != 1 or raw_off.shape[0] < 1:
            msg = f"offsets must be 1D with length T + 1 >= 1, got shape {raw_off.shape}"
            raise ValueError(msg)
        off_arr: NDArray[np.int64] = np.ascontiguousarray(raw_off, dtype=np.int64)
        n_steps = int(off_arr.shape[0]) - 1
        edge_arr = _check_event_edges(edges, n, directed=directed)
        if int(off_arr[0]) != 0 or int(off_arr[-1]) != int(edge_arr.shape[0]):
            msg = (
                f"offsets must start at 0 and end at total edges ({edge_arr.shape[0]}), "
                f"got [{int(off_arr[0])}..{int(off_arr[-1])}]"
            )
            raise ValueError(msg)
        if n_steps >= 1 and bool((np.diff(off_arr) < 0).any()):
            msg = "offsets must be non-decreasing"
            raise ValueError(msg)
        _validate_snapshot_slices(edge_arr, off_arr)

        t_arr = _check_times(times, n_steps, strictly_increasing=True)
        w_arr = None if weights is None else check_weights(weights, int(edge_arr.shape[0]))
        x_arr = _check_snapshot_node_x(node_x, n_steps, n)
        lbl_arr = _check_snapshot_labels(node_labels, n_steps, n)

        object.__setattr__(self, "_n_nodes", n)
        object.__setattr__(self, "_edges", _ro(edge_arr))
        object.__setattr__(self, "_offsets", _ro(off_arr))
        object.__setattr__(self, "_times", _ro(t_arr))
        object.__setattr__(self, "_weights", None if w_arr is None else _ro(w_arr))
        object.__setattr__(self, "_node_x", None if x_arr is None else _ro(x_arr))
        object.__setattr__(self, "_node_labels", None if lbl_arr is None else _ro(lbl_arr))
        object.__setattr__(self, "_directed", directed)
        object.__setattr__(self, "_metadata", freeze_metadata(metadata))

    @classmethod
    def _from_trusted(  # noqa: PLR0913 - internal trusted CSR constructor
        cls,
        *,
        n_nodes: int,
        edges: NDArray[np.int64],
        offsets: NDArray[np.int64],
        times: NDArray[np.float64],
        weights: NDArray[np.float64] | None,
        node_x: np.ndarray | None,
        node_labels: NDArray[np.int64] | None,
        directed: bool,
        metadata: Mapping[str, Any] | None,
    ) -> SnapshotGraph:
        obj = cls.__new__(cls)
        object.__setattr__(obj, "_n_nodes", n_nodes)
        object.__setattr__(obj, "_edges", _ro_view(edges))
        object.__setattr__(obj, "_offsets", _ro_view(offsets))
        object.__setattr__(obj, "_times", _ro_view(times))
        object.__setattr__(obj, "_weights", None if weights is None else _ro_view(weights))
        object.__setattr__(obj, "_node_x", None if node_x is None else _ro_view(node_x))
        object.__setattr__(
            obj,
            "_node_labels",
            None if node_labels is None else _ro_view(node_labels),
        )
        object.__setattr__(obj, "_directed", directed)
        object.__setattr__(obj, "_metadata", freeze_metadata(metadata))
        return obj

    @property
    def n_nodes(self) -> int:
        """Number of nodes ``N``."""
        return self._n_nodes

    @property
    def n_steps(self) -> int:
        """Number of snapshots ``T``."""
        return int(self._times.shape[0])

    @property
    def total_edges(self) -> int:
        """Total edges stored across all snapshots ``E_total``."""
        return int(self._edges.shape[0])

    @property
    def times(self) -> NDArray[np.float64]:
        """Read-only strictly increasing ``(T,)`` snapshot timestamps."""
        return self._times

    @property
    def edges(self) -> NDArray[np.int64]:
        """Read-only concatenated ``(E_total, 2)`` snapshot edge buffer."""
        return self._edges

    @property
    def offsets(self) -> NDArray[np.int64]:
        """Read-only ``(T + 1,)`` CSR snapshot offsets."""
        return self._offsets

    @property
    def weights(self) -> NDArray[np.float64] | None:
        """Optional read-only ``(E_total,)`` positive edge weights."""
        return self._weights

    @property
    def node_x(self) -> np.ndarray | None:
        """Optional read-only ``(T, N, F)`` per-snapshot node features."""
        return self._node_x

    @property
    def node_labels(self) -> NDArray[np.int64] | None:
        """Optional read-only ``(N,)`` or ``(T, N)`` node community labels."""
        return self._node_labels

    @property
    def directed(self) -> bool:
        """Whether snapshot edges are directed arcs."""
        return self._directed

    @property
    def metadata(self) -> Mapping[str, Any]:
        """Read-only metadata mapping."""
        return self._metadata

    @property
    def snapshots(self) -> Sequence[Graph]:
        """Lazy zero-copy sequence of per-step :class:`~plekton.Graph` objects."""
        return _SnapshotSequence(self)

    def _snapshot_at(self, index: int) -> Graph:
        if isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer)):
            msg = f"snapshot index must be an integer, got {type(index).__name__}"
            raise TypeError(msg)
        t = int(index)
        if t < 0:
            t += self.n_steps
        if t < 0 or t >= self.n_steps:
            msg = f"snapshot index {index} out of range for {self.n_steps} snapshots"
            raise IndexError(msg)
        lo = int(self._offsets[t])
        hi = int(self._offsets[t + 1])
        lbl = (
            None
            if self._node_labels is None
            else (self._node_labels[t] if self._node_labels.ndim == _NDIM_2 else self._node_labels)
        )
        x = None if self._node_x is None else self._node_x[t]
        w = None if self._weights is None else self._weights[lo:hi]
        return trusted_graph(
            self._edges[lo:hi],
            self._n_nodes,
            labels=lbl,
            x=x,
            weights=w,
            directed=self._directed,
            metadata={"time": float(self._times[t]), "step": t},
        )

    def __len__(self) -> int:
        """Return the number of snapshots ``T``."""
        return self.n_steps

    @overload
    def __getitem__(self, index: int) -> Graph: ...

    @overload
    def __getitem__(self, index: slice) -> list[Graph]: ...

    def __getitem__(self, index: int | slice) -> Graph | list[Graph]:
        """Return snapshot ``t`` (zero-copy :class:`~plekton.Graph`) or a slice of snapshots."""
        if isinstance(index, slice):
            return [self._snapshot_at(i) for i in range(*index.indices(self.n_steps))]
        return self._snapshot_at(index)

    def to_event_graph(self) -> EventGraph:
        """Convert each snapshot edge at step ``t`` into a timestamped event at ``times[t]``.

        An :class:`EventGraph` holds one label per node and no node features, so
        ``node_x`` and labels that change from step to step are dropped, with a
        :class:`UserWarning`; labels that never change are kept.
        """
        counts = np.diff(self._offsets)
        timestamps = np.repeat(self._times, counts)
        event_ids = np.arange(self.total_edges, dtype=np.int64)
        event_attrs: dict[str, np.ndarray] = {}
        if self._weights is not None:
            event_attrs["weight"] = self._weights
        static_labels: NDArray[np.int64] | None = None
        dropped = ["node_x"] if self._node_x is not None and self.n_steps > 0 else []
        if self._node_labels is not None:
            if self._node_labels.ndim == 1:
                static_labels = self._node_labels
            elif self.n_steps > 0 and bool((self._node_labels == self._node_labels[0]).all()):
                static_labels = self._node_labels[0]
            elif self.n_steps > 0:
                dropped.append("node_labels (they change over time)")
        if dropped:
            msg = (
                f"to_event_graph drops {' and '.join(dropped)}: an EventGraph holds one "
                "label per node and no node features"
            )
            warnings.warn(msg, UserWarning, stacklevel=2)
        return _trusted_event_graph(
            n_nodes=self._n_nodes,
            event_ids=event_ids,
            edges=self._edges,
            timestamps=np.ascontiguousarray(timestamps, dtype=np.float64),
            event_attrs=event_attrs,
            directed=self._directed,
            node_labels=static_labels,
            metadata=self._metadata,
        )

    def save_npz(self, path: str | Path, *, compressed: bool = True) -> Path:
        """Save to a deterministic ``.npz`` archive (``plekton.snapshot-graph/v1``)."""
        arrays: dict[str, np.ndarray] = {
            "n_nodes": np.asarray(self._n_nodes, dtype=np.int64),
            "directed": np.asarray(self._directed, dtype=np.bool_),
            "times": self._times,
            "edges": self._edges,
            "offsets": self._offsets,
        }
        if self._weights is not None:
            arrays["weights"] = self._weights
        if self._node_x is not None:
            arrays["node_x"] = self._node_x
        if self._node_labels is not None:
            arrays["node_labels"] = self._node_labels
        meta = thaw_metadata(self._metadata)
        if meta:
            arrays["metadata_json"] = np.asarray(
                json.dumps(meta, sort_keys=True, allow_nan=False),
                dtype=str,
            )
        return write_npz(
            path,
            arrays,
            schema=SNAPSHOT_GRAPH_SCHEMA,
            version=_PKG_VERSION,
            compressed=compressed,
        )

    @classmethod
    def from_npz(cls, path: str | Path) -> SnapshotGraph:
        """Load a ``plekton.snapshot-graph/v1`` ``.npz`` archive."""
        with np.load(Path(path), allow_pickle=False) as archive:
            read_npz_schema(archive, SNAPSHOT_GRAPH_SCHEMA)
            n_nodes = int(archive["n_nodes"].item())
            directed = bool(archive["directed"].item())
            times = np.asarray(archive["times"], dtype=np.float64)
            edges = np.asarray(archive["edges"], dtype=np.int64)
            offsets = np.asarray(archive["offsets"], dtype=np.int64)
            weights = (
                np.asarray(archive["weights"], dtype=np.float64) if "weights" in archive else None
            )
            node_x = np.asarray(archive["node_x"]) if "node_x" in archive else None
            node_labels = (
                np.asarray(archive["node_labels"], dtype=np.int64)
                if "node_labels" in archive
                else None
            )
            meta = _decode_metadata_json(archive, "metadata_json")
        return cls(
            edges,
            offsets,
            times,
            n_nodes=n_nodes,
            weights=weights,
            node_x=node_x,
            node_labels=node_labels,
            directed=directed,
            metadata=meta,
        )

    def __repr__(self) -> str:
        """Return a compact summary of this :class:`SnapshotGraph`."""
        return (
            f"SnapshotGraph(n_nodes={self._n_nodes}, n_steps={self.n_steps}, "
            f"total_edges={self.total_edges}, directed={self._directed})"
        )


def _trusted_snapshot_graph(  # noqa: PLR0913 - mirrors SnapshotGraph stored fields
    *,
    n_nodes: int,
    edges: NDArray[np.int64],
    offsets: NDArray[np.int64],
    times: NDArray[np.float64],
    weights: NDArray[np.float64] | None,
    node_x: np.ndarray | None,
    node_labels: NDArray[np.int64] | None,
    directed: bool,
    metadata: Mapping[str, Any] | None,
) -> SnapshotGraph:
    obj = SnapshotGraph.__new__(SnapshotGraph)
    object.__setattr__(obj, "_n_nodes", n_nodes)
    object.__setattr__(obj, "_edges", _ro_view(edges))
    object.__setattr__(obj, "_offsets", _ro_view(offsets))
    object.__setattr__(obj, "_times", _ro_view(times))
    object.__setattr__(obj, "_weights", None if weights is None else _ro_view(weights))
    object.__setattr__(obj, "_node_x", None if node_x is None else _ro_view(node_x))
    object.__setattr__(
        obj,
        "_node_labels",
        None if node_labels is None else _ro_view(node_labels),
    )
    object.__setattr__(obj, "_directed", directed)
    object.__setattr__(obj, "_metadata", freeze_metadata(metadata))
    return obj


# ─── Deterministic Temporal Generators ────────────────────────────────────────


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
    steps = _check_int_param("n_steps", n_steps, minimum=1)
    d = _check_int_param("n_dims", n_dims, minimum=1)
    c_val = _check_float_param("coupling", coupling)
    p_val = _check_float_param("persistence", persistence)
    n_val = _check_float_param("noise_std", noise_std)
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


def generate_temporal_events(  # noqa: PLR0913 - ADN + Hawkes point-process parameters
    n_nodes: int,
    n_communities: int,
    duration: float,
    *,
    rate: float = 1.0,
    homophily: float = 0.8,
    burstiness: float = 0.0,
    activity_exponent: float | None = None,
    hawkes_decay: float | None = None,
    directed: bool = False,
    seed: int | None = None,
) -> EventGraph:
    """Generate a continuous-time ADN + Hawkes blockmodel event stream.

    Combines a heterogeneous activity-driven network (Perra et al., *Sci. Rep.*
    2012, https://doi.org/10.1038/srep00469) with an exact univariate
    exponential-kernel Hawkes process (Hawkes, *Biometrika* 1971,
    https://doi.org/10.1093/biomet/58.1.83) simulated via Ogata's modified
    thinning (Ogata, *IEEE Trans. Inf. Theory* 1981,
    https://doi.org/10.1109/TIT.1981.1056305):

    - ``activity_exponent`` (``None`` or ``> 2.0``): draws per-node stationary
      activities from ``Pareto(1, gamma - 1)`` normalised to exact mean ``rate``.
    - ``burstiness`` (``eta in [0, 1)``): exact Hawkes branching ratio
      ``eta = alpha / beta`` (``0.0`` reduces to homogeneous Poisson; for
      ``eta > 0``, stationary Fano factor is ``1 / (1 - eta)^2``).
    - ``hawkes_decay`` (``beta > 0``): exponential kernel decay rate (defaults
      to ``10.0 * rate``).
    """
    n = _check_int_param("n_nodes", n_nodes, minimum=2)
    k = _check_int_param("n_communities", n_communities, minimum=1)
    dur = _check_float_param("duration", duration)
    r_val = _check_float_param("rate", rate)
    h_val = _check_float_param("homophily", homophily)
    b_val = _check_float_param("burstiness", burstiness)
    act_exp = (
        None
        if activity_exponent is None
        else _check_float_param("activity_exponent", activity_exponent)
    )
    decay = None if hawkes_decay is None else _check_float_param("hawkes_decay", hawkes_decay)
    if not isinstance(directed, bool):
        msg = f"directed must be a bool, got {type(directed).__name__}"
        raise TypeError(msg)
    resolved = resolve_seed(seed)
    eids, edges, timestamps, node_labels = _ext.generate_temporal_events(
        n,
        k,
        dur,
        r_val,
        h_val,
        b_val,
        act_exp,
        decay,
        directed,
        resolved,
    )
    return _trusted_event_graph(
        n_nodes=n,
        event_ids=eids,
        edges=edges,
        timestamps=timestamps,
        event_attrs={},
        directed=directed,
        node_labels=node_labels,
        metadata={
            "model": "temporal_events",
            "n_communities": k,
            "duration": dur,
            "rate": r_val,
            "homophily": h_val,
            "burstiness": b_val,
            "activity_exponent": act_exp,
            "hawkes_decay": decay,
            "seed": resolved,
        },
    )


def generate_temporal_snapshots(
    n_nodes: int,
    n_communities: int,
    n_steps: int,
    *,
    p_in: float,
    p_out: float,
    p_stay: float = 0.9,
    label_switch_prob: float = 0.0,
    seed: int | None = None,
) -> SnapshotGraph:
    """Generate a Markovian formation-dissolution dynamic SBM snapshot sequence.

    Maintains stationary block densities ``(p_in, p_out)`` under edge persistence
    ``p_stay in [0, 1]`` with optional node community drift ``label_switch_prob``:
    when a node switches community, the pairs whose block type changed are
    re-coupled to their new density (an edge survives with ``p_new / p_old`` when
    the density drops; a pair gains an edge with ``(p_new - p_old) / (1 - p_old)``
    when it rises). Deterministic per ``seed``.
    """
    n = _check_int_param("n_nodes", n_nodes, minimum=1)
    k = _check_int_param("n_communities", n_communities, minimum=1)
    steps = _check_int_param("n_steps", n_steps, minimum=1)
    pin = _check_float_param("p_in", p_in)
    pout = _check_float_param("p_out", p_out)
    pstay = _check_float_param("p_stay", p_stay)
    pswitch = _check_float_param("label_switch_prob", label_switch_prob)
    resolved = resolve_seed(seed)
    times, edges, offsets, labels_per_step = _ext.generate_temporal_snapshots(
        n,
        k,
        steps,
        pin,
        pout,
        pstay,
        pswitch,
        resolved,
    )
    return _trusted_snapshot_graph(
        n_nodes=n,
        edges=edges,
        offsets=offsets,
        times=times,
        weights=None,
        node_x=None,
        node_labels=labels_per_step,
        directed=False,
        metadata={
            "model": "temporal_snapshots",
            "n_communities": k,
            "p_in": pin,
            "p_out": pout,
            "p_stay": pstay,
            "label_switch_prob": pswitch,
            "seed": resolved,
        },
    )


# ─── Temporal Estimation & Fit-to-Generate Bridges ────────────────────────────

_MIN_STEPS_FOR_DYNAMICS = 2
_MIN_NODES_TEMPORAL = 2
_MIN_EVENTS_FOR_ADN = 20
_OLS_DET_EPS = 1e-12
_LOG_TAIL_EPS = 1e-6
_ADN_MAX_GAMMA = 8.0


def _weighted_neighbor_means(graph: Graph, x_prev: np.ndarray) -> np.ndarray:
    """Compute weighted incoming neighbour averages ``M(t)`` matching the Rust AR core."""
    n_nodes = graph.n_nodes
    means = np.zeros_like(x_prev, dtype=np.float64)
    if graph.n_edges == 0:
        return means
    u = graph.edges[:, 0]
    v = graph.edges[:, 1]
    w = (
        np.ones(graph.n_edges, dtype=np.float64)
        if graph.weights is None
        else np.asarray(graph.weights, dtype=np.float64)
    )
    deg = np.zeros(n_nodes, dtype=np.float64)
    w_exp = w[:, None, None]
    np.add.at(means, v, w_exp * x_prev[u])
    np.add.at(deg, v, w)
    if not graph.directed:
        np.add.at(means, u, w_exp * x_prev[v])
        np.add.at(deg, u, w)
    pos = deg > 0.0
    means[pos] /= deg[pos, None, None]
    return means


def fit_coupled_signals(signal_graph: SignalGraph) -> dict[str, Any]:
    """Estimate graph-coupled AR parameters ``(persistence, coupling, noise_std)`` via OLS.

    Fits ``X(t+1) = persistence * X(t) + coupling * M(t) + noise_std * eps`` in
    closed form on ``signal_graph``. Pass the returned dictionary to
    :func:`generate_coupled_signals_from_fit` (with either the original graph or
    a synthetic BTER/DC-SBM clone) to synthesise a matching :class:`SignalGraph`.
    """
    if not isinstance(signal_graph, SignalGraph):
        msg = f"fit_coupled_signals expects a SignalGraph, got {type(signal_graph).__name__}"
        raise TypeError(msg)
    if signal_graph.n_steps < _MIN_STEPS_FOR_DYNAMICS:
        msg = f"fit_coupled_signals requires n_steps >= 2, got {signal_graph.n_steps}"
        raise ValueError(msg)

    x_prev = np.asarray(signal_graph.signals[:, :-1, :], dtype=np.float64)
    y_next = np.asarray(signal_graph.signals[:, 1:, :], dtype=np.float64)
    m_prev = _weighted_neighbor_means(signal_graph.graph, x_prev)

    a1 = x_prev.ravel()
    a2 = m_prev.ravel()
    y = y_next.ravel()

    s11 = float(np.dot(a1, a1))
    s12 = float(np.dot(a1, a2))
    s22 = float(np.dot(a2, a2))
    r1 = float(np.dot(a1, y))
    r2 = float(np.dot(a2, y))
    det = s11 * s22 - s12 * s12

    if det > _OLS_DET_EPS:
        persistence = (s22 * r1 - s12 * r2) / det
        coupling = (-s12 * r1 + s11 * r2) / det
    elif s11 > _OLS_DET_EPS:
        persistence = r1 / s11
        coupling = 0.0
    else:
        persistence = 0.0
        coupling = 0.0

    pred = persistence * a1 + coupling * a2
    resid = y - pred
    noise_std = float(np.sqrt(max(0.0, float(np.mean(resid * resid)))))
    ss_tot = float(np.sum((y - float(np.mean(y))) ** 2))
    r2_score: float | None = (
        float(1.0 - float(np.sum(resid * resid)) / ss_tot) if ss_tot > _OLS_DET_EPS else None
    )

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
    graph), Hawkes ``(burstiness, hawkes_decay)`` via exact ``O(M)`` Ogata
    maximum likelihood with BIC selection against Poisson, and Perra ADN
    ``activity_exponent`` when per-node activity is overdispersed.

    An undirected event does not say which end started it: each event counts
    for its two ends in proportion to their current intensities (filtered
    forward in time, targets assumed drawn symmetrically), an approximation of
    the exact likelihood the directed case uses.
    """
    if not isinstance(event_graph, EventGraph):
        msg = f"fit_temporal_events expects an EventGraph, got {type(event_graph).__name__}"
        raise TypeError(msg)
    if event_graph.n_nodes < _MIN_NODES_TEMPORAL:
        msg = f"fit_temporal_events requires n_nodes >= 2, got {event_graph.n_nodes}"
        raise ValueError(msg)

    resolved_seed = resolve_seed(seed)
    labels, provenance, used_seed = _resolve_event_labels(event_graph, resolved_seed)
    n_comms = max(1, min(event_graph.n_nodes, int(np.unique(labels).size)))

    if event_graph.n_events == 0:
        return {
            "n_nodes": event_graph.n_nodes,
            "n_communities": n_comms,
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
    duration = span if span > 0.0 else max(float(ts[-1]), 1.0)
    rate = float(event_graph.n_events) / (float(event_graph.n_nodes) * duration)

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
        # Undirected canonical edges (u < v) hide the initiator: the fit weighs, for
        # each event, the probability that either end started it.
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
            0.0, inc_counts - float(event_graph.n_events) / event_graph.n_nodes
        )

    activity_exponent = _estimate_adn_exponent(node_counts, burstiness=burstiness)

    return {
        "n_nodes": event_graph.n_nodes,
        "n_communities": n_comms,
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
    """Generate a synthetic :class:`EventGraph` from :func:`fit_temporal_events` output."""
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
    return generate_temporal_events(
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
    )


def _snapshot_edge_set(snapshot_graph: SnapshotGraph, step: int) -> set[tuple[int, int]]:
    s = int(snapshot_graph.offsets[step])
    e = int(snapshot_graph.offsets[step + 1])
    rows = snapshot_graph.edges[s:e]
    return {(int(u), int(v)) for u, v in rows.tolist()}


def _resolve_snapshot_labels(
    snapshot_graph: SnapshotGraph,
    seed: int | None,
) -> tuple[np.ndarray, str, int | None]:
    n = snapshot_graph.n_nodes
    t_steps = snapshot_graph.n_steps
    if snapshot_graph.node_labels is not None:
        declared = np.asarray(snapshot_graph.node_labels, dtype=np.int64)
        if declared.ndim == 1:  # static labels hold at every step
            declared = np.broadcast_to(declared[None, :], (t_steps, n)).copy()
        return declared, "declared", None
    used_seed = resolve_seed(seed)
    if snapshot_graph.total_edges > 0:
        union_edges = np.unique(snapshot_graph.edges, axis=0)
        detected, _ = _fit.label_propagation(union_edges, n_nodes=n, seed=used_seed)
        base_labels = np.asarray(detected, dtype=np.int64)
    else:
        base_labels = np.zeros(n, dtype=np.int64)
    return np.broadcast_to(base_labels[None, :], (t_steps, n)).copy(), "detected", used_seed


def _snapshot_block_densities(
    snapshot_graph: SnapshotGraph,
    labels_per_step: np.ndarray,
) -> tuple[float, float]:
    n = snapshot_graph.n_nodes
    total_pairs_per_step = n * (n - 1) // 2
    intra_edges = 0
    inter_edges = 0
    intra_pairs = 0
    inter_pairs = 0
    for t in range(snapshot_graph.n_steps):
        lbl = labels_per_step[t]
        _, counts = np.unique(lbl, return_counts=True)
        step_intra_pairs = int(np.sum(counts * (counts - 1) // 2))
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
    to their new block density. When ``node_labels`` is absent, detects a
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
    labels_per_step, provenance, used_seed = _resolve_snapshot_labels(snapshot_graph, seed)
    n_comms = max(1, min(n, int(np.unique(labels_per_step).size)))
    p_in, p_out = _snapshot_block_densities(snapshot_graph, labels_per_step)

    kept_total = 0
    prev_total = 0
    if t_steps >= _MIN_STEPS_FOR_DYNAMICS:
        prev_set = _snapshot_edge_set(snapshot_graph, 0)
        for t in range(1, t_steps):
            curr_set = _snapshot_edge_set(snapshot_graph, t)
            stays = labels_per_step[t - 1] == labels_per_step[t]
            settled = {e for e in prev_set if stays[e[0]] and stays[e[1]]}
            kept_total += len(settled & curr_set)
            prev_total += len(settled)
            prev_set = curr_set
    p_stay = float(np.clip(kept_total / prev_total, 0.0, 1.0)) if prev_total > 0 else 0.0

    if t_steps >= _MIN_STEPS_FOR_DYNAMICS and snapshot_graph.node_labels is not None:
        switches = int(np.sum(labels_per_step[1:] != labels_per_step[:-1]))
        label_switch_prob = float(np.clip(switches / ((t_steps - 1) * n), 0.0, 1.0))
    else:
        label_switch_prob = 0.0

    return {
        "n_nodes": n,
        "n_communities": n_comms,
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
    """Generate a synthetic :class:`SnapshotGraph` from :func:`fit_temporal_snapshots` output."""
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
    return generate_temporal_snapshots(
        fitted["n_nodes"],
        fitted["n_communities"],
        steps,
        p_in=fitted["p_in"],
        p_out=fitted["p_out"],
        p_stay=fitted["p_stay"],
        label_switch_prob=float(fitted.get("label_switch_prob", 0.0)),
        seed=seed,
    )
