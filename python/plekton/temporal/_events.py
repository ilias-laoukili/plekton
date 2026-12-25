# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ilias Laoukili
"""View 2: :class:`EventGraph` and :func:`generate_temporal_events`."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from plekton._graph import Graph, check_weights, freeze_metadata, thaw_metadata, trusted_graph
from plekton._npz import read_npz_schema, write_npz
from plekton._plekton import MAX_SNAPSHOTS
from plekton._plekton import temporal as _ext
from plekton._seed import resolve_seed
from plekton._validate import (
    PKG_VERSION,
    check_attr_name,
    check_float,
    check_int,
    check_uint64_fits_int64,
    decode_metadata_json,
    read_npz_bool_scalar,
    read_npz_int_scalar,
    read_npz_required,
    readonly_view,
)
from plekton.temporal._common import (
    EVENT_GRAPH_SCHEMA,
    NDIM_2,
    aggregate_edges,
    check_event_edges,
    check_node_labels_1d,
    check_slice_bound,
    check_times,
    reject_mutation,
    ro_store,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Mapping

    import numpy.typing as npt
    from numpy.typing import NDArray

    from plekton.temporal._snapshots import SnapshotGraph


def _check_event_ids(event_ids: npt.ArrayLike | None, n_events: int) -> NDArray[np.int64]:
    if event_ids is None:
        return np.arange(n_events, dtype=np.int64)
    raw_ids = np.asarray(event_ids)
    if (
        raw_ids.ndim == 1
        and raw_ids.size == 0
        and n_events == 0
        and not isinstance(event_ids, np.ndarray)
    ):
        return np.empty(0, dtype=np.int64)
    if raw_ids.dtype == np.bool_ or not np.issubdtype(raw_ids.dtype, np.integer):
        msg = f"event_ids must hold integer values, got dtype {raw_ids.dtype}"
        raise TypeError(msg)
    if raw_ids.shape != (n_events,):
        msg = f"event_ids must have shape ({n_events},), got {raw_ids.shape}"
        raise ValueError(msg)
    check_uint64_fits_int64(raw_ids, "event_ids")
    eid_arr: NDArray[np.int64] = np.ascontiguousarray(raw_ids, dtype=np.int64)
    if n_events >= NDIM_2 and np.unique(eid_arr).shape[0] != n_events:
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
        safe_key = check_attr_name(key, kind="event_attrs")
        a = np.ascontiguousarray(val)
        if a.dtype == np.object_:
            msg = f"event_attrs[{safe_key!r}] cannot use dtype=object"
            raise TypeError(msg)
        if a.ndim == 0 or a.shape[0] != n_events:
            msg = f"event_attrs[{safe_key!r}] must have leading dim {n_events}, got {a.shape}"
            raise ValueError(msg)
        attrs[safe_key] = ro_store(a, val)
    return attrs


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
        n = check_int("n_nodes", n_nodes, minimum=0)
        if not isinstance(directed, bool):
            msg = f"directed must be a bool, got {type(directed).__name__}"
            raise TypeError(msg)
        edge_arr = check_event_edges(edges, n, directed=directed)
        n_events = int(edge_arr.shape[0])
        ts_arr = check_times(timestamps, n_events, strictly_increasing=False, name="timestamps")
        eid_arr = _check_event_ids(event_ids, n_events)
        attrs = _check_event_attrs(event_attrs, n_events)
        lbl_arr = check_node_labels_1d(node_labels, n)

        object.__setattr__(self, "_n_nodes", n)
        object.__setattr__(self, "_event_ids", ro_store(eid_arr, event_ids))
        object.__setattr__(self, "_edges", ro_store(edge_arr, edges))
        object.__setattr__(self, "_timestamps", ro_store(ts_arr, timestamps))
        object.__setattr__(self, "_event_attrs", freeze_metadata(attrs))
        object.__setattr__(self, "_directed", directed)
        object.__setattr__(
            self,
            "_node_labels",
            None if lbl_arr is None else ro_store(lbl_arr, node_labels),
        )
        object.__setattr__(self, "_metadata", freeze_metadata(metadata))

    def __setattr__(self, name: str, value: object) -> None:
        """Refuse attribute assignment on immutable :class:`EventGraph`."""
        reject_mutation("EventGraph", name)

    def __delattr__(self, name: str) -> None:
        """Refuse attribute deletion on immutable :class:`EventGraph`."""
        reject_mutation("EventGraph", name)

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
        start_val = check_slice_bound("t_start", t_start)
        end_val = check_slice_bound("t_end", t_end)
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
        unique_edges, weights = aggregate_edges(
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
        *,
        closed: bool,
    ) -> tuple[float, float]:
        """Return the checked ``[t0, t1]`` range, refused above ``MAX_SNAPSHOTS`` windows."""
        t0 = float(self._timestamps[0]) if t_start is None else check_float("t_start", t_start)
        t1 = float(self._timestamps[-1]) if t_end is None else check_float("t_end", t_end)
        if t1 < t0:
            msg = f"invalid window range [{t0}, {t1}]"
            raise ValueError(msg)
        if t1 > t0 and (t0 + stride <= t0 or t1 - stride >= t1):
            msg = (
                f"step ({stride}) is below float64 precision at timestamp magnitude "
                f"[{t0}, {t1}]; shift timestamps to a smaller origin or use a larger step"
            )
            raise ValueError(msg)
        # Unless the range is closed, one more window starts at or before its end.
        span = (t1 - t0) / stride
        n_windows = span if closed else np.floor(span) + 1
        if n_windows > MAX_SNAPSHOTS:
            msg = (
                f"[{t0}, {t1}] holds about {n_windows:.0f} windows of step {stride}, more than "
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

        Windows are ``[start, start + window_size)``, with a start every ``step`` from
        ``t_start`` (default: first event) up to the last event. A given ``t_end`` closes the
        range: windows that reach it also hold an event exactly at ``t_end``, and no window
        starts there unless ``step > window_size``. To cut the observed span into equal parts,
        pass ``t_end=timestamps[-1]``.

        At most ``MAX_SNAPSHOTS`` (1 000 000) windows: a longer range raises
        :class:`ValueError` before any window is built.
        """
        from plekton.temporal._snapshots import (  # noqa: PLC0415 - avoids circular import
            SnapshotGraph,
            _trusted_snapshot_graph,
        )

        win = check_float("window_size", window_size)
        if win <= 0.0:
            msg = f"window_size must be finite and > 0, got {window_size}"
            raise ValueError(msg)
        stride = win if step is None else check_float("step", step)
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

        closed = t_end is not None and win >= stride
        t0, t1 = self._window_range(stride, t_start, t_end, closed=closed)

        tumbling = stride == win
        starts_t: list[float] = []
        edge_chunks: list[NDArray[np.int64]] = []
        weight_chunks: list[NDArray[np.float64]] = []
        offsets: list[int] = [0]

        # Rounding error of an edge, and no more: events just before an edge must not move.
        tol = min(1e-3 * stride, 2.0 * math.ulp(max(abs(t0), abs(t1), t1 - t0, stride)))
        k = 0
        while True:
            w_lo = t0 + k * stride
            if k > 0 and (w_lo >= t1 - tol if closed else w_lo > t1 + tol):
                break
            if starts_t and w_lo <= starts_t[-1]:
                msg = (
                    f"step ({stride}) lost float64 precision at window {k} (w_lo={w_lo}); "
                    "shift timestamps to a smaller origin or use a larger step"
                )
                raise ValueError(msg)
            next_lo = t0 + (k + 1) * stride
            w_hi = next_lo if tumbling else (w_lo + win)
            # An event within rounding distance of an edge belongs to the window starting there.
            lo_idx = int(np.searchsorted(self._timestamps, max(w_lo - tol, t0), side="left"))
            if t_end is not None and w_hi >= t1 - tol:
                hi_idx = int(np.searchsorted(self._timestamps, t1, side="right"))
            else:
                hi_idx = int(np.searchsorted(self._timestamps, w_hi - tol, side="left"))
            hi_idx = max(hi_idx, lo_idx)
            sub_e = self._edges[lo_idx:hi_idx]
            sub_w = None if w_ev is None else w_ev[lo_idx:hi_idx]
            uniq_e, agg_w = aggregate_edges(sub_e, aggregate=aggregate, weights_per_event=sub_w)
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
            version=PKG_VERSION,
            compressed=compressed,
        )

    @classmethod
    def from_npz(cls, path: str | Path) -> EventGraph:
        """Load a ``plekton.event-graph/v1`` ``.npz`` archive."""
        with np.load(Path(path), allow_pickle=False) as archive:
            read_npz_schema(archive, EVENT_GRAPH_SCHEMA)
            n_nodes = read_npz_int_scalar(archive, "n_nodes")
            directed = read_npz_bool_scalar(archive, "directed")
            event_ids = read_npz_required(archive, "event_ids")
            edges = read_npz_required(archive, "edges")
            timestamps = read_npz_required(archive, "timestamps")
            node_labels = np.asarray(archive["node_labels"]) if "node_labels" in archive else None
            event_attrs = {
                k.removeprefix("event_attr__"): np.asarray(archive[k])
                for k in archive.files
                if k.startswith("event_attr__")
            }
            meta = decode_metadata_json(archive, "metadata_json")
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
    object.__setattr__(obj, "_event_ids", readonly_view(event_ids))
    object.__setattr__(obj, "_edges", readonly_view(edges))
    object.__setattr__(obj, "_timestamps", readonly_view(timestamps))
    object.__setattr__(
        obj,
        "_event_attrs",
        freeze_metadata({k: readonly_view(v) for k, v in event_attrs.items()}),
    )
    object.__setattr__(obj, "_directed", directed)
    object.__setattr__(
        obj,
        "_node_labels",
        None if node_labels is None else readonly_view(node_labels),
    )
    object.__setattr__(obj, "_metadata", freeze_metadata(metadata))
    return obj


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
    2012, https://doi.org/10.1038/srep00469) with a univariate
    exponential-kernel Hawkes process (Hawkes, *Biometrika* 1971,
    https://doi.org/10.1093/biomet/58.1.83) simulated via Ogata's modified
    thinning (Ogata, *IEEE Trans. Inf. Theory* 1981,
    https://doi.org/10.1109/TIT.1981.1056305):

    - ``activity_exponent`` (``None`` or ``> 2.0``): draws per-node stationary
      activities from ``Pareto(1, gamma - 1)`` normalised to exact mean ``rate``.
    - ``burstiness`` (``eta in [0, 1)``): Hawkes branching ratio
      ``eta = alpha / beta`` (``0.0`` reduces to homogeneous Poisson; for
      ``eta > 0`` the starting excitation is drawn from a Gamma approximation of
      its stationary law: the mean rate is ``rate`` from time 0 and the count
      Fano factor tends to ``1 / (1 - eta)^2``).
    - ``hawkes_decay`` (``beta > 0``): exponential kernel decay rate (defaults
      to ``10.0 * rate``).

    Communities have equal sizes (to one node).
    """
    return _generate_events(
        n_nodes,
        n_communities,
        duration,
        rate=rate,
        homophily=homophily,
        burstiness=burstiness,
        activity_exponent=activity_exponent,
        hawkes_decay=hawkes_decay,
        directed=directed,
        seed=seed,
    )


def _generate_events(  # noqa: PLR0913 - generate_temporal_events plus the group sizes
    n_nodes: int,
    n_communities: int,
    duration: float,
    *,
    rate: float,
    homophily: float,
    burstiness: float,
    activity_exponent: float | None,
    hawkes_decay: float | None,
    directed: bool,
    seed: int | None,
    block_sizes: list[int] | None = None,
) -> EventGraph:
    """Generate events on groups of ``block_sizes``, or on equal groups when ``None``."""
    n = check_int("n_nodes", n_nodes, minimum=2)
    k = check_int("n_communities", n_communities, minimum=1)
    dur = check_float("duration", duration)
    r_val = check_float("rate", rate)
    h_val = check_float("homophily", homophily)
    b_val = check_float("burstiness", burstiness)
    act_exp = (
        None if activity_exponent is None else check_float("activity_exponent", activity_exponent)
    )
    decay = None if hawkes_decay is None else check_float("hawkes_decay", hawkes_decay)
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
        block_sizes,
    )
    metadata: dict[str, Any] = {
        "model": "temporal_events",
        "n_communities": k,
        "duration": dur,
        "rate": r_val,
        "homophily": h_val,
        "burstiness": b_val,
        "activity_exponent": act_exp,
        "hawkes_decay": decay,
        "seed": resolved,
    }
    if block_sizes is not None:
        metadata["block_sizes"] = block_sizes
    return _trusted_event_graph(
        n_nodes=n,
        event_ids=eids,
        edges=edges,
        timestamps=timestamps,
        event_attrs={},
        directed=directed,
        node_labels=node_labels,
        metadata=metadata,
    )
