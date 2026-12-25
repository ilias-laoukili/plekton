# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ilias Laoukili
"""View 3: :class:`SnapshotGraph` and :func:`generate_temporal_snapshots`."""

from __future__ import annotations

import json
import warnings
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, overload

import numpy as np

from plekton._graph import Graph, check_weights, freeze_metadata, thaw_metadata, trusted_graph
from plekton._npz import read_npz_schema, write_npz
from plekton._plekton import temporal as _ext
from plekton._seed import resolve_seed
from plekton._validate import (
    PKG_VERSION,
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
    NDIM_2,
    NDIM_3,
    SNAPSHOT_GRAPH_SCHEMA,
    check_event_edges,
    check_real_array,
    check_times,
    reject_mutation,
    ro_store,
)
from plekton.temporal._events import EventGraph, _trusted_event_graph

if TYPE_CHECKING:  # pragma: no cover - typing only
    import numpy.typing as npt
    from numpy.typing import NDArray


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
        if hi - lo < NDIM_2:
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
    raw = check_real_array("node_x", node_x)
    if raw.ndim != NDIM_3 or raw.shape[0] != n_steps or raw.shape[1] != n_nodes:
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
    check_uint64_fits_int64(arr, "node_labels")
    out: NDArray[np.int64] = np.ascontiguousarray(arr, dtype=np.int64)
    if out.size and int(np.min(out)) < 0:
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
        n = check_int("n_nodes", n_nodes, minimum=0)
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
        check_uint64_fits_int64(raw_off, "offsets")
        off_arr: NDArray[np.int64] = np.ascontiguousarray(raw_off, dtype=np.int64)
        n_steps = int(off_arr.shape[0]) - 1
        edge_arr = check_event_edges(edges, n, directed=directed)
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

        t_arr = check_times(times, n_steps, strictly_increasing=True)
        w_arr = None if weights is None else check_weights(weights, int(edge_arr.shape[0]))
        x_arr = _check_snapshot_node_x(node_x, n_steps, n)
        lbl_arr = _check_snapshot_labels(node_labels, n_steps, n)

        object.__setattr__(self, "_n_nodes", n)
        object.__setattr__(self, "_edges", ro_store(edge_arr, edges))
        object.__setattr__(self, "_offsets", ro_store(off_arr, offsets))
        object.__setattr__(self, "_times", ro_store(t_arr, times))
        object.__setattr__(
            self,
            "_weights",
            None if w_arr is None else ro_store(w_arr, weights),
        )
        object.__setattr__(
            self,
            "_node_x",
            None if x_arr is None else ro_store(x_arr, node_x),
        )
        object.__setattr__(
            self,
            "_node_labels",
            None if lbl_arr is None else ro_store(lbl_arr, node_labels),
        )
        object.__setattr__(self, "_directed", directed)
        object.__setattr__(self, "_metadata", freeze_metadata(metadata))

    def __setattr__(self, name: str, value: object) -> None:
        """Refuse attribute assignment on immutable :class:`SnapshotGraph`."""
        reject_mutation("SnapshotGraph", name)

    def __delattr__(self, name: str) -> None:
        """Refuse attribute deletion on immutable :class:`SnapshotGraph`."""
        reject_mutation("SnapshotGraph", name)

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
            else (self._node_labels[t] if self._node_labels.ndim == NDIM_2 else self._node_labels)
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
            version=PKG_VERSION,
            compressed=compressed,
        )

    @classmethod
    def from_npz(cls, path: str | Path) -> SnapshotGraph:
        """Load a ``plekton.snapshot-graph/v1`` ``.npz`` archive."""
        with np.load(Path(path), allow_pickle=False) as archive:
            read_npz_schema(archive, SNAPSHOT_GRAPH_SCHEMA)
            n_nodes = read_npz_int_scalar(archive, "n_nodes")
            directed = read_npz_bool_scalar(archive, "directed")
            times = read_npz_required(archive, "times")
            edges = read_npz_required(archive, "edges")
            offsets = read_npz_required(archive, "offsets")
            weights = np.asarray(archive["weights"]) if "weights" in archive else None
            node_x = np.asarray(archive["node_x"]) if "node_x" in archive else None
            node_labels = np.asarray(archive["node_labels"]) if "node_labels" in archive else None
            meta = decode_metadata_json(archive, "metadata_json")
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
    object.__setattr__(obj, "_edges", readonly_view(edges))
    object.__setattr__(obj, "_offsets", readonly_view(offsets))
    object.__setattr__(obj, "_times", readonly_view(times))
    object.__setattr__(obj, "_weights", None if weights is None else readonly_view(weights))
    object.__setattr__(obj, "_node_x", None if node_x is None else readonly_view(node_x))
    object.__setattr__(
        obj,
        "_node_labels",
        None if node_labels is None else readonly_view(node_labels),
    )
    object.__setattr__(obj, "_directed", directed)
    object.__setattr__(obj, "_metadata", freeze_metadata(metadata))
    return obj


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
    when it rises). Communities have equal sizes (to one node). Deterministic per
    ``seed``.
    """
    return _generate_snapshots(
        n_nodes,
        n_communities,
        n_steps,
        p_in=p_in,
        p_out=p_out,
        p_stay=p_stay,
        label_switch_prob=label_switch_prob,
        seed=seed,
    )


def _generate_snapshots(  # noqa: PLR0913 - generate_temporal_snapshots plus the group sizes
    n_nodes: int,
    n_communities: int,
    n_steps: int,
    *,
    p_in: float,
    p_out: float,
    p_stay: float,
    label_switch_prob: float,
    seed: int | None,
    block_sizes: list[int] | None = None,
) -> SnapshotGraph:
    """Generate snapshots on groups of ``block_sizes``, or on equal groups when ``None``."""
    n = check_int("n_nodes", n_nodes, minimum=1)
    k = check_int("n_communities", n_communities, minimum=1)
    steps = check_int("n_steps", n_steps, minimum=1)
    pin = check_float("p_in", p_in)
    pout = check_float("p_out", p_out)
    pstay = check_float("p_stay", p_stay)
    pswitch = check_float("label_switch_prob", label_switch_prob)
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
        block_sizes,
    )
    metadata: dict[str, Any] = {
        "model": "temporal_snapshots",
        "n_communities": k,
        "p_in": pin,
        "p_out": pout,
        "p_stay": pstay,
        "label_switch_prob": pswitch,
        "seed": resolved,
    }
    if block_sizes is not None:
        metadata["block_sizes"] = block_sizes
    return _trusted_snapshot_graph(
        n_nodes=n,
        edges=edges,
        offsets=offsets,
        times=times,
        weights=None,
        node_x=None,
        node_labels=labels_per_step,
        directed=False,
        metadata=metadata,
    )
