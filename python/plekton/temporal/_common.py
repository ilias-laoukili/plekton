# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ilias Laoukili
"""Shared helpers, schema constants, and validators for ``plekton.temporal``."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from plekton._validate import (
    check_float,
    check_int,
    check_uint64_fits_int64,
    readonly_view,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Mapping

    import numpy.typing as npt
    from numpy.typing import NDArray

SIGNAL_GRAPH_SCHEMA = "plekton.signal-graph/v1"
EVENT_GRAPH_SCHEMA = "plekton.event-graph/v1"
SNAPSHOT_GRAPH_SCHEMA = "plekton.snapshot-graph/v1"

NDIM_2 = 2
NDIM_3 = 3


def ro_copy(arr: np.ndarray) -> np.ndarray:
    """Return a read-only view of ``arr``, copying if caller-owned and writeable."""
    out = arr.copy() if arr.flags.writeable else arr
    out.setflags(write=False)
    return out


def ro_owned(arr: np.ndarray) -> np.ndarray:
    """Mark a freshly allocated array read-only without copying."""
    arr.setflags(write=False)
    return arr


def ro_store(arr: np.ndarray, original: object) -> np.ndarray:
    """Store ``arr`` read-only without copying when it is already freshly allocated."""
    return ro_owned(arr) if arr is not original else ro_copy(arr)


def ro_view(arr: np.ndarray) -> np.ndarray:
    """Return a zero-copy read-only view of ``arr``."""
    return readonly_view(arr)


def reject_mutation(cls_name: str, attr: str) -> None:
    """Raise ``AttributeError`` for attempts to mutate immutable temporal views."""
    msg = f"{cls_name} is immutable (cannot modify attribute {attr!r})"
    raise AttributeError(msg)


def check_int_param(name: str, value: object, *, minimum: int = 0) -> int:
    """Validate an integer scalar parameter."""
    return check_int(name, value, minimum=minimum)


def check_float_param(name: str, value: object, *, allow_inf: bool = False) -> float:
    """Validate a finite real scalar parameter."""
    return check_float(name, value, allow_inf=allow_inf)


def check_slice_bound(name: str, value: float | None) -> float | None:
    """Validate an optional time-slice endpoint (allowing ``±inf``)."""
    if value is None:
        return None
    return check_float_param(name, value, allow_inf=True)


def check_real_array(name: str, values: npt.ArrayLike) -> np.ndarray:
    """Validate a real numeric array (rejecting booleans and non-numeric dtypes)."""
    arr = np.asarray(values)
    if arr.dtype == np.bool_ or not (
        np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)
    ):
        msg = f"{name} must hold real numeric values, got dtype {arr.dtype}"
        raise TypeError(msg)
    return arr


def check_times(
    times: npt.ArrayLike | None,
    length: int,
    *,
    strictly_increasing: bool,
    name: str = "times",
) -> NDArray[np.float64]:
    """Validate a 1-D finite monotonic timestamp array."""
    if times is None:
        return np.arange(length, dtype=np.float64)
    raw = check_real_array(name, times)
    if raw.ndim != 1 or raw.shape[0] != length:
        msg = f"{name} must have shape ({length},), got {raw.shape}"
        raise ValueError(msg)
    out: NDArray[np.float64] = np.ascontiguousarray(raw, dtype=np.float64)
    if not np.isfinite(out).all():
        msg = f"{name} must contain only finite values"
        raise ValueError(msg)
    if length >= NDIM_2:
        diffs = np.diff(out)
        bad = bool((diffs <= 0.0).any()) if strictly_increasing else bool((diffs < 0.0).any())
        if bad:
            order = "strictly increasing" if strictly_increasing else "non-decreasing"
            msg = f"{name} must be {order}"
            raise ValueError(msg)
    return out


def check_node_labels_1d(
    labels: npt.ArrayLike | None,
    n_nodes: int,
) -> NDArray[np.int64] | None:
    """Validate an optional 1-D non-negative integer node label array."""
    if labels is None:
        return None
    arr = np.asarray(labels)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        msg = f"node_labels must hold integer values, got dtype {arr.dtype}"
        raise TypeError(msg)
    if arr.shape != (n_nodes,):
        msg = f"node_labels must have shape ({n_nodes},), got {arr.shape}"
        raise ValueError(msg)
    check_uint64_fits_int64(arr, "node_labels")
    out: NDArray[np.int64] = np.ascontiguousarray(arr, dtype=np.int64)
    if n_nodes and int(out.min()) < 0:
        msg = "node_labels must be non-negative"
        raise ValueError(msg)
    return out


def check_event_edges(
    edges: npt.ArrayLike,
    n_nodes: int,
    *,
    directed: bool,
) -> NDArray[np.int64]:
    """Validate an ``(M, 2)`` integer temporal edge array (no self-loops, in-bounds)."""
    raw = np.asarray(edges)
    if raw.ndim == 1 and raw.size == 0 and not isinstance(edges, np.ndarray):
        return np.empty((0, 2), dtype=np.int64)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer):
        msg = f"edges must hold integer node ids, got dtype {raw.dtype}"
        raise TypeError(msg)
    if raw.ndim != NDIM_2 or raw.shape[1] != NDIM_2:
        msg = f"edges must have shape (M, 2), got {raw.shape}"
        raise ValueError(msg)
    check_uint64_fits_int64(raw, "edges")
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


def decode_metadata_json(
    archive: Mapping[str, np.ndarray],
    key: str = "metadata_json",
) -> dict[str, Any]:
    """Decode an optional JSON metadata dictionary from an open ``.npz`` archive."""
    if key not in archive:
        return {}
    raw = json.loads(str(archive[key].item()))
    if not isinstance(raw, dict):
        msg = f"{key} must decode to a dict, got {type(raw).__name__}"
        raise TypeError(msg)
    return raw


def aggregate_edges(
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
