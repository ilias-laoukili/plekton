# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ilias Laoukili
"""Temporal graph views, generators, inter-view conversions, and schema-tagged ``.npz`` I/O.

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

from plekton.temporal._common import (
    EVENT_GRAPH_SCHEMA,
    SIGNAL_GRAPH_SCHEMA,
    SNAPSHOT_GRAPH_SCHEMA,
)
from plekton.temporal._events import EventGraph, generate_temporal_events
from plekton.temporal._fit import (
    fit_coupled_signals,
    fit_temporal_events,
    fit_temporal_snapshots,
    generate_coupled_signals_from_fit,
    generate_temporal_events_from_fit,
    generate_temporal_snapshots_from_fit,
)
from plekton.temporal._signals import SignalGraph, generate_coupled_signals
from plekton.temporal._snapshots import SnapshotGraph, generate_temporal_snapshots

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
