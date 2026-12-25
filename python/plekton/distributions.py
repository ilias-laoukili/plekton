# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ilias Laoukili
"""Empirical feature distributions for synthetic graphs.

Bridges abstract synthetic graphs (Gaussian node features) and graphs whose
features follow the exact empirical distribution of a real dataset via
per-class bootstrap sampling.

Quick start
-----------
>>> from plekton.distributions import fit_from_dataset, generate_realistic
>>> model = fit_from_dataset(pyg_data)
>>> data = generate_realistic(500, 2, 0.8, 8.0, model, seed=42)  # PyG Data
>>> print(data.x.shape, data.num_edges)
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from plekton._generators import generate_sbm
from plekton._seed import resolve_seed

if TYPE_CHECKING:
    from torch_geometric.data import Data

_FEATURE_DIM_RANK = 2


class RealisticFeatureModel:
    """Per-class empirical feature matrices for bootstrap sampling."""

    def __init__(self, class_features: dict[int, np.ndarray]) -> None:
        """Bind the model to one 2-D float32 feature bank per class."""
        if not class_features:
            msg = "class_features must not be empty"
            raise ValueError(msg)
        converted: dict[int, np.ndarray] = {}
        feat_dim: int | None = None
        for cid, raw in class_features.items():
            arr = np.asarray(raw)
            if arr.dtype == np.bool_ or not (
                np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)
            ):
                msg = f"Class {cid} feature array must hold real numeric values, got {arr.dtype}"
                raise TypeError(msg)
            if arr.ndim != _FEATURE_DIM_RANK:
                msg = "Each class_features array must be 2-D [N_class, F]"
                raise ValueError(msg)
            if arr.shape[0] == 0:
                msg = f"Class {cid} feature array must not be empty"
                raise ValueError(msg)
            if feat_dim is None:
                feat_dim = int(arr.shape[1])
            elif arr.shape[1] != feat_dim:
                msg = (
                    "All class feature arrays must have the same number of features; "
                    f"got {feat_dim} and {arr.shape[1]}"
                )
                raise ValueError(msg)
            with np.errstate(over="ignore"):
                cast = np.ascontiguousarray(arr, dtype=np.float32)
            if not np.isfinite(cast).all():
                msg = f"Class {cid} feature array must contain only finite float32 values"
                raise ValueError(msg)
            converted[int(cid)] = cast
        self.class_features: dict[int, np.ndarray] = converted
        self._feat_dim: int = feat_dim if feat_dim is not None else 0
        self._class_ids: list[int] = sorted(self.class_features.keys())

    @property
    def feat_dim(self) -> int:
        """Number of features per node."""
        return self._feat_dim

    @property
    def n_classes(self) -> int:
        """Number of distinct classes in the fitted model."""
        return len(self._class_ids)

    @property
    def class_ids(self) -> list[int]:
        """Sorted list of class labels present in the model."""
        return list(self._class_ids)

    def sample(
        self,
        class_id: int,
        n: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Sample ``n`` feature vectors for ``class_id`` by bootstrap."""
        mapped = (
            class_id
            if class_id in self.class_features
            else self._class_ids[class_id % self.n_classes]
        )
        pool = self.class_features[mapped]
        indices = rng.integers(0, len(pool), size=n)
        return pool[indices]

    def __repr__(self) -> str:
        """Show per-class bank sizes rather than dumping raw arrays."""
        sizes = {k: v.shape[0] for k, v in self.class_features.items()}
        return (
            f"RealisticFeatureModel(n_classes={self.n_classes}, "
            f"feat_dim={self.feat_dim}, class_sizes={sizes})"
        )


def fit_from_dataset(data: Data) -> RealisticFeatureModel:
    """Fit a :class:`RealisticFeatureModel` from a PyG ``Data`` object."""
    if data.x is None:
        msg = "data.x is None — the dataset must have node features."
        raise ValueError(msg)
    if data.y is None:
        msg = "data.y is None — the dataset must have class labels."
        raise ValueError(msg)

    x_np: np.ndarray = data.x.detach().cpu().float().numpy()
    y_np: np.ndarray = data.y.detach().cpu().long().numpy()
    if y_np.ndim == 2 and y_np.shape[1] == 1:  # noqa: PLR2004
        y_np = y_np.squeeze(1)
    if x_np.ndim != 2 or y_np.ndim != 1 or len(x_np) != len(y_np):  # noqa: PLR2004
        msg = f"expected 2-D x (N, F) and 1-D y (N,), got x={x_np.shape} y={y_np.shape}"
        raise ValueError(msg)

    class_ids = np.unique(y_np)
    class_features: dict[int, np.ndarray] = {}
    for cid in class_ids:
        rows = x_np[y_np == cid]
        class_features[int(cid)] = rows.astype(np.float32)

    return RealisticFeatureModel(class_features)


def _derive_p_in_p_out(
    n_nodes: int,
    n_communities: int,
    homophily: float,
    avg_degree: float,
) -> tuple[float, float]:
    """Derive ``(p_in, p_out)`` matching target homophily and average degree.

    With one community, or only communities of one node, every edge goes to the only side that
    has pairs. Raises :class:`ValueError` when a probability would exceed 1.
    """
    if n_nodes <= 0 or n_communities <= 0:
        msg = f"n_nodes ({n_nodes}) and n_communities ({n_communities}) must be > 0"
        raise ValueError(msg)
    if not math.isfinite(homophily) or not 0.0 <= homophily <= 1.0:
        msg = f"homophily must be finite and in [0, 1], got {homophily}"
        raise ValueError(msg)
    if not math.isfinite(avg_degree) or avg_degree < 0.0:
        msg = f"avg_degree must be finite and >= 0, got {avg_degree}"
        raise ValueError(msg)
    # Partners per node on each side. The generator gives ``larger`` communities one more node.
    size, larger = divmod(n_nodes, n_communities)
    pairs_in = size * (n_communities * (size - 1) + 2 * larger) / n_nodes
    pairs_out = n_nodes - 1 - pairs_in
    if pairs_out <= 0.0:
        share_in = 1.0
    elif pairs_in <= 0.0:
        share_in = 0.0
    else:
        share_in = homophily

    def probability(share: float, pairs: float) -> float:
        wanted = share * avg_degree
        if wanted <= 0.0:
            return 0.0
        return wanted / pairs if pairs > 0.0 else math.inf

    p_in = probability(share_in, pairs_in)
    p_out = probability(1.0 - share_in, pairs_out)
    largest = max(p_in, p_out)
    # The margin accepts a request exactly at the limit despite rounding.
    if largest > 1.0 + 1e-9:
        msg = (
            f"avg_degree ({avg_degree}) cannot be reached with homophily {homophily} and "
            f"{n_communities} communities of {n_nodes} nodes in all: an edge probability would "
            f"be {largest:.3f}; the largest reachable avg_degree is {avg_degree / largest}"
        )
        raise ValueError(msg)
    return min(1.0, p_in), min(1.0, p_out)


def generate_realistic(  # noqa: PLR0913 - flat SBM + feature-model generation surface
    n_nodes: int,
    n_communities: int,
    homophily: float,
    avg_degree: float,
    feature_model: RealisticFeatureModel,
    *,
    p_in: float | None = None,
    p_out: float | None = None,
    theta_exponent: float | None = None,
    seed: int | None = None,
) -> Data:
    """Generate a PyG ``Data`` graph with SBM/DC-SBM topology and bootstrapped features.

    One seed drives both the topology and the feature bootstrap; ``seed=None``
    draws it, and ``data.seed`` records the seed that ran.

    Raises :class:`ValueError` when no edge probability up to 1 gives ``avg_degree`` with this
    ``homophily`` and these communities. ``p_in`` and ``p_out`` replace both when given.
    """
    import torch  # noqa: PLC0415 - optional extra
    from torch_geometric.data import Data  # noqa: PLC0415 - optional extra

    if (p_in is None) != (p_out is None):
        msg = "p_in and p_out must both be provided or both be None."
        raise ValueError(msg)

    if p_in is not None and p_out is not None:
        eff_p_in, eff_p_out = float(p_in), float(p_out)
    else:
        eff_p_in, eff_p_out = _derive_p_in_p_out(
            n_nodes,
            n_communities,
            float(homophily),
            float(avg_degree),
        )

    used = resolve_seed(seed)
    graph = generate_sbm(
        n_nodes,
        n_communities,
        eff_p_in,
        eff_p_out,
        theta_exponent=theta_exponent,
        seed=used,
    )
    labels_np = graph.labels
    if labels_np is None:  # pragma: no cover - generate_sbm always labels its nodes
        msg = "internal: generate_sbm returned no labels"
        raise RuntimeError(msg)

    rng = np.random.default_rng(used)
    x_np = np.empty((n_nodes, feature_model.feat_dim), dtype=np.float32)
    for cid in np.unique(labels_np):
        mask = labels_np == cid
        x_np[mask] = feature_model.sample(int(cid), int(mask.sum()), rng)

    return Data(
        edge_index=torch.from_numpy(graph.edge_index),
        x=torch.from_numpy(x_np),
        y=torch.from_numpy(labels_np.copy()),
        num_nodes=n_nodes,
        effective_h=graph.metadata["homophily"],
        seed=used,
    )
