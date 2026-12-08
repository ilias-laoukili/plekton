# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ilias Laoukili
"""Discrete denoising diffusion for small graphs (optional ``plekton[diffusion]`` extra).

Implements a DiGress-style discrete marginal diffusion model (C. Vignac,
I. Krawczuk, A. Siraudin, B. Wang, V. Cevher & P. Frossard, *"DiGress: Discrete
Denoising diffusion for graph generation"*, *ICLR* 2023,
https://openreview.net/forum?id=UaAD-Nu86WX) in pure PyTorch with zero
additional dependencies beyond ``torch`` and ``numpy``.

Requires::

    pip install plekton[diffusion]

Quick start
-----------
>>> import plekton
>>> from plekton.diffusion import DiscreteGraphDiffusion, evaluate_generation
>>> train = [plekton.generate_sbm(20, 2, 0.5, 0.05, seed=s) for s in range(64)]
>>> model = DiscreteGraphDiffusion(n_steps=30, hidden_dim=48, n_layers=2, seed=0)
>>> _ = model.fit(train, epochs=40, batch_size=16)
>>> generated = model.sample(16, seed=1)
>>> report = evaluate_generation(train, generated)
"""

from __future__ import annotations

import importlib
import math
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from plekton import metrics
from plekton._graph import Graph, trusted_graph
from plekton._seed import resolve_seed

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Sequence

    import torch as _torch

    TorchModule = Any
else:
    TorchModule = object

__all__ = [
    "DIFFUSION_SCHEMA",
    "DiscreteGraphDiffusion",
    "evaluate_generation",
]

DIFFUSION_SCHEMA = "plekton.diffusion/v1"

try:
    _PKG_VERSION: str = version("plekton")
except PackageNotFoundError:  # pragma: no cover - editable source tree
    _PKG_VERSION = "0.0.0+unknown"

_EPS = 1e-12
_PROB_CLAMP = 1e-4
_MIN_GRID_POINTS = 2


def _require_torch() -> _torch:
    """Import ``torch`` on demand with a clear installation hint when absent."""
    try:
        return importlib.import_module("torch")
    except ImportError as exc:
        msg = (
            "plekton.diffusion requires PyTorch; install the optional extra with: "
            "pip install 'plekton[diffusion]'"
        )
        raise ImportError(msg) from exc


def _resolve_device(torch: _torch, device: str) -> _torch.device:
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


def _check_pos_int(name: str, value: object, *, minimum: int = 1) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        msg = f"{name} must be an integer, got {type(value).__name__}"
        raise TypeError(msg)
    val = int(value)
    if val < minimum:
        msg = f"{name} must be >= {minimum}, got {val}"
        raise ValueError(msg)
    return val


def _check_pos_float(name: str, value: object) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (int, float, np.integer, np.floating),
    ):
        msg = f"{name} must be a real number, got {type(value).__name__}"
        raise TypeError(msg)
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        msg = f"{name} must be finite and > 0, got {value}"
        raise ValueError(msg)
    return val


def _cosine_schedule(n_steps: int, s: float = 0.008) -> tuple[np.ndarray, np.ndarray]:
    """Cosine cumulative retention ``alpha_bar[0..T]`` and per-step ``beta[1..T]``."""
    steps = np.arange(n_steps + 1, dtype=np.float64)
    f = np.cos(((steps / n_steps) + s) / (1.0 + s) * (0.5 * math.pi)) ** 2
    alpha_bar = np.clip(f / f[0], 1e-5, 1.0)
    alpha_bar[0] = 1.0
    alphas = np.clip(alpha_bar[1:] / alpha_bar[:-1], 1e-4, 1.0)
    betas = np.clip(1.0 - alphas, 1e-5, 0.999)
    return alpha_bar.astype(np.float32), betas.astype(np.float32)


def _build_denoiser(
    torch: _torch,
    *,
    hidden_dim: int,
    n_layers: int,
    n_heads: int,
    n_classes: int,
) -> _torch.nn.Module:
    """Construct the lightweight DiGress-style Graph Transformer denoiser."""
    nn = torch.nn
    nn_func = torch.nn.functional

    edge_dim = max(16, hidden_dim // 2)
    node_in = (n_classes if n_classes > 0 else 1) + 2
    edge_in = 3

    class _GraphTransformerLayer(torch.nn.Module):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__()
            self.n_heads = n_heads
            self.head_dim = hidden_dim // n_heads
            self.q_proj = nn.Linear(hidden_dim, hidden_dim)
            self.k_proj = nn.Linear(hidden_dim, hidden_dim)
            self.v_proj = nn.Linear(hidden_dim, hidden_dim)
            self.e_bias = nn.Linear(edge_dim, n_heads)
            self.e_gate = nn.Linear(edge_dim, n_heads)
            self.out_proj = nn.Linear(hidden_dim, hidden_dim)
            self.norm_h1 = nn.LayerNorm(hidden_dim)
            self.norm_h2 = nn.LayerNorm(hidden_dim)
            self.ffn_h = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim * 2),
                nn.GELU(),
                nn.Linear(hidden_dim * 2, hidden_dim),
            )
            self.t_node = nn.Linear(hidden_dim, hidden_dim * 2)

            self.pair_sum = nn.Linear(hidden_dim, edge_dim)
            self.pair_prod = nn.Linear(hidden_dim, edge_dim)
            self.t_edge = nn.Linear(hidden_dim, edge_dim * 2)
            self.norm_e = nn.LayerNorm(edge_dim)
            self.ffn_e = nn.Sequential(
                nn.Linear(edge_dim, edge_dim * 2),
                nn.GELU(),
                nn.Linear(edge_dim * 2, edge_dim),
            )

        def forward(
            self,
            h: _torch.Tensor,
            e: _torch.Tensor,
            t_emb: _torch.Tensor,
            node_mask: _torch.Tensor,
            pair_mask: _torch.Tensor,
        ) -> tuple[_torch.Tensor, _torch.Tensor]:
            bsz, n_nodes, _ = h.shape
            q = self.q_proj(h).view(bsz, n_nodes, self.n_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(h).view(bsz, n_nodes, self.n_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(h).view(bsz, n_nodes, self.n_heads, self.head_dim).transpose(1, 2)

            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            bias = self.e_bias(e).permute(0, 3, 1, 2)
            gate = torch.sigmoid(self.e_gate(e)).permute(0, 3, 1, 2)
            scores = scores * gate + bias

            scores = scores.masked_fill((~node_mask).unsqueeze(1).unsqueeze(2), -1e9)
            attn = torch.softmax(scores, dim=-1)
            attn = attn.masked_fill((~node_mask).unsqueeze(1).unsqueeze(3), 0.0)

            ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, n_nodes, hidden_dim)
            h = self.norm_h1(h + self.out_proj(ctx))
            scale_t, shift_t = self.t_node(t_emb).chunk(2, dim=-1)
            h = self.norm_h2(
                h + self.ffn_h(h * (1.0 + scale_t.unsqueeze(1)) + shift_t.unsqueeze(1)),
            )
            h = h * node_mask.unsqueeze(-1).float()

            hi = h.unsqueeze(2)
            hj = h.unsqueeze(1)
            pair_msg = self.pair_sum(hi + hj) + self.pair_prod(hi * hj)
            e_scale, e_shift = self.t_edge(t_emb).chunk(2, dim=-1)
            e_mod = (e + pair_msg) * (1.0 + e_scale[:, None, None, :]) + e_shift[:, None, None, :]
            e = self.norm_e(e + self.ffn_e(e_mod))
            e = 0.5 * (e + e.transpose(1, 2))
            e = e * pair_mask.unsqueeze(-1).float()
            return h, e

    class _Denoiser(torch.nn.Module):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__()
            self.n_classes = n_classes
            self.hidden_dim = hidden_dim
            self.node_in = nn.Linear(node_in, hidden_dim)
            self.edge_in = nn.Linear(edge_in, edge_dim)
            self.time_mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.layers = nn.ModuleList([_GraphTransformerLayer() for _ in range(n_layers)])
            self.edge_out = nn.Linear(edge_dim, 2)
            self.node_out = nn.Linear(hidden_dim, n_classes) if n_classes > 0 else None

        def _time_embed(self, t_norm: _torch.Tensor) -> _torch.Tensor:
            half = self.hidden_dim // 2
            freqs = torch.exp(
                torch.arange(half, device=t_norm.device, dtype=torch.float32)
                * (-math.log(10_000.0) / max(1, half - 1)),
            )
            ang = t_norm.unsqueeze(-1) * freqs.unsqueeze(0) * math.tau
            emb = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
            if emb.shape[-1] < self.hidden_dim:
                emb = nn_func.pad(emb, (0, self.hidden_dim - emb.shape[-1]))
            return self.time_mlp(emb)

        def forward(
            self,
            adj_t: _torch.Tensor,
            x_t: _torch.Tensor | None,
            t_norm: _torch.Tensor,
            node_mask: _torch.Tensor,
        ) -> tuple[_torch.Tensor, _torch.Tensor | None]:
            bsz, n_nodes, _ = adj_t.shape
            mask_f = node_mask.float()
            n_real = mask_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
            pair_mask = node_mask.unsqueeze(1) & node_mask.unsqueeze(2)
            eye = torch.eye(n_nodes, device=adj_t.device, dtype=torch.bool).unsqueeze(0)
            pair_mask = pair_mask & (~eye)

            adj_f = adj_t.float() * pair_mask.float()
            deg = adj_f.sum(dim=-1) / (n_real - 1.0).clamp(min=1.0)
            adj2 = torch.bmm(adj_f, adj_f)
            tri = (adj2 * adj_f).sum(dim=-1) / ((n_real - 1.0) * (n_real - 2.0)).clamp(min=1.0)
            cn = adj2 / (n_real - 2.0).clamp(min=1.0).unsqueeze(-1)

            if self.n_classes > 0 and x_t is not None:
                x_oh = nn_func.one_hot(x_t.clamp(min=0), num_classes=self.n_classes).float()
                node_feats = torch.cat([x_oh, deg.unsqueeze(-1), tri.unsqueeze(-1)], dim=-1)
            else:
                ones = torch.ones((bsz, n_nodes, 1), device=adj_t.device, dtype=torch.float32)
                node_feats = torch.cat([ones, deg.unsqueeze(-1), tri.unsqueeze(-1)], dim=-1)

            edge_feats = torch.stack([1.0 - adj_f, adj_f, cn], dim=-1)
            h = self.node_in(node_feats) * mask_f.unsqueeze(-1)
            e = self.edge_in(edge_feats) * pair_mask.unsqueeze(-1).float()
            t_emb = self._time_embed(t_norm)

            for layer in self.layers:
                h, e = layer(h, e, t_emb, node_mask, pair_mask)

            e_logits = self.edge_out(e)
            e_logits = 0.5 * (e_logits + e_logits.transpose(1, 2))
            x_logits = self.node_out(h) if self.node_out is not None else None
            return e_logits, x_logits

    return _Denoiser()


def _q_matrix(torch: _torch, alpha: float, marginal: _torch.Tensor) -> _torch.Tensor:
    """Discrete marginal transition matrix ``Q = alpha * I + (1 - alpha) * 1 m^T``."""
    k = marginal.shape[0]
    eye = torch.eye(k, device=marginal.device, dtype=torch.float32)
    return alpha * eye + (1.0 - alpha) * marginal.unsqueeze(0).expand(k, k)


def _posterior_probs(
    torch: _torch,
    z_t_onehot: _torch.Tensor,
    pred_z0_probs: _torch.Tensor,
    q_t: _torch.Tensor,
    q_bar_prev: _torch.Tensor,
) -> _torch.Tensor:
    """Exact DiGress reverse posterior ``p_theta(z_{t-1} | z_t)`` summed over ``z_0``."""
    term_t = torch.matmul(z_t_onehot, q_t.transpose(0, 1))
    denom = torch.matmul(term_t, q_bar_prev.transpose(0, 1)).clamp(min=_EPS)
    weighted = pred_z0_probs / denom
    probs = torch.matmul(weighted, q_bar_prev) * term_t
    return probs / probs.sum(dim=-1, keepdim=True).clamp(min=_EPS)


def _collate_graphs(
    torch: _torch,
    graphs: Sequence[Graph],
    label_to_idx: dict[int, int] | None,
    device: _torch.device,
) -> tuple[_torch.Tensor, _torch.Tensor | None, _torch.Tensor]:
    """Pack a batch of graphs into padded ``(adj, x_idx, node_mask)`` tensors."""
    bsz = len(graphs)
    max_n = max(g.n_nodes for g in graphs)
    adj = torch.zeros((bsz, max_n, max_n), dtype=torch.long)
    mask = torch.zeros((bsz, max_n), dtype=torch.bool)
    x_idx = torch.zeros((bsz, max_n), dtype=torch.long) if label_to_idx is not None else None

    for b, g in enumerate(graphs):
        n = g.n_nodes
        mask[b, :n] = True
        if g.n_edges > 0:
            u = torch.from_numpy(g.edges[:, 0].copy())
            v = torch.from_numpy(g.edges[:, 1].copy())
            adj[b, u, v] = 1
            adj[b, v, u] = 1
        if x_idx is not None and label_to_idx is not None and g.labels is not None:
            mapped = [label_to_idx[int(lbl)] for lbl in g.labels.tolist()]
            x_idx[b, :n] = torch.tensor(mapped, dtype=torch.long)

    return (
        adj.to(device),
        None if x_idx is None else x_idx.to(device),
        mask.to(device),
    )


def _pair_masks(
    torch: _torch,
    node_mask: _torch.Tensor,
) -> tuple[_torch.Tensor, _torch.Tensor]:
    """Return ``(pair_mask, upper_mask)`` excluding diagonal and padded nodes."""
    n_nodes = node_mask.shape[1]
    dev = node_mask.device
    pair_mask = node_mask.unsqueeze(1) & node_mask.unsqueeze(2)
    eye = torch.eye(n_nodes, device=dev, dtype=torch.bool).unsqueeze(0)
    pair_mask = pair_mask & (~eye)
    triu = torch.triu(torch.ones((n_nodes, n_nodes), device=dev, dtype=torch.bool), diagonal=1)
    return pair_mask, triu.unsqueeze(0) & pair_mask


def _sample_upper_symmetric(
    torch: _torch,
    edge_probs: _torch.Tensor,
    pair_mask: _torch.Tensor,
    generator: _torch.Generator,
) -> _torch.Tensor:
    """Sample symmetric binary adjacency from ``edge_probs (..., 2)`` on ``u < v``."""
    n_nodes = edge_probs.shape[1]
    p1 = edge_probs[..., 1].clamp(0.0, 1.0)
    triu = torch.triu(
        torch.ones((n_nodes, n_nodes), device=p1.device, dtype=torch.bool), diagonal=1
    )
    triu_mask = triu.unsqueeze(0) & pair_mask
    rand = torch.rand(p1.shape, device=p1.device, generator=generator)
    upper = ((rand < p1) & triu_mask).long()
    return upper + upper.transpose(1, 2)


def _sample_categorical(
    torch: _torch,
    probs: _torch.Tensor,
    generator: _torch.Generator,
) -> _torch.Tensor:
    """Sample integer category from last-axis ``probs`` using a seeded ``Generator``."""
    cdf = probs.cumsum(dim=-1)
    cdf[..., -1] = 1.0
    u = torch.rand((*probs.shape[:-1], 1), device=probs.device, generator=generator)
    return (cdf < u).sum(dim=-1).clamp(max=probs.shape[-1] - 1)


def _tensors_to_graphs(
    adj_t: _torch.Tensor,
    x_t: _torch.Tensor | None,
    sizes: list[int],
    label_values: list[int] | None,
    used_seed: int,
) -> list[Graph]:
    adj_np = adj_t.detach().cpu().numpy()
    x_np = None if x_t is None else x_t.detach().cpu().numpy()
    lut = None if label_values is None else np.asarray(label_values, dtype=np.int64)

    out: list[Graph] = []
    for i, sz in enumerate(sizes):
        sub_adj = adj_np[i, :sz, :sz]
        u_idx, v_idx = np.nonzero(np.triu(sub_adj, k=1))
        edges = (
            np.ascontiguousarray(np.column_stack([u_idx, v_idx]), dtype=np.int64)
            if u_idx.size > 0
            else np.empty((0, 2), dtype=np.int64)
        )
        labels_arr = (
            np.ascontiguousarray(lut[x_np[i, :sz]], dtype=np.int64)
            if x_np is not None and lut is not None
            else None
        )
        out.append(
            trusted_graph(
                edges,
                sz,
                labels=labels_arr,
                metadata={"model": "discrete_diffusion", "seed": used_seed},
            ),
        )
    return out


class DiscreteGraphDiffusion:
    """DiGress-style discrete marginal diffusion model for small undirected graphs.

    Learns the empirical distribution of graph sizes, edge densities, local
    motifs/clustering, and optional discrete node ``labels`` from a collection
    of :class:`~plekton.Graph` instances (typically ``n_nodes <= 128``), then
    samples fresh simple undirected :class:`~plekton.Graph` objects.

    Parameters
    ----------
    n_steps
        Number of discrete diffusion steps ``T >= 2``.
    hidden_dim
        Node embedding width of the Graph Transformer denoiser (must be
        divisible by ``n_heads``).
    n_layers
        Number of Graph Transformer layers (``>= 1``).
    n_heads
        Number of multi-head attention heads (``>= 1``).
    max_nodes
        Hard upper bound on graph size ``N`` to guard against quadratic
        ``O(N^2)`` attention/adjacency memory blow-up.
    lambda_edge
        Weight on the edge cross-entropy loss relative to the node-label loss.
    seed
        Optional random seed for model initialisation and training shuffles.

    """

    def __init__(
        self,
        *,
        n_steps: int = 50,
        hidden_dim: int = 64,
        n_layers: int = 3,
        n_heads: int = 4,
        max_nodes: int = 128,
        lambda_edge: float = 5.0,
        seed: int | None = None,
    ) -> None:
        """Validate hyperparameters and prepare an unfitted diffusion model."""
        self.n_steps = _check_pos_int("n_steps", n_steps, minimum=2)
        self.hidden_dim = _check_pos_int("hidden_dim", hidden_dim, minimum=4)
        self.n_layers = _check_pos_int("n_layers", n_layers, minimum=1)
        self.n_heads = _check_pos_int("n_heads", n_heads, minimum=1)
        if self.hidden_dim % self.n_heads != 0:
            msg = f"hidden_dim ({self.hidden_dim}) must be divisible by n_heads ({self.n_heads})"
            raise ValueError(msg)
        self.max_nodes = _check_pos_int("max_nodes", max_nodes, minimum=2)
        self.lambda_edge = _check_pos_float("lambda_edge", lambda_edge)
        self.seed = resolve_seed(seed)

        self._alpha_bar, self._betas = _cosine_schedule(self.n_steps)
        self._model: _torch.nn.Module | None = None
        self._size_values: list[int] = []
        self._size_probs: list[float] = []
        self._m_edge: list[float] = [0.5, 0.5]
        self._m_node: list[float] | None = None
        self._label_values: list[int] | None = None
        self._device_str: str = "cpu"

    @property
    def is_fitted(self) -> bool:
        """Whether :meth:`fit` (or :meth:`load`) has initialised the model."""
        return self._model is not None

    def _validate_corpus(
        self,
        graphs: Sequence[Graph],
    ) -> tuple[list[Graph], dict[int, int] | None]:
        graph_list = list(graphs)
        if not graph_list:
            msg = "DiscreteGraphDiffusion.fit requires at least one Graph"
            raise ValueError(msg)

        has_labels = graph_list[0].labels is not None
        label_set: set[int] = set()
        for idx, g in enumerate(graph_list):
            if not isinstance(g, Graph):
                msg = f"graphs[{idx}] must be a plekton.Graph, got {type(g).__name__}"
                raise TypeError(msg)
            if g.directed:
                msg = (
                    f"graphs[{idx}] is directed; DiscreteGraphDiffusion only supports "
                    "undirected graphs"
                )
                raise ValueError(msg)
            if g.n_nodes < 1 or g.n_nodes > self.max_nodes:
                msg = (
                    f"graphs[{idx}] has n_nodes={g.n_nodes}, outside [1, {self.max_nodes}]; "
                    "raise max_nodes explicitly if you have memory for O(N^2) diffusion"
                )
                raise ValueError(msg)
            if (g.labels is not None) != has_labels:
                msg = (
                    "all training graphs must consistently either carry labels or have labels=None"
                )
                raise ValueError(msg)
            if g.labels is not None:
                label_set.update(int(x) for x in np.unique(g.labels).tolist())

        if not has_labels:
            return graph_list, None
        return graph_list, {lbl: i for i, lbl in enumerate(sorted(label_set))}

    def _estimate_priors(
        self,
        corpus: Sequence[Graph],
        label_to_idx: dict[int, int] | None,
    ) -> int:
        size_counts: dict[int, int] = {}
        total_edges = 0
        total_pairs = 0
        class_counts = (
            np.zeros(len(label_to_idx), dtype=np.float64) if label_to_idx is not None else None
        )
        for g in corpus:
            size_counts[g.n_nodes] = size_counts.get(g.n_nodes, 0) + 1
            total_edges += g.n_edges
            total_pairs += g.n_nodes * (g.n_nodes - 1) // 2
            if class_counts is not None and label_to_idx is not None and g.labels is not None:
                for lbl in g.labels.tolist():
                    class_counts[label_to_idx[int(lbl)]] += 1.0

        self._size_values = sorted(size_counts)
        tot_g = float(len(corpus))
        self._size_probs = [size_counts[n] / tot_g for n in self._size_values]

        emp_density = (total_edges / total_pairs) if total_pairs > 0 else 0.5
        p_edge = float(np.clip(emp_density, _PROB_CLAMP, 1.0 - _PROB_CLAMP))
        self._m_edge = [1.0 - p_edge, p_edge]

        if class_counts is not None and label_to_idx is not None:
            probs = np.clip(class_counts / max(1.0, float(class_counts.sum())), _PROB_CLAMP, 1.0)
            probs = probs / probs.sum()
            self._m_node = [float(x) for x in probs.tolist()]
            self._label_values = sorted(label_to_idx)
            return len(self._label_values)
        self._m_node = None
        self._label_values = None
        return 0

    def _train_batch(  # noqa: PLR0913 - internal batch-step tensors
        self,
        torch: _torch,
        *,
        model: _torch.nn.Module,
        optimizer: _torch.optim.Optimizer,
        batch_graphs: Sequence[Graph],
        label_to_idx: dict[int, int] | None,
        alpha_bar_t: _torch.Tensor,
        m_e_t: _torch.Tensor,
        m_x_t: _torch.Tensor | None,
        gen: _torch.Generator,
        dev: _torch.device,
    ) -> tuple[float, float, float]:
        nn_func = torch.nn.functional
        adj0, x0, node_mask = _collate_graphs(torch, batch_graphs, label_to_idx, dev)
        pair_mask, upper_mask = _pair_masks(torch, node_mask)
        bsz = adj0.shape[0]

        t_int = torch.randint(1, self.n_steps + 1, (bsz,), device=dev, generator=gen)
        a_bar = alpha_bar_t[t_int]

        # Marginal forward corruption: q(E_t | E_0) = a_bar * E_0 + (1 - a_bar) * m_E.
        adj0_oh = nn_func.one_hot(adj0, num_classes=2).float()
        e_probs = (
            a_bar[:, None, None, None] * adj0_oh
            + (1.0 - a_bar[:, None, None, None]) * m_e_t[None, None, None, :]
        )
        adj_t = _sample_upper_symmetric(torch, e_probs, pair_mask, gen)

        x_t = None
        if x0 is not None and m_x_t is not None:
            n_classes = m_x_t.shape[0]
            x0_oh = nn_func.one_hot(x0, num_classes=n_classes).float()
            x_probs = (
                a_bar[:, None, None] * x0_oh + (1.0 - a_bar[:, None, None]) * m_x_t[None, None, :]
            )
            x_t = _sample_categorical(torch, x_probs, gen) * node_mask.long()

        e_logits, x_logits = model(adj_t, x_t, t_int.float() / float(self.n_steps), node_mask)
        edge_loss = (
            nn_func.cross_entropy(e_logits[upper_mask], adj0[upper_mask])
            if upper_mask.any()
            else torch.zeros((), device=dev)
        )
        node_loss = (
            nn_func.cross_entropy(x_logits[node_mask], x0[node_mask])
            if x_logits is not None and x0 is not None
            else torch.zeros((), device=dev)
        )
        loss = self.lambda_edge * edge_loss + node_loss
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        return float(loss.item()), float(edge_loss.item()), float(node_loss.item())

    def fit(
        self,
        graphs: Sequence[Graph],
        *,
        epochs: int = 100,
        batch_size: int = 32,
        lr: float = 1e-3,
        device: str = "auto",
        verbose: bool = False,
    ) -> dict[str, list[float]]:
        """Train the discrete diffusion denoiser on ``graphs`` and return loss history."""
        torch = _require_torch()
        n_epochs = _check_pos_int("epochs", epochs, minimum=1)
        b_size = _check_pos_int("batch_size", batch_size, minimum=1)
        lr_val = _check_pos_float("lr", lr)

        corpus, label_to_idx = self._validate_corpus(graphs)
        dev = _resolve_device(torch, device)
        self._device_str = str(dev)
        n_classes = self._estimate_priors(corpus, label_to_idx)

        torch.manual_seed(self.seed)
        model = _build_denoiser(
            torch,
            hidden_dim=self.hidden_dim,
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            n_classes=n_classes,
        ).to(dev)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr_val, weight_decay=1e-4)

        m_e_t = torch.tensor(self._m_edge, device=dev, dtype=torch.float32)
        m_x_t = (
            torch.tensor(self._m_node, device=dev, dtype=torch.float32)
            if self._m_node is not None
            else None
        )
        alpha_bar_t = torch.from_numpy(self._alpha_bar).to(dev)
        rng = np.random.default_rng(self.seed)
        gen = torch.Generator(device=dev).manual_seed(self.seed)

        history: dict[str, list[float]] = {"loss": [], "edge_loss": [], "node_loss": []}
        model.train()

        for epoch in range(n_epochs):
            order = rng.permutation(len(corpus))
            totals = [0.0, 0.0, 0.0]
            n_batches = 0
            for start in range(0, len(corpus), b_size):
                batch_graphs = [corpus[int(i)] for i in order[start : start + b_size]]
                tot_l, edge_l, node_l = self._train_batch(
                    torch,
                    model=model,
                    optimizer=optimizer,
                    batch_graphs=batch_graphs,
                    label_to_idx=label_to_idx,
                    alpha_bar_t=alpha_bar_t,
                    m_e_t=m_e_t,
                    m_x_t=m_x_t,
                    gen=gen,
                    dev=dev,
                )
                totals[0] += tot_l
                totals[1] += edge_l
                totals[2] += node_l
                n_batches += 1

            denom = max(1, n_batches)
            history["loss"].append(totals[0] / denom)
            history["edge_loss"].append(totals[1] / denom)
            history["node_loss"].append(totals[2] / denom)
            if verbose and ((epoch + 1) % max(1, n_epochs // 5) == 0 or epoch == 0):
                print(  # noqa: T201 - explicit verbose training progress requested by caller
                    f"[DiscreteGraphDiffusion] epoch {epoch + 1}/{n_epochs} "
                    f"loss={history['loss'][-1]:.4f} edge={history['edge_loss'][-1]:.4f} "
                    f"node={history['node_loss'][-1]:.4f}",
                )

        model.eval()
        self._model = model
        return history

    def _reverse_step(  # noqa: PLR0913 - internal single reverse diffusion step
        self,
        torch: _torch,
        *,
        model: _torch.nn.Module,
        step: int,
        adj_t: _torch.Tensor,
        x_t: _torch.Tensor | None,
        node_mask: _torch.Tensor,
        pair_mask: _torch.Tensor,
        m_e_t: _torch.Tensor,
        m_x_t: _torch.Tensor | None,
        gen: _torch.Generator,
    ) -> tuple[_torch.Tensor, _torch.Tensor | None]:
        nn_func = torch.nn.functional
        count = adj_t.shape[0]
        t_norm = torch.full((count,), float(step) / float(self.n_steps), device=adj_t.device)
        e_logits, x_logits = model(adj_t, x_t, t_norm, node_mask)
        p_e0 = torch.softmax(e_logits, dim=-1)

        if step == 1:
            next_adj = _sample_upper_symmetric(torch, p_e0, pair_mask, gen)
            next_x = (
                _sample_categorical(torch, torch.softmax(x_logits, dim=-1), gen) * node_mask.long()
                if x_t is not None and x_logits is not None
                else x_t
            )
            return next_adj, next_x

        beta_t = float(self._betas[step - 1])
        a_bar_prev = float(self._alpha_bar[step - 1])
        q_e = _q_matrix(torch, 1.0 - beta_t, m_e_t)
        q_e_bar = _q_matrix(torch, a_bar_prev, m_e_t)
        p_e_prev = _posterior_probs(
            torch,
            nn_func.one_hot(adj_t, num_classes=2).float(),
            p_e0,
            q_e,
            q_e_bar,
        )
        next_adj = _sample_upper_symmetric(torch, p_e_prev, pair_mask, gen)

        next_x = x_t
        if x_t is not None and x_logits is not None and m_x_t is not None:
            n_classes = m_x_t.shape[0]
            q_x = _q_matrix(torch, 1.0 - beta_t, m_x_t)
            q_x_bar = _q_matrix(torch, a_bar_prev, m_x_t)
            p_x_prev = _posterior_probs(
                torch,
                nn_func.one_hot(x_t, num_classes=n_classes).float(),
                torch.softmax(x_logits, dim=-1),
                q_x,
                q_x_bar,
            )
            next_x = _sample_categorical(torch, p_x_prev, gen) * node_mask.long()
        return next_adj, next_x

    def sample(
        self,
        n_graphs: int,
        *,
        n_nodes: int | None = None,
        seed: int | None = None,
        device: str | None = None,
    ) -> list[Graph]:
        """Generate ``n_graphs`` fresh simple undirected :class:`~plekton.Graph` instances."""
        if self._model is None:
            msg = "DiscreteGraphDiffusion is not fitted; call fit(graphs) or load(path) first"
            raise RuntimeError(msg)
        torch = _require_torch()
        count = _check_pos_int("n_graphs", n_graphs, minimum=1)
        fixed_n: int | None = None
        if n_nodes is not None:
            fixed_n = _check_pos_int("n_nodes", n_nodes, minimum=1)
            if fixed_n > self.max_nodes:
                msg = f"n_nodes ({fixed_n}) exceeds max_nodes ({self.max_nodes})"
                raise ValueError(msg)

        used_seed = resolve_seed(seed)
        dev = _resolve_device(torch, self._device_str if device is None else device)
        model = self._model.to(dev)
        model.eval()

        rng = np.random.default_rng(used_seed)
        sizes = (
            [fixed_n] * count
            if fixed_n is not None
            else [
                int(x)
                for x in rng.choice(
                    self._size_values,
                    size=count,
                    replace=True,
                    p=self._size_probs,
                ).tolist()
            ]
        )

        max_n = max(sizes)
        node_mask = torch.zeros((count, max_n), device=dev, dtype=torch.bool)
        for i, sz in enumerate(sizes):
            node_mask[i, :sz] = True
        pair_mask, _ = _pair_masks(torch, node_mask)

        m_e_t = torch.tensor(self._m_edge, device=dev, dtype=torch.float32)
        m_x_t = (
            torch.tensor(self._m_node, device=dev, dtype=torch.float32)
            if self._m_node is not None
            else None
        )
        gen = torch.Generator(device=dev).manual_seed(used_seed)

        with torch.no_grad():
            e_prior = m_e_t[None, None, None, :].expand(count, max_n, max_n, 2)
            adj_t = _sample_upper_symmetric(torch, e_prior, pair_mask, gen)
            x_t = None
            if m_x_t is not None:
                x_prior = m_x_t[None, None, :].expand(count, max_n, m_x_t.shape[0])
                x_t = _sample_categorical(torch, x_prior, gen) * node_mask.long()

            for step in range(self.n_steps, 0, -1):
                adj_t, x_t = self._reverse_step(
                    torch,
                    model=model,
                    step=step,
                    adj_t=adj_t,
                    x_t=x_t,
                    node_mask=node_mask,
                    pair_mask=pair_mask,
                    m_e_t=m_e_t,
                    m_x_t=m_x_t,
                    gen=gen,
                )

        return _tensors_to_graphs(adj_t, x_t, sizes, self._label_values, used_seed)

    def save(self, path: str | Path) -> Path:
        """Persist a fitted diffusion model to ``path`` (signed ``plekton.diffusion/v1``)."""
        if self._model is None:
            msg = "cannot save an unfitted DiscreteGraphDiffusion model"
            raise RuntimeError(msg)
        torch = _require_torch()
        out_path = Path(path)
        payload: dict[str, Any] = {
            "plekton_schema": DIFFUSION_SCHEMA,
            "plekton_version": _PKG_VERSION,
            "config": {
                "n_steps": self.n_steps,
                "hidden_dim": self.hidden_dim,
                "n_layers": self.n_layers,
                "n_heads": self.n_heads,
                "max_nodes": self.max_nodes,
                "lambda_edge": self.lambda_edge,
                "seed": self.seed,
            },
            "priors": {
                "size_values": list(self._size_values),
                "size_probs": list(self._size_probs),
                "m_edge": list(self._m_edge),
                "m_node": None if self._m_node is None else list(self._m_node),
                "label_values": None if self._label_values is None else list(self._label_values),
            },
            "state_dict": {k: v.detach().cpu() for k, v in self._model.state_dict().items()},
        }
        torch.save(payload, out_path)
        return out_path

    @classmethod
    def load(cls, path: str | Path, *, device: str = "cpu") -> DiscreteGraphDiffusion:
        """Load a ``plekton.diffusion/v1`` checkpoint safely (``weights_only=True``)."""
        torch = _require_torch()
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        if not isinstance(payload, dict) or payload.get("plekton_schema") != DIFFUSION_SCHEMA:
            schema = payload.get("plekton_schema") if isinstance(payload, dict) else None
            msg = f"invalid diffusion checkpoint schema {schema!r}; expected {DIFFUSION_SCHEMA!r}"
            raise ValueError(msg)

        cfg = payload["config"]
        priors = payload["priors"]
        obj = cls(
            n_steps=int(cfg["n_steps"]),
            hidden_dim=int(cfg["hidden_dim"]),
            n_layers=int(cfg["n_layers"]),
            n_heads=int(cfg["n_heads"]),
            max_nodes=int(cfg["max_nodes"]),
            lambda_edge=float(cfg["lambda_edge"]),
            seed=int(cfg["seed"]),
        )
        obj._size_values = [int(x) for x in priors["size_values"]]
        obj._size_probs = [float(x) for x in priors["size_probs"]]
        obj._m_edge = [float(x) for x in priors["m_edge"]]
        obj._m_node = None if priors["m_node"] is None else [float(x) for x in priors["m_node"]]
        obj._label_values = (
            None if priors["label_values"] is None else [int(x) for x in priors["label_values"]]
        )
        n_classes = 0 if obj._label_values is None else len(obj._label_values)

        dev = _resolve_device(torch, device)
        obj._device_str = str(dev)
        model = _build_denoiser(
            torch,
            hidden_dim=obj.hidden_dim,
            n_layers=obj.n_layers,
            n_heads=obj.n_heads,
            n_classes=n_classes,
        )
        model.load_state_dict(payload["state_dict"])
        model.to(dev)
        model.eval()
        obj._model = model
        return obj


def _ks_and_w1(a: list[float], b: list[float]) -> tuple[float | None, float | None]:
    """Exact 1D two-sample KS statistic and Wasserstein-1 distance in pure NumPy."""
    if not a or not b:
        return None, None
    xa = np.sort(np.asarray(a, dtype=np.float64))
    xb = np.sort(np.asarray(b, dtype=np.float64))
    grid = np.sort(np.concatenate([xa, xb]))
    cdf_a = np.searchsorted(xa, grid, side="right") / float(xa.size)
    cdf_b = np.searchsorted(xb, grid, side="right") / float(xb.size)
    ks = float(np.max(np.abs(cdf_a - cdf_b)))
    if grid.size < _MIN_GRID_POINTS:
        return ks, 0.0
    w1 = float(np.sum(np.abs(cdf_a[:-1] - cdf_b[:-1]) * np.diff(grid)))
    return ks, w1


def _graph_fingerprint(g: Graph) -> tuple[Any, ...]:
    """Permutation-invariant structural fingerprint (size, degrees, 2-hop degrees, labels)."""
    degs = (
        np.bincount(g.edges.ravel(), minlength=g.n_nodes)
        if g.n_edges > 0
        else np.zeros(g.n_nodes, dtype=np.int64)
    )
    two_hop = np.zeros(g.n_nodes, dtype=np.int64)
    if g.n_edges > 0:
        u = g.edges[:, 0]
        v = g.edges[:, 1]
        np.add.at(two_hop, u, degs[v])
        np.add.at(two_hop, v, degs[u])
    node_sig = sorted(
        (
            int(degs[i]),
            int(two_hop[i]),
            None if g.labels is None else int(g.labels[i]),
        )
        for i in range(g.n_nodes)
    )
    return (g.n_nodes, g.n_edges, tuple(node_sig))


def _collect_corpus_metrics(corpus: Sequence[Graph]) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {
        "density": [],
        "mean_degree": [],
        "clustering": [],
        "transitivity": [],
        "assortativity": [],
        "homophily": [],
    }
    for g in corpus:
        if g.n_nodes > 0:
            out["mean_degree"].append(2.0 * g.n_edges / g.n_nodes)
        for name, val in (
            ("density", metrics.density(g)),
            ("clustering", metrics.clustering(g)),
            ("transitivity", metrics.transitivity(g)),
            ("assortativity", metrics.assortativity(g)),
            ("homophily", metrics.homophily(g) if g.labels is not None else None),
        ):
            if val is not None:
                out[name].append(val)
    return out


def evaluate_generation(
    real_graphs: Sequence[Graph],
    generated_graphs: Sequence[Graph],
) -> dict[str, Any]:
    """Evaluate generated graphs against reference graphs using ``plekton.metrics``.

    Works in pure NumPy (does not require PyTorch). Compares distributions of
    ``density``, ``mean_degree``, ``clustering``, ``transitivity``,
    ``assortativity``, and (when labelled) ``homophily`` via exact 1D two-sample
    KS and Wasserstein-1 distances, plus ``uniqueness`` and ``novelty`` based on
    a permutation-invariant degree + 2-hop + label multiset fingerprint.
    """
    real = list(real_graphs)
    gen = list(generated_graphs)
    if not real or not gen:
        msg = "evaluate_generation requires non-empty real_graphs and generated_graphs"
        raise ValueError(msg)

    real_m = _collect_corpus_metrics(real)
    gen_m = _collect_corpus_metrics(gen)

    summary: dict[str, Any] = {}
    for key in real_m:
        ks, w1 = _ks_and_w1(real_m[key], gen_m[key])
        summary[key] = {
            "real_mean": float(np.mean(real_m[key])) if real_m[key] else None,
            "generated_mean": float(np.mean(gen_m[key])) if gen_m[key] else None,
            "ks": ks,
            "wasserstein1": w1,
        }

    real_fps = {_graph_fingerprint(g) for g in real}
    gen_fps = [_graph_fingerprint(g) for g in gen]
    uniqueness = len(set(gen_fps)) / float(len(gen_fps))
    novelty = sum(fp not in real_fps for fp in gen_fps) / float(len(gen_fps))

    return {
        "n_real": len(real),
        "n_generated": len(gen),
        "uniqueness": uniqueness,
        "novelty": novelty,
        "metrics": summary,
    }
