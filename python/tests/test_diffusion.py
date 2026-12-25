# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ilias Laoukili
"""Tests for optional ``plekton.diffusion`` (DiGress-style discrete graph diffusion)."""

from __future__ import annotations

import importlib.util
from typing import TYPE_CHECKING

import numpy as np
import plekton
import pytest
from plekton.diffusion import DIFFUSION_SCHEMA, DiscreteGraphDiffusion

if TYPE_CHECKING:
    from pathlib import Path

HAS_TORCH = importlib.util.find_spec("torch") is not None


def test_hyperparameter_validation_and_unfitted_guards() -> None:
    """DiscreteGraphDiffusion validates hyperparameters before touching torch."""
    with pytest.raises(ValueError, match="n_steps"):
        DiscreteGraphDiffusion(n_steps=1)
    with pytest.raises(ValueError, match="divisible"):
        DiscreteGraphDiffusion(hidden_dim=30, n_heads=4)
    with pytest.raises(ValueError, match="max_nodes"):
        DiscreteGraphDiffusion(max_nodes=1)
    with pytest.raises(TypeError, match="integer"):
        DiscreteGraphDiffusion(n_steps=True)

    model = DiscreteGraphDiffusion(n_steps=10, hidden_dim=16, n_layers=1, n_heads=2, seed=0)
    assert not model.is_fitted
    with pytest.raises(RuntimeError, match="not fitted"):
        model.sample(2)


@pytest.mark.requires_torch
@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
def test_fit_sample_save_load_and_determinism(tmp_path: Path) -> None:
    """Full fit -> sample -> save -> load lifecycle on small labelled graphs."""
    train = [plekton.generate_sbm(12, 2, 0.7, 0.05, seed=s) for s in range(16)]
    model = DiscreteGraphDiffusion(
        n_steps=12,
        hidden_dim=32,
        n_layers=2,
        n_heads=4,
        max_nodes=24,
        seed=42,
    )
    hist = model.fit(train, epochs=8, batch_size=8, lr=3e-3, device="cpu")
    assert model.is_fitted
    assert len(hist["loss"]) == 8
    assert np.isfinite(hist["loss"]).all()

    s1 = model.sample(4, seed=7, device="cpu")
    s2 = model.sample(4, seed=7, device="cpu")
    assert len(s1) == 4
    for g1, g2 in zip(s1, s2, strict=True):
        assert isinstance(g1, plekton.Graph)
        assert not g1.directed
        assert g1.labels is not None
        assert g2.labels is not None
        np.testing.assert_array_equal(g1.edges, g2.edges)
        np.testing.assert_array_equal(g1.labels, g2.labels)
        assert g1.metadata["model"] == "discrete_diffusion"

    ckpt = tmp_path / "diff.pt"
    model.save(ckpt)
    loaded = DiscreteGraphDiffusion.load(ckpt, device="cpu")
    assert loaded.is_fitted
    s3 = loaded.sample(4, seed=7, device="cpu")
    for g1, g3 in zip(s1, s3, strict=True):
        np.testing.assert_array_equal(g1.edges, g3.edges)
        assert g1.labels is not None
        assert g3.labels is not None
        np.testing.assert_array_equal(g1.labels, g3.labels)

    assert DIFFUSION_SCHEMA == "plekton.diffusion/v1"


@pytest.mark.requires_torch
@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
def test_the_global_torch_random_state_is_left_alone(tmp_path: Path) -> None:
    """Fit reseeded the caller's own random draws, and load advanced them."""
    import torch  # noqa: PLC0415 - optional extra, absent from the base test run

    train = [plekton.generate_sbm(10, 2, 0.5, 0.05, seed=s) for s in range(4)]
    model = DiscreteGraphDiffusion(n_steps=4, hidden_dim=8, n_layers=1, n_heads=2, seed=0)
    torch.manual_seed(123)
    before = torch.get_rng_state()
    model.fit(train, epochs=1, device="cpu")
    model.sample(2, seed=1, device="cpu")
    DiscreteGraphDiffusion.load(model.save(tmp_path / "m.pt"), device="cpu")
    assert torch.equal(torch.get_rng_state(), before)


@pytest.mark.requires_torch
@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
def test_load_refuses_a_size_prior_above_max_nodes(tmp_path: Path) -> None:
    """B19: an edited checkpoint sampled 200-node graphs under max_nodes=32."""
    import torch  # noqa: PLC0415 - optional extra, absent from the base test run

    train = [plekton.generate_sbm(12, 2, 0.5, 0.05, seed=s) for s in range(4)]
    model = DiscreteGraphDiffusion(
        n_steps=4,
        hidden_dim=8,
        n_layers=1,
        n_heads=2,
        max_nodes=32,
        seed=0,
    )
    model.fit(train, epochs=1)
    path = model.save(tmp_path / "m.pt")
    payload = torch.load(path, weights_only=True)
    payload["priors"]["size_values"], payload["priors"]["size_probs"] = [200], [1.0]
    torch.save(payload, path)
    with pytest.raises(ValueError, match="n_nodes=200, outside"):
        DiscreteGraphDiffusion.load(path)
