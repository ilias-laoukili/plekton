# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ilias Laoukili
"""Tests for optional ``plekton.diffusion`` (DiGress-style discrete graph diffusion)."""

from __future__ import annotations

import importlib.util
from typing import TYPE_CHECKING

import numpy as np
import plekton
import pytest
from plekton.diffusion import DIFFUSION_SCHEMA, DiscreteGraphDiffusion, evaluate_generation

if TYPE_CHECKING:
    from pathlib import Path

HAS_TORCH = importlib.util.find_spec("torch") is not None


def test_evaluate_generation_works_without_torch() -> None:
    """evaluate_generation runs in pure NumPy using plekton.metrics."""
    real = [plekton.generate_sbm(16, 2, 0.5, 0.05, seed=s) for s in range(10)]
    gen = [plekton.generate_sbm(16, 2, 0.5, 0.05, seed=100 + s) for s in range(10)]
    report = evaluate_generation(real, gen)
    assert report["n_real"] == 10
    assert report["n_generated"] == 10
    assert 0.0 <= report["uniqueness"] <= 1.0
    assert 0.0 <= report["novelty"] <= 1.0
    assert report["metrics"]["density"]["ks"] is not None
    assert report["metrics"]["homophily"]["real_mean"] is not None

    with pytest.raises(ValueError, match="non-empty"):
        evaluate_generation([], gen)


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
