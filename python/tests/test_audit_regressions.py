# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ilias Laoukili
"""Regression tests pinning every concrete bug uncovered during the repository audit."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import plekton
import pytest
from plekton import (
    Graph,
    distributions,
    fit,
    hetero,
    metrics,
    mixing_graph,
    null,
    sparsify,
    splits,
    sweep,
    temporal,
)
from plekton import _plekton as ext

if TYPE_CHECKING:
    from types import ModuleType

ROOT = Path(__file__).resolve().parents[2]


def _load_verus_sync_module(name: str = "verify_verus_sync_under_test") -> ModuleType:
    """Import ``scripts/verify_verus_sync.py`` dynamically for unit testing."""
    script = ROOT / "scripts" / "verify_verus_sync.py"
    spec = importlib.util.spec_from_file_location(name, script)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_fit_hawkes_undirected_rejects_mismatched_source_target_lengths() -> None:
    """FFI must never silently truncate mismatched sources/targets via .zip()."""
    with pytest.raises(ValueError, match="sources length"):
        ext.temporal.fit_hawkes_params_undirected(
            2,
            np.array([0, 1, 0, 1], dtype=np.int64),
            np.array([1, 0, 1, 0, 999999], dtype=np.int64),
            np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64),
            3.0,
        )


def test_temporal_uint64_wraparound_precision_and_immutability() -> None:
    """EventGraph rejects uint64>INT64_MAX, float64 precision-loss steps, and mutation."""
    with pytest.raises(ValueError, match="int64 max"):
        temporal.EventGraph(
            [[0, 1]],
            [0.0],
            n_nodes=2,
            event_ids=np.array([2**63], dtype=np.uint64),
        )

    eg_big_t = temporal.EventGraph([[0, 1], [0, 1]], [1e17, 1e17 + 16.0], n_nodes=2)
    with pytest.raises(ValueError, match="float64 precision"):
        eg_big_t.to_snapshot_graph(window_size=1.0, step=1.0)

    eg = temporal.EventGraph([[0, 1]], [0.0], n_nodes=2)
    with pytest.raises(AttributeError, match="immutable"):
        eg._n_nodes = 999  # type: ignore[misc]  # noqa: SLF001

    sg = temporal.generate_temporal_snapshots(6, 2, 3, p_in=0.5, p_out=0.1, seed=1)
    with pytest.raises(AttributeError, match="immutable"):
        sg._n_nodes = 999  # type: ignore[misc]  # noqa: SLF001

    sig = temporal.generate_coupled_signals(plekton.generate_sbm(6, 2, 0.5, 0.1, seed=1), 4, seed=2)
    with pytest.raises(AttributeError, match="immutable"):
        sig._graph = plekton.Graph([], n_nodes=1)  # type: ignore[misc]  # noqa: SLF001


def test_graph_rejects_bad_empty_arrays_and_unsafe_attr_names_and_corrupt_npz(
    tmp_path: Path,
) -> None:
    """Empty arrays still check shape/dtype; attr names reject traversal; .npz checks dtypes."""
    with pytest.raises(TypeError, match="integer"):
        plekton.Graph(np.empty((0, 5), dtype=str), n_nodes=3)
    with pytest.raises(ValueError, match="shape"):
        plekton.Graph(np.empty((0, 5), dtype=np.int64), n_nodes=3)
    with pytest.raises(TypeError, match="integer"):
        plekton.Graph.from_edge_index(np.empty((5, 0), dtype=str), n_nodes=3)
    with pytest.raises(TypeError, match="integer"):
        plekton.Graph([], n_nodes=0, labels=np.empty((0, 5), dtype=str))

    with pytest.raises(ValueError, match="invalid edge_attrs name"):
        plekton.Graph([[0, 1]], n_nodes=2, edge_attrs={"../escape": [1.0]})

    # Corrupted .npz with float edges or string directed flag must fail cleanly.
    bad_npz = tmp_path / "corrupt.npz"
    np.savez(
        bad_npz,
        plekton_schema=np.asarray("plekton.graph/v2", dtype=str),
        plekton_version=np.asarray("0.2.0", dtype=str),
        n_nodes=np.asarray(2, dtype=np.int64),
        directed=np.asarray("false", dtype=str),
        edges=np.asarray([[0.9, 1.9]], dtype=np.float64),
    )
    with pytest.raises(ValueError, match="0-D bool scalar"):
        plekton.Graph.from_npz(bad_npz)


def test_json_to_graph_and_networkx_strict_validation() -> None:
    """_plekton.json_to_graph validates edge bounds/simplicity; nx converters enforce parity."""
    bad_doc = {
        "metadata": {"schema": "plekton.graph/v2", "n_nodes": 2, "n_edges": 1},
        "nodes": [{"id": 0}, {"id": 1}],
        "edges": [{"source": 0, "target": 999}],
    }
    with pytest.raises(ValueError, match=r"outside 0\.\.2"):
        ext.json_to_graph(json.dumps(bad_doc))

    nx = pytest.importorskip("networkx")
    from plekton.nx import networkx_to_json, to_networkx  # noqa: PLC0415

    with pytest.raises(ValueError, match=r"outside 0\.\.2"):
        to_networkx(bad_doc)

    unknown_schema = {
        "metadata": {"schema": "plekton.graph/v99", "n_nodes": 2, "n_edges": 1},
        "nodes": [{"id": 0, "community": 0}, {"id": 1, "community": 1}],
        "edges": [{"source": 0, "target": 1}],
    }
    with pytest.raises(ValueError, match="schema"):
        to_networkx(unknown_schema)

    g_partial = nx.Graph()
    g_partial.add_node(0, features=[1.0, 2.0])
    g_partial.add_node(1)
    with pytest.raises(ValueError, match="all nodes or none"):
        networkx_to_json(g_partial)


def test_diffusion_rejects_unlabelled_single_node_and_malformed_checkpoint(
    tmp_path: Path,
) -> None:
    """Unlabelled 1-node graphs fail cleanly before backward; malformed checkpoints fail load."""
    torch = pytest.importorskip("torch")
    from plekton.diffusion import DIFFUSION_SCHEMA, DiscreteGraphDiffusion  # noqa: PLC0415

    model = DiscreteGraphDiffusion(n_steps=2, hidden_dim=8, n_layers=1, n_heads=2, seed=0)
    with pytest.raises(ValueError, match=r"outside \[2,"):
        model.fit([plekton.Graph([], n_nodes=1)], epochs=1, device="cpu")

    bad_ckpt = tmp_path / "bad.pt"
    torch.save({"plekton_schema": DIFFUSION_SCHEMA, "config": {}}, bad_ckpt)
    with pytest.raises(ValueError, match="malformed diffusion checkpoint"):
        DiscreteGraphDiffusion.load(bad_ckpt)


def test_null_distribution_chunked_custom_matches_rust_beyond_batch_boundary() -> None:
    """Chunked custom-callable null distribution stays identical to Rust across >32 samples."""
    g = plekton.generate_sbm(40, 2, 0.35, 0.05, seed=5)
    r_rust = null.null_distribution(g, "transitivity", n_samples=70, seed=123)
    r_py = null.null_distribution(g, plekton.metrics.transitivity, n_samples=70, seed=123)
    np.testing.assert_allclose(r_rust["samples"], r_py["samples"], rtol=1e-12, atol=1e-12)


def test_verify_verus_sync_rejects_assume_specification_and_unknown_chars() -> None:
    """Strict Verus sync script catches assume_specification and unrecognized characters."""
    mod = _load_verus_sync_module()
    assert "assume_specification" in mod.FORBIDDEN_TCB_TOKENS
    with pytest.raises(ValueError, match="unrecognized token"):
        mod.tokenize("fn f() { $ }")


def test_verus_sync_rejects_raw_string_and_nested_comment_tcb_bypasses() -> None:
    """Raw strings, nested block comments, cfg(not(test)), and missing verus! are handled safely."""
    mod = _load_verus_sync_module("verify_verus_sync_tcb")

    raw_bypass = 'verus! { fn f() { let _ = r#"hello"world"#; assume(false); } }'
    tokens = mod.tokenize(raw_bypass)
    assert "assume" in tokens

    nested = "/* outer /* inner */ still comment */ fn ok() { assume_termination(); }"
    tokens_nested = mod.tokenize(nested)
    assert "outer" not in tokens_nested
    assert "inner" not in tokens_nested
    assert "assume_termination" in tokens_nested
    assert "assume_termination" in mod.FORBIDDEN_TCB_TOKENS
    assert "exec_allows_no_decreases_clause" in mod.FORBIDDEN_TCB_TOKENS

    cfg_not_test = "#[cfg(not(test))] fn prod() { let x = 1; } #[cfg(test)] mod tests {}"
    stripped = mod._strip_kernel_tokens(mod.tokenize(cfg_not_test))  # noqa: SLF001
    assert "prod" in stripped
    assert "tests" not in stripped

    with pytest.raises(ValueError, match="verus!"):
        mod._extract_verus_body(mod.tokenize("fn bypass() {}"))  # noqa: SLF001


def test_ffi_graph_to_json_rejects_negative_and_self_loop_edges() -> None:
    """Direct FFI ``graph_to_json`` refuses self-loops and out-of-range/negative endpoints."""
    with pytest.raises(ValueError, match="non-negative"):
        ext.graph_to_json(np.array([[-1], [-1]], dtype=np.int64), 3, directed=False)
    with pytest.raises(ValueError, match="self-loop"):
        ext.graph_to_json(np.array([[1], [1]], dtype=np.int64), 3, directed=False)
    with pytest.raises(ValueError, match="out of bounds"):
        ext.graph_to_json(np.array([[0], [5]], dtype=np.int64), 3, directed=False)


def test_ffi_json_to_graph_rejects_non_canonical_undirected_edge() -> None:
    """Undirected JSON edges with ``source > target`` are rejected inside Rust FFI."""
    doc = {
        "metadata": {
            "schema": "plekton.graph/v2",
            "n_nodes": 3,
            "n_edges": 1,
            "directed": False,
            "weighted": False,
        },
        "nodes": [{"id": 0}, {"id": 1}, {"id": 2}],
        "edges": [{"source": 2, "target": 0}],
    }
    with pytest.raises(ValueError, match="canonical"):
        ext.json_to_graph(json.dumps(doc))
    with pytest.raises(ValueError, match="canonical"):
        Graph.from_json(doc)


def test_graph_npz_rejects_1d_schema_and_nan_metadata(tmp_path: Path) -> None:
    """NPZ loaders require 0-D string schema and strict JSON (no NaN/Infinity)."""
    undirected_scalar = np.bool_(0)
    bad_schema = tmp_path / "bad_schema.npz"
    np.savez(
        bad_schema,
        plekton_schema=np.array(["plekton.graph/v2"]),
        n_nodes=np.asarray(2, dtype=np.int64),
        directed=np.asarray(undirected_scalar, dtype=np.bool_),
        edges=np.array([[0, 1]], dtype=np.int64),
    )
    with pytest.raises(ValueError, match="0-D string"):
        Graph.from_npz(bad_schema)

    nan_meta = tmp_path / "nan_meta.npz"
    np.savez(
        nan_meta,
        plekton_schema=np.asarray("plekton.graph/v2", dtype=str),
        n_nodes=np.asarray(2, dtype=np.int64),
        directed=np.asarray(undirected_scalar, dtype=np.bool_),
        edges=np.array([[0, 1]], dtype=np.int64),
        metadata_json=np.asarray('{"x": NaN}', dtype=str),
    )
    with pytest.raises(ValueError, match="NaN"):
        Graph.from_npz(nan_meta)


@pytest.mark.requires_pyg
def test_to_pyg_weighted_gcn_directed_and_float32_bounds() -> None:
    """``to_pyg`` emits float32 ``edge_weight`` compatible with GCNConv and supports directed."""
    torch = pytest.importorskip("torch")
    nn_pyg = pytest.importorskip("torch_geometric.nn")
    from plekton.pyg import to_pyg  # noqa: PLC0415

    g = Graph(
        [[0, 1], [1, 2], [0, 2]],
        n_nodes=3,
        x=np.ones((3, 4), dtype=np.float32),
        weights=[0.5, 1.5, 2.0],
    )
    data = to_pyg(g)
    assert data.edge_weight is not None
    assert data.edge_weight.dtype == torch.float32
    conv1 = nn_pyg.GCNConv(4, 4)
    conv2 = nn_pyg.GCNConv(4, 2)
    out = conv2(
        conv1(data.x, data.edge_index, data.edge_weight).relu(),
        data.edge_index,
        data.edge_weight,
    )
    assert out.shape == (3, 2)

    dg = Graph([[0, 1], [1, 2]], n_nodes=3, directed=True, weights=[1.0, 2.0])
    ddata = to_pyg(dg)
    assert ddata.edge_index.shape == (2, 2)
    assert ddata.edge_weight is not None
    assert ddata.edge_weight.shape == (2,)
    assert ddata.edge_weight.dtype == torch.float32

    huge_g = Graph([[0, 1]], n_nodes=2, weights=[1e300])
    with pytest.raises(ValueError, match="float32"):
        to_pyg(huge_g)
    tiny_g = Graph([[0, 1]], n_nodes=2, weights=[1e-300])
    with pytest.raises(ValueError, match="float32"):
        to_pyg(tiny_g)


def test_temporal_regressions() -> None:
    """Cover EventGraph empty ids, decimal window slivers, scale-invariant OLS, span=0, FFI."""
    with pytest.raises((TypeError, ValueError)):
        temporal.EventGraph([[0, 1], [1, 2]], [0.0, 1.0], n_nodes=3, event_ids=[])
    with pytest.raises(ValueError, match="event_ids must have shape"):
        temporal.EventGraph(
            [[0, 1], [1, 2]],
            [0.0, 1.0],
            n_nodes=3,
            event_ids=np.empty(0, dtype=np.int64),
        )

    eg = temporal.EventGraph([[0, 1], [1, 2]], [0.0, 0.9], n_nodes=3)
    sg = eg.to_snapshot_graph(window_size=0.3)
    assert sg.n_steps == 4  # the event at 0.9 starts its own window
    assert sg.total_edges == 2

    base_g = plekton.generate_sbm(30, 2, 0.3, 0.05, seed=3)
    sig_ref = temporal.generate_coupled_signals(
        base_g,
        n_steps=40,
        n_dims=2,
        persistence=0.7,
        coupling=0.2,
        noise_std=0.1,
        seed=4,
    )
    fit_ref = temporal.fit_coupled_signals(sig_ref)
    for scale in (1e-8, 1e6):
        scaled = temporal.SignalGraph(base_g, sig_ref.signals * scale)
        fit_s = temporal.fit_coupled_signals(scaled)
        assert fit_s["persistence"] == pytest.approx(fit_ref["persistence"], abs=1e-6)
        assert fit_s["coupling"] == pytest.approx(fit_ref["coupling"], abs=1e-6)
        assert fit_s["r2"] is not None
        assert fit_s["r2"] == pytest.approx(fit_ref["r2"], abs=1e-6)

    unix_t = 1_700_000_000.0
    eg_instant = temporal.EventGraph([[0, 1], [1, 2]], [unix_t, unix_t], n_nodes=3)
    fitted_ev = temporal.fit_temporal_events(eg_instant, seed=0)
    assert fitted_ev["duration"] == 1.0

    strided_src = np.array([0, 99, 1, 99, 0, 99, 1, 99], dtype=np.int64)[::2]
    strided_dst = np.array([1, 99, 2, 99, 2, 99, 0, 99], dtype=np.int64)[::2]
    strided_ts = np.array([0.0, 99.0, 0.2, 99.0, 0.4, 99.0, 0.8, 99.0], dtype=np.float64)[::2]
    assert not strided_src.flags.c_contiguous
    b_dir, _ = ext.temporal.fit_hawkes_params(3, strided_src, strided_ts, 1.0)
    b_undir, _ = ext.temporal.fit_hawkes_params_undirected(
        3,
        strided_src,
        strided_dst,
        strided_ts,
        1.0,
    )
    assert 0.0 <= b_dir < 1.0
    assert 0.0 <= b_undir < 1.0


def test_splits_regressions() -> None:
    """Cover 10-class x 3-group packing, binary class-0 degeneracy, inverted spans, NumPy keys."""
    labels = np.tile(np.arange(10, dtype=np.int64), 3)
    groups = [f"g{i}" for i in range(3) for _ in range(10)]
    tr, va, te = splits.grouped_split(
        groups,
        fracs=(0.7, 0.15, 0.15),
        seed=0,
        labels=labels,
        strict=False,
    )
    assert tr.sum() > 0
    assert va.sum() > 0
    assert te.sum() > 0

    bin_groups = [f"b{i}" for i in range(4) for _ in range(2)]
    bin_labels = np.array([0, 0, 1, 1, 1, 1, 1, 1], dtype=np.int64)
    with pytest.raises(splits.DegenerateSplitError):
        splits.grouped_split(
            bin_groups,
            fracs=(0.5, 0.25, 0.25),
            seed=0,
            labels=bin_labels,
            strict=True,
        )

    with pytest.raises(ValueError, match="end_timestamps"):
        splits.temporal_split(
            np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
            end_timestamps=np.array([0.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
        )

    with pytest.raises(ValueError, match="labels must be 1-D"):
        splits.temporal_split(
            np.arange(8, dtype=np.float64),
            labels=np.array([0, 1], dtype=np.int64),
            strict=False,
        )

    with pytest.raises(ValueError, match="group_keys must not be empty"):
        splits.grouped_split(np.array([], dtype=str))  # type: ignore[arg-type]


@pytest.mark.requires_torch
def test_diffusion_regressions(tmp_path: Path) -> None:
    """Cover unlabelled corpus, variable sizes, categorical u=0, and checkpoint validation."""
    torch = pytest.importorskip("torch")
    from plekton import diffusion  # noqa: PLC0415

    probs = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.5, 0.5]])
    gen = torch.Generator().manual_seed(0)
    for _ in range(20):
        idx = diffusion._sample_categorical(probs, generator=gen)  # noqa: SLF001
        assert int(idx[0].item()) == 2
        assert int(idx[1].item()) in {1, 2}

    corpus = [
        Graph([[0, 1], [1, 2]], n_nodes=3),
        Graph([[0, 1], [1, 2], [2, 3], [0, 3]], n_nodes=4),
        Graph([[0, 1], [1, 2], [2, 3], [3, 4]], n_nodes=5),
    ]
    model = diffusion.DiscreteGraphDiffusion(n_steps=4, hidden_dim=16, n_layers=1, seed=7)
    model.fit(corpus, epochs=2, batch_size=3)
    sampled = model.sample(2, seed=11)
    assert len(sampled) == 2
    assert all(g.labels is None for g in sampled)

    ckpt = tmp_path / "model.pt"
    model.save(ckpt)
    loaded = diffusion.DiscreteGraphDiffusion.load(ckpt)
    assert loaded.sample(1, seed=11)[0].n_nodes == sampled[0].n_nodes

    payload = torch.load(ckpt, map_location="cpu", weights_only=True)
    bad_lbl = {
        **payload,
        "priors": {**payload["priors"], "label_values": [-1, 0], "m_node": [0.5, 0.5]},
    }
    bad_lbl_path = tmp_path / "bad_lbl.pt"
    torch.save(bad_lbl, bad_lbl_path)
    with pytest.raises(ValueError, match="label_values"):
        diffusion.DiscreteGraphDiffusion.load(bad_lbl_path)

    bad_probs = {
        **payload,
        "priors": {
            **payload["priors"],
            "size_probs": [0.0] * len(payload["priors"]["size_values"]),
        },
    }
    bad_probs_path = tmp_path / "bad_probs.pt"
    torch.save(bad_probs, bad_probs_path)
    with pytest.raises(ValueError, match="size_probs"):
        diffusion.DiscreteGraphDiffusion.load(bad_probs_path)


def test_sweep_bounded_workers_and_api_validation(tmp_path: Path) -> None:
    """Verify bounded-memory multi-worker sweep and strict scalar/dtype validation."""
    out_jsonl = tmp_path / "sweep.jsonl"
    base = {
        "model_type": "sbm",
        "parameters": {"n_nodes": 12, "n_communities": 2, "homophily": 0.7, "avg_degree": 3.0},
    }
    res = sweep.sweep(
        base=base,
        sweep_params={"homophily": [0.3, 0.5, 0.7]},
        count_per_config=2,
        base_seed=42,
        output_path=out_jsonl,
        keep_in_memory=False,
        workers=2,
    )
    assert res == []
    lines = out_jsonl.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 6
    parsed = [json.loads(line) for line in lines]
    assert [row["config"]["parameters"]["homophily"] for row in parsed] == [
        0.3,
        0.3,
        0.5,
        0.5,
        0.7,
        0.7,
    ]

    with pytest.raises(TypeError, match="features"):
        hetero.to_hetero_data(
            {"schema": hetero.SCHEMA, "features": ["bad"], "nodes": {}, "edges": []},
        )
    with pytest.raises(TypeError, match="src_type"):
        hetero.to_hetero_data(
            {
                "schema": hetero.SCHEMA,
                "nodes": {"a": ["1"]},
                "edges": [
                    {"src_type": 123, "relation": "r", "dst_type": "a", "edge_index": [[], []]}
                ],
            },
        )

    with pytest.raises(ValueError, match="finite"):
        distributions.RealisticFeatureModel({0: np.array([[1.0, np.nan]])})
    with pytest.raises(TypeError, match="real numeric"):
        distributions.RealisticFeatureModel({0: np.array([[True, False]])})

    g = plekton.generate_sbm(10, 2, 0.5, 0.1, seed=0)
    bad_bool = True
    with pytest.raises(TypeError, match="integer"):
        plekton.generate_sbm(bad_bool, 2, 0.5, 0.1, seed=0)
    with pytest.raises(ValueError, match=">= 0"):
        plekton.generate_ba(-5, seed=0)
    with pytest.raises(ValueError, match="2D"):
        plekton.generate_sbm_from_fit(4, [2, 2], [0.5, 0.1, 0.1, 0.5], seed=0)
    with pytest.raises(TypeError, match="integer"):
        fit.label_propagation(g, max_rounds=True, seed=0)
    with pytest.raises(ValueError, match=">= 0"):
        fit.overlapping_communities(g, rounds=-1, seed=0)
    with pytest.raises(TypeError, match="integer"):
        mixing_graph(bad_bool, mean_degree=1.0, seed=0)
    with pytest.raises(TypeError, match="real numeric"):
        sparsify.select_mask(g, np.ones(g.n_edges, dtype=bool), "threshold", 0.5)
    with pytest.raises(ValueError, match="1-D"):
        sparsify.select_mask(g, np.ones((g.n_edges, 1)), "threshold", 0.5)
    with pytest.raises(TypeError, match="integer"):
        sparsify.approx_effective_resistance(g, max_cg_iters=True, seed=0)

    disc = Graph([[0, 1], [2, 3]], n_nodes=4)
    with pytest.raises(TypeError, match="integer"):
        metrics.total_effective_resistance(disc, seed="bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="integer"):
        metrics.total_effective_resistance(disc, max_cg_iters=True)


def test_second_audit_regressions_temporal_diffusion_nx_and_verus_sync(tmp_path: Path) -> None:
    """Regressions for extreme signal weights, gapped windows, diffusion priors, nx, Verus sync."""
    # #4: fit_coupled_signals handles extreme edge weights (1e308) without NaN.
    g_heavy = Graph([[0, 1], [1, 2], [0, 2]], n_nodes=3, weights=[1e308, 1e308, 1e308])
    sg = temporal.generate_coupled_signals(
        g_heavy,
        n_steps=20,
        n_dims=2,
        coupling=0.25,
        persistence=0.6,
        noise_std=0.2,
        seed=7,
    )
    fitted = temporal.fit_coupled_signals(sg)
    assert np.isfinite(fitted["persistence"])
    assert np.isfinite(fitted["coupling"])
    assert np.isfinite(fitted["noise_std"])

    # #6: EventGraph.to_snapshot_graph keeps final event on boundary t1 when step > window_size.
    eg = temporal.EventGraph(
        n_nodes=3,
        edges=np.array([[0, 1], [1, 2], [0, 2]], dtype=np.int64),
        timestamps=np.array([0.0, 0.2, 1.0], dtype=np.float64),
        event_ids=np.array([0, 1, 2], dtype=np.int64),
    )
    snap = eg.to_snapshot_graph(window_size=0.5, step=1.0)
    assert snap.n_steps == 2
    assert snap.snapshots[0].n_edges == 2
    assert snap.snapshots[1].n_edges == 1

    # #10: DiscreteGraphDiffusion.load renormalizes m_edge and m_node within tolerance.
    torch = pytest.importorskip("torch")
    from plekton.diffusion import DiscreteGraphDiffusion  # noqa: PLC0415

    model = DiscreteGraphDiffusion(n_steps=2, hidden_dim=8, n_layers=1, n_heads=2, seed=0)
    corpus = [
        Graph([[0, 1], [1, 2]], n_nodes=3, labels=[0, 1, 0]),
        Graph([[0, 1], [0, 2]], n_nodes=3, labels=[1, 0, 1]),
    ]
    model.fit(corpus, epochs=1, device="cpu")
    ckpt = tmp_path / "drift_priors.pt"
    model.save(ckpt)
    payload = torch.load(ckpt, map_location="cpu", weights_only=True)
    payload["priors"]["m_edge"] = [0.50004, 0.50004]
    payload["priors"]["m_node"] = [0.50004, 0.50004]
    torch.save(payload, ckpt)
    reloaded = DiscreteGraphDiffusion.load(ckpt)
    assert np.isclose(sum(reloaded._m_edge), 1.0, atol=1e-12)  # noqa: SLF001
    assert reloaded._m_node is not None  # noqa: SLF001
    assert np.isclose(sum(reloaded._m_node), 1.0, atol=1e-12)  # noqa: SLF001

    # #12: to_networkx preserves original_id even when JSON key is unicode-escaped.
    pytest.importorskip("networkx")
    from plekton.nx import to_networkx  # noqa: PLC0415

    escaped_json = (
        '{"metadata":{"schema":"plekton.graph/v2","n_nodes":2,"n_edges":1,"directed":false,'
        '"weighted":false},"nodes":[{"id":0,"\\u006friginal_id":"alpha"},'
        '{"id":1,"\\u006friginal_id":"beta"}],"edges":[{"source":0,"target":1}]}'
    )
    nxg = to_networkx(escaped_json)
    assert nxg.nodes[0]["original_id"] == "alpha"
    assert nxg.nodes[1]["original_id"] == "beta"

    # #9: verify_verus_sync stops #[cfg(test)] skipping at ';' before the next exec function.
    script = ROOT / "scripts" / "verify_verus_sync.py"
    spec = importlib.util.spec_from_file_location("verify_verus_sync_cfg_test", script)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    stripped = mod._strip_kernel_tokens(  # noqa: SLF001
        mod.tokenize("#[cfg(test)] use std::collections::HashSet; pub fn real() -> usize { 1 }"),
    )
    assert stripped == ["pub", "fn", "real", "(", ")", "->", "usize", "{", "1", "}"]
