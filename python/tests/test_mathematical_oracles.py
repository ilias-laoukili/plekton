# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ilias Laoukili
"""Independent mathematical, differential, and statistical oracles for plekton.

Every test in this module cross-checks plekton's Rust/Python implementations
against an independent reference formula or library (`numpy.linalg.pinv`,
`scipy.sparse.csgraph`, `networkx`, or closed-form expectations from the cited
literature) so subtle implementation bugs in floating-point or stochastic code
cannot slip through.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import plekton
import pytest
from plekton import metrics, null, sparsify, splits, temporal

# ---------------------------------------------------------------------------
# Helpers — completely independent dense linear-algebra & textbook oracles
# ---------------------------------------------------------------------------


def _dense_laplacian(
    n_nodes: int,
    edges: np.ndarray,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Build exact dense weighted Laplacian L_w = D_w - W in float64."""
    lap = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    w = np.ones(len(edges), dtype=np.float64) if weights is None else np.asarray(weights, float)
    for (u, v), wt in zip(edges, w, strict=True):
        ui, vi = int(u), int(v)
        if ui == vi:
            continue
        lap[ui, ui] += wt
        lap[vi, vi] += wt
        lap[ui, vi] -= wt
        lap[vi, ui] -= wt
    return lap


def _exact_effective_resistances(
    n_nodes: int,
    edges: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Exact per-edge effective resistance and Kirchhoff index via dense pinv(L_w)."""
    lap = _dense_laplacian(n_nodes, edges, weights)
    pinv = np.linalg.pinv(lap, rcond=1e-12)
    r_edges = np.array(
        [
            pinv[int(u), int(u)] + pinv[int(v), int(v)] - 2.0 * pinv[int(u), int(v)]
            for u, v in edges
        ],
        dtype=np.float64,
    )
    r_total = float(n_nodes * np.trace(pinv))
    return r_edges, r_total


def _oracle_platonov_metrics(
    n_nodes: int,
    edges: np.ndarray,
    labels: np.ndarray,
) -> tuple[float, float, float]:
    """Independent reference implementation of Platonov et al. (NeurIPS 2023)."""
    adj: list[list[int]] = [[] for _ in range(n_nodes)]
    for u, v in edges:
        adj[int(u)].append(int(v))
        adj[int(v)].append(int(u))

    # Node homophily: mean over non-isolated nodes of same-label neighbour share.
    per_node = [
        sum(1 for nb in adj[u] if labels[nb] == labels[u]) / len(adj[u])
        for u in range(n_nodes)
        if adj[u]
    ]
    h_node = float(np.mean(per_node))

    # Edge homophily + degree-weighted class probabilities p(c) = D_c / (2E).
    n_edges = len(edges)
    h_edge = sum(1 for u, v in edges if labels[int(u)] == labels[int(v)]) / n_edges
    classes = sorted({int(c) for c in labels})
    deg_by_class = {
        c: sum(len(adj[u]) for u in range(n_nodes) if int(labels[u]) == c) for c in classes
    }
    p_bar = {c: deg_by_class[c] / (2.0 * n_edges) for c in classes}
    denom = 1.0 - sum(p * p for p in p_bar.values())
    h_adj = (h_edge - (1.0 - denom)) / denom

    # Label informativeness: I(y_u; y_v) / H(y_u) over directed edge endpoints.
    joint: dict[tuple[int, int], float] = {}
    for u, v in edges:
        cu, cv = int(labels[int(u)]), int(labels[int(v)])
        joint[(cu, cv)] = joint.get((cu, cv), 0.0) + 1.0 / (2.0 * n_edges)
        joint[(cv, cu)] = joint.get((cv, cu), 0.0) + 1.0 / (2.0 * n_edges)
    entropy = -sum(p * math.log(p) for p in p_bar.values() if p > 0.0)
    mi = sum(
        p_ab * math.log(p_ab / (p_bar[a] * p_bar[b]))
        for (a, b), p_ab in joint.items()
        if p_ab > 0.0
    )
    return h_node, h_adj, mi / entropy


def _oracle_disparity_pvalues(
    n_nodes: int,
    edges: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Exact Serrano et al. (PNAS 2009) per-edge min-endpoint p-values."""
    deg = np.zeros(n_nodes, dtype=np.int64)
    strength = np.zeros(n_nodes, dtype=np.float64)
    for (u, v), w in zip(edges, weights, strict=True):
        deg[int(u)] += 1
        deg[int(v)] += 1
        strength[int(u)] += float(w)
        strength[int(v)] += float(w)

    pvals = np.empty(len(edges), dtype=np.float64)
    for idx, ((u, v), w) in enumerate(zip(edges, weights, strict=True)):
        ui, vi = int(u), int(v)
        p_u = 1.0 if deg[ui] <= 1 else (1.0 - float(w) / strength[ui]) ** (deg[ui] - 1)
        p_v = 1.0 if deg[vi] <= 1 else (1.0 - float(w) / strength[vi]) ** (deg[vi] - 1)
        pvals[idx] = min(p_u, p_v)
    return pvals


def _bh_step_up_mask(pvals: np.ndarray, alpha: float) -> np.ndarray:
    """Independent Benjamini–Hochberg step-up rejection mask."""
    m = len(pvals)
    order = np.argsort(pvals, kind="mergesort")
    ranked = pvals[order]
    thresholds = alpha * (np.arange(1, m + 1, dtype=np.float64) / m)
    passing = np.nonzero(ranked <= thresholds)[0]
    mask = np.zeros(m, dtype=bool)
    if len(passing) > 0:
        cutoff = int(passing[-1])
        mask[order[: cutoff + 1]] = True
    return mask


# ---------------------------------------------------------------------------
# 1. Exact Effective Resistance & Kirchhoff Index vs dense L_w^+
# ---------------------------------------------------------------------------


def test_effective_resistance_matches_exact_pinv_on_canonical_and_weighted_graphs() -> None:
    """Verify approx_effective_resistance and total_effective_resistance against exact pinv(L_w)."""
    # Closed-form canonical families: K_n, P_n, C_n, Star S_n.
    n = 12
    complete_edges = np.array([(i, j) for i in range(n) for j in range(i + 1, n)], dtype=np.int64)
    path_edges = np.array([(i, i + 1) for i in range(n - 1)], dtype=np.int64)
    cycle_edges = np.vstack([path_edges, np.array([[0, n - 1]], dtype=np.int64)])
    star_edges = np.array([(0, i) for i in range(1, n)], dtype=np.int64)

    canonical_cases = [
        ("K_12", complete_edges, 2.0 / n, float(n - 1)),
        ("P_12", path_edges, 1.0, float(n * (n * n - 1) / 6)),
        ("C_12", cycle_edges, (n - 1.0) / n, float(n * (n * n - 1) / 12)),
        ("S_12", star_edges, 1.0, float((n - 1) ** 2)),
    ]

    for name, edges, expected_edge_r, expected_tot in canonical_cases:
        exact_r, exact_tot = _exact_effective_resistances(n, edges)
        np.testing.assert_allclose(exact_r, expected_edge_r, rtol=1e-10, err_msg=name)
        assert exact_tot == pytest.approx(expected_tot, rel=1e-10)

        g = plekton.Graph(n_nodes=n, edges=edges)
        got_r = sparsify.approx_effective_resistance(
            g,
            epsilon=0.05,
            max_dim=2048,
            cg_tol=1e-10,
            seed=42,
        )
        got_tot = metrics.total_effective_resistance(
            g,
            epsilon=0.05,
            max_dim=2048,
            cg_tol=1e-10,
            seed=42,
        )
        assert got_tot is not None
        # With k=2048 JL projections, relative error is well within 10% for every edge.
        np.testing.assert_allclose(got_r, exact_r, rtol=0.10, err_msg=f"{name} per-edge ER")
        assert got_tot == pytest.approx(exact_tot, rel=0.08)

    # Random weighted connected graph with wide conductance dynamic range (0.05 .. 50.0).
    rng = np.random.default_rng(123)
    base = plekton.generate_sbm(20, 2, 0.55, 0.15, seed=7)
    weights = np.exp(rng.uniform(math.log(0.05), math.log(50.0), size=base.n_edges))
    weighted = plekton.Graph(n_nodes=base.n_nodes, edges=base.edges, weights=weights)

    exact_w_r, exact_w_tot = _exact_effective_resistances(
        weighted.n_nodes,
        weighted.edges,
        weights,
    )
    got_w_r, diag = sparsify.approx_effective_resistance(
        weighted,
        epsilon=0.05,
        max_dim=2048,
        cg_tol=1e-10,
        seed=99,
        return_diagnostics=True,
    )
    assert diag["converged"] is True
    assert diag["total_effective_resistance"] == pytest.approx(exact_w_tot, rel=0.10)
    # Effective resistance on weighted graphs: R_eff(u, v) = (e_u - e_v)^T L_w^+ (e_u - e_v).
    np.testing.assert_allclose(got_w_r, exact_w_r, rtol=0.12)


# ---------------------------------------------------------------------------
# 2. Spectral Sparsification — Unbiasedness E[L_tilde] = L & Quadratic Forms
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["independent", "with_replacement"])
def test_spectral_sparsify_is_unbiased_in_expectation_and_preserves_quadratics(
    mode: Literal["independent", "with_replacement"],
) -> None:
    """Empirical average of reweighted Laplacians converges to exact L_G (weighted & unweighted)."""
    rng = np.random.default_rng(2026)
    base = plekton.generate_sbm(18, 2, 0.75, 0.20, seed=11)
    weights = rng.uniform(0.5, 4.0, size=base.n_edges)
    g = plekton.Graph(n_nodes=base.n_nodes, edges=base.edges, weights=weights)
    exact_lap = _dense_laplacian(g.n_nodes, g.edges, weights)

    n_trials = 120
    avg_lap = np.zeros_like(exact_lap)
    for trial in range(n_trials):
        sp = sparsify.spectral_sparsify(
            g,
            retention_ratio=0.6,
            mode=mode,
            n_samples=max(1, round(g.n_edges * 0.6)) if mode == "with_replacement" else None,
            epsilon=0.15,
            max_dim=512,
            seed=1000 + trial,
        )
        assert sp.weights is not None
        avg_lap += _dense_laplacian(sp.n_nodes, sp.edges, sp.weights)
    avg_lap /= n_trials

    rel_frob = float(np.linalg.norm(avg_lap - exact_lap, "fro") / np.linalg.norm(exact_lap, "fro"))
    assert rel_frob < 0.08, f"{mode}: E[L_tilde] drifted from L_G (rel_frob={rel_frob:.4f})"

    # Quadratic form preservation on mean-zero test vectors.
    for vec_idx in range(10):
        x = rng.standard_normal(g.n_nodes)
        x -= x.mean()
        q_exact = float(x @ exact_lap @ x)
        q_avg = float(x @ avg_lap @ x)
        assert q_avg == pytest.approx(q_exact, rel=0.10), f"{mode} quadratic #{vec_idx}"


# ---------------------------------------------------------------------------
# 3. Disparity Filter — Exact Serrano et al. (2009) Analytic Formula Oracle
# ---------------------------------------------------------------------------


def test_disparity_filter_matches_exact_serrano_formula_and_corrections() -> None:
    """Compare disparity_filter_mask and p-values against exact (1 - w/s)^(k-1) oracle."""
    rng = np.random.default_rng(77)
    base = plekton.generate_sbm(30, 3, 0.45, 0.08, seed=5)
    # Heavy-tailed weights so some edges are strongly significant and others are noise.
    weights = np.exp(rng.normal(0.0, 2.2, size=base.n_edges))
    g = plekton.Graph(n_nodes=base.n_nodes, edges=base.edges, weights=weights)

    oracle_p = _oracle_disparity_pvalues(g.n_nodes, g.edges, weights)

    for correction in ("none", "bonferroni", "bh"):
        for alpha in (0.01, 0.05, 0.2):
            mask, p_min, _p_adj = sparsify.disparity_filter_mask(
                g,
                alpha=alpha,
                correction=correction,  # type: ignore[arg-type]
                return_pvalues=True,
            )
            np.testing.assert_allclose(p_min, oracle_p, rtol=1e-11, atol=1e-13)
            if correction == "none":
                expected_mask = oracle_p <= alpha
            elif correction == "bonferroni":
                expected_mask = (oracle_p * g.n_edges) <= alpha
            else:
                expected_mask = _bh_step_up_mask(oracle_p, alpha)
            np.testing.assert_array_equal(
                mask,
                expected_mask,
                err_msg=f"disparity mismatch for correction={correction}, alpha={alpha}",
            )


# ---------------------------------------------------------------------------
# 4. Metric Backbone — Exact APSP Oracle (SciPy shortest_path)
# ---------------------------------------------------------------------------


def test_metric_backbone_matches_exact_scipy_apsp() -> None:
    """Verify metric_backbone_mask equals d(u, v) <= D_APSP(u, v) + eps * d(u, v) bit-for-bit."""
    csgraph = pytest.importorskip("scipy.sparse.csgraph")
    rng = np.random.default_rng(314)

    for seed in (1, 2, 3):
        g = plekton.generate_sbm(25, 3, 0.40, 0.05, seed=seed)
        distances = rng.uniform(0.1, 10.0, size=g.n_edges)
        eps = 1e-9

        got = sparsify.metric_backbone_mask(g, distances, epsilon=eps)

        adj = np.full((g.n_nodes, g.n_nodes), np.inf, dtype=np.float64)
        np.fill_diagonal(adj, 0.0)
        for (u, v), d in zip(g.edges, distances, strict=True):
            adj[int(u), int(v)] = float(d)
            adj[int(v), int(u)] = float(d)
        apsp = csgraph.shortest_path(adj, directed=False)
        expected = np.array(
            [
                float(d) <= float(apsp[int(u), int(v)]) + eps * float(d)
                for (u, v), d in zip(g.edges, distances, strict=True)
            ],
            dtype=bool,
        )
        np.testing.assert_array_equal(got, expected, err_msg=f"backbone mismatch seed={seed}")


# ---------------------------------------------------------------------------
# 5. GNN & Structural Metrics vs Independent NumPy / NetworkX Oracles
# ---------------------------------------------------------------------------


def test_dirichlet_energy_matches_exact_quadratic_form() -> None:
    """Verify standard and normalized Dirichlet energy against tr(X^T L X) in NumPy."""
    rng = np.random.default_rng(42)
    base = plekton.generate_sbm(24, 3, 0.40, 0.08, seed=13)
    x = rng.standard_normal((base.n_nodes, 5)).astype(np.float64)
    weights = rng.uniform(0.2, 5.0, size=base.n_edges)

    for w in (None, weights):
        g = plekton.Graph(n_nodes=base.n_nodes, edges=base.edges, x=x, weights=w)
        lap = _dense_laplacian(g.n_nodes, g.edges, w)
        deg = np.diag(lap)

        # Standard: 0.5 * sum_{(u,v)} w_uv ||x_u - x_v||^2 = 0.5 * tr(X^T L X)?
        # Note: L = D - W gives x^T L x = sum_{u<v} w_uv (x_u - x_v)^2; plekton divides by 2
        # only if summing directed pairs. Check exact definition: 0.5 * sum_{e=(u,v)}? Let's verify:
        # In plekton-metrics/src/dirichlet.rs: energy = sum_{(u,v) undirected} w_uv ||x_u - x_v||^2.
        expected_unnorm = float(np.trace(x.T @ lap @ x))
        got_unnorm = metrics.dirichlet_energy(g, normalized=False)
        assert got_unnorm == pytest.approx(expected_unnorm, rel=1e-6)

        inv_sqrt_d = np.divide(
            1.0,
            np.sqrt(deg),
            out=np.zeros_like(deg, dtype=np.float64),
            where=deg > 0.0,
        )
        x_norm = x * inv_sqrt_d[:, None]
        expected_norm = float(np.trace(x_norm.T @ lap @ x_norm))
        got_norm = metrics.dirichlet_energy(g, normalized=True)
        assert got_norm == pytest.approx(expected_norm, rel=1e-6)


def test_platonov_homophily_and_li_match_independent_reference() -> None:
    """Verify node_homophily, adjusted_homophily, and label_informativeness vs Platonov (2023)."""
    for p_in, p_out, seed in [(0.45, 0.05, 1), (0.05, 0.40, 2), (0.20, 0.20, 3)]:
        g = plekton.generate_sbm(45, 3, p_in, p_out, seed=seed)
        assert g.labels is not None
        exp_node, exp_adj, exp_li = _oracle_platonov_metrics(g.n_nodes, g.edges, g.labels)

        assert metrics.node_homophily(g) == pytest.approx(exp_node, abs=1e-12)
        assert metrics.adjusted_homophily(g) == pytest.approx(exp_adj, abs=1e-12)
        assert metrics.label_informativeness(g) == pytest.approx(exp_li, abs=1e-12)


def test_structural_metrics_and_similarities_match_networkx() -> None:
    """Differential check of clustering, transitivity, assortativity, components, density, sims."""
    nx = pytest.importorskip("networkx")
    for g in (
        plekton.generate_sbm(40, 4, 0.30, 0.04, seed=21),
        plekton.generate_ba(35, m=3, seed=22),
    ):
        g_nx = nx.Graph()
        g_nx.add_nodes_from(range(g.n_nodes))
        g_nx.add_edges_from((int(u), int(v)) for u, v in g.edges)

        assert metrics.components(g) == nx.number_connected_components(g_nx)
        assert metrics.density(g) == pytest.approx(nx.density(g_nx), abs=1e-12)
        assert metrics.transitivity(g) == pytest.approx(nx.transitivity(g_nx), abs=1e-12)
        assert metrics.clustering(g) == pytest.approx(nx.average_clustering(g_nx), abs=1e-12)
        assert metrics.assortativity(g) == pytest.approx(
            nx.degree_assortativity_coefficient(g_nx),
            abs=1e-10,
        )

        # Per-edge Jaccard & Adamic-Adar against direct NetworkX definitions.
        jacc = sparsify.similarity_scores(g, "jaccard")
        aa = sparsify.similarity_scores(g, "adamic_adar")
        for idx, (u_raw, v_raw) in enumerate(g.edges):
            u, v = int(u_raw), int(v_raw)
            nu = set(g_nx.neighbors(u))
            nv = set(g_nx.neighbors(v))
            inter = nu & nv
            union = nu | nv
            exp_j = len(inter) / len(union) if union else 0.0
            # plekton Adamic-Adar uses 1 / ln(deg(w) + 1) to stay finite for degree-1 hubs.
            exp_aa = sum(1.0 / math.log(g_nx.degree(w) + 1.0) for w in inter)
            assert jacc[idx] == pytest.approx(exp_j, abs=1e-12)
            assert aa[idx] == pytest.approx(exp_aa, abs=1e-12)


# ---------------------------------------------------------------------------
# 6. Statistical Fidelity Oracles for Generators & Null Models
# ---------------------------------------------------------------------------


def test_sbm_and_csbm_match_theoretical_expectations() -> None:
    """Monte Carlo moment checks proving SBM and cSBM hit theoretical formulas."""
    # SBM: empirical intra/inter densities over 40 draws stay within 4 binomial SE.
    n_nodes, k, p_in, p_out = 60, 3, 0.30, 0.05
    n_draws = 40
    intra_edges = 0
    inter_edges = 0
    for s in range(n_draws):
        g = plekton.generate_sbm(n_nodes, k, p_in, p_out, seed=500 + s)
        assert g.labels is not None
        same = g.labels[g.edges[:, 0]] == g.labels[g.edges[:, 1]]
        intra_edges += int(same.sum())
        inter_edges += int((~same).sum())

    block = n_nodes // k
    poss_intra = n_draws * k * (block * (block - 1) // 2)
    poss_inter = n_draws * (k * (k - 1) // 2) * (block * block)
    p_in_hat = intra_edges / poss_intra
    p_out_hat = inter_edges / poss_inter
    se_in = math.sqrt(p_in * (1.0 - p_in) / poss_intra)
    se_out = math.sqrt(p_out * (1.0 - p_out) / poss_inter)
    assert abs(p_in_hat - p_in) < 4.0 * se_in
    assert abs(p_out_hat - p_out) < 4.0 * se_out

    # cSBM: empirical feature covariance matches configured Cholesky covariance matrix.
    cov = [1.0, 0.6, 0.6, 1.0]
    g_csbm = plekton.generate_csbm(
        1_200,
        2,
        homophily=0.8,
        avg_degree=8.0,
        feat_dim=2,
        mu=0.0,
        covariance=cov,
        seed=77,
    )
    assert g_csbm.x is not None
    emp_cov = np.cov(g_csbm.x, rowvar=False)
    np.testing.assert_allclose(emp_cov, np.array([[1.0, 0.6], [0.6, 1.0]]), atol=0.12)


def test_agm_matches_exact_pair_probabilities() -> None:
    """AGM hits exact 1 - exp(-sum_c f_uc f_vc) for 0, 1, and 2 shared communities."""
    # 10 nodes in comm 0 only, 10 in both 0 & 1, 10 in comm 1 only.
    aff = np.zeros((30, 2), dtype=np.float64)
    f0, f1 = 0.5, 0.6
    aff[:20, 0] = f0
    aff[10:, 1] = f1
    expected_p0 = 1.0 - math.exp(-(f0 * f0))
    expected_p1 = 1.0 - math.exp(-(f1 * f1))
    expected_both = 1.0 - math.exp(-(f0 * f0 + f1 * f1))

    cnt_c0 = 0
    cnt_both = 0
    cnt_c1 = 0
    cnt_disjoint = 0
    n_agm = 80
    for s in range(n_agm):
        ga = plekton.generate_agm(aff, background_prob=0.0, seed=900 + s)
        for u_raw, v_raw in ga.edges:
            u, v = int(u_raw), int(v_raw)
            if u < 10 and v < 10:
                cnt_c0 += 1
            elif 10 <= u < 20 and 10 <= v < 20:
                cnt_both += 1
            elif u >= 20 and v >= 20:
                cnt_c1 += 1
            elif u < 10 and v >= 20:
                cnt_disjoint += 1

    pairs_10 = n_agm * (10 * 9 // 2)
    assert cnt_disjoint == 0
    assert cnt_c0 / pairs_10 == pytest.approx(expected_p0, abs=0.03)
    assert cnt_both / pairs_10 == pytest.approx(expected_both, abs=0.03)
    assert cnt_c1 / pairs_10 == pytest.approx(expected_p1, abs=0.03)


def test_temporal_hawkes_and_snapshots_match_theoretical_stationarity() -> None:
    """Verify Hawkes stationary rate & overdispersion vs Poisson, and Markovian snapshot density."""
    # Poisson (burstiness=0): per-node rate a_u = rate => total rate = N * rate, Fano ~ 1.
    n_nodes_ev = 30
    pois_rate = 4.0
    ev_pois = temporal.generate_temporal_events(
        n_nodes_ev,
        2,
        duration=200.0,
        rate=pois_rate,
        burstiness=0.0,
        seed=10,
    )
    assert ev_pois.n_events / 200.0 == pytest.approx(n_nodes_ev * pois_rate, rel=0.05)
    bins_pois, _ = np.histogram(ev_pois.timestamps, bins=40, range=(0.0, 200.0))
    fano_pois = float(np.var(bins_pois, ddof=1) / np.mean(bins_pois))
    assert 0.5 < fano_pois < 1.8

    # Self-exciting Hawkes (eta=0.6): mu_u = rate*(1-eta), alpha = eta*beta =>
    # stationary total rate = N * rate and asymptotic count Fano = 1 / (1 - eta)^2 = 6.25.
    eta = 0.6
    base_rate = 2.0
    ev_hawkes = temporal.generate_temporal_events(
        n_nodes_ev,
        2,
        duration=400.0,
        rate=base_rate,
        burstiness=eta,
        hawkes_decay=2.0,
        seed=11,
    )
    empirical_rate = ev_hawkes.n_events / 400.0
    theoretical_rate = n_nodes_ev * base_rate
    assert empirical_rate == pytest.approx(theoretical_rate, rel=0.08)
    bins_h, _ = np.histogram(ev_hawkes.timestamps, bins=40, range=(0.0, 400.0))
    fano_hawkes = float(np.var(bins_h, ddof=1) / np.mean(bins_h))
    expected_fano = 1.0 / ((1.0 - eta) ** 2)
    assert fano_hawkes == pytest.approx(expected_fano, rel=0.45)
    assert fano_hawkes > 2.5

    # Markovian snapshots: stationary intra/inter densities hold from t=0 through t=T-1.
    sn = temporal.generate_temporal_snapshots(
        60,
        3,
        n_steps=25,
        p_in=0.35,
        p_out=0.05,
        p_stay=0.80,
        seed=12,
    )
    snaps = sn.snapshots
    intra_rates = []
    inter_rates = []
    for g_t in snaps:
        assert g_t.labels is not None
        same = g_t.labels[g_t.edges[:, 0]] == g_t.labels[g_t.edges[:, 1]]
        intra_rates.append(float(same.sum()) / (3 * 20 * 19 / 2))
        inter_rates.append(float((~same).sum()) / (3 * 20 * 20))
    assert float(np.mean(intra_rates)) == pytest.approx(0.35, abs=0.03)
    assert float(np.mean(inter_rates)) == pytest.approx(0.05, abs=0.015)


def test_null_distribution_pvalue_formula_and_degree_invariants() -> None:
    """Verify Monte Carlo p-value formula (count + 1) / (n_valid + 1) and degree invariants."""
    g = plekton.generate_sbm(36, 3, 0.55, 0.04, seed=3)
    res = null.null_distribution(g, "transitivity", n_samples=40, seed=9)
    obs = res["observed"]
    samples = [s for s in res["samples"] if s is not None]
    assert obs is not None
    assert res["n_valid"] == len(samples)

    ge = sum(1 for s in samples if s >= obs)
    le = sum(1 for s in samples if s <= obs)
    assert res["p_greater"] == pytest.approx((ge + 1) / (len(samples) + 1), abs=1e-12)
    assert res["p_less"] == pytest.approx((le + 1) / (len(samples) + 1), abs=1e-12)

    # Rewiring preserves exact degrees across 20 random graphs.
    for seed in range(20):
        gr = plekton.generate_sbm(30, 3, 0.30, 0.08, seed=100 + seed)
        rw = null.rewire_degree_preserving(gr, seed=200 + seed)
        deg_orig = np.bincount(gr.edges.ravel(), minlength=gr.n_nodes)
        deg_rw = np.bincount(rw.edges.ravel(), minlength=rw.n_nodes)
        np.testing.assert_array_equal(deg_orig, deg_rw)


# ---------------------------------------------------------------------------
# 7. Leakage-Free Split Invariants (Zero Group Overlap & Strict Embargo)
# ---------------------------------------------------------------------------


def test_grouped_and_temporal_split_leakage_invariants() -> None:
    """Stress-test zero group leakage, exact partition, and strict chronological embargo."""
    rng = np.random.default_rng(404)
    for seed in range(15):
        n = 300
        groups = [f"grp_{i // 5}" for i in range(n)]
        labels = rng.integers(0, 3, size=n)
        tr, va, te = splits.grouped_split(groups, labels=labels, seed=seed)

        # Exact partition of all nodes.
        assert tr.shape == va.shape == te.shape == (n,)
        np.testing.assert_array_equal(tr.astype(int) + va.astype(int) + te.astype(int), np.ones(n))

        # Zero group leakage across splits.
        g_tr = {groups[i] for i in np.nonzero(tr)[0]}
        g_va = {groups[i] for i in np.nonzero(va)[0]}
        g_te = {groups[i] for i in np.nonzero(te)[0]}
        assert g_tr.isdisjoint(g_va)
        assert g_tr.isdisjoint(g_te)
        assert g_va.isdisjoint(g_te)

    # Chronological split with embargo: strict temporal separation.
    ts = np.sort(rng.uniform(0.0, 1000.0, size=500))
    embargo = 25.0
    tr_t, va_t, te_t = splits.temporal_split(ts, embargo_seconds=embargo)
    assert not np.any(tr_t & va_t)
    assert not np.any(tr_t & te_t)
    assert not np.any(va_t & te_t)
    assert float(ts[va_t].min()) >= float(ts[tr_t].max()) + embargo
    assert float(ts[te_t].min()) >= float(ts[va_t].max()) + embargo
