# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ilias Laoukili
"""Tests for ``plekton.splits`` — leakage-free grouped & temporal splitters."""

from __future__ import annotations

import numpy as np
import pytest
from plekton.splits import (
    DegenerateSplitError,
    grouped_split,
    grouped_temporal_split,
    split_diagnostics,
    temporal_split,
)

_FRACTION_TOL = 0.10
_N_SPLITS = 3
_SUM_TOL = 1e-9


def _split_groups(group_keys: list[str], masks: tuple[np.ndarray, ...]) -> list[set[str]]:
    return [{group_keys[i] for i in range(len(group_keys)) if m[i]} for m in masks]


def _concentrated_corpus() -> tuple[list[str], np.ndarray]:
    """One dominant group holds 88% of rows; one smaller group is 100% positive."""
    pos_groups = [
        ("g0", 9076, 162),
        ("g1", 784, 168),
        ("g2", 122, 122),
        ("g3", 8, 6),
        ("g4", 2, 1),
        ("g5", 1, 1),
    ]
    neg_groups = [
        ("n0", 72),
        ("n1", 57),
        ("n2", 18),
        ("n3", 136),
        ("n4", 5),
        ("n5", 6),
        ("n6", 5),
        ("n7", 5),
        ("n8", 3),
    ]
    keys: list[str] = []
    labels: list[int] = []
    for key, rows, pos in pos_groups:
        keys += [key] * rows
        labels += [1] * pos + [0] * (rows - pos)
    for key, rows in neg_groups:
        keys += [key] * rows
        labels += [0] * rows
    return keys, np.array(labels)


def test_grouped_split_is_disjoint_and_covers_all_nodes() -> None:
    """Masks are pairwise disjoint and cover every node."""
    group_keys = [f"grp-{i % 20}" for i in range(400)]
    train, val, test = grouped_split(group_keys, seed=7)
    assert not (train & val).any()
    assert not (train & test).any()
    assert not (val & test).any()
    assert int((train | val | test).sum()) == len(group_keys)


def test_grouped_split_no_group_spans_two_splits() -> None:
    """Every group lands in exactly one split."""
    group_keys = [f"grp-{i % 13}" for i in range(260)]
    train, val, test = grouped_split(group_keys, seed=3)
    g_train, g_val, g_test = _split_groups(group_keys, (train, val, test))
    assert g_train.isdisjoint(g_val)
    assert g_train.isdisjoint(g_test)
    assert g_val.isdisjoint(g_test)
    assert g_train | g_val | g_test == set(group_keys)


def test_grouped_split_is_deterministic() -> None:
    """Same seed reproduces identical masks; another seed changes the partition."""
    group_keys = [f"g{i % 37}" for i in range(500)]
    a = grouped_split(group_keys, seed=11)
    b = grouped_split(group_keys, seed=11)
    for ma, mb in zip(a, b, strict=True):
        assert (ma == mb).all()
    c = grouped_split(group_keys, seed=12)
    assert not all((ma == mc).all() for ma, mc in zip(a, c, strict=True))


def test_grouped_split_rejects_bad_fractions() -> None:
    """Fractions not summing to 1.0 raise ValueError."""
    with pytest.raises(ValueError, match="sum"):
        grouped_split(["a", "b", "c"], fracs=(0.5, 0.3, 0.1), seed=0)


def test_grouped_split_stratifies_positives_across_splits() -> None:
    """Positive-bearing groups are distributed across every active split."""
    group_keys: list[str] = []
    labels: list[int] = []
    for _ in range(500):
        group_keys.append("dom")
        labels.append(0)
    labels[0] = labels[1] = 1
    for g in range(5):
        for _ in range(10):
            group_keys.append(f"pos{g}")
            labels.append(1)
    for g in range(4):
        for _ in range(8):
            group_keys.append(f"neg{g}")
            labels.append(0)
    y = np.array(labels)

    train, val, test = grouped_split(group_keys, seed=1, labels=y, strict=False)
    for m in (train, val, test):
        assert m.any()
        assert int(y[m].sum()) > 0
    dom_idx = [i for i, k in enumerate(group_keys) if k == "dom"]
    assert train[dom_idx].all()


def test_split_diagnostics_reports_realised_fractions_and_priors() -> None:
    """Diagnostics report realised fractions, counts, and per-split positive priors."""
    keys = [f"g{i // 100}" for i in range(1000)]
    y = np.zeros(len(keys), dtype=int)
    y[::10] = 1
    masks = grouped_split(keys, seed=5, labels=y)

    diag = split_diagnostics(masks, keys, labels=y)
    assert len(diag["realised_fracs"]) == _N_SPLITS
    assert abs(sum(diag["realised_fracs"]) - 1.0) < _SUM_TOL
    assert sum(diag["counts"]) == len(keys)
    assert len(diag["positive_priors"]) == _N_SPLITS
    assert diag["n_groups"] == 10

    unlabelled = split_diagnostics(masks, keys, labels=None)
    assert unlabelled["positive_priors"] is None
    assert unlabelled["global_positive_prior"] is None


def test_grouped_split_raises_on_degenerate_sizes_and_attaches_diagnostics() -> None:
    """A dominant group collapsing the test split raises DegenerateSplitError."""
    keys, y = _concentrated_corpus()
    with pytest.raises(DegenerateSplitError, match="test") as raised:
        grouped_split(keys, fracs=(0.64, 0.16, 0.20), seed=7, labels=y)
    assert raised.value.diagnostics["n_groups"] == 15
    assert raised.value.diagnostics["realised_fracs"][2] < _FRACTION_TOL


def test_grouped_split_rejects_skewed_class_priors() -> None:
    """A 100%-positive group landing alone triggers the prior-skew guard."""
    keys: list[str] = []
    labels: list[int] = []

    def add(key: str, rows: int, pos: int) -> None:
        keys.extend([key] * rows)
        labels.extend([1] * pos + [0] * (rows - pos))

    add("big", 1000, 20)
    add("mid", 600, 60)
    add("pure-pos", 300, 300)
    for i in range(20):
        add(f"neg{i}", 50, 0)

    with pytest.raises(DegenerateSplitError, match="prior"):
        grouped_split(keys, fracs=(0.64, 0.16, 0.20), seed=1, labels=np.array(labels))


def test_grouped_split_accepts_well_conditioned_corpus() -> None:
    """A balanced multi-group corpus passes cleanly within tolerances."""
    keys: list[str] = []
    labels: list[int] = []
    for i in range(200):
        n = 50
        pos = 5 if i % 3 == 0 else 0
        keys.extend([f"group-{i}"] * n)
        labels.extend([1] * pos + [0] * (n - pos))
    y = np.array(labels)

    train, val, test = grouped_split(keys, fracs=(0.64, 0.16, 0.20), seed=3, labels=y)
    diag = split_diagnostics((train, val, test), keys, labels=y)
    for realised, requested in zip(diag["realised_fracs"], (0.64, 0.16, 0.20), strict=True):
        assert abs(realised - requested) < _FRACTION_TOL
    assert all(prior > 0.0 for prior in diag["positive_priors"])


def test_temporal_split_orders_chronologically_and_applies_embargo() -> None:
    """Chronological cuts purge records whose end time crosses the boundary + embargo."""
    starts = np.arange(100, dtype=float)
    ends = starts.copy()
    ends[60] = 90.0  # straddles train/val boundary
    train, val, test = temporal_split(
        starts,
        fracs=(0.64, 0.16, 0.20),
        end_timestamps=ends,
        embargo_seconds=1.0,
    )
    assert not train[60]
    assert not (train & val).any()
    assert not (val & test).any()
    assert starts[train].max() < starts[val].min() < starts[test].min()


def test_grouped_temporal_split_refuses_straddling_groups() -> None:
    """A group present in both past and future raises DegenerateSplitError."""
    starts = np.arange(100, dtype=float)
    keys = [f"g{i % 5}" for i in range(100)]
    with pytest.raises(DegenerateSplitError, match=r"straddle|appear on both sides"):
        grouped_temporal_split(starts, keys, fracs=(0.64, 0.16, 0.20))


def test_temporal_split_embargo_is_monotonic_and_handles_zero_train_frac() -> None:
    """Larger embargo removes strictly more rows; fracs[0]==0 yields an empty train mask."""
    starts = np.arange(100, dtype=float)
    ends = starts.copy()
    ends[60] = 63.5  # crosses train_end=63.0 by 0.5s

    tr_small, va_small, te_small = temporal_split(
        starts,
        fracs=(0.64, 0.16, 0.20),
        end_timestamps=ends,
        embargo_seconds=1.0,
        strict=False,
    )
    tr_large, va_large, te_large = temporal_split(
        starts,
        fracs=(0.64, 0.16, 0.20),
        end_timestamps=ends,
        embargo_seconds=5.0,
        strict=False,
    )
    assert not tr_small[60]
    assert not tr_large[60]
    assert int(va_large.sum()) < int(va_small.sum())
    assert int(te_large.sum()) < int(te_small.sum())

    tr0, va0, te0 = temporal_split(starts, fracs=(0.0, 0.5, 0.5), strict=False)
    assert not tr0.any()
    assert int(va0.sum()) + int(te0.sum()) == len(starts)

    with pytest.raises(ValueError, match="embargo_seconds"):
        temporal_split(starts, embargo_seconds=-1.0)


def test_grouped_split_validates_inputs_and_handles_fewer_groups_than_splits() -> None:
    """Empty keys, negative fracs, length mismatches, and <3 groups behave cleanly."""
    with pytest.raises(ValueError, match="empty"):
        grouped_split([], seed=0)
    with pytest.raises(ValueError, match="non-negative"):
        grouped_split(["a", "b", "c"], fracs=(-0.2, 0.6, 0.6), seed=0)
    with pytest.raises(ValueError, match="entries"):
        grouped_split(["a", "b", "c"], labels=np.array([0, 1]), seed=0)

    # Only 2 groups for 3 splits must not crash _rescue_empty_splits.
    tr, va, te = grouped_split(["a", "a", "b", "b"], seed=0, strict=False)
    assert int((tr | va | te).sum()) == 4


def test_two_way_temporal_split_does_not_purge_tail_val_and_validates_inputs() -> None:
    """With fracs[2] == 0, val is the final split and its tail intervals must not be purged."""
    starts = np.arange(10.0)
    ends = starts + 2.0  # every record ends after its start
    _tr, va, te = temporal_split(starts, fracs=(0.8, 0.2, 0.0), end_timestamps=ends, strict=False)
    assert not te.any()
    assert int(va.sum()) == 2
    assert va[8]
    assert va[9]

    with pytest.raises(ValueError, match="size_tolerance"):
        temporal_split(starts, size_tolerance=float("nan"))
    with pytest.raises(ValueError, match="prior_tolerance"):
        grouped_split(["a", "b", "c"], prior_tolerance=float("nan"), seed=0)
    with pytest.raises(ValueError, match="1-D"):
        temporal_split(np.zeros((2, 3)))
    with pytest.raises(ValueError, match="non-negative integers"):
        grouped_split(["a", "b", "c"], labels=np.array([0.0, 1.5, 0.0]), seed=0)
    with pytest.raises(ValueError, match="non-negative integers"):
        grouped_split(["a", "b", "c"], labels=np.array([-1, 0, 1]), seed=0)


def test_grouped_split_multiclass_stratification_and_determinism() -> None:
    """Multi-class integer labels (e.g. cSBM) stratify cleanly without group leakage."""
    n = 400
    groups = [f"g{i // 4}" for i in range(n)]
    labels = np.array([i % 4 for i in range(n)], dtype=np.int64)

    tr1, va1, te1 = grouped_split(groups, fracs=(0.64, 0.16, 0.20), labels=labels, seed=42)
    tr2, va2, te2 = grouped_split(groups, fracs=(0.64, 0.16, 0.20), labels=labels, seed=42)
    np.testing.assert_array_equal(tr1, tr2)
    np.testing.assert_array_equal(va1, va2)
    np.testing.assert_array_equal(te1, te2)
    assert int((tr1 | va1 | te1).sum()) == n
    assert not (tr1 & va1).any()
    assert not (tr1 & te1).any()
    assert not (va1 & te1).any()

    # Every class appears in every split near its 25% global rate.
    for mask in (tr1, va1, te1):
        for cls in range(4):
            rate = float((labels[mask] == cls).mean())
            assert 0.15 <= rate <= 0.35

    # Degeneracy check: a class trapped inside a single group fails under strict=True.
    skewed_groups = [f"g{i // 4}" for i in range(40)]
    skewed_labels = np.array([0] * 12 + [1] * 12 + [2] * 12 + [3] * 4, dtype=np.int64)
    with pytest.raises(DegenerateSplitError, match="class 3"):
        grouped_split(skewed_groups, labels=skewed_labels, seed=0)
