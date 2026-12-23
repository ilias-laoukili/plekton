# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ilias Laoukili
"""Parameter sweep utility for ``plekton``.

Generates graphs over a cross-product of parameter values by calling
the compiled Rust engine in a loop. Every graph gets an explicit seed, recorded
in its entry's ``config["seed"]``, so any graph of a sweep can be regenerated.

With a base seed — ``base_seed``, or else the ``"seed"`` of ``base`` — each
graph's seed is derived from that base seed, the graph's own configuration
(without its seed) and its replica number, through SHA-256 (see
:func:`plekton._seed.derive_seed`). Adding a value to the grid therefore leaves
the seed, and the graph, of every other entry unchanged, and the same entry gets
the same seed in every process. Without a base seed, each graph draws a fresh one.

Streaming output
----------------
Pass ``output_path`` to write results to disk as they are generated, which
lets you recover partial results if the sweep is interrupted:

- Files ending in ``.jsonl`` or ``.ndjson`` → one JSON object per line
  (JSON Lines / newline-delimited JSON).
- All other extensions (e.g. ``.json``) → a JSON array written when the
  sweep completes.

Quick start
-----------
>>> from plekton.sweep import sweep
>>> results = sweep(
...     base={"model_type": "csbm", "parameters": {
...         "n_nodes": 500, "n_communities": 4, "homophily": 0.5,
...         "avg_degree": 8.0, "features_dim": 16, "mu": 1.0,
...     }},
...     sweep_params={"homophily": [0.2, 0.5, 0.8]},
...     count_per_config=10,
...     base_seed=42,
... )
>>> len(results)
30
>>> results[0].keys()
dict_keys(['config', 'graph'])
"""

from __future__ import annotations

import contextlib
import copy
import itertools
import json
import os
import tempfile
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

import plekton as _rs
from plekton._seed import derive_seed, resolve_seed
from plekton._validate import check_int

if TYPE_CHECKING:
    from collections.abc import Iterator


def _base_seed(base: dict[str, Any], base_seed: int | None) -> int | None:
    """Return the seed every graph's seed derives from, or ``None`` to draw each one.

    ``base_seed`` comes first; when it is ``None`` the ``"seed"`` of ``base`` stands
    in for it, so a seeded base config gives distinct, reproducible replicas rather
    than copies of a single graph. Both given and different is ambiguous: refused.
    """
    in_base = base.get("seed")
    if base_seed is None:
        return None if in_base is None else resolve_seed(in_base)
    chosen = resolve_seed(base_seed)
    if in_base is not None and resolve_seed(in_base) != chosen:
        msg = f"base_seed={chosen} contradicts base['seed']={in_base!r}; give only one of them"
        raise ValueError(msg)
    return chosen


def _build_configs(
    base: dict[str, Any],
    sweep_params: dict[str, list[Any]],
    count: int,
    root: int | None,
) -> Iterator[dict[str, Any]]:
    keys = sorted(sweep_params.keys())
    for combo in itertools.product(*[sweep_params[key] for key in keys]):
        for replica in range(count):
            config = copy.deepcopy(base)
            config.setdefault("parameters", {})
            for k, v in zip(keys, combo, strict=True):
                config["parameters"][k] = v
            config["seed"] = (
                resolve_seed(None) if root is None else derive_seed(root, config, replica)
            )
            yield config


def _generate_entry(config: dict[str, Any]) -> dict[str, Any]:
    graph_json = _rs.generate_from_config(json.dumps(config))
    return {"config": config, "graph": json.loads(graph_json)}


def _iter_entries(
    configs: Iterator[dict[str, Any]],
    *,
    n_workers: int,
    stack: contextlib.ExitStack,
) -> Iterator[dict[str, Any]]:
    """Yield generated sweep entries in deterministic order with bounded in-flight memory."""
    if n_workers == 1:
        for cfg in configs:
            yield _generate_entry(cfg)
        return
    pool = stack.enter_context(ThreadPoolExecutor(max_workers=n_workers))
    max_inflight = 2 * n_workers
    pending: deque[Future[dict[str, Any]]] = deque()
    try:
        for cfg in configs:
            pending.append(pool.submit(_generate_entry, cfg))
            if len(pending) >= max_inflight:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()
    finally:
        for fut in pending:
            fut.cancel()


def sweep(
    base: dict[str, Any],
    sweep_params: dict[str, list[Any]],
    count_per_config: int = 1,
    base_seed: int | None = None,
    output_path: str | Path | None = None,
    *,
    keep_in_memory: bool = True,
    workers: int = 1,
) -> list[dict[str, Any]]:
    """Generate graphs over a cross-product of parameter values.

    Parameters
    ----------
    base:
        Base config dict (``model_type`` + ``parameters`` keys).
        Copied for each combination — the original is never mutated.
    sweep_params:
        Mapping of parameter name → list of values to sweep over.
        Keys must match fields inside ``base["parameters"]``.
        The cross-product of all lists is enumerated.
    count_per_config:
        Number of graphs to generate for each parameter combination
        (useful for averaging over random seeds).
    base_seed:
        The seed every graph's seed derives from, together with the graph's
        configuration (without its seed) and its replica number — see the module
        docstring. ``None`` uses the ``"seed"`` of ``base`` instead when it has one,
        and otherwise draws a fresh seed for every graph. Either way the seed that
        ran is in the entry's ``config["seed"]``.
    output_path:
        Optional path to write results to disk.

        - ``.jsonl`` / ``.ndjson`` — one compact JSON object per line,
          overwritten on start and flushed after each graph so partial results
          survive an interruption.
        - Any other extension (e.g. ``.json``) — a pretty-printed JSON
          array written atomically when the sweep finishes.
    keep_in_memory:
        When ``True`` (default), return all entries as a list. Set to ``False``
        with a ``.jsonl`` / ``.ndjson`` ``output_path`` to stream large sweeps in
        constant memory (returns ``[]``).
    workers:
        Number of worker threads (default ``1``). Because the Rust generator
        releases the GIL, ``workers > 1`` generates configurations in parallel
        while preserving deterministic output order.

    Returns
    -------
    list[dict]
        One entry per generated graph: ``{"config": {...}, "graph": {...}}``,
        or ``[]`` when ``keep_in_memory=False``.

    Raises
    ------
    ValueError
        If ``count_per_config < 1``, ``workers < 1``, ``keep_in_memory=False``
        without a ``.jsonl`` / ``.ndjson`` ``output_path``, if ``base_seed`` and
        ``base["seed"]`` contradict each other, or if a seeded config holds NaN/Inf.

    Examples
    --------
    Stream results to a JSON Lines file for large sweeps:

    >>> results = sweep(
    ...     base=get_preset("csbm-easy"),
    ...     sweep_params={"homophily": [0.2, 0.5, 0.8]},
    ...     count_per_config=5,
    ...     base_seed=42,
    ...     output_path="results.jsonl",
    ... )
    >>> len(results)
    15

    """
    count = check_int("count_per_config", count_per_config, minimum=1)
    n_workers = check_int("workers", workers, minimum=1)
    if not isinstance(keep_in_memory, bool):
        msg = f"keep_in_memory must be a bool, got {type(keep_in_memory).__name__}"
        raise TypeError(msg)
    root = _base_seed(base, base_seed)

    out_path = None if output_path is None else Path(output_path)
    jsonl_mode = out_path is not None and out_path.suffix.lower() in {".jsonl", ".ndjson"}
    if not keep_in_memory and not jsonl_mode:
        msg = "keep_in_memory=False requires a .jsonl or .ndjson output_path"
        raise ValueError(msg)

    configs = _build_configs(base, sweep_params, count, root)
    results: list[dict[str, Any]] = []
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)

    # newline="\n" on every write: text mode would otherwise write \r\n on Windows.
    with contextlib.ExitStack() as stack:
        jsonl_file = (
            stack.enter_context(out_path.open("w", encoding="utf-8", newline="\n"))
            if jsonl_mode and out_path is not None
            else None
        )
        for entry in _iter_entries(configs, n_workers=n_workers, stack=stack):
            if keep_in_memory:
                results.append(entry)
            if jsonl_file is not None:
                jsonl_file.write(json.dumps(entry, separators=(",", ":")) + "\n")
                jsonl_file.flush()

    if out_path is not None and not jsonl_mode:
        fd, tmp_name = tempfile.mkstemp(dir=out_path.parent, suffix=".tmp")
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                json.dump(results, handle, indent=2)
            tmp_path.replace(out_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

    return results
