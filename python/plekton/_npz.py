# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ilias Laoukili
"""Deterministic ``.npz`` reader/writer carrying ``plekton_schema`` and ``plekton_version``."""

from __future__ import annotations

import secrets
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.lib import format as np_format

from plekton._validate import check_attr_name, read_npz_str_scalar

if TYPE_CHECKING:
    from collections.abc import Mapping

# Fixed DOS epoch timestamp so identical inputs produce byte-identical .npz archives.
_ZIP_DATE = (1980, 1, 1, 0, 0, 0)


def write_npz(
    path: str | Path,
    arrays: Mapping[str, np.ndarray],
    *,
    schema: str,
    version: str,
    compressed: bool = True,
) -> Path:
    """Write a deterministic ``.npz`` archive with ``plekton_schema`` and ``plekton_version``.

    The archive is written to a temporary file in the same directory and renamed
    over ``path`` only once complete: a failure leaves any existing file intact.
    """
    out = Path(path)
    compression = zipfile.ZIP_DEFLATED if compressed else zipfile.ZIP_STORED
    payload: dict[str, np.ndarray] = {
        "plekton_schema": np.asarray(schema, dtype=str),
        "plekton_version": np.asarray(version, dtype=str),
    }
    for key in sorted(arrays):
        safe_key = check_attr_name(key, kind=".npz entry")
        payload[safe_key] = np.asarray(arrays[key])

    tmp = out.with_name(f".{out.name}.{secrets.token_hex(8)}.tmp")
    handle = tmp.open("xb")  # exclusive create: never clobbers another writer's file
    try:
        with handle, zipfile.ZipFile(handle, mode="w", compression=compression) as zf:
            for key, arr in payload.items():
                info = zipfile.ZipInfo(filename=f"{key}.npy", date_time=_ZIP_DATE)
                info.compress_type = compression
                with zf.open(info, mode="w", force_zip64=True) as entry:
                    np_format.write_array(entry, arr, allow_pickle=False)
        tmp.replace(out)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return out


def read_npz_schema(archive: Mapping[str, np.ndarray], expected: str) -> None:
    """Check that an open ``.npz`` archive declares ``plekton_schema == expected``.

    ``plekton_version`` is provenance only: it stays in the archive and is never
    copied into the loaded object's metadata, so a load-save cycle is byte-identical.
    """
    if "plekton_schema" not in archive:
        msg = f"missing 'plekton_schema' header in .npz archive (expected {expected!r})"
        raise ValueError(msg)
    schema = read_npz_str_scalar(archive, "plekton_schema")
    if schema != expected:
        msg = f"unsupported .npz schema {schema!r}; expected {expected!r}"
        raise ValueError(msg)
