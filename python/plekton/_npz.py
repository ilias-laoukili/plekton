# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ilias Laoukili
"""Deterministic ``.npz`` reader/writer carrying ``plekton_schema`` and ``plekton_version``."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.lib import format as np_format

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
    """Write a deterministic ``.npz`` archive with ``plekton_schema`` and ``plekton_version``."""
    out = Path(path)
    compression = zipfile.ZIP_DEFLATED if compressed else zipfile.ZIP_STORED
    payload: dict[str, np.ndarray] = {
        "plekton_schema": np.asarray(schema, dtype=str),
        "plekton_version": np.asarray(version, dtype=str),
    }
    for key in sorted(arrays):
        payload[key] = np.asarray(arrays[key])

    with zipfile.ZipFile(out, mode="w", compression=compression) as zf:
        for key, arr in payload.items():
            buf = io.BytesIO()
            np_format.write_array(buf, arr, allow_pickle=False)
            info = zipfile.ZipInfo(filename=f"{key}.npy", date_time=_ZIP_DATE)
            info.compress_type = compression
            zf.writestr(info, buf.getvalue())
    return out


def read_npz_schema(archive: Mapping[str, np.ndarray], expected: str) -> tuple[str, str | None]:
    """Validate ``plekton_schema`` in an open ``.npz`` archive and return ``(schema, version)``."""
    if "plekton_schema" not in archive:
        msg = f"missing 'plekton_schema' header in .npz archive (expected {expected!r})"
        raise ValueError(msg)
    schema = str(archive["plekton_schema"].item())
    if schema != expected:
        msg = f"unsupported .npz schema {schema!r}; expected {expected!r}"
        raise ValueError(msg)
    version = str(archive["plekton_version"].item()) if "plekton_version" in archive else None
    return schema, version
