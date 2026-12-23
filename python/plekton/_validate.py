# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ilias Laoukili
"""Shared internal scalar/array validators, package version, and zero-copy views."""

from __future__ import annotations

import json
import math
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any, NoReturn

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Mapping

INT64_MAX = (1 << 63) - 1

try:
    PKG_VERSION: str = version("plekton")
except PackageNotFoundError:  # pragma: no cover - editable source tree without dist-info
    PKG_VERSION = "0.0.0+unknown"


def check_int(name: str, value: object, *, minimum: int = 0) -> int:
    """Validate an integer scalar (rejecting ``bool``) with a lower bound."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        msg = f"{name} must be an integer, got {type(value).__name__}"
        raise TypeError(msg)
    val = int(value)
    if val < minimum:
        msg = f"{name} must be >= {minimum}, got {val}"
        raise ValueError(msg)
    return val


def check_float(
    name: str,
    value: object,
    *,
    allow_inf: bool = False,
    minimum: float | None = None,
    strictly_positive: bool = False,
) -> float:
    """Validate a real scalar (rejecting ``bool`` and ``NaN``/``Inf`` by default)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (int, float, np.integer, np.floating),
    ):
        msg = f"{name} must be a real number, got {type(value).__name__}"
        raise TypeError(msg)
    val = float(value)
    if math.isnan(val) or (not allow_inf and not math.isfinite(val)):
        msg = f"{name} must be finite, got {value}"
        raise ValueError(msg)
    if strictly_positive and val <= 0.0:
        msg = f"{name} must be > 0, got {val}"
        raise ValueError(msg)
    if minimum is not None and val < minimum:
        msg = f"{name} must be >= {minimum}, got {val}"
        raise ValueError(msg)
    return val


def readonly_view(arr: np.ndarray) -> np.ndarray:
    """Return a read-only view of ``arr`` without copying its buffer."""
    view = arr.view()
    view.setflags(write=False)
    return view


def check_attr_name(name: object, *, kind: str = "attribute") -> str:
    """Validate an attribute key so it is safe both in-memory and as a ZIP entry name."""
    if not isinstance(name, str):
        msg = f"{kind} keys must be strings, got {name!r}"
        raise TypeError(msg)
    if not name or "/" in name or "\\" in name or ".." in name or "\x00" in name:
        msg = (
            f"invalid {kind} name {name!r}: must be non-empty and must not contain "
            "'/', '\\\\', '..', or NUL"
        )
        raise ValueError(msg)
    return name


def check_uint64_fits_int64(arr: np.ndarray, name: str) -> None:
    """Reject ``uint64`` arrays with entries exceeding ``INT64_MAX`` before ``int64`` cast."""
    if arr.dtype == np.uint64 and arr.size > 0 and int(arr.max()) > INT64_MAX:
        msg = f"{name} contains value {int(arr.max())} exceeding int64 max ({INT64_MAX})"
        raise ValueError(msg)


def read_npz_required(archive: Mapping[str, np.ndarray], key: str) -> np.ndarray:
    """Fetch a required key from an open ``.npz`` archive, raising ``ValueError`` if missing."""
    if key not in archive:
        msg = f"missing required entry {key!r} in .npz archive"
        raise ValueError(msg)
    return np.asarray(archive[key])


def read_npz_int_scalar(archive: Mapping[str, np.ndarray], key: str) -> int:
    """Read a strict integer scalar from an ``.npz`` archive (rejects floats/bools/strings)."""
    arr = read_npz_required(archive, key)
    if arr.ndim != 0 or arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        msg = (
            f".npz entry {key!r} must be a 0-D integer scalar, "
            f"got shape {arr.shape}, dtype {arr.dtype}"
        )
        raise ValueError(msg)
    check_uint64_fits_int64(arr, key)
    return int(arr.item())


def read_npz_bool_scalar(archive: Mapping[str, np.ndarray], key: str) -> bool:
    """Read a strict boolean scalar from an ``.npz`` archive (rejects strings/ints/floats)."""
    arr = read_npz_required(archive, key)
    if arr.ndim != 0 or arr.dtype != np.bool_:
        msg = (
            f".npz entry {key!r} must be a 0-D bool scalar, "
            f"got shape {arr.shape}, dtype {arr.dtype}"
        )
        raise ValueError(msg)
    return bool(arr.item())


def read_npz_str_scalar(archive: Mapping[str, np.ndarray], key: str) -> str:
    """Read a strict 0-D string scalar from an ``.npz`` archive."""
    arr = read_npz_required(archive, key)
    if arr.ndim != 0 or not np.issubdtype(arr.dtype, np.str_):
        msg = (
            f".npz entry {key!r} must be a 0-D string scalar, "
            f"got shape {arr.shape}, dtype {arr.dtype}"
        )
        raise ValueError(msg)
    return str(arr.item())


def _reject_json_constant(token: str) -> NoReturn:
    msg = f"non-standard JSON constant {token!r} is not allowed in metadata_json"
    raise ValueError(msg)


def decode_metadata_json(
    archive: Mapping[str, np.ndarray],
    key: str = "metadata_json",
) -> dict[str, Any]:
    """Decode an optional strict JSON metadata dictionary from an open ``.npz`` archive."""
    if key not in archive:
        return {}
    raw: Any = json.loads(read_npz_str_scalar(archive, key), parse_constant=_reject_json_constant)
    if not isinstance(raw, dict):
        msg = f"{key} must decode to a dict, got {type(raw).__name__}"
        raise TypeError(msg)
    return raw
