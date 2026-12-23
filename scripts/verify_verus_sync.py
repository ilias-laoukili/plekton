# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ilias Laoukili
"""Audit Verus TCB hygiene and enforce token-level sync between plekton-verus and plekton-kernels.

Checks:
1. Zero forbidden TCB escape hatches in ``crates/plekton-verus/src/*.rs``
   (``assume``, ``admit``, ``external_body``, ``external_*_specification``, ``external``,
   ``unsafe``, ``unwrap``, ``expect``, ``todo``, ``unimplemented``, ``panic``).
2. Exact module parity between ``crates/plekton-verus/src/`` and ``crates/plekton-kernels/src/``.
3. Token-level executable identity: stripping Verus-only ghost items/annotations from
   ``crates/plekton-verus/src/<mod>.rs`` produces the exact same token sequence as
   ``crates/plekton-kernels/src/<mod>.rs`` (minus ``#[cfg(test)]`` unit tests and
   Rust-only attributes / ``const`` fn qualifiers).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERUS_SRC = ROOT / "crates" / "plekton-verus" / "src"
KERNELS_SRC = ROOT / "crates" / "plekton-kernels" / "src"

FORBIDDEN_TCB_TOKENS: frozenset[str] = frozenset(
    {
        "assume",
        "assume_specification",
        "assume_termination",
        "admit",
        "exec_allows_no_decreases_clause",
        "external_body",
        "external_fn_specification",
        "external_type_specification",
        "external_trait_specification",
        "external",
        "unsafe",
        "unwrap",
        "expect",
        "todo",
        "unimplemented",
        "panic",
    },
)

_TOKEN_RE = re.compile(
    r"""
    \s+                                       | # whitespace
    //[^\n]*                                  | # line comment
    "(?:\\.|[^"\\])*"                         | # string literal
    '(?:\\.|[^'\\])'                          | # char literal
    '[A-Za-z_][A-Za-z0-9_]*                   | # lifetime
    [A-Za-z_][A-Za-z0-9_]*                    | # identifier / keyword
    [0-9][0-9_]*(?:u128|u64|u32|u16|u8|usize)?| # integer literal
    =~~=| =~=| ~=| ===| !==| &&&| \|\|\||
    ==>| <==>| <=| >=| ==| !=| &&| \|\|| ::| ->| =>| \+=| -=|
    [{}()\[\];:,.\-+*/%<>!=&|^#@?~]
    """,
    re.VERBOSE,
)

_RAW_STR_START_RE = re.compile(r'(?:b|c)?r(#*)"')
_CFG_TEST_ATTR: list[str] = ["#", "[", "cfg", "(", "test", ")", "]"]
_CLAUSE_KEYWORDS: frozenset[str] = frozenset({"requires", "ensures", "invariant", "decreases"})
_BLOCK_EXPR_KEYWORDS: frozenset[str] = frozenset({"match", "if", "else"})
_CLOSE_FOR: dict[str, str] = {"{": "}", "(": ")", "[": "]"}
_MIN_PAREN_TOKENS = 2


def _scan_block_comment(source: str, start: int) -> int:
    """Return index past a possibly nested Rust ``/* ... */`` block comment."""
    depth = 1
    pos = start + 2
    n = len(source)
    while pos < n and depth > 0:
        two = source[pos : pos + 2]
        if two == "/*":
            depth += 1
            pos += 2
        elif two == "*/":
            depth -= 1
            pos += 2
        else:
            pos += 1
    if depth != 0:
        msg = f"unterminated block comment at offset {start}"
        raise ValueError(msg)
    return pos


def _scan_raw_string(source: str, start: int, hashes: str) -> int:
    """Return index past a Rust raw string literal starting at ``start``."""
    quote_pos = source.index('"', start)
    closing = '"' + hashes
    end_pos = source.find(closing, quote_pos + 1)
    if end_pos == -1:
        msg = f"unterminated raw string literal at offset {start}"
        raise ValueError(msg)
    return end_pos + len(closing)


def tokenize(source: str) -> list[str]:
    """Tokenize Rust/Verus source strictly, rejecting any unrecognized character."""
    tokens: list[str] = []
    pos = 0
    n = len(source)
    while pos < n:
        if source[pos : pos + 2] == "/*":
            pos = _scan_block_comment(source, pos)
            continue
        raw_match = _RAW_STR_START_RE.match(source, pos)
        if raw_match is not None:
            end = _scan_raw_string(source, pos, raw_match.group(1))
            tokens.append(source[pos:end])
            pos = end
            continue
        match = _TOKEN_RE.match(source, pos)
        if match is None:
            msg = f"unrecognized token starting with {source[pos : pos + 16]!r} at offset {pos}"
            raise ValueError(msg)
        tok = match.group(0)
        pos = match.end()
        if not tok[0].isspace() and not tok.startswith("//"):
            tokens.append(tok)
    return tokens


def find_matching(tokens: list[str], open_idx: int) -> int:
    """Return index of matching closing delimiter for ``tokens[open_idx]``."""
    opener = tokens[open_idx]
    closer = _CLOSE_FOR[opener]
    depth = 0
    for idx in range(open_idx, len(tokens)):
        if tokens[idx] == opener:
            depth += 1
        elif tokens[idx] == closer:
            depth -= 1
            if depth == 0:
                return idx
    msg = f"unmatched {opener!r} at token index {open_idx}"
    raise ValueError(msg)


def audit_tcb(path: Path) -> list[str]:
    """Return any forbidden TCB token violations in ``path``."""
    tokens = tokenize(path.read_text(encoding="utf-8"))
    rel = path.relative_to(ROOT)
    return [f"{rel}: forbidden TCB token {tok!r}" for tok in tokens if tok in FORBIDDEN_TCB_TOKENS]


def _skip_attribute(tokens: list[str], idx: int) -> int:
    """Skip an outer/inner attribute ``#[...]`` or ``#![...]`` starting at ``#``."""
    pos = idx + 1
    if pos < len(tokens) and tokens[pos] == "!":
        pos += 1
    if pos < len(tokens) and tokens[pos] == "[":
        return find_matching(tokens, pos) + 1
    return idx + 1


def _extract_verus_body(tokens: list[str]) -> list[str]:
    """Extract all ``verus! { ... }`` bodies and reject executable items outside them."""
    body: list[str] = []
    found_verus = False
    idx = 0
    n = len(tokens)
    while idx < n:
        tok = tokens[idx]
        if tok == "#":
            idx = _skip_attribute(tokens, idx)
            continue
        if tok == "use":
            while idx < n and tokens[idx] != ";":
                idx += 1
            idx += 1
            continue
        if idx + 2 < n and tok == "verus" and tokens[idx + 1] == "!" and tokens[idx + 2] == "{":
            end = find_matching(tokens, idx + 2)
            body.extend(tokens[idx + 3 : end])
            found_verus = True
            idx = end + 1
            continue
        msg = f"unexpected token {tok!r} outside verus! {{ ... }} at token index {idx}"
        raise ValueError(msg)
    if not found_verus:
        msg = "missing verus! { ... } block in verified module"
        raise ValueError(msg)
    return body


def _is_ghost_fn_start(tokens: list[str], idx: int) -> bool:
    """Detect ``[pub] [open|closed] spec fn`` or ``[pub] proof fn``."""
    pos = idx
    if pos < len(tokens) and tokens[pos] == "pub":
        pos += 1
    if pos < len(tokens) and tokens[pos] in {"open", "closed"}:
        pos += 1
    return pos + 1 < len(tokens) and tokens[pos] in {"spec", "proof"} and tokens[pos + 1] == "fn"


def _skip_through_brace_block(tokens: list[str], idx: int) -> int:
    """Advance from ``idx`` to just past the next balanced ``{ ... }`` block."""
    pos = idx
    while pos < len(tokens) and tokens[pos] != "{":
        pos = find_matching(tokens, pos) + 1 if tokens[pos] in _CLOSE_FOR else pos + 1
    if pos < len(tokens) and tokens[pos] == "{":
        return find_matching(tokens, pos) + 1
    return pos


def _skip_verus_clause(tokens: list[str], idx: int) -> int:
    """Skip a ``requires`` / ``ensures`` / ``invariant`` / ``decreases`` clause up to body ``{``."""
    n = len(tokens)
    pos = idx + 1
    while pos < n:
        tok = tokens[pos]
        if tok == "{":
            return pos
        if tok in _BLOCK_EXPR_KEYWORDS:
            pos = _skip_through_brace_block(tokens, pos + 1)
            continue
        pos = find_matching(tokens, pos) + 1 if tok in _CLOSE_FOR else pos + 1
    return pos


def _skip_angle_generics(tokens: list[str], idx: int) -> int:
    """Advance past a balanced ``<...>`` generic parameter list starting at ``<``."""
    depth = 0
    pos = idx
    while pos < len(tokens):
        if tokens[pos] == "<":
            depth += 1
        elif tokens[pos] == ">":
            depth -= 1
            if depth == 0:
                return pos + 1
        pos += 1
    return pos


def _skip_ghost_arg(tokens: list[str], idx: int, out: list[str]) -> int:
    """Skip a Verus ``Ghost(x)[: Ghost<T>][,]`` parameter or argument."""
    n = len(tokens)
    if out and out[-1] == ",":
        out.pop()
    pos = find_matching(tokens, idx + 1) + 1
    if pos + 2 < n and tokens[pos] == ":" and tokens[pos + 1] == "Ghost" and tokens[pos + 2] == "<":
        pos = _skip_angle_generics(tokens, pos + 2)
    if pos + 1 < n and tokens[pos] == "," and tokens[pos + 1] == ")":
        pos += 1
    return pos


def _skip_empty_proof_else(tokens: list[str], idx: int) -> int | None:
    """Return end index if ``else { proof { ... } }`` contains only a proof block."""
    n = len(tokens)
    if idx + 3 < n and tokens[idx + 1] == "{" and tokens[idx + 2] == "proof":
        block_end = find_matching(tokens, idx + 1)
        proof_end = find_matching(tokens, idx + 3)
        if proof_end + 1 == block_end:
            return block_end + 1
    return None


def _skip_let_ghost(tokens: list[str], idx: int) -> int:
    """Skip a ``let ghost ...;`` statement starting at ``let``."""
    pos = idx + 2
    n = len(tokens)
    while pos < n and tokens[pos] != ";":
        pos = find_matching(tokens, pos) + 1 if tokens[pos] in _CLOSE_FOR else pos + 1
    return pos + 1


def _strip_verus_tokens(tokens: list[str]) -> list[str]:
    """Strip Verus-only ghost items, clauses, and proof blocks from ``tokens``."""
    out: list[str] = []
    idx = 0
    n = len(tokens)
    while idx < n:
        tok = tokens[idx]

        if tok == "#":
            idx = _skip_attribute(tokens, idx)
            continue
        if _is_ghost_fn_start(tokens, idx):
            idx = _skip_through_brace_block(tokens, idx)
            continue
        if tok == "proof" and idx + 1 < n and tokens[idx + 1] == "{":
            idx = find_matching(tokens, idx + 1) + 1
            continue
        if tok == "else" and (after := _skip_empty_proof_else(tokens, idx)) is not None:
            idx = after
            continue
        if tok == "let" and idx + 1 < n and tokens[idx + 1] == "ghost":
            idx = _skip_let_ghost(tokens, idx)
            continue
        if tok == "Ghost" and idx + 1 < n and tokens[idx + 1] == "(":
            idx = _skip_ghost_arg(tokens, idx, out)
            continue
        if tok in _CLAUSE_KEYWORDS:
            idx = _skip_verus_clause(tokens, idx)
            continue
        if tok == "->" and idx + 4 < n and tokens[idx + 1] == "(" and tokens[idx + 3] == ":":
            close = find_matching(tokens, idx + 1)
            out.append("->")
            out.extend(tokens[idx + 4 : close])
            idx = close + 1
            continue

        out.append(tok)
        idx += 1
    return out


def _skip_cfg_test_item(tokens: list[str], idx: int) -> int:
    """Skip the Rust item after ``#[cfg(test)]`` (either ``...;`` or ``... { ... }``)."""
    pos = idx
    n = len(tokens)
    while pos < n and tokens[pos] == "#":
        pos = _skip_attribute(tokens, pos)
    while pos < n:
        tok = tokens[pos]
        if tok == ";":
            return pos + 1
        if tok == "{":
            return find_matching(tokens, pos) + 1
        pos = find_matching(tokens, pos) + 1 if tok in _CLOSE_FOR else pos + 1
    return pos


def _strip_kernel_tokens(tokens: list[str]) -> list[str]:
    """Strip Rust-only attributes, imports, ``const`` fn qualifiers, and ``#[cfg(test)]`` blocks."""
    out: list[str] = []
    idx = 0
    n = len(tokens)
    while idx < n:
        tok = tokens[idx]
        if tok == "#":
            next_idx = _skip_attribute(tokens, idx)
            attr_tokens = tokens[idx:next_idx]
            if attr_tokens == _CFG_TEST_ATTR:
                idx = _skip_cfg_test_item(tokens, next_idx)
                continue
            idx = next_idx
            continue
        if tok == "use":
            while idx < n and tokens[idx] != ";":
                idx += 1
            idx += 1
            continue
        if tok == "const" and idx + 1 < n and tokens[idx + 1] == "fn":
            idx += 1
            continue
        out.append(tok)
        idx += 1
    return out


def _split_top_level_comma(tokens: list[str]) -> int:
    """Return index of the first top-level comma in ``tokens``, or -1."""
    depth = 0
    for idx, tok in enumerate(tokens):
        if tok in _CLOSE_FOR:
            depth += 1
        elif tok in _CLOSE_FOR.values():
            depth -= 1
        elif tok == "," and depth == 0:
            return idx
    return -1


def _normalize_vec_set(tokens: list[str]) -> list[str]:
    """Normalize vstd ``vec.set(idx, val)`` to standard Rust ``vec[idx] = val``."""
    out: list[str] = []
    idx = 0
    n = len(tokens)
    while idx < n:
        if (
            idx + 3 < n
            and tokens[idx] == "."
            and tokens[idx + 1] == "set"
            and tokens[idx + 2] == "("
        ):
            close = find_matching(tokens, idx + 2)
            inner = tokens[idx + 3 : close]
            comma = _split_top_level_comma(inner)
            if comma != -1:
                out.append("[")
                out.extend(inner[:comma])
                out.extend(("]", "="))
                out.extend(inner[comma + 1 :])
                idx = close + 1
                continue
        out.append(tokens[idx])
        idx += 1
    return out


def _unwrap_outer_parens(tokens: list[str]) -> list[str]:
    """Unwrap one redundant outer pair of parentheses around an expression."""
    if (
        len(tokens) >= _MIN_PAREN_TOKENS
        and tokens[0] == "("
        and find_matching(tokens, 0) == len(tokens) - 1
    ):
        return tokens[1:-1]
    return tokens


def _match_assign_op(tokens: list[str], idx: int) -> tuple[list[str], int] | None:
    """Match ``<lhs> = <lhs> (+|-) <rhs>;`` and rewrite to ``<lhs> (+=|-=) <rhs>;``."""
    n = len(tokens)
    for lhs_len in (3, 1):
        eq = idx + lhs_len
        if eq >= n or tokens[eq] != "=":
            continue
        lhs = tokens[idx:eq]
        if tokens[eq + 1 : eq + 1 + lhs_len] != lhs:
            continue
        op_idx = eq + 1 + lhs_len
        if op_idx >= n or tokens[op_idx] not in {"+", "-"}:
            continue
        semi = op_idx + 1
        while semi < n and tokens[semi] != ";":
            semi += 1
        if semi < n:
            rhs = _unwrap_outer_parens(tokens[op_idx + 1 : semi])
            op = "+=" if tokens[op_idx] == "+" else "-="
            return [*lhs, op, *rhs, ";"], semi + 1
    return None


def _normalize_assign_ops(tokens: list[str]) -> list[str]:
    """Normalize ``x = x + rhs;`` / ``x = x - rhs;`` to ``x += rhs;`` / ``x -= rhs;``."""
    out: list[str] = []
    idx = 0
    n = len(tokens)
    while idx < n:
        rewritten = _match_assign_op(tokens, idx)
        if rewritten is not None:
            out.extend(rewritten[0])
            idx = rewritten[1]
            continue
        if tokens[idx] in {"+=", "-="} and idx + 2 < n and tokens[idx + 1] == "(":
            close = find_matching(tokens, idx + 1)
            if close + 1 < n and tokens[close + 1] == ";":
                out.append(tokens[idx])
                out.extend(tokens[idx + 2 : close])
                out.append(";")
                idx = close + 2
                continue
        out.append(tokens[idx])
        idx += 1
    return out


def _normalize_self_ctor(tokens: list[str], struct_name: str | None) -> list[str]:
    """Normalize ``<StructName> {`` to ``Self {``."""
    if struct_name is None:
        return tokens
    return [
        "Self" if tok == struct_name and i + 1 < len(tokens) and tokens[i + 1] == "{" else tok
        for i, tok in enumerate(tokens)
    ]


def _normalize_exec_idioms(tokens: list[str], *, struct_name: str | None) -> list[str]:
    """Apply the three explicit semantics-preserving vstd/clippy normalizations."""
    step1 = _normalize_vec_set(tokens)
    step2 = _normalize_assign_ops(step1)
    return _normalize_self_ctor(step2, struct_name)


def main() -> int:
    """Run TCB audit, module parity check, and executable token-stream comparison."""
    errors: list[str] = []

    verus_files = sorted(p.relative_to(VERUS_SRC).as_posix() for p in VERUS_SRC.rglob("*.rs"))
    kernel_files = sorted(p.relative_to(KERNELS_SRC).as_posix() for p in KERNELS_SRC.rglob("*.rs"))
    if verus_files != kernel_files:
        errors.append(f"module mismatch: verus={verus_files} vs kernels={kernel_files}")

    for name in verus_files:
        errors.extend(audit_tcb(VERUS_SRC / name))

    kernel_set = set(kernel_files)
    for name in verus_files:
        if name not in kernel_set:
            continue
        verus_raw = tokenize((VERUS_SRC / name).read_text(encoding="utf-8"))
        kernel_raw = tokenize((KERNELS_SRC / name).read_text(encoding="utf-8"))

        if name == "lib.rs":
            verus_exec = _strip_kernel_tokens(verus_raw)
            kernel_exec = _strip_kernel_tokens(kernel_raw)
        else:
            struct_name = "DisjointSet" if name == "union_find.rs" else None
            try:
                verus_body = _extract_verus_body(verus_raw)
            except ValueError as exc:
                errors.append(f"{name}: {exc}")
                continue
            verus_exec = _normalize_exec_idioms(
                _strip_verus_tokens(verus_body),
                struct_name=struct_name,
            )
            kernel_exec = _normalize_exec_idioms(
                _strip_kernel_tokens(kernel_raw),
                struct_name=struct_name,
            )

        if verus_exec != kernel_exec:
            diff_pos = next(
                (
                    i
                    for i in range(min(len(verus_exec), len(kernel_exec)))
                    if verus_exec[i] != kernel_exec[i]
                ),
                min(len(verus_exec), len(kernel_exec)),
            )
            v_ctx = " ".join(verus_exec[max(0, diff_pos - 4) : diff_pos + 8])
            k_ctx = " ".join(kernel_exec[max(0, diff_pos - 4) : diff_pos + 8])
            errors.append(
                f"{name}: executable mismatch at token {diff_pos}:\n"
                f"  plekton-verus:   {v_ctx}\n"
                f"  plekton-kernels: {k_ctx}",
            )

    if errors:
        for err in errors:
            sys.stderr.write(f"ERROR: {err}\n")
        return 1

    checked_mods = [name for name in verus_files if name != "lib.rs"]
    sys.stdout.write(
        f"Verus TCB & sync check PASSED: {len(checked_mods)} verified modules "
        f"({', '.join(checked_mods)}), 0 TCB violations, 100% executable token match.\n",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
