# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ilias Laoukili
"""Build-time helpers for the plekton docs site: one MkDocs hook, one Griffe extension.

``on_page_markdown`` turns the ``$...$`` LaTeX of the Markdown pages into MathML, which the
browser renders with its own math font: no JavaScript, no CDN.

``RestToMarkdown`` rewrites the reST markup left in plekton's docstrings, in the copy that
mkdocstrings reads (the source files stay as they are): ``:class:`~plekton.Graph```
becomes `` `plekton.Graph` ``, and a paragraph ending in ``::`` ends in ``:``, since the
indented block after it is already a Markdown code block. Double backticks need nothing:
Markdown reads them as code spans. Unindented ``>>>`` lines outside an Examples section,
which Markdown would read as nested quotes, are fenced as code.
"""

from __future__ import annotations

import re

import griffe
from latex2mathml.converter import convert

# shortcut: every $...$ pair on a line is read as inline math (true of every page today);
# switch to pymdownx.arithmatex's parser once a page needs a literal dollar sign.
_MATH = re.compile(r"\$([^$\n]+)\$")
_ROLE = re.compile(r":[a-z]+:`~?([^`]+)`")
_LITERAL_MARKER = re.compile(r"::$", re.MULTILINE)
_DOCTEST = re.compile(r">>>(?: |$)")
_SECTION_RULE = re.compile(r"-{3,}")


def _fence_doctests(text: str) -> str:
    """Fence each unindented doctest run, up to its blank line, outside an Examples section.

    Griffe already renders the doctests of a numpydoc Examples section as code.
    """
    lines = text.split("\n")
    out: list[str] = []
    section, fenced = "", False
    for i, line in enumerate(lines):
        if fenced and not line.strip():
            out.append("```")
            fenced = False
        if line.strip() and i + 1 < len(lines) and _SECTION_RULE.fullmatch(lines[i + 1].strip()):
            section = line.strip().lower()
        if not fenced and section not in {"example", "examples"} and _DOCTEST.match(line):
            out.append("```pycon")
            fenced = True
        out.append(line)
    if fenced:
        out.append("```")
    return "\n".join(out)


def on_page_markdown(markdown: str, **_kwargs: object) -> str:
    """Replace each ``$...$`` formula with MathML, wrapped in a span.

    Python-Markdown counts ``<math>`` as block-level: unwrapped, a formula opening a line
    would be taken for a raw HTML block.
    """
    return _MATH.sub(lambda match: f"<span>{convert(match[1])}</span>", markdown)


class RestToMarkdown(griffe.Extension):
    """Rewrite reST roles and literal-block markers in every docstring Griffe loads."""

    # on_instance, not on_object: Griffe fires on_object for members only, never for the
    # top-level package, and a docstring is already final when its object is created.
    def on_instance(self, *, obj: griffe.Object, **_kwargs: object) -> None:
        """Rewrite the docstring of ``obj`` before mkdocstrings parses it."""
        if obj.docstring is not None:
            text = _ROLE.sub(r"`\1`", obj.docstring.value)
            obj.docstring.value = _fence_doctests(_LITERAL_MARKER.sub(":", text))


if __name__ == "__main__":  # self-check: python docs/hooks.py
    sample = "Quick start\n-----------\n>>> f()\n1\n\nExamples\n--------\n>>> g()\n"
    fenced = "Quick start\n-----------\n```pycon\n>>> f()\n1\n```\n\nExamples\n--------\n>>> g()\n"
    assert _fence_doctests(sample) == fenced, _fence_doctests(sample)  # noqa: S101
