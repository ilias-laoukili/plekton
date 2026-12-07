# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ilias Laoukili
"""Build-time helper for the plekton docs site: a MkDocs hook.

``on_page_markdown`` turns the ``$...$`` LaTeX of the Markdown pages into MathML, which the
browser renders with its own math font: no JavaScript, no CDN.
"""

from __future__ import annotations

import re

from latex2mathml.converter import convert

# shortcut: every $...$ pair on a line is read as inline math (true of every page today);
# switch to pymdownx.arithmatex's parser once a page needs a literal dollar sign.
_MATH = re.compile(r"\$([^$\n]+)\$")


def on_page_markdown(markdown: str, **_kwargs: object) -> str:
    """Replace each ``$...$`` formula with MathML, wrapped in a span.

    Python-Markdown counts ``<math>`` as block-level: unwrapped, a formula opening a line
    would be taken for a raw HTML block.
    """
    return _MATH.sub(lambda match: f"<span>{convert(match[1])}</span>", markdown)
