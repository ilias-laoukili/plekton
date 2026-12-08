# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ilias Laoukili
"""Build the plekton docs site into site/: ``python docs/build.py``.

MkDocs renders the guide and the Python API, with the chrome of docs/overrides/ in its
templates. cargo doc renders the Rust crates, copied under rust/, and this script gives each
rustdoc page the same chrome. Pagefind then indexes both for the topbar's search. Needs the
docs dependency group and a Rust toolchain. Ported from anamorph's docs/scripts/build.sh.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
CHROME = ROOT / "docs" / "overrides"
# rustdoc pages load the site's stylesheets, then rustdoc's adapter; plekton's icon replaces Rust's.
RUSTDOC_HEAD = (
    '<link rel="icon" href="/plekton/assets/favicon.svg">'
    '<link rel="stylesheet" href="/plekton/stylesheets/branding.css">'
    '<link rel="stylesheet" href="/plekton/stylesheets/rustdoc.css">'
)
RUSTDOC_ICONS = re.compile(r'<link rel="(?:alternate )?icon"[^>]*static\.files/favicon[^>]*>')
# Page furniture inside the indexed content: buttons, collapsed summaries, rustdoc's § anchors
# and "Source" links, and mkdocstrings' source listings.
UNINDEXED = (
    "button",
    "summary",
    "a.anchor",
    "a.doc-anchor",
    "a.src",
    "details.mkdocstrings-source",
)


def run(*cmd: str) -> None:
    """Run ``cmd`` from the repository root; a failure stops the build."""
    subprocess.run(cmd, cwd=ROOT, check=True)  # noqa: S603


def main() -> None:
    """Build MkDocs and rustdoc into site/, give rustdoc the chrome, index both."""
    run(sys.executable, "-m", "mkdocs", "build", "--strict")
    run("cargo", "clean", "--doc")  # crates documented by an earlier run would be copied too
    run("cargo", "doc", "--no-deps", "--workspace", "--exclude", "plekton-python")
    rust = SITE / "rust"
    shutil.copytree(ROOT / "target" / "doc", rust, ignore=shutil.ignore_patterns(".lock"))
    (rust / "index.html").write_text(
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta http-equiv="refresh" content="0; url=plekton/"></head></html>\n',
    )

    head = RUSTDOC_HEAD + (CHROME / "head.html").read_text()
    top = (CHROME / "topbar.html").read_text()
    foot = (CHROME / "footer.html").read_text()
    tagged: set[str] = set()
    for page in SITE.rglob("*.html"):
        parts = page.relative_to(SITE).parts
        html = page.read_text()
        if parts[0] == "rust":
            opening, section = '<section id="main-content" class="content"', "Rust API"
            if opening not in html:  # rustdoc's redirects to re-exported items, rust/index.html
                continue
            html = RUSTDOC_ICONS.sub("", html).replace("</head>", head + "</head>", 1)
            html = re.sub(r"<body[^>]*>", lambda body: body.group() + top, html, count=1)
            html = html.replace("</main>", foot + "</main>", 1)
            # The crates' pages, not rustdoc's help and settings (in rust/ itself) or source views.
            indexed = page.parent != rust and parts[1] != "src"
        else:
            opening = '<article class="md-content__inner md-typeset"'
            section = "Python API" if parts[0] == "api" else "Docs"
            indexed = parts != ("404.html",) and opening in html
        if indexed:
            tag = f' data-pagefind-body data-pagefind-meta="section:{section}"'
            html = html.replace(opening, opening + tag, 1)
            tagged.add(section)
        page.write_text(html)
    # Markup moved by a new Material or rustdoc would leave a whole section unsearchable.
    if missing := {"Docs", "Python API", "Rust API"} - tagged:
        sys.exit(f"docs/build.py: no page to index under {', '.join(sorted(missing))}")

    excluded = [arg for selector in UNINDEXED for arg in ("--exclude-selectors", selector)]
    run(sys.executable, "-m", "pagefind", "--site", str(SITE), *excluded)


if __name__ == "__main__":
    main()
