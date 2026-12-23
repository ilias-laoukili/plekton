# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ilias Laoukili
"""Deterministically render light and dark SVG charts for README.md and docs/index.md.

Uses only the Python standard library and plekton's brand palette from
``docs/stylesheets/branding.css``. Output is byte-identical across runs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = ROOT / "assets"
DOCS_ASSETS_DIR = ROOT / "docs" / "assets"

FONT_SANS = "system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
FONT_MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"


@dataclass(frozen=True)
class Theme:
    """Visual tokens matching ``docs/stylesheets/branding.css``."""

    suffix: str
    bg: str
    surface: str
    border: str
    grid: str
    ink: str
    muted: str
    primary: str
    primary_soft: str
    accent: str
    accent_bg: str
    accent_ink: str
    other_bar: str
    pill_bg: str
    pill_ink: str
    highlight_row: str


LIGHT = Theme(
    suffix="",
    bg="#FFFFFF",
    surface="#F5F5FA",
    border="#E3E3EE",
    grid="#ECECF4",
    ink="#1B1B2B",
    muted="#5C5F72",
    primary="#2C3849",
    primary_soft="#33567D",
    accent="#33567D",
    accent_bg="#E8EFF7",
    accent_ink="#223D5C",
    other_bar="#B8BFCE",
    pill_bg="#EAEAF2",
    pill_ink="#2C3849",
    highlight_row="#F2F6FB",
)

DARK = Theme(
    suffix="-dark",
    bg="#0D1117",
    surface="#161B22",
    border="#2B313B",
    grid="#21262D",
    ink="#E6EDF3",
    muted="#8B949E",
    primary="#9FB4CC",
    primary_soft="#7E9EC2",
    accent="#9FB4CC",
    accent_bg="#1E2C3D",
    accent_ink="#C5D7EA",
    other_bar="#4B5563",
    pill_bg="#21262D",
    pill_ink="#C9D1D9",
    highlight_row="#151F2B",
)


@dataclass(frozen=True)
class BenchRow:
    """One measured row from ``benchmarks/bench.py --quick``."""

    label: str
    engine: str
    nodes: str
    ms: float
    ram_mib: float
    highlight: bool = False


BENCH_ROWS: tuple[BenchRow, ...] = (
    BenchRow("BA (m = 5)", "plekton", "10k nodes", 2.14, 37.8),
    BenchRow("mixing_graph (2 attrs)", "plekton", "2k nodes", 2.61, 40.2),
    BenchRow("SBM (sparse)", "plekton", "10k nodes", 7.49, 37.9, highlight=True),
    BenchRow("cSBM (F = 32)", "plekton", "10k nodes", 11.08, 39.6),
    BenchRow("DC-SBM (γ = 2.5)", "plekton", "10k nodes", 12.39, 38.0),
    BenchRow("SBM (sparse)", "networkx", "10k nodes", 1023.87, 51.8),
)


def _svg_open(width: int, height: int, aria_label: str, theme: Theme) -> list[str]:
    return [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'width="{width}" height="{height}" role="img" aria-label="{escape(aria_label)}">'
        ),
        "  <style>",
        f"    .sans {{ font-family: {FONT_SANS}; }}",
        f"    .mono {{ font-family: {FONT_MONO}; }}",
        "  </style>",
        (
            f'  <rect x="1" y="1" width="{width - 2}" height="{height - 2}" rx="12" '
            f'fill="{theme.bg}" stroke="{theme.border}" stroke-width="1.2"/>'
        ),
    ]


def render_bench_svg(theme: Theme) -> str:
    """Render the dual-panel latency (log ms) and peak memory (MiB) benchmark chart."""
    w, h = 800, 396
    lines = _svg_open(w, h, "plekton generation speed and peak memory benchmarks", theme)

    # Header
    lines.append(
        f'  <text x="22" y="34" class="sans" font-size="16" font-weight="600" '
        f'fill="{theme.ink}">Generation latency &amp; peak memory</text>',
    )
    lines.append(
        f'  <text x="22" y="53" class="sans" font-size="11.5" fill="{theme.muted}">'
        "Fresh subprocess per task · median of 3 runs · K = 5, mean degree 10, homophily 0.75"
        "</text>",
    )

    # Panel geometry (fits cleanly inside 800px with generous label space)
    lat_x0, lat_w = 206.0, 260.0
    ram_x0, ram_w = 560.0, 140.0
    lines.append(
        f'  <text x="{lat_x0:.0f}" y="84" class="sans" font-size="11" font-weight="600" '
        f'fill="{theme.muted}">MEDIAN TIME (MS, LOG SCALE · LOWER IS BETTER)</text>',
    )
    lines.append(
        f'  <text x="{ram_x0:.0f}" y="84" class="sans" font-size="11" font-weight="600" '
        f'fill="{theme.muted}">PEAK RAM (MIB)</text>',
    )

    y_top, row_h = 98, 40
    y_bot = y_top + len(BENCH_ROWS) * row_h

    # Highlight band for SBM plekton row
    for i, row in enumerate(BENCH_ROWS):
        if row.highlight:
            ry = y_top + i * row_h + 2
            lines.append(
                f'  <rect x="14" y="{ry}" width="{w - 28}" height="{row_h - 4}" rx="7" '
                f'fill="{theme.highlight_row}"/>',
            )

    # Log-scale latency gridlines: 1, 10, 100, 1000 ms (range log10 in [0.0, 3.25])
    max_log = 3.25
    for tick in (1, 10, 100, 1000):
        tx = lat_x0 + (math.log10(tick) / max_log) * lat_w
        lines.append(
            f'  <line x1="{tx:.1f}" y1="{y_top}" x2="{tx:.1f}" y2="{y_bot}" '
            f'stroke="{theme.grid}" stroke-width="1"/>',
        )
        lines.append(
            f'  <text x="{tx:.1f}" y="{y_bot + 16}" text-anchor="middle" class="mono" '
            f'font-size="10.5" fill="{theme.muted}">{tick}</text>',
        )

    # Linear RAM gridlines: 0, 20, 40, 60 MiB
    max_ram = 60.0
    for tick in (0, 20, 40, 60):
        rx = ram_x0 + (tick / max_ram) * ram_w
        lines.append(
            f'  <line x1="{rx:.1f}" y1="{y_top}" x2="{rx:.1f}" y2="{y_bot}" '
            f'stroke="{theme.grid}" stroke-width="1"/>',
        )
        lines.append(
            f'  <text x="{rx:.1f}" y="{y_bot + 16}" text-anchor="middle" class="mono" '
            f'font-size="10.5" fill="{theme.muted}">{tick}</text>',
        )

    # Rows & bars
    speedup = round(BENCH_ROWS[-1].ms / BENCH_ROWS[2].ms)
    for i, row in enumerate(BENCH_ROWS):
        cy = y_top + i * row_h + row_h / 2
        is_plekton = row.engine == "plekton"
        bar_fill = theme.primary if is_plekton else theme.other_bar
        weight = "600" if row.highlight else "500"

        # Task label + meta
        lines.append(
            f'  <text x="22" y="{cy - 2:.1f}" class="sans" font-size="12" font-weight="{weight}" '
            f'fill="{theme.ink}">{escape(row.label)}</text>',
        )
        lines.append(
            f'  <text x="22" y="{cy + 12:.1f}" class="sans" font-size="10.5" '
            f'fill="{theme.muted}">{escape(row.engine)} · {escape(row.nodes)}</text>',
        )

        # Latency bar
        bw = max(6.0, (math.log10(max(row.ms, 1.0)) / max_log) * lat_w)
        bar_h = 16
        by = cy - bar_h / 2
        lines.append(
            f'  <rect x="{lat_x0:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bar_h}" rx="4" '
            f'fill="{bar_fill}"/>',
        )
        ms_str = f"{row.ms:,.1f} ms" if row.ms >= 100.0 else f"{row.ms:.2f} ms"
        tx_lbl = lat_x0 + bw + 8
        lines.append(
            f'  <text x="{tx_lbl:.1f}" y="{cy + 4:.1f}" class="mono" font-size="11" '
            f'font-weight="{weight}" fill="{theme.ink}">{ms_str}</text>',
        )
        if row.highlight:
            badge_x = tx_lbl + 62
            lines.append(
                f'  <rect x="{badge_x:.1f}" y="{cy - 10:.1f}" width="80" height="20" rx="10" '
                f'fill="{theme.accent_bg}"/>',
            )
            lines.append(
                f'  <text x="{badge_x + 40:.1f}" y="{cy + 3.5:.1f}" text-anchor="middle" '
                f'class="sans" font-size="10.5" font-weight="600" fill="{theme.accent_ink}">'
                f"{speedup}× faster</text>",
            )

        # RAM bar
        rw = (row.ram_mib / max_ram) * ram_w
        lines.append(
            f'  <rect x="{ram_x0:.1f}" y="{by:.1f}" width="{rw:.1f}" height="{bar_h}" rx="4" '
            f'fill="{bar_fill}" fill-opacity="{0.82 if is_plekton else 0.95:.2f}"/>',
        )
        lines.append(
            f'  <text x="{ram_x0 + rw + 8:.1f}" y="{cy + 4:.1f}" class="mono" font-size="11" '
            f'fill="{theme.ink}">{row.ram_mib:.1f} MiB</text>',
        )

    # Footer
    lines.append(
        f'  <text x="22" y="{h - 18}" class="sans" font-size="10.5" fill="{theme.muted}">'
        "Apple A18 Pro · Darwin arm64 · Python 3.11.17 · RAM = full-process ru_maxrss · "
        "Reproduce: python benchmarks/bench.py --quick</text>",
    )
    lines.append("</svg>\n")
    return "\n".join(lines)


@dataclass(frozen=True)
class CapabilityCard:
    """One functional domain card in the capability overview graphic."""

    title: str
    module: str
    bullets: tuple[str, ...]


CAPABILITY_CARDS: tuple[CapabilityCard, ...] = (
    CapabilityCard(
        "Generate",
        "plekton",
        (
            "SBM, exact DC-SBM & cSBM",
            "BA & multi-attr mixing_graph",
            "BTER (degree + clustering)",
            "Hyperbolic S¹/ℍ² & AGM",
        ),
    ),
    CapabilityCard(
        "Estimate & Nulls",
        "fit · null",
        (
            "fit_blockmodel & fit_bter",
            "Label propagation & SLPA",
            "Simple configuration model",
            "Maslov–Sneppen & Monte Carlo",
        ),
    ),
    CapabilityCard(
        "Metrics",
        "metrics",
        (
            "Homophily & label info (LI)",
            "Dirichlet energy & Kirchhoff",
            "Clustering, transit. & assort.",
            "evaluate_generation (KS, W1)",
        ),
    ),
    CapabilityCard(
        "Sparsify",
        "sparsify",
        (
            "Reweighted spectral sparsifier",
            "Approx. effective resistance",
            "Disparity filter (Bonf. / BH)",
            "Metric backbone & guards",
        ),
    ),
    CapabilityCard(
        "Temporal",
        "temporal",
        (
            "SignalGraph + without_edges()",
            "EventGraph (ADN + Hawkes)",
            "SnapshotGraph (dynamic SBM)",
            "fit_* → generate_* & bridges",
        ),
    ),
    CapabilityCard(
        "Workflows & I/O",
        "splits · io",
        (
            "Leakage-free group/time splits",
            "Small-graph discrete diffusion",
            "PyG, NetworkX & SciPy bridges",
            "JSON v2, .npz, sweep & presets",
        ),
    ),
)


def render_capabilities_svg(theme: Theme) -> str:
    """Render the 2x3 functional capability map plus base/extras footer."""
    w, h = 800, 468
    lines = _svg_open(w, h, "plekton functional capabilities and optional extras", theme)

    lines.append(
        f'  <text x="22" y="34" class="sans" font-size="16" font-weight="600" '
        f'fill="{theme.ink}">Capabilities at a glance</text>',
    )
    lines.append(
        f'  <text x="22" y="53" class="sans" font-size="11.5" fill="{theme.muted}">'
        "Every tool shares one immutable, zero-copy plekton.Graph representation</text>",
    )

    # 3 columns x 2 rows: 22 + 3*242 + 2*15 = 778, right margin = 22
    cols, card_w, card_h, gap_x, gap_y = 3, 242, 152, 15, 16
    start_x, start_y = 22, 72
    for idx, card in enumerate(CAPABILITY_CARDS):
        col = idx % cols
        row = idx // cols
        cx = start_x + col * (card_w + gap_x)
        cy = start_y + row * (card_h + gap_y)

        lines.append(
            f'  <rect x="{cx}" y="{cy}" width="{card_w}" height="{card_h}" rx="10" '
            f'fill="{theme.surface}" stroke="{theme.border}" stroke-width="1"/>',
        )
        lines.append(
            f'  <rect x="{cx + 14}" y="{cy + 13}" width="24" height="3" rx="1.5" '
            f'fill="{theme.primary}"/>',
        )
        lines.append(
            f'  <text x="{cx + 14}" y="{cy + 35}" class="sans" font-size="13" font-weight="600" '
            f'fill="{theme.ink}">{escape(card.title)}</text>',
        )
        mod_w = len(card.module) * 6.2 + 14
        mod_x = cx + card_w - 12 - mod_w
        lines.append(
            f'  <rect x="{mod_x:.1f}" y="{cy + 21}" width="{mod_w:.1f}" height="18" rx="9" '
            f'fill="{theme.pill_bg}"/>',
        )
        lines.append(
            f'  <text x="{mod_x + mod_w / 2:.1f}" y="{cy + 33.5}" text-anchor="middle" '
            f'class="mono" font-size="9.5" fill="{theme.pill_ink}">{escape(card.module)}</text>',
        )

        for bi, bullet in enumerate(card.bullets):
            by = cy + 60 + bi * 22
            lines.append(
                f'  <circle cx="{cx + 18}" cy="{by - 3.5}" r="2.1" fill="{theme.accent}"/>',
            )
            lines.append(
                f'  <text x="{cx + 27}" y="{by}" class="sans" font-size="11" '
                f'fill="{theme.muted}">{escape(bullet)}</text>',
            )

    # Bottom extras strip
    bar_y = start_y + 2 * card_h + gap_y + 16
    lines.append(
        f'  <rect x="22" y="{bar_y}" width="{w - 44}" height="38" rx="9" '
        f'fill="{theme.surface}" stroke="{theme.border}" stroke-width="1"/>',
    )
    lines.append(
        f'  <rect x="32" y="{bar_y + 8}" width="136" height="22" rx="11" fill="{theme.primary}"/>',
    )
    lines.append(
        f'  <text x="100" y="{bar_y + 22.5}" text-anchor="middle" class="sans" font-size="10.5" '
        f'font-weight="600" fill="{theme.bg}">Base: NumPy only</text>',
    )
    lines.append(
        f'  <text x="180" y="{bar_y + 22.5}" class="sans" font-size="11" fill="{theme.muted}">'
        "Extras:</text>",
    )
    extras = (
        ("[scipy]", 224, 58),
        ("[networkx]", 289, 78),
        ("[pyg]", 374, 48),
        ("[diffusion]", 429, 82),
        ("Rust: cargo add plekton", 614, 154),
    )
    for label, px, pw in extras:
        lines.append(
            f'  <rect x="{px}" y="{bar_y + 8}" width="{pw}" height="22" rx="11" '
            f'fill="{theme.pill_bg}"/>',
        )
        lines.append(
            f'  <text x="{px + pw / 2:.1f}" y="{bar_y + 22.5}" text-anchor="middle" '
            f'class="mono" font-size="10" fill="{theme.pill_ink}">{escape(label)}</text>',
        )

    lines.append("</svg>\n")
    return "\n".join(lines)


@dataclass(frozen=True)
class CompCell:
    """One cell in the visual comparison matrix."""

    level: str  # "full", "half", "empty"
    text: str


@dataclass(frozen=True)
class CompRow:
    """One row comparing plekton against NetworkX, igraph/graph-tool, and PyG."""

    capability: str
    cells: tuple[CompCell, CompCell, CompCell, CompCell]


COMP_TOOLS: tuple[str, ...] = ("plekton", "NetworkX", "igraph / graph-tool", "PyG")
COMP_ROWS: tuple[CompRow, ...] = (
    CompRow(
        "Base install footprint",
        (
            CompCell("full", "NumPy only"),
            CompCell("full", "Pure Python"),
            CompCell("half", "C / C++ libs"),
            CompCell("half", "PyTorch"),
        ),
    ),
    CompRow(
        "10k-node SBM speed",
        (
            CompCell("full", "7.5 ms"),
            CompCell("empty", "1,024 ms"),
            CompCell("full", "Fast (C/C++)"),
            CompCell("empty", "N/A"),
        ),
    ),
    CompRow(
        "Zero-copy NumPy & replay",
        (
            CompCell("full", "Built-in"),
            CompCell("empty", "Dict-based"),
            CompCell("half", "Copy / wrap"),
            CompCell("half", "Tensors"),
        ),
    ),
    CompRow(
        "Spectral & disparity tools",
        (
            CompCell("full", "Built-in"),
            CompCell("empty", "External"),
            CompCell("empty", "External"),
            CompCell("empty", "External"),
        ),
    ),
    CompRow(
        "Temporal views & fit → gen",
        (
            CompCell("full", "3 views + fit"),
            CompCell("empty", "Manual"),
            CompCell("empty", "Manual"),
            CompCell("empty", "Datasets"),
        ),
    ),
    CompRow(
        "General analytics & layout",
        (
            CompCell("empty", "Non-goal"),
            CompCell("full", "Authoritative"),
            CompCell("full", "Authoritative"),
            CompCell("half", "GNN layers"),
        ),
    ),
)


def _status_glyph(cx: float, cy: float, level: str, theme: Theme, *, emphasize: bool) -> list[str]:
    r = 5.0
    stroke_col = theme.primary if emphasize else theme.muted
    if level == "full":
        fill = theme.primary if emphasize else theme.primary_soft
        return [f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{fill}"/>']
    if level == "half":
        return [
            (
                f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="none" '
                f'stroke="{stroke_col}" stroke-width="1.5"/>'
            ),
            (
                f'  <path d="M {cx:.1f} {cy - r:.1f} A {r} {r} 0 0 0 {cx:.1f} {cy + r:.1f} Z" '
                f'fill="{stroke_col}"/>'
            ),
        ]
    return [
        (
            f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="none" '
            f'stroke="{theme.muted}" stroke-width="1.4" stroke-opacity="0.7"/>'
        ),
    ]


def render_comparison_svg(theme: Theme) -> str:
    """Render the dot-matrix tool comparison graphic."""
    w, h = 800, 372
    lines = _svg_open(
        w, h, "Comparison of plekton with NetworkX, igraph/graph-tool, and PyG", theme
    )

    lines.append(
        f'  <text x="22" y="34" class="sans" font-size="16" font-weight="600" '
        f'fill="{theme.ink}">Comparison with existing tools</text>',
    )
    lines.append(
        f'  <text x="22" y="53" class="sans" font-size="11.5" fill="{theme.muted}">'
        "Focused on synthesis, calibration, structural metrics, and sparsification — "
        "not general-purpose graph analytics</text>",
    )

    col_lefts = (242.0, 382.0, 514.0, 668.0)
    col_widths = (130.0, 124.0, 146.0, 110.0)
    header_y = 88
    y_start = 104
    row_h = 36
    table_bot = y_start + len(COMP_ROWS) * row_h

    # Subtle highlight behind the plekton column
    lines.append(
        f'  <rect x="{col_lefts[0] - 8:.1f}" y="70" width="{col_widths[0] + 4:.1f}" '
        f'height="{table_bot - 64}" rx="9" fill="{theme.highlight_row}" '
        f'stroke="{theme.border}" stroke-width="1"/>',
    )

    # Column headers
    lines.append(
        f'  <text x="22" y="{header_y}" class="sans" font-size="11" font-weight="600" '
        f'fill="{theme.muted}">CAPABILITY</text>',
    )
    for ci, tool in enumerate(COMP_TOOLS):
        weight = "700" if ci == 0 else "600"
        fill = theme.ink if ci == 0 else theme.muted
        lines.append(
            f'  <text x="{col_lefts[ci] + 4:.1f}" y="{header_y}" class="sans" '
            f'font-size="11.5" font-weight="{weight}" fill="{fill}">{escape(tool)}</text>',
        )

    # Rows
    for ri, row in enumerate(COMP_ROWS):
        ry = y_start + ri * row_h
        cy = ry + row_h / 2
        if ri > 0:
            lines.append(
                f'  <line x1="22" y1="{ry}" x2="{w - 22}" y2="{ry}" '
                f'stroke="{theme.grid}" stroke-width="1"/>',
            )
        lines.append(
            f'  <text x="22" y="{cy + 4:.1f}" class="sans" font-size="12" font-weight="500" '
            f'fill="{theme.ink}">{escape(row.capability)}</text>',
        )
        for ci, cell in enumerate(row.cells):
            gx = col_lefts[ci] + 10
            lines.extend(_status_glyph(gx, cy, cell.level, theme, emphasize=(ci == 0)))
            text_fill = theme.ink if (ci == 0 and cell.level == "full") else theme.muted
            weight = "600" if (ci == 0 and cell.level == "full") else "400"
            lines.append(
                f'  <text x="{gx + 12:.1f}" y="{cy + 4:.1f}" class="sans" font-size="11" '
                f'font-weight="{weight}" fill="{text_fill}">{escape(cell.text)}</text>',
            )

    # Legend with comfortable spacing below table
    ly = h - 18
    lx = 22.0
    for level, desc, step in (
        ("full", "Built-in / authoritative", 168.0),
        ("half", "Partial or heavier stack", 170.0),
        ("empty", "External or intentional non-goal", 0.0),
    ):
        lines.extend(_status_glyph(lx + 5, ly - 3.5, level, theme, emphasize=True))
        lines.append(
            f'  <text x="{lx + 16:.1f}" y="{ly}" class="sans" font-size="10.5" '
            f'fill="{theme.muted}">{escape(desc)}</text>',
        )
        lx += step

    lines.append("</svg>\n")
    return "\n".join(lines)


def main() -> int:
    """Render all light and dark SVG charts into ``assets/`` and ``docs/assets/``."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    charts = (
        ("bench-speed", render_bench_svg, True),
        ("capabilities", render_capabilities_svg, True),
        ("comparison", render_comparison_svg, True),
    )
    for stem, renderer, copy_to_docs in charts:
        for theme in (LIGHT, DARK):
            svg = renderer(theme)
            filename = f"{stem}{theme.suffix}.svg"
            (ASSETS_DIR / filename).write_text(svg, encoding="utf-8", newline="\n")
            if copy_to_docs:
                (DOCS_ASSETS_DIR / filename).write_text(svg, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
