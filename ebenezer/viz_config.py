"""
Single-source visual token system for Ebenezer Money.

Exports non-overlapping semantic, tax-bucket, asset-class, cash-flow,
strategy-slot, wealth-cone, and chart default tokens to both `:root` CSS
custom properties and JSON payloads for client-side Plotly and SVG rendering.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict

from ebenezer.config import SURVIVAL_FLOOR_DOLLARS

_HEX_COLOR_RE = re.compile(r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")

SEMANTIC_TOKENS: Dict[str, str] = {
    "bg_page": "#ffffff",
    "surface": "#ffffff",
    "surface_muted": "#f8f9fa",
    "surface_hover": "#f1f3f4",
    "track_bg": "#e8eaed",
    "text_main": "#202124",
    "text_muted": "#5f6368",
    "text_subtle": "#475569",
    "on_accent": "#ffffff",
    "border": "#dadce0",
    "border_strong": "#cbd5e1",
    "accent": "#1a73e8",
    "accent_hover": "#1765cc",
    "accent_soft": "#e8f0fe",
    "accent_text": "#174ea6",
    "accent_border": "#aecbfa",
    "green": "#188038",
    "green_soft": "#e6f4ea",
    "green_border": "#a3e2b4",
    "red": "#d93025",
    "red_hover": "#b3261e",
    "red_soft": "#fce8e6",
    "red_text": "#a50e0e",
    "red_border": "#f6aea9",
    "amber": "#b06000",
    "amber_soft": "#fef7e0",
    "amber_text": "#5f370e",
    "amber_border": "#f5d682",
    "amber_strong_border": "#f9ab00",
    "shadow_xs": "rgba(0, 0, 0, 0.05)",
    "shadow_sm": "rgba(32, 33, 36, 0.08)",
    "shadow_md": "rgba(32, 33, 36, 0.14)",
    "shadow_lg": "rgba(60, 64, 67, 0.24)",
    "shadow_dialog": "rgba(60, 64, 67, 0.3)",
    "shadow_accent_hover": "rgba(26, 115, 232, 0.08)",
    "backdrop_modal": "rgba(32, 33, 36, 0.5)",
    "backdrop_popover": "rgba(32, 33, 36, 0.25)",
    "spinner_track": "rgba(26, 115, 232, 0.2)",
}

TAX_BUCKET_TOKENS: Dict[str, str] = {
    "traditional": "#1a56db",
    "roth_hsa": "#16a34a",
    "hsa": "#0d9488",
    "taxable": "#d97706",
    "cash": "#0284c7",
    "home_other": "#7c3aed",
    "liabilities": "#d93025",
    "beneficiary_ira": "#0e7490",
}

ASSET_CLASS_TOKENS: Dict[str, str] = {
    "stock": "#0f766e",
    "bond": "#6366f1",
    "cash": "#64748b",
    "other": "#9333ea",
}

STRATEGY_SLOT_TOKENS: Dict[str, str] = {
    "slot_1": "#006ba2",
    "slot_2": "#379a8b",
    "slot_3": "#c2410c",
    "slot_4": "#9a607f",
    "slot_5": "#334155",
}

CASH_FLOW_TOKENS: Dict[str, str] = {
    "earned_salary": "#16a34a",
    "social_security": "#0284c7",
    "pension": "#0d9488",
    "taxable_yield": "#1a56db",
    "other_inflows": "#64748b",
    "principal_draw": "#d97706",
    "hub": "#1e3a8a",
    "essential": "#0369a1",
    "discretionary": "#ea580c",
    "big_item_set_aside": "#7c3aed",
    "ongoing_additions": "#475569",
    "net_savings": "#15803d",
    "other_grouped": "#94a3b8",
    "over_max": "#d93025",
    "taxes_paid": "#b91c1c",
    "health_cost": "#be185d",
    "roth_conversion": "#9333ea",
    "rmd_withdrawal": "#0891b2",
    "beneficiary_draw": "#4f46e5",
    "qcd": "#059669",
    "external_retirement_contributions": "#047857",
}

CONE_TOKENS: Dict[str, Any] = {
    "band_outer_fill": "#bae6fd",
    "band_outer_alpha": 0.28,
    "band_inner_fill": "#0e7490",
    "band_inner_alpha": 0.46,
    "p10_line": "#d97706",
    "p50_median": "#006ba2",
    "p90_line": "#379a8b",
    "optimal_plan": "#16a34a",
    "after_tax_wealth": "#1d4ed8",
    "naive_plan": "#5f6368",
    "shock_median": "#d93025",
    "shock_p10": "#b06000",
    "failure_band_fill": SEMANTIC_TOKENS["red"],
    "failure_band_alpha": 0.14,
    "failure_path_line": SEMANTIC_TOKENS["red_text"],
    "drawdown_fill": "#006ba2",
    "drawdown_fill_alpha": 0.12,
    "survival_floor_dollars": SURVIVAL_FLOOR_DOLLARS,
    "survival_floor_line": "#b91c1c",
    "target_fi_line": "#d93025",
    "what_if_line": "#7c3aed",
    "hist_bar_fill": "#16a34a",
    "hist_not_reached_fill": "#d93025",
    "hist_p10_line": "#188038",
    "hist_p50_line": "#006ba2",
    "hist_p90_line": "#d97706",
    "grid_color": "#e5e7eb",
    "grid_subtle": "#f1f3f4",
    "zero_line_color": "#94a3b8",
    "annotation_color": "#475569",
    "axis_text_color": "#475569",
    "paper_bgcolor": "rgba(0, 0, 0, 0)",
    "plot_bgcolor": "rgba(0, 0, 0, 0)",
}

CHART_DEFAULTS: Dict[str, Any] = {
    "font_family": (
        '"Google Sans", "Product Sans", Roboto, -apple-system, '
        'BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif'
    ),
    "mono_font_family": '"Roboto Mono", ui-monospace, SFMono-Regular, Menlo, monospace',
    "radius_card_px": 12,
    "radius_control_px": 8,
    "font_size_desktop": 11,
    "font_size_compact": 10,
    "legend_font_size_desktop": 11,
    "legend_font_size_compact": 9.5,
    "compact_breakpoint_px": 520,
    "sankey_link_alpha": 0.28,
    "sankey_over_cap_alpha": 0.46,
    "area_fill_alpha": 0.46,
    "bar_alpha": 0.78,
    "drawdown_fill_alpha": 0.12,
    "sparkline_stroke_width": 1.8,
    "sparkline_fill_alpha": 0.12,
    "primary_line_width": 2.8,
    "secondary_line_width": 1.8,
    "median_line_width": 3.0,
    "donut_hole": 0.62,
}


def hex_to_rgba(hex_color: str, alpha: float) -> str:
    """Convert a `#RGB` or `#RRGGBB` color string and alpha in `[0, 1]` to `rgba(r, g, b, a)`."""
    if not isinstance(hex_color, str):
        raise ValueError(f"hex_color must be a string, got {type(hex_color).__name__}")
    clean = hex_color.strip()
    if not _HEX_COLOR_RE.match(clean):
        raise ValueError(f"Invalid hex color {hex_color!r}; expected #RGB or #RRGGBB")

    if isinstance(alpha, bool):
        raise ValueError("alpha must be a numeric float in [0.0, 1.0], not bool")
    try:
        alpha_f = float(alpha)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid alpha {alpha!r}: {exc}") from exc

    if not math.isfinite(alpha_f) or alpha_f < 0.0 or alpha_f > 1.0:
        raise ValueError(f"alpha must be finite and within [0.0, 1.0], got {alpha!r}")
    if alpha_f == 0.0:
        alpha_f = 0.0

    digits = clean[1:]
    if len(digits) == 3:
        digits = "".join(ch * 2 for ch in digits)
    red = int(digits[0:2], 16)
    green = int(digits[2:4], 16)
    blue = int(digits[4:6], 16)
    alpha_str = f"{alpha_f:.4f}".rstrip("0").rstrip(".") or "0"
    return f"rgba({red}, {green}, {blue}, {alpha_str})"


def build_viz_config_payload() -> Dict[str, Any]:
    """Return a JSON-serializable snapshot of all Ebenezer Money visual tokens and chart defaults."""
    return {
        "semantic": dict(SEMANTIC_TOKENS),
        "tax_buckets": dict(TAX_BUCKET_TOKENS),
        "asset_classes": dict(ASSET_CLASS_TOKENS),
        "cash_flow": dict(CASH_FLOW_TOKENS),
        "strategy_slots": list(STRATEGY_SLOT_TOKENS.values()),
        "wealth_cone": dict(CONE_TOKENS),
        "charts": dict(CHART_DEFAULTS),
    }


def _to_css_kebab(key: str) -> str:
    return key.strip().replace("_", "-")


def render_viz_css_vars() -> str:
    """Render `:root { ... }` CSS custom property declarations for `<style id="eb-viz-tokens">`."""
    lines = [":root {"]

    for key, value in SEMANTIC_TOKENS.items():
        lines.append(f"  --eb-{_to_css_kebab(key)}: {value};")

    for key, value in TAX_BUCKET_TOKENS.items():
        lines.append(f"  --eb-bucket-{_to_css_kebab(key)}: {value};")

    for key, value in ASSET_CLASS_TOKENS.items():
        lines.append(f"  --eb-asset-{_to_css_kebab(key)}: {value};")

    for key, value in CASH_FLOW_TOKENS.items():
        lines.append(f"  --eb-flow-{_to_css_kebab(key)}: {value};")

    for key, value in STRATEGY_SLOT_TOKENS.items():
        lines.append(f"  --eb-strategy-{_to_css_kebab(key)}: {value};")

    for key, value in CONE_TOKENS.items():
        if isinstance(value, str):
            lines.append(f"  --eb-cone-{_to_css_kebab(key)}: {value};")

    band_outer_rgba = hex_to_rgba(
        CONE_TOKENS["band_outer_fill"],
        CONE_TOKENS["band_outer_alpha"],
    )
    band_inner_rgba = hex_to_rgba(
        CONE_TOKENS["band_inner_fill"],
        CONE_TOKENS["band_inner_alpha"],
    )
    drawdown_rgba = hex_to_rgba(
        CONE_TOKENS["drawdown_fill"],
        CONE_TOKENS["drawdown_fill_alpha"],
    )
    failure_band_rgba = hex_to_rgba(
        CONE_TOKENS["failure_band_fill"],
        CONE_TOKENS["failure_band_alpha"],
    )
    lines.append(f"  --eb-cone-band-outer: {band_outer_rgba};")
    lines.append(f"  --eb-cone-band-inner: {band_inner_rgba};")
    lines.append(f"  --eb-cone-drawdown-fill-rgba: {drawdown_rgba};")
    lines.append(f"  --eb-cone-failure-band-rgba: {failure_band_rgba};")

    lines.append(f"  --eb-font-sans: {CHART_DEFAULTS['font_family']};")
    lines.append(f"  --eb-font-mono: {CHART_DEFAULTS['mono_font_family']};")
    lines.append(f"  --eb-radius-card: {int(CHART_DEFAULTS['radius_card_px'])}px;")
    lines.append(f"  --eb-radius-control: {int(CHART_DEFAULTS['radius_control_px'])}px;")

    aliases = (
        ("--bg-page", "var(--eb-bg-page)"),
        ("--surface", "var(--eb-surface)"),
        ("--surface-muted", "var(--eb-surface-muted)"),
        ("--surface-hover", "var(--eb-surface-hover)"),
        ("--text-main", "var(--eb-text-main)"),
        ("--text-muted", "var(--eb-text-muted)"),
        ("--border-color", "var(--eb-border)"),
        ("--accent", "var(--eb-accent)"),
        ("--accent-hover", "var(--eb-accent-hover)"),
        ("--accent-soft", "var(--eb-accent-soft)"),
        ("--brand-green", "var(--eb-green)"),
        ("--brand-red", "var(--eb-red)"),
        ("--brand-amber", "var(--eb-amber)"),
        ("--radius-card", "var(--eb-radius-card)"),
        ("--radius-control", "var(--eb-radius-control)"),
        ("--font-sans", "var(--eb-font-sans)"),
        ("--font-mono", "var(--eb-font-mono)"),
        ("--color-muted-text", "var(--eb-text-muted)"),
        ("--color-text", "var(--eb-text-main)"),
        ("--color-hover-bg", "var(--eb-surface-hover)"),
    )
    for alias_name, alias_target in aliases:
        lines.append(f"  {alias_name}: {alias_target};")

    lines.append("}")
    rendered = "\n".join(lines)
    if "</style" in rendered.lower():
        raise ValueError("Unsafe </style sequence detected in rendered CSS variables.")
    return rendered
