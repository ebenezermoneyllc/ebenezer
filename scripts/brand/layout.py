"""
Lockup, social-card and review-sheet layouts built from the shared brand geometry.

All sizes are in user units. Lockups use a 64-unit-tall mark box; the wordmark cap height is
centered on the fan's ink center (y = 32), so `Ebenezer` / `Money` sit optically level with the
mark. `Ebenezer` uses Roboto Medium (500, like `.brand-title`) and `Money` uses Roboto Bold (700).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import List, Sequence, Tuple

from scripts.brand.geometry import (
    BLUE,
    FAN_COLOR,
    FAN_ON_DARK,
    INK,
    MASKABLE_SAFE_RADIUS,
    MUTED,
    PANEL,
    RULE,
    TEAL,
    TILE_APPLE,
    TILE_MASKABLE,
    TILE_SMALL,
    TILE_STANDARD,
    VIEWBOX,
    WHITE,
    WORDMARK_DARK,
    WORDMARK_LIGHT,
    Group,
    LinearGradient,
    Node,
    PathShape,
    RoundRect,
    Scene,
    Solid,
    WordmarkStyle,
    app_tile,
    circle_commands,
    fan_cone,
    fan_mono,
    quantize,
    quantize_commands,
    round_rect_commands,
)
from scripts.brand.ttf import TextRun, TrueTypeFont, layout_runs, measure_runs

FONT_DIR = Path(__file__).resolve().parent / "fonts"
WORDMARK_SIZE = 40.0          # em size in mark-box units (cap height ≈ 28.4 of the 64-unit box)
WORDMARK_TRACKING = -0.01     # em, mirrors `.brand-title { letter-spacing: -0.01em }`
FAN_INK_LEFT = 2.5            # origin dot left edge (cx 6 − r 3.5)
FAN_INK_RIGHT = 58.0          # flush vertical right edge of fan bands & trimmed median cap
FAN_OPTICAL_CENTER_X = 34.5   # area-weighted center of mass (vs. 30.25 bbox midpoint) for stacked balance
FAN_INK_TOP = 6.0
FAN_INK_BOTTOM = 58.0
MARK_TEXT_GAP = 10.5          # fan ink → first glyph origin


@dataclass(frozen=True)
class Fonts:
    medium: TrueTypeFont
    bold: TrueTypeFont


@lru_cache(maxsize=1)
def load_fonts() -> Fonts:
    return Fonts(
        medium=TrueTypeFont(FONT_DIR / "Roboto-Medium.ttf"),
        bold=TrueTypeFont(FONT_DIR / "Roboto-Bold.ttf"),
    )


def text_nodes(
    runs: Sequence[Tuple[str, TrueTypeFont, str]],
    size: float,
    x: float,
    baseline: float,
    tracking: float = 0.0,
) -> Tuple[Tuple[Node, ...], float]:
    """Outlines `(text, font, color)` runs into filled paths; returns `(nodes, pen_end_x)`."""
    text_runs = [TextRun(text, font) for text, font, _color in runs]
    commands, end = layout_runs(text_runs, size, x, baseline, tracking)
    nodes = tuple(
        PathShape(quantize_commands(cmds), fill=Solid(color)) for cmds, (_t, _f, color) in zip(commands, runs) if cmds
    )
    return nodes, end


def text_width(runs: Sequence[Tuple[str, TrueTypeFont, str]], size: float, tracking: float = 0.0) -> float:
    return measure_runs([TextRun(text, font) for text, font, _c in runs], size, tracking)


def cap_height(size: float) -> float:
    font = load_fonts().medium
    return font.cap_height / font.units_per_em * size


def wordmark_runs(style: WordmarkStyle) -> List[Tuple[str, TrueTypeFont, str]]:
    fonts = load_fonts()
    return [("Ebenezer", fonts.medium, style.wealth), (" Money", fonts.bold, style.cone)]


# ---------------------------------------------------------------------------
# Lockups
# ---------------------------------------------------------------------------
def horizontal_lockup(style: WordmarkStyle) -> Scene:
    runs = wordmark_runs(style)
    baseline = (FAN_INK_TOP + FAN_INK_BOTTOM) / 2.0 + cap_height(WORDMARK_SIZE) / 2.0
    text_x = FAN_INK_RIGHT + MARK_TEXT_GAP
    words, end = text_nodes(runs, WORDMARK_SIZE, text_x, baseline, WORDMARK_TRACKING)
    width = quantize(end + FAN_INK_LEFT)
    return Scene(width, VIEWBOX, fan_cone(style.fan) + words, label="Ebenezer Money")


STACK_MARK_SCALE = 1.5
STACK_GAP = 12.0
STACK_MARGIN = 6.0


def stacked_lockup(style: WordmarkStyle) -> Scene:
    runs = wordmark_runs(style)
    words_w = text_width(runs, WORDMARK_SIZE, WORDMARK_TRACKING)
    mark_ink_w = (FAN_INK_RIGHT - FAN_INK_LEFT) * STACK_MARK_SCALE
    width = quantize(max(words_w, mark_ink_w) + 2.0 * STACK_MARGIN)
    center = width / 2.0
    # Align the fan's optical center of mass (heavier right mouth) over the wordmark center.
    fan_center = FAN_OPTICAL_CENTER_X * STACK_MARK_SCALE
    mark_top = STACK_MARGIN - FAN_INK_TOP * STACK_MARK_SCALE
    mark = Group(
        fan_cone(style.fan), scale=STACK_MARK_SCALE, tx=quantize(center - fan_center), ty=quantize(mark_top)
    )
    baseline = mark_top + FAN_INK_BOTTOM * STACK_MARK_SCALE + STACK_GAP + cap_height(WORDMARK_SIZE)
    words, _end = text_nodes(runs, WORDMARK_SIZE, center - words_w / 2.0, baseline, WORDMARK_TRACKING)
    height = quantize(baseline + STACK_MARGIN)
    return Scene(width, height, (mark,) + words, label="Ebenezer Money")


# ---------------------------------------------------------------------------
# Social card (Open Graph 1200 × 630)
# ---------------------------------------------------------------------------
OG_WIDTH = 1200.0
OG_HEIGHT = 630.0
OG_LOCKUP_SCALE = 3.0
OG_SUBTITLE = "Self-Hosted, Local-First Personal Finance"
OG_SUBTITLE_SIZE = 38.0
OG_SUBTITLE_GAP = 38.0
OG_TAGLINE = "Free Fair Source Python & SQLite · No Subscription"
OG_TAGLINE_SIZE = 27.0
OG_TAGLINE_GAP = 24.0
OG_CARD_INSET = 36.0
OG_CARD_RADIUS = 24.0
OG_ACCENT_HEIGHT = 8.0


def og_image() -> Scene:
    lockup = horizontal_lockup(WORDMARK_LIGHT)
    card_x = OG_CARD_INSET
    card_y = OG_CARD_INSET
    card_w = OG_WIDTH - 2.0 * OG_CARD_INSET
    card_h = OG_HEIGHT - 2.0 * OG_CARD_INSET
    lockup_scale = min(OG_LOCKUP_SCALE, (card_w - 96.0) / lockup.width)
    lw = lockup.width * lockup_scale
    fonts = load_fonts()
    sub_runs = [(OG_SUBTITLE, fonts.medium, INK)]
    sub_w = text_width(sub_runs, OG_SUBTITLE_SIZE)
    sub_cap = cap_height(OG_SUBTITLE_SIZE)
    tag_runs = [(OG_TAGLINE, fonts.medium, MUTED)]
    tag_w = text_width(tag_runs, OG_TAGLINE_SIZE)
    tag_cap = cap_height(OG_TAGLINE_SIZE)
    # Lockup ink spans y 6..58 of its 64-unit box; center the ink + two-line copy block vertically.
    ink_top = FAN_INK_TOP * lockup_scale
    ink_h = (FAN_INK_BOTTOM - FAN_INK_TOP) * lockup_scale
    block_h = ink_h + OG_SUBTITLE_GAP + sub_cap + OG_TAGLINE_GAP + tag_cap
    top = round((OG_HEIGHT - block_h) / 2.0)
    ty = top - ink_top
    tx = round((OG_WIDTH - lw) / 2.0)
    accent_bar = RoundRect(
        0.0,
        0.0,
        OG_WIDTH,
        OG_ACCENT_HEIGHT,
        0.0,
        LinearGradient("eb-og-accent", 0.0, 0.0, OG_WIDTH, 0.0, ((0.0, BLUE), (1.0, TEAL))),
    )
    card_fill = RoundRect(card_x, card_y, card_w, card_h, OG_CARD_RADIUS, Solid(WHITE))
    card_border = PathShape(
        round_rect_commands(card_x, card_y, card_w, card_h, OG_CARD_RADIUS),
        stroke=Solid(RULE),
        stroke_width=2.0,
    )
    group = Group(lockup.children, scale=lockup_scale, tx=tx, ty=ty)
    sub_baseline = top + ink_h + OG_SUBTITLE_GAP + sub_cap
    subtitle, _end = text_nodes(sub_runs, OG_SUBTITLE_SIZE, (OG_WIDTH - sub_w) / 2.0, sub_baseline)
    tag_baseline = sub_baseline + OG_TAGLINE_GAP + tag_cap
    tagline, _end2 = text_nodes(tag_runs, OG_TAGLINE_SIZE, (OG_WIDTH - tag_w) / 2.0, tag_baseline)
    return Scene(
        OG_WIDTH,
        OG_HEIGHT,
        (accent_bar, card_fill, card_border, group) + subtitle + tagline,
        label="Ebenezer Money",
        background=Solid(PANEL),
    )


# ---------------------------------------------------------------------------
# Review sheet
# ---------------------------------------------------------------------------
SHEET_WIDTH = 1600.0
SHEET_MARGIN = 40.0
PANEL_GAP = 20.0
PANEL_PAD = 32.0
LABEL_SIZE = 15.0
PREVIEW_SIZES = (64, 32, 16)


def _icon(nodes: Tuple[Node, ...], x: float, y: float, size: float) -> Group:
    return Group(nodes, scale=size / VIEWBOX, tx=x, ty=y)


def _row_previews(big: Tuple[Node, ...], small: Tuple[Node, ...], x: float, y: float) -> Tuple[List[Node], float]:
    """128-unit hero plus 64/32/16 previews (the ≤ 32 px previews take the `small` variant)."""
    nodes: List[Node] = [_icon(big, x, y, 128)]
    px = x + 128 + 40
    for size in PREVIEW_SIZES:
        variant = small if size <= 32 else big
        nodes.append(_icon(variant, px, y + 128 - size, size))
        px += size + 32
    return nodes, px


def brand_sheet() -> Scene:
    fonts = load_fonts()
    panel_w = (SHEET_WIDTH - 2 * SHEET_MARGIN - PANEL_GAP) / 2.0
    panel_top = 120.0
    nodes: List[Node] = []

    title, _ = text_nodes(
        [("Ebenezer", fonts.medium, INK), (" Money", fonts.bold, WORDMARK_LIGHT.cone),
         (" brand assets", fonts.medium, INK)],
        30.0, SHEET_MARGIN, 62.0, WORDMARK_TRACKING,
    )
    note, _ = text_nodes(
        [("Generated by scripts/build_brand_assets.py from scripts/brand/geometry.py, Roboto 2.138 outlines",
          fonts.medium, MUTED)],
        LABEL_SIZE, SHEET_MARGIN, 92.0,
    )
    nodes.extend(title + note)

    horiz_light = horizontal_lockup(WORDMARK_LIGHT)
    horiz_dark = horizontal_lockup(WORDMARK_DARK)
    stack_light = stacked_lockup(WORDMARK_LIGHT)
    stack_dark = stacked_lockup(WORDMARK_DARK)

    panels = (
        ("light", SHEET_MARGIN, WHITE, MUTED, fan_cone(FAN_COLOR), fan_cone(fan_mono(INK)), horiz_light, stack_light),
        ("dark", SHEET_MARGIN + panel_w + PANEL_GAP, INK, RULE, fan_cone(FAN_ON_DARK), fan_cone(fan_mono(WHITE)),
         horiz_dark, stack_dark),
    )
    tile_std = app_tile(TILE_STANDARD)
    tile_small = app_tile(TILE_SMALL)
    panel_h = 0.0
    panel_nodes: List[Tuple[float, Solid, List[Node]]] = []
    for name, px0, bg, label_color, mark, mono, horiz, stack in panels:
        items: List[Node] = []
        x = px0 + PANEL_PAD
        y = panel_top + PANEL_PAD

        def label(text: str, baseline: float) -> None:
            glyphs, _end = text_nodes([(text, fonts.medium, label_color)], LABEL_SIZE, x, baseline)
            items.extend(glyphs)

        mark_label = "ebenezer-mark.svg" if name == "light" else "Fan Cone on dark (used in *-dark.svg lockups)"
        mono_label = "ebenezer-mark-mono-dark.svg" if name == "light" else "ebenezer-mark-mono-light.svg"
        rows = (
            (mark, mark, f"{mark_label}  ·  128 / 64 / 32 / 16 px"),
            (mono, mono, f"{mono_label}  ·  128 / 64 / 32 / 16 px"),
            (tile_std, tile_small, "ebenezer-app-icon.svg  ·  favicon.svg small-size tile at 32 / 16 px"),
        )
        for big, small, text in rows:
            row_nodes, _end = _row_previews(big, small, x, y)
            items.extend(row_nodes)
            label(text, y + 128 + 28)
            y += 128 + 60

        # Full-bleed platform icons: apple-touch (180), maskable with its 80% safe zone, icon-192.
        icon_size = 96
        apple = app_tile(TILE_APPLE)
        maskable = app_tile(TILE_MASKABLE)
        items.append(_icon(apple, x, y, icon_size))
        items.append(_icon(maskable, x + icon_size + 40, y, icon_size))
        cx = x + icon_size + 40 + icon_size / 2.0
        cy = y + icon_size / 2.0
        r = MASKABLE_SAFE_RADIUS * icon_size / VIEWBOX
        items.append(PathShape(circle_commands(cx, cy, r), stroke=Solid(WHITE, 0.7), stroke_width=1.0))
        items.append(_icon(tile_std, x + 2 * (icon_size + 40), y, icon_size))
        label("apple-touch-icon.png  ·  icon-maskable-512.png (80% safe zone)  ·  icon-192.png", y + icon_size + 28)
        y += icon_size + 60

        hscale = min(2.0, (panel_w - 2.0 * PANEL_PAD) / horiz.width)
        items.append(Group(horiz.children, scale=hscale, tx=x, ty=y))
        horiz_name = "ebenezer-logo-horizontal.svg" if name == "light" else "ebenezer-logo-horizontal-dark.svg"
        label(horiz_name, y + horiz.height * hscale + 28)
        y += horiz.height * hscale + 60

        items.append(Group(stack.children, scale=1.0, tx=x, ty=y))
        stack_name = "ebenezer-logo-stacked.svg" if name == "light" else "ebenezer-logo-stacked-dark.svg"
        label(stack_name, y + stack.height + 28)
        y += stack.height + 44
        panel_h = max(panel_h, y - panel_top)
        panel_nodes.append((px0, Solid(bg), items))

    for px0, bg, items in panel_nodes:
        nodes.append(RoundRect(px0, panel_top, panel_w, panel_h, 16.0, bg))
        nodes.extend(items)
    height = float(round(panel_top + panel_h + SHEET_MARGIN))
    return Scene(SHEET_WIDTH, height, tuple(nodes), label="Ebenezer Money brand sheet", background=Solid(PANEL))
