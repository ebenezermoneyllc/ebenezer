"""
Single source of truth for Ebenezer Money brand geometry and colors.

Everything the pipeline draws is plain data built from the primitives below
(`PathShape`, `Circle`, `RoundRect`, `Group`, `Scene`) with paints (`Solid`,
`LinearGradient`). Both `scripts.brand.svg` and `scripts.brand.raster` walk the same
objects, so the vector SVGs and the PNG/ICO rasters can never drift apart.

How I edit the marks:

* Colors: every paint pulls from `ebenezer.viz_config` tokens through the palette
  constants (`INK`, `WHITE`, `SKY`, `TEAL`, `BLUE`, `MUTED`). Change a token there and
  re-run `.venv/bin/python scripts/build_brand_assets.py`.
* Shape: the approved 64 × 64 concept paths live in `FAN_*` / `TILE_*` path strings
  (SVG `M/L/Q/C/Z` syntax, absolute coordinates only).
* Styles: `FanStyle` / `TileStyle` hold the opacities, median stroke width and origin-dot
  radius for each variant (color, dark background, mono, standard tile, small tile).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import re
from typing import List, Optional, Sequence, Tuple, Union

from ebenezer.viz_config import SEMANTIC_TOKENS, CONE_TOKENS

Command = Tuple

# ---------------------------------------------------------------------------
# Palette (token references only — zero hex literals in the brand pipeline)
# ---------------------------------------------------------------------------
INK = SEMANTIC_TOKENS["text_main"]
MUTED = SEMANTIC_TOKENS["text_muted"]
WHITE = SEMANTIC_TOKENS["on_accent"]
PANEL = SEMANTIC_TOKENS["surface_muted"]
RULE = SEMANTIC_TOKENS["border"]
SKY = CONE_TOKENS["band_outer_fill"]
TEAL = CONE_TOKENS["band_inner_fill"]
BLUE = CONE_TOKENS["p50_median"]

KAPPA = 0.5522847498307936  # cubic Bézier circle constant: 4 · (√2 − 1) / 3

VIEWBOX = 64.0


# ---------------------------------------------------------------------------
# Paints & primitives
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Solid:
    color: str
    opacity: float = 1.0


@dataclass(frozen=True)
class LinearGradient:
    """Two-or-more stop linear gradient in the element's user space (`userSpaceOnUse`)."""

    gid: str
    x1: float
    y1: float
    x2: float
    y2: float
    stops: Tuple[Tuple[float, str], ...]


Paint = Union[Solid, LinearGradient]


@dataclass(frozen=True)
class PathShape:
    commands: Tuple[Command, ...]
    fill: Optional[Paint] = None
    stroke: Optional[Solid] = None
    stroke_width: float = 0.0


@dataclass(frozen=True)
class Circle:
    cx: float
    cy: float
    r: float
    fill: Paint


@dataclass(frozen=True)
class RoundRect:
    x: float
    y: float
    w: float
    h: float
    rx: float
    fill: Paint


@dataclass(frozen=True)
class Group:
    """Uniform scale then translate: device = (local · scale) + (tx, ty)."""

    children: Tuple["Node", ...]
    scale: float = 1.0
    tx: float = 0.0
    ty: float = 0.0


Node = Union[PathShape, Circle, RoundRect, Group]


@dataclass(frozen=True)
class Scene:
    width: float
    height: float
    children: Tuple[Node, ...]
    label: str = "Ebenezer Money"
    background: Optional[Paint] = None


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------
COORD_DECIMALS = 2  # SVG precision; computed coordinates snap here so SVG and PNG match exactly


def quantize(value: float) -> float:
    """Snaps a computed coordinate to the SVG precision (and folds −0.0 into 0.0)."""
    return round(value, COORD_DECIMALS) + 0.0


def quantize_commands(commands: Sequence[Command]) -> Tuple[Command, ...]:
    return tuple((cmd[0], *(quantize(v) for v in cmd[1:])) for cmd in commands)


_TOKEN_RE = re.compile(r"[MLQCZ]|-?\d*\.?\d+(?:e-?\d+)?")
_ARITY = {"M": 2, "L": 2, "Q": 4, "C": 6, "Z": 0}


def parse_path(d: str) -> Tuple[Command, ...]:
    """Parses absolute SVG path data restricted to `M/L/Q/C/Z` into command tuples."""
    tokens = _TOKEN_RE.findall(d)
    if "".join(tokens).replace(" ", "") == "":
        raise ValueError("Empty path data")
    stripped = re.sub(r"[\s,]+", "", d)
    if stripped != "".join(tokens):
        raise ValueError(f"Unsupported path syntax (absolute M/L/Q/C/Z only): {d!r}")
    commands: List[Command] = []
    i = 0
    while i < len(tokens):
        op = tokens[i]
        if op not in _ARITY:
            raise ValueError(f"Expected a command letter at token {i} in {d!r}")
        n = _ARITY[op]
        args = tuple(float(t) for t in tokens[i + 1 : i + 1 + n])
        if len(args) != n:
            raise ValueError(f"Command {op} needs {n} numbers in {d!r}")
        commands.append((op, *args))
        i += 1 + n
    return tuple(commands)


def circle_commands(cx: float, cy: float, r: float) -> Tuple[Command, ...]:
    k = KAPPA * r
    return (
        ("M", cx + r, cy),
        ("C", cx + r, cy + k, cx + k, cy + r, cx, cy + r),
        ("C", cx - k, cy + r, cx - r, cy + k, cx - r, cy),
        ("C", cx - r, cy - k, cx - k, cy - r, cx, cy - r),
        ("C", cx + k, cy - r, cx + r, cy - k, cx + r, cy),
        ("Z",),
    )


def round_rect_commands(x: float, y: float, w: float, h: float, rx: float) -> Tuple[Command, ...]:
    if rx <= 0.0:
        return (("M", x, y), ("L", x + w, y), ("L", x + w, y + h), ("L", x, y + h), ("Z",))
    r = min(rx, w / 2.0, h / 2.0)
    k = KAPPA * r
    return (
        ("M", x + r, y),
        ("L", x + w - r, y),
        ("C", x + w - r + k, y, x + w, y + r - k, x + w, y + r),
        ("L", x + w, y + h - r),
        ("C", x + w, y + h - r + k, x + w - r + k, y + h, x + w - r, y + h),
        ("L", x + r, y + h),
        ("C", x + r - k, y + h, x, y + h - r + k, x, y + h - r),
        ("L", x, y + r),
        ("C", x, y + r - k, x + r - k, y, x + r, y),
        ("Z",),
    )


def _trim_quad_to_right_edge(d: str, right_x: float, half_stroke: float) -> Tuple[Command, ...]:
    """Trims a single `M x0 y0 Q x1 y1 x2 y2` curve so its round endcap sits flush at `right_x`."""
    cmds = parse_path(d)
    if len(cmds) != 2 or cmds[0][0] != "M" or cmds[1][0] != "Q":
        return cmds
    _, x0, y0 = cmds[0]
    _, x1, y1, x2, y2 = cmds[1]
    target_x = right_x - half_stroke
    if target_x >= x2 or target_x <= x0:
        return cmds
    # Solve x(t) = (x0 - 2*x1 + x2)*t^2 + 2*(x1 - x0)*t + x0 == target_x for t in (0, 1).
    a = x0 - 2.0 * x1 + x2
    b = 2.0 * (x1 - x0)
    c = x0 - target_x
    if abs(a) < 1e-12:
        t = -c / b
    else:
        disc = max(0.0, b * b - 4.0 * a * c)
        t = (-b + disc**0.5) / (2.0 * a)
    t = max(0.0, min(1.0, t))
    qx = x0 + t * (x1 - x0)
    qy = y0 + t * (y1 - y0)
    ex = (1.0 - t) ** 2 * x0 + 2.0 * (1.0 - t) * t * x1 + t**2 * x2
    ey = (1.0 - t) ** 2 * y0 + 2.0 * (1.0 - t) * t * y1 + t**2 * y2
    return quantize_commands((("M", x0, y0), ("Q", qx, qy, ex, ey)))


# ---------------------------------------------------------------------------
# Concept 1 — Fan Cone (primary mark)
# ---------------------------------------------------------------------------
FAN_OUTER = "M6 40 Q30 30 58 6 L58 58 Q30 46 6 40 Z"
FAN_INNER = "M6 40 Q30 34 58 18 L58 44 Q30 41 6 40 Z"
FAN_MEDIAN_RAW = "M6 40 Q30 37.5 58 30"
FAN_RIGHT_EDGE = 58.0
FAN_ORIGIN = (6.0, 40.0)


@dataclass(frozen=True)
class FanStyle:
    outer: Solid
    inner: Solid
    median: Solid
    dot: Solid
    median_width: float = 3.5
    dot_radius: float = 3.5


FAN_COLOR = FanStyle(outer=Solid(SKY), inner=Solid(TEAL, 0.55), median=Solid(BLUE), dot=Solid(BLUE))
# Dark backgrounds: the hierarchy flips to dim → bright. The outer band becomes a deep teal
# glow, the inner band a translucent sky layer on top of it, and the median/dot go white so
# they read as the brightest element (matching the white `Wealth` in the dark lockups).
FAN_ON_DARK = FanStyle(outer=Solid(TEAL, 0.75), inner=Solid(SKY, 0.45), median=Solid(WHITE), dot=Solid(WHITE))


def fan_mono(color: str) -> FanStyle:
    """Single-ink Fan Cone: one color at stepped opacities (bands translucent, median solid)."""
    return FanStyle(outer=Solid(color, 0.22), inner=Solid(color, 0.45), median=Solid(color), dot=Solid(color))


def fan_cone(style: FanStyle) -> Tuple[Node, ...]:
    median_cmds = _trim_quad_to_right_edge(FAN_MEDIAN_RAW, FAN_RIGHT_EDGE, style.median_width / 2.0)
    return (
        PathShape(parse_path(FAN_OUTER), fill=style.outer),
        PathShape(parse_path(FAN_INNER), fill=style.inner),
        PathShape(median_cmds, stroke=style.median, stroke_width=style.median_width),
        Circle(FAN_ORIGIN[0], FAN_ORIGIN[1], style.dot_radius, style.dot),
    )


# ---------------------------------------------------------------------------
# Concept 3 — App Tile (favicon, app icons, social avatar)
# ---------------------------------------------------------------------------
TILE_OUTER = "M12 42 Q32 33 54 12 L54 54 Q32 47 12 42 Z"
TILE_INNER = "M12 42 Q32 37 54 22 L54 44 Q32 43 12 42 Z"
TILE_MEDIAN_RAW = "M12 42 Q32 39.5 54 32"
TILE_RIGHT_EDGE = 54.0
TILE_ORIGIN = (12.0, 42.0)
# Ink bounding-box center of the tile fan (dot left edge 8.5 → band tips 54; y 12 → 54),
# used to re-center the fan inside full-bleed icons.
TILE_FAN_CENTER = (31.25, 33.0)


@dataclass(frozen=True)
class TileStyle:
    rect: Tuple[float, float, float, float, float]  # x, y, w, h, rx
    outer_opacity: float
    inner_opacity: float
    median_width: float
    dot_radius: float
    fan_scale: float = 1.0
    recenter: bool = False
    gradient_id: str = "eb-tile-gradient"


TILE_STANDARD = TileStyle(
    rect=(2.0, 2.0, 60.0, 60.0, 14.0), outer_opacity=0.28, inner_opacity=0.45, median_width=3.5, dot_radius=3.5
)
# Optical correction for 16/32 px rasters and the SVG favicon: full-size square with a
# tighter corner ratio (10/64 ≈ 0.16 vs 14/60 ≈ 0.23), the fan enlarged 10 % around its own
# center, a heavier median, a larger origin dot and denser bands so the fan survives at
# browser-tab size.
TILE_SMALL = TileStyle(
    rect=(0.0, 0.0, 64.0, 64.0, 10.0),
    outer_opacity=0.36,
    inner_opacity=0.56,
    median_width=5.0,
    dot_radius=4.5,
    fan_scale=1.1,
    recenter=True,
    gradient_id="eb-tile-gradient-small",
)
# Full-bleed squares: the platform applies its own mask, so the gradient fills the whole
# square and the fan shrinks around its own center (Apple ≈ 86 %, maskable stays inside the
# 80% safe-zone circle: farthest ink point ≈ 31 × 0.78 ≈ 24.1 ≤ 25.6 units).
TILE_APPLE = replace(
    TILE_STANDARD, rect=(0.0, 0.0, 64.0, 64.0, 0.0), fan_scale=0.86, recenter=True, gradient_id="eb-tile-gradient-bleed"
)
TILE_MASKABLE = replace(TILE_APPLE, fan_scale=0.78)
MASKABLE_SAFE_RADIUS = 0.4 * VIEWBOX


def tile_gradient(style: TileStyle) -> LinearGradient:
    x, y, w, h, _rx = style.rect
    return LinearGradient(style.gradient_id, x, y, x + w, y + h, ((0.0, BLUE), (1.0, TEAL)))


def app_tile(style: TileStyle) -> Tuple[Node, ...]:
    x, y, w, h, rx = style.rect
    median_cmds = _trim_quad_to_right_edge(TILE_MEDIAN_RAW, TILE_RIGHT_EDGE, style.median_width / 2.0)
    fan: Tuple[Node, ...] = (
        PathShape(parse_path(TILE_OUTER), fill=Solid(WHITE, style.outer_opacity)),
        PathShape(parse_path(TILE_INNER), fill=Solid(WHITE, style.inner_opacity)),
        PathShape(median_cmds, stroke=Solid(WHITE), stroke_width=style.median_width),
        Circle(TILE_ORIGIN[0], TILE_ORIGIN[1], style.dot_radius, Solid(WHITE)),
    )
    nodes: List[Node] = [RoundRect(x, y, w, h, rx, tile_gradient(style))]
    if style.recenter:
        k = style.fan_scale
        cx, cy = TILE_FAN_CENTER
        nodes.append(
            Group(fan, scale=k, tx=quantize(VIEWBOX / 2.0 - cx * k), ty=quantize(VIEWBOX / 2.0 - cy * k))
        )
    else:
        nodes.extend(fan)
    return tuple(nodes)


def icon_scene(nodes: Sequence[Node], label: str = "Ebenezer Money") -> Scene:
    return Scene(VIEWBOX, VIEWBOX, tuple(nodes), label=label)


@dataclass(frozen=True)
class WordmarkStyle:
    wealth: str
    cone: str
    fan: FanStyle


WORDMARK_LIGHT = WordmarkStyle(wealth=INK, cone=BLUE, fan=FAN_COLOR)
WORDMARK_DARK = WordmarkStyle(wealth=WHITE, cone=SKY, fan=FAN_ON_DARK)
