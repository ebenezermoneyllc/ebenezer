"""
Deterministic SVG serializer for `scripts.brand.geometry` scenes.

Output rules: absolute coordinates, numbers rounded to 2 decimals with trailing zeros
stripped, gradients emitted once in `<defs>` (`gradientUnits="userSpaceOnUse"`), and no
`<text>` elements (wordmarks arrive as glyph outlines from `scripts.brand.ttf`).
"""

from __future__ import annotations

from html import escape
from typing import Dict, List, Sequence

from scripts.brand.geometry import (
    COORD_DECIMALS,
    Circle,
    Command,
    Group,
    LinearGradient,
    Node,
    PathShape,
    RoundRect,
    Scene,
    Solid,
)


def fmt(value: float) -> str:
    text = f"{value:.{COORD_DECIMALS}f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def path_data(commands: Sequence[Command]) -> str:
    parts: List[str] = []
    for cmd in commands:
        op = cmd[0]
        if op == "Z":
            parts.append("Z")
        else:
            parts.append(op + " ".join(fmt(v) for v in cmd[1:]))
    return " ".join(parts)


def _paint_attrs(prefix: str, paint) -> str:
    if isinstance(paint, LinearGradient):
        return f' {prefix}="url(#{paint.gid})"'
    if isinstance(paint, Solid):
        attrs = f' {prefix}="{paint.color}"'
        if paint.opacity < 1.0:
            attrs += f' {prefix}-opacity="{fmt(paint.opacity)}"'
        return attrs
    raise TypeError(f"Unsupported paint {paint!r}")


def _collect_gradients(nodes: Sequence[Node], found: Dict[str, LinearGradient]) -> None:
    for node in nodes:
        if isinstance(node, Group):
            _collect_gradients(node.children, found)
            continue
        paint = getattr(node, "fill", None)
        if isinstance(paint, LinearGradient):
            prior = found.get(paint.gid)
            if prior is not None and prior != paint:
                raise ValueError(f"Gradient id {paint.gid!r} reused with different geometry")
            found[paint.gid] = paint


def _node_xml(node: Node, indent: str, out: List[str]) -> None:
    if isinstance(node, Group):
        transform: List[str] = []
        if node.tx != 0.0 or node.ty != 0.0:
            transform.append(f"translate({fmt(node.tx)} {fmt(node.ty)})")
        if node.scale != 1.0:
            transform.append(f"scale({fmt(node.scale)})")
        attr = f' transform="{" ".join(transform)}"' if transform else ""
        out.append(f"{indent}<g{attr}>")
        for child in node.children:
            _node_xml(child, indent + "  ", out)
        out.append(f"{indent}</g>")
    elif isinstance(node, PathShape):
        attrs = f'd="{path_data(node.commands)}"'
        if node.fill is not None:
            attrs += _paint_attrs("fill", node.fill)
        else:
            attrs += ' fill="none"'
        if node.stroke is not None:
            attrs += _paint_attrs("stroke", node.stroke)
            attrs += f' stroke-width="{fmt(node.stroke_width)}" stroke-linecap="round" stroke-linejoin="round"'
        out.append(f"{indent}<path {attrs}/>")
    elif isinstance(node, Circle):
        out.append(
            f'{indent}<circle cx="{fmt(node.cx)}" cy="{fmt(node.cy)}" r="{fmt(node.r)}"'
            f"{_paint_attrs('fill', node.fill)}/>"
        )
    elif isinstance(node, RoundRect):
        rx = f' rx="{fmt(node.rx)}"' if node.rx > 0.0 else ""
        out.append(
            f'{indent}<rect x="{fmt(node.x)}" y="{fmt(node.y)}" width="{fmt(node.w)}" height="{fmt(node.h)}"{rx}'
            f"{_paint_attrs('fill', node.fill)}/>"
        )
    else:
        raise TypeError(f"Unsupported node {node!r}")


def render_svg(scene: Scene) -> str:
    gradients: Dict[str, LinearGradient] = {}
    _collect_gradients(scene.children, gradients)
    out: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {fmt(scene.width)} {fmt(scene.height)}" '
        f'width="{fmt(scene.width)}" height="{fmt(scene.height)}" role="img" aria-label="{escape(scene.label)}">'
    ]
    if gradients:
        out.append("  <defs>")
        for gid in sorted(gradients):
            g = gradients[gid]
            out.append(
                f'    <linearGradient id="{gid}" x1="{fmt(g.x1)}" y1="{fmt(g.y1)}" x2="{fmt(g.x2)}" y2="{fmt(g.y2)}" '
                'gradientUnits="userSpaceOnUse">'
            )
            for offset, color in g.stops:
                out.append(f'      <stop offset="{fmt(offset)}" stop-color="{color}"/>')
            out.append("    </linearGradient>")
        out.append("  </defs>")
    if scene.background is not None:
        out.append(
            f'  <rect width="{fmt(scene.width)}" height="{fmt(scene.height)}"{_paint_attrs("fill", scene.background)}/>'
        )
    for node in scene.children:
        _node_xml(node, "  ", out)
    out.append("</svg>")
    return "\n".join(out) + "\n"
