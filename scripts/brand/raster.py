"""
Standard-library rasterizer, PNG writer and ICO writer for brand scenes.

Pipeline per shape:

1. Flatten `M/L/Q/C/Z` commands into device-space polygons (uniform subdivision sized so the
   chord error stays under `FLATTEN_TOLERANCE_PX`). Circles and rounded rects reuse the cubic
   Bézier outlines from `scripts.brand.geometry`, so no transcendental math enters the output.
2. Strokes become a union of same-orientation polygons (one quad per segment plus a disc at
   every vertex), which yields round caps and joins under the nonzero rule.
3. Coverage: `SUBSAMPLES` sub-scanlines per pixel row with exact horizontal span coverage
   (nonzero winding), accumulated through a difference array.
4. Compositing: premultiplied source-over into a float RGBA canvas; gradients evaluate at pixel
   centers in the shape's local user space, matching SVG `gradientUnits="userSpaceOnUse"`.

Every step is plain IEEE-754 arithmetic in a fixed order, so repeated runs produce identical
pixels everywhere and byte-identical PNG/ICO files with the same zlib build. Because zlib builds
differ across machines, staleness checks compare PNG/ICO assets by decoded content
(`asset_content_equal`) rather than by compressed bytes.
"""

from __future__ import annotations

from array import array
import math
import struct
from typing import List, Optional, Sequence, Tuple
import zlib

from scripts.brand.geometry import (
    Circle,
    Command,
    Group,
    LinearGradient,
    Node,
    PathShape,
    RoundRect,
    Scene,
    Solid,
    circle_commands,
    round_rect_commands,
)

FLATTEN_TOLERANCE_PX = 0.02
SUBSAMPLES = 16

Point = Tuple[float, float]
Transform = Tuple[float, float, float]  # scale, tx, ty


def hex_to_unit_rgb(color: str) -> Tuple[float, float, float]:
    value = color.lstrip("#")
    if len(value) == 3:
        value = "".join(ch * 2 for ch in value)
    if len(value) != 6:
        raise ValueError(f"Expected #rgb or #rrggbb color, got {color!r}")
    return (int(value[0:2], 16) / 255.0, int(value[2:4], 16) / 255.0, int(value[4:6], 16) / 255.0)


# ---------------------------------------------------------------------------
# Flattening & stroking
# ---------------------------------------------------------------------------
def flatten(commands: Sequence[Command], xf: Transform) -> List[Tuple[List[Point], bool]]:
    """Returns `(points, closed)` subpaths in device space."""
    s, tx, ty = xf
    subpaths: List[Tuple[List[Point], bool]] = []
    current: List[Point] = []
    start: Optional[Point] = None
    for cmd in commands:
        op = cmd[0]
        if op == "M":
            if len(current) > 1:
                subpaths.append((current, False))
            start = (cmd[1] * s + tx, cmd[2] * s + ty)
            current = [start]
        elif op == "L":
            current.append((cmd[1] * s + tx, cmd[2] * s + ty))
        elif op == "Q":
            x0, y0 = current[-1]
            x1, y1 = cmd[1] * s + tx, cmd[2] * s + ty
            x2, y2 = cmd[3] * s + tx, cmd[4] * s + ty
            dd = math.hypot(x0 - 2.0 * x1 + x2, y0 - 2.0 * y1 + y2)
            n = max(1, math.ceil(math.sqrt(dd / (4.0 * FLATTEN_TOLERANCE_PX))))
            for i in range(1, n + 1):
                t = i / n
                u = 1.0 - t
                current.append((u * u * x0 + 2.0 * u * t * x1 + t * t * x2, u * u * y0 + 2.0 * u * t * y1 + t * t * y2))
        elif op == "C":
            x0, y0 = current[-1]
            x1, y1 = cmd[1] * s + tx, cmd[2] * s + ty
            x2, y2 = cmd[3] * s + tx, cmd[4] * s + ty
            x3, y3 = cmd[5] * s + tx, cmd[6] * s + ty
            dd = max(
                math.hypot(x0 - 2.0 * x1 + x2, y0 - 2.0 * y1 + y2),
                math.hypot(x1 - 2.0 * x2 + x3, y1 - 2.0 * y2 + y3),
            )
            n = max(1, math.ceil(math.sqrt(3.0 * dd / (4.0 * FLATTEN_TOLERANCE_PX))))
            for i in range(1, n + 1):
                t = i / n
                u = 1.0 - t
                a, b, c, d = u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t
                current.append((a * x0 + b * x1 + c * x2 + d * x3, a * y0 + b * y1 + c * y2 + d * y3))
        elif op == "Z":
            if current:
                subpaths.append((current, True))
            current = []
        else:
            raise ValueError(f"Unsupported path command {op!r}")
    if len(current) > 1:
        subpaths.append((current, False))
    return subpaths


def _signed_area(poly: Sequence[Point]) -> float:
    area = 0.0
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        area += x0 * y1 - x1 * y0
    return area / 2.0


def _positive(poly: List[Point]) -> List[Point]:
    return poly if _signed_area(poly) >= 0.0 else poly[::-1]


def stroke_polygons(commands: Sequence[Command], xf: Transform, width: float) -> List[List[Point]]:
    """Round-cap / round-join stroke outline as a nonzero union of positive polygons."""
    hw = width * xf[0] / 2.0
    polys: List[List[Point]] = []
    for pts, closed in flatten(commands, xf):
        if closed and pts[0] != pts[-1]:
            pts = pts + [pts[0]]
        deduped: List[Point] = [pts[0]]
        for p in pts[1:]:
            if p != deduped[-1]:
                deduped.append(p)
        for (x0, y0), (x1, y1) in zip(deduped, deduped[1:]):
            length = math.hypot(x1 - x0, y1 - y0)
            nx = -(y1 - y0) / length * hw
            ny = (x1 - x0) / length * hw
            polys.append(_positive([(x0 + nx, y0 + ny), (x1 + nx, y1 + ny), (x1 - nx, y1 - ny), (x0 - nx, y0 - ny)]))
        for x, y in deduped:
            disc = flatten(circle_commands(x, y, hw), (1.0, 0.0, 0.0))[0][0]
            polys.append(_positive(disc))
    return polys


# ---------------------------------------------------------------------------
# Coverage
# ---------------------------------------------------------------------------
class Coverage:
    """Per-row coverage (0..1) inside an integer pixel bounding box."""

    __slots__ = ("x0", "y0", "x1", "y1", "rows")

    def __init__(self, x0: int, y0: int, x1: int, y1: int, rows: List[array]) -> None:
        self.x0, self.y0, self.x1, self.y1, self.rows = x0, y0, x1, y1, rows


def coverage(polys: Sequence[Sequence[Point]], width: int, height: int) -> Optional[Coverage]:
    edges: List[Tuple[float, float, float, float, int]] = []
    min_x = min_y = math.inf
    max_x = max_y = -math.inf
    for poly in polys:
        n = len(poly)
        if n < 3:
            continue
        for i in range(n):
            xa, ya = poly[i]
            xb, yb = poly[(i + 1) % n]
            min_x = min(min_x, xa)
            max_x = max(max_x, xa)
            min_y = min(min_y, ya)
            max_y = max(max_y, ya)
            if ya == yb:
                continue
            if ya < yb:
                edges.append((ya, yb, xa, (xb - xa) / (yb - ya), 1))
            else:
                edges.append((yb, ya, xb, (xa - xb) / (ya - yb), -1))
    if not edges:
        return None
    bx0 = max(0, math.floor(min_x))
    bx1 = min(width, math.ceil(max_x))
    by0 = max(0, math.floor(min_y))
    by1 = min(height, math.ceil(max_y))
    if bx0 >= bx1 or by0 >= by1:
        return None
    edges.sort()
    bw = bx1 - bx0
    weight = 1.0 / SUBSAMPLES
    rows: List[array] = []
    next_edge = 0
    active: List[Tuple[float, float, float, float, int]] = []
    fx1 = float(bw)
    for py in range(by0, by1):
        row_top = float(py)
        row_bottom = row_top + 1.0
        while next_edge < len(edges) and edges[next_edge][0] < row_bottom:
            active.append(edges[next_edge])
            next_edge += 1
        active = [e for e in active if e[1] > row_top]
        diff = [0.0] * (bw + 2)
        part = [0.0] * (bw + 2)
        for k in range(SUBSAMPLES):
            sy = row_top + (k + 0.5) * weight
            crossings = [
                (e[2] + (sy - e[0]) * e[3], e[4]) for e in active if e[0] <= sy < e[1]
            ]
            if not crossings:
                continue
            crossings.sort()
            winding = 0
            span_start = 0.0
            for x, direction in crossings:
                was_inside = winding != 0
                winding += direction
                if not was_inside and winding != 0:
                    span_start = x
                elif was_inside and winding == 0:
                    xa = min(max(span_start - bx0, 0.0), fx1)
                    xb = min(max(x - bx0, 0.0), fx1)
                    if xb <= xa:
                        continue
                    ia = int(xa)
                    ib = int(xb)
                    if ia == ib:
                        part[ia] += xb - xa
                    else:
                        part[ia] += (ia + 1) - xa
                        diff[ia + 1] += 1.0
                        diff[ib] -= 1.0
                        part[ib] += xb - ib
        row = array("d", bytes(8 * bw))
        running = 0.0
        for i in range(bw):
            running += diff[i]
            value = (running + part[i]) * weight
            row[i] = 1.0 if value > 1.0 else value
        rows.append(row)
    return Coverage(bx0, by0, bx1, by1, rows)


# ---------------------------------------------------------------------------
# Canvas & compositing
# ---------------------------------------------------------------------------
class Canvas:
    """Premultiplied float RGBA canvas."""

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        size = width * height
        self.r = array("d", bytes(8 * size))
        self.g = array("d", bytes(8 * size))
        self.b = array("d", bytes(8 * size))
        self.a = array("d", bytes(8 * size))

    def composite(self, cov: Coverage, paint, xf: Transform) -> None:
        if isinstance(paint, Solid):
            cr, cg, cb = hex_to_unit_rgb(paint.color)
            alpha = paint.opacity
            gradient = None
        elif isinstance(paint, LinearGradient):
            alpha = 1.0
            gradient = _GradientSampler(paint, xf)
            cr = cg = cb = 0.0
        else:
            raise TypeError(f"Unsupported paint {paint!r}")
        R, G, B, A = self.r, self.g, self.b, self.a
        w = self.width
        for row_idx, row in enumerate(cov.rows):
            py = cov.y0 + row_idx
            base = py * w + cov.x0
            for i, c in enumerate(row):
                if c <= 0.0:
                    continue
                a = c * alpha
                if gradient is not None:
                    cr, cg, cb = gradient.sample(cov.x0 + i + 0.5, py + 0.5)
                idx = base + i
                inv = 1.0 - a
                R[idx] = cr * a + R[idx] * inv
                G[idx] = cg * a + G[idx] * inv
                B[idx] = cb * a + B[idx] * inv
                A[idx] = a + A[idx] * inv

    def to_rgba8(self) -> Tuple[bytes, bool]:
        """Returns `(rgba_bytes, has_transparency)` with straight (un-premultiplied) alpha."""
        out = bytearray(4 * self.width * self.height)
        opaque = True
        R, G, B, A = self.r, self.g, self.b, self.a
        for idx in range(self.width * self.height):
            a = A[idx]
            o = 4 * idx
            if a <= 0.0:
                opaque = False
                continue
            a8 = int(a * 255.0 + 0.5)
            if a8 > 255:
                a8 = 255
            if a8 < 255:
                opaque = False
            inv = 1.0 / a
            out[o] = min(255, int(R[idx] * inv * 255.0 + 0.5))
            out[o + 1] = min(255, int(G[idx] * inv * 255.0 + 0.5))
            out[o + 2] = min(255, int(B[idx] * inv * 255.0 + 0.5))
            out[o + 3] = a8
        return bytes(out), not opaque


class _GradientSampler:
    def __init__(self, paint: LinearGradient, xf: Transform) -> None:
        self.s, self.tx, self.ty = xf
        self.x1, self.y1 = paint.x1, paint.y1
        self.dx = paint.x2 - paint.x1
        self.dy = paint.y2 - paint.y1
        self.den = self.dx * self.dx + self.dy * self.dy
        if self.den == 0.0:
            raise ValueError(f"Degenerate gradient {paint.gid!r}")
        self.stops = [(off, hex_to_unit_rgb(color)) for off, color in paint.stops]

    def sample(self, px: float, py: float) -> Tuple[float, float, float]:
        lx = (px - self.tx) / self.s
        ly = (py - self.ty) / self.s
        t = ((lx - self.x1) * self.dx + (ly - self.y1) * self.dy) / self.den
        stops = self.stops
        if t <= stops[0][0]:
            return stops[0][1]
        for (o0, c0), (o1, c1) in zip(stops, stops[1:]):
            if t <= o1:
                f = (t - o0) / (o1 - o0)
                return (c0[0] + (c1[0] - c0[0]) * f, c0[1] + (c1[1] - c0[1]) * f, c0[2] + (c1[2] - c0[2]) * f)
        return stops[-1][1]


def _draw_nodes(canvas: Canvas, nodes: Sequence[Node], xf: Transform) -> None:
    s, tx, ty = xf
    for node in nodes:
        if isinstance(node, Group):
            _draw_nodes(canvas, node.children, (s * node.scale, tx + node.tx * s, ty + node.ty * s))
            continue
        if isinstance(node, PathShape):
            if node.fill is not None:
                polys = [pts for pts, _closed in flatten(node.commands, xf)]
                _fill(canvas, polys, node.fill, xf)
            if node.stroke is not None:
                _fill(canvas, stroke_polygons(node.commands, xf, node.stroke_width), node.stroke, xf)
        elif isinstance(node, Circle):
            polys = [pts for pts, _closed in flatten(circle_commands(node.cx, node.cy, node.r), xf)]
            _fill(canvas, polys, node.fill, xf)
        elif isinstance(node, RoundRect):
            cmds = round_rect_commands(node.x, node.y, node.w, node.h, node.rx)
            polys = [pts for pts, _closed in flatten(cmds, xf)]
            _fill(canvas, polys, node.fill, xf)
        else:
            raise TypeError(f"Unsupported node {node!r}")


def _fill(canvas: Canvas, polys: List[List[Point]], paint, xf: Transform) -> None:
    cov = coverage(polys, canvas.width, canvas.height)
    if cov is not None:
        canvas.composite(cov, paint, xf)


def render_scene(scene: Scene, width_px: int) -> Canvas:
    """Rasterizes `scene` at `width_px` (height follows the scene aspect ratio exactly)."""
    scale = width_px / scene.width
    height_px = scene.height * scale
    if abs(height_px - round(height_px)) > 1e-9:
        raise ValueError(f"{scene.label}: {width_px}px width gives a fractional height {height_px}")
    canvas = Canvas(width_px, int(round(height_px)))
    xf = (scale, 0.0, 0.0)
    if scene.background is not None:
        bg = round_rect_commands(0.0, 0.0, scene.width, scene.height, 0.0)
        _fill(canvas, [pts for pts, _c in flatten(bg, xf)], scene.background, xf)
    _draw_nodes(canvas, scene.children, xf)
    return canvas


# ---------------------------------------------------------------------------
# PNG, ICO & ICNS encoders
# ---------------------------------------------------------------------------
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
ICNS_MAGIC = b"icns"


def _png_chunk(tag: bytes, payload: bytes) -> bytes:
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)


def _filter_rows(raw: bytes, width: int, height: int, bpp: int) -> bytes:
    """Adaptive per-row PNG filtering (None / Sub / Up, minimum absolute-sum heuristic)."""
    stride = width * bpp
    out = bytearray()
    prev = bytes(stride)
    for y in range(height):
        row = raw[y * stride : (y + 1) * stride]
        sub = bytes(row[:bpp]) + bytes((row[i] - row[i - bpp]) & 0xFF for i in range(bpp, stride))
        up = bytes((row[i] - prev[i]) & 0xFF for i in range(stride))
        best_tag, best_bytes, best_score = 0, row, sum(v if v < 128 else 256 - v for v in row)
        for tag, candidate in ((1, sub), (2, up)):
            score = sum(v if v < 128 else 256 - v for v in candidate)
            if score < best_score:
                best_tag, best_bytes, best_score = tag, candidate, score
        out.append(best_tag)
        out += best_bytes
        prev = row
    return bytes(out)


def encode_png(canvas: Canvas, force_opaque: bool = False) -> bytes:
    rgba, has_alpha = canvas.to_rgba8()
    width, height = canvas.width, canvas.height
    if has_alpha and not force_opaque:
        color_type, bpp, raw = 6, 4, rgba
    else:
        color_type, bpp = 2, 3
        raw = bytes(b for i, b in enumerate(rgba) if i % 4 != 3)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
    idat = zlib.compress(_filter_rows(raw, width, height, bpp), 9)
    return PNG_SIGNATURE + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", idat) + _png_chunk(b"IEND", b"")


def encode_ico(pngs: Sequence[Tuple[int, bytes]]) -> bytes:
    """ICO container with PNG-compressed entries (`(size_px, png_bytes)`, size ≤ 256)."""
    header = struct.pack("<HHH", 0, 1, len(pngs))
    offset = 6 + 16 * len(pngs)
    entries = b""
    blobs = b""
    for size, png in pngs:
        if not 1 <= size <= 256:
            raise ValueError(f"ICO entry size {size} is outside 1..256")
        dim = size % 256
        entries += struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(png), offset)
        blobs += png
        offset += len(png)
    return header + entries + blobs


def encode_icns(chunks: Sequence[Tuple[bytes, bytes]]) -> bytes:
    """Apple `.icns` container with PNG-compressed OSType chunks (`(tag_4bytes, png_bytes)`)."""
    if not chunks:
        raise ValueError("ICNS container requires at least one chunk")
    parts: List[bytes] = []
    for raw_tag, raw_png in chunks:
        tag = bytes(raw_tag)
        png = bytes(raw_png)
        if len(tag) != 4 or not all(32 <= b < 127 for b in tag):
            raise ValueError(f"ICNS OSType tag must be 4 printable ASCII bytes, got {raw_tag!r}")
        if len(png) <= len(PNG_SIGNATURE) or png[:8] != PNG_SIGNATURE:
            raise ValueError(f"ICNS chunk {tag!r} payload must be a non-empty PNG")
        parts.append(tag + struct.pack(">I", 8 + len(png)) + png)
    body = b"".join(parts)
    return ICNS_MAGIC + struct.pack(">I", 8 + len(body)) + body


# ---------------------------------------------------------------------------
# Decoders & content comparison (zlib-build independent)
# ---------------------------------------------------------------------------


def png_chunks(data: bytes) -> List[Tuple[bytes, bytes]]:
    """Splits a PNG into `(tag, payload)` chunks after validating the signature and CRCs."""
    if data[:8] != PNG_SIGNATURE:
        raise ValueError("Missing PNG signature")
    chunks: List[Tuple[bytes, bytes]] = []
    pos = 8
    while pos < len(data):
        if pos + 12 > len(data):
            raise ValueError("Truncated PNG chunk header")
        length, tag = struct.unpack(">I4s", data[pos : pos + 8])
        payload = data[pos + 8 : pos + 8 + length]
        (crc,) = struct.unpack(">I", data[pos + 8 + length : pos + 12 + length])
        if len(payload) != length or zlib.crc32(tag + payload) & 0xFFFFFFFF != crc:
            raise ValueError(f"Corrupt PNG chunk {tag!r}")
        chunks.append((tag, payload))
        pos += 12 + length
    if not chunks or chunks[0][0] != b"IHDR" or chunks[-1][0] != b"IEND":
        raise ValueError("PNG must start with IHDR and end with IEND")
    return chunks


def decode_png(data: bytes) -> Tuple[Tuple[int, ...], Tuple[bytes, ...], bytes]:
    """
    Decodes an 8-bit non-interlaced RGB/RGBA PNG into
    `(ihdr_fields, chunk_tags, unfiltered_scanlines)`.

    The result depends only on image content, never on the zlib build or compression level that
    produced the IDAT stream, so it is the comparison key for PNG and ICO assets.
    """
    chunks = png_chunks(data)
    width, height, bit_depth, color_type, compression, filter_method, interlace = struct.unpack(
        ">IIBBBBB", chunks[0][1]
    )
    if bit_depth != 8 or color_type not in (2, 6) or compression or filter_method or interlace:
        raise ValueError(f"Unsupported PNG layout (depth {bit_depth}, color type {color_type}, interlace {interlace})")
    bpp = 4 if color_type == 6 else 3
    raw = zlib.decompress(b"".join(payload for tag, payload in chunks if tag == b"IDAT"))
    stride = width * bpp
    if len(raw) != height * (stride + 1):
        raise ValueError("PNG IDAT length does not match IHDR dimensions")
    out = bytearray()
    prev = bytearray(stride)
    for y in range(height):
        base = y * (stride + 1)
        ftype = raw[base]
        row = bytearray(raw[base + 1 : base + 1 + stride])
        if ftype == 1:
            for i in range(bpp, stride):
                row[i] = (row[i] + row[i - bpp]) & 0xFF
        elif ftype == 2:
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 0xFF
        elif ftype == 3:
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif ftype == 4:
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pred = a if pa <= pb and pa <= pc else (b if pb <= pc else c)
                row[i] = (row[i] + pred) & 0xFF
        elif ftype != 0:
            raise ValueError(f"Unknown PNG filter type {ftype}")
        out += row
        prev = row
    tags = tuple(tag for tag, _payload in chunks if tag != b"IDAT")
    ihdr = (width, height, bit_depth, color_type, compression, filter_method, interlace)
    return ihdr, tags, bytes(out)


def decode_ico(data: bytes) -> List[Tuple[Tuple[int, ...], bytes]]:
    """Returns `[(directory_entry_without_size_and_offset, png_bytes), ...]` in directory order."""
    if len(data) < 6:
        raise ValueError("Truncated ICO header")
    reserved, kind, count = struct.unpack("<HHH", data[:6])
    if reserved != 0 or kind != 1:
        raise ValueError("Not an ICO icon directory")
    entries: List[Tuple[Tuple[int, ...], bytes]] = []
    for i in range(count):
        w, h, colors, res, planes, bpp, length, offset = struct.unpack("<BBBBHHII", data[6 + 16 * i : 22 + 16 * i])
        blob = data[offset : offset + length]
        if len(blob) != length:
            raise ValueError(f"ICO entry {i} points past the end of the file")
        entries.append(((w, h, colors, res, planes, bpp), blob))
    return entries


def decode_icns(data: bytes) -> List[Tuple[bytes, bytes]]:
    """Returns `[(tag_4bytes, png_bytes), ...]` after validating the `.icns` header and chunk bounds."""
    if len(data) < 8 or data[:4] != ICNS_MAGIC:
        raise ValueError("Not an ICNS container")
    (total_len,) = struct.unpack(">I", data[4:8])
    if total_len != len(data):
        raise ValueError(f"ICNS header length {total_len} does not match file size {len(data)}")
    entries: List[Tuple[bytes, bytes]] = []
    pos = 8
    while pos < total_len:
        if pos + 8 > total_len:
            raise ValueError("Truncated ICNS chunk header")
        tag = data[pos : pos + 4]
        (chunk_len,) = struct.unpack(">I", data[pos + 4 : pos + 8])
        if chunk_len <= 8 or pos + chunk_len > total_len:
            raise ValueError(f"ICNS chunk {tag!r} length {chunk_len} is out of bounds")
        entries.append((tag, data[pos + 8 : pos + chunk_len]))
        pos += chunk_len
    if not entries:
        raise ValueError("ICNS container holds zero chunks")
    return entries


def png_content_equal(a: bytes, b: bytes) -> bool:
    return decode_png(a) == decode_png(b)


def ico_content_equal(a: bytes, b: bytes) -> bool:
    """Exact directory (count, order, sizes, depth) plus decoded-content equality per PNG entry."""
    ea, eb = decode_ico(a), decode_ico(b)
    if [meta for meta, _ in ea] != [meta for meta, _ in eb]:
        return False
    return all(png_content_equal(pa, pb) for (_m, pa), (_n, pb) in zip(ea, eb))


def icns_content_equal(a: bytes, b: bytes) -> bool:
    """Exact OSType chunk tags/order plus decoded-content equality per PNG chunk."""
    ca, cb = decode_icns(a), decode_icns(b)
    if [tag for tag, _ in ca] != [tag for tag, _ in cb]:
        return False
    return all(png_content_equal(pa, pb) for (_ta, pa), (_tb, pb) in zip(ca, cb))


def asset_content_equal(name: str, a: bytes, b: bytes) -> bool:
    """
    Compares two versions of a generated asset. PNG, ICO and ICNS files compare by decoded pixels
    (zlib builds differ across macOS, Linux CI and Docker images); everything else
    (SVG, `site.webmanifest`) compares byte-for-byte.
    """
    if a == b:
        return True
    try:
        if name.endswith(".png"):
            return png_content_equal(a, b)
        if name.endswith(".ico"):
            return ico_content_equal(a, b)
        if name.endswith(".icns"):
            return icns_content_equal(a, b)
    except (ValueError, zlib.error, struct.error):
        return False
    return False
