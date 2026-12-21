"""
Minimal standard-library TrueType reader for build-time wordmark outlines.

I read only the tables the brand pipeline needs from the vendored Roboto files:

* `head` (unitsPerEm, loca format), `maxp` (glyph count), `hhea` + `hmtx` (advance widths)
* `cmap` format 4 (Unicode BMP → glyph id)
* `loca` + `glyf` (simple and composite glyphs with quadratic contours)
* GPOS `kern` feature pair adjustments (PairPos formats 1 and 2, including Extension lookups),
  plus the legacy `kern` table when a font ships one

Glyph outlines come back as path commands in font units (y-up), using the same
`("M", x, y)`, `("L", x, y)`, `("Q", cx, cy, x, y)`, `("Z",)` tuples that
`scripts.brand.geometry` consumes, so text and mark geometry share one pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct
from typing import Dict, List, Sequence, Tuple

Command = Tuple

_ON_CURVE = 0x01
_X_SHORT = 0x02
_Y_SHORT = 0x04
_REPEAT = 0x08
_X_SAME_OR_POS = 0x10
_Y_SAME_OR_POS = 0x20

_ARG_WORDS = 0x0001
_ARGS_XY = 0x0002
_HAS_SCALE = 0x0008
_MORE_COMPONENTS = 0x0020
_XY_SCALE = 0x0040
_TWO_BY_TWO = 0x0080


@dataclass(frozen=True)
class TextRun:
    """One styled run of text inside a laid-out line."""

    text: str
    font: "TrueTypeFont"


class TrueTypeFont:
    """Parses one `.ttf` file into glyph outlines, advances and pair kerning."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._data = self.path.read_bytes()
        self._tables = self._read_table_directory()
        self.units_per_em = self._u16(self._table("head") + 18)
        self._loca_long = self._s16(self._table("head") + 50) == 1
        self.num_glyphs = self._u16(self._table("maxp") + 4)
        hhea = self._table("hhea")
        self.ascender = self._s16(hhea + 4)
        self.descender = self._s16(hhea + 6)
        self._num_hmetrics = self._u16(hhea + 34)
        self._advances = self._read_advances()
        self._cmap = self._read_cmap()
        self._loca = self._read_loca()
        self._kern = self._read_gpos_kerning()
        self._kern.update(self._read_legacy_kern())
        self._outline_cache: Dict[int, List[Command]] = {}
        self.cap_height = self._measure_cap_height()

    # ------------------------------------------------------------------ binary helpers
    def _u16(self, off: int) -> int:
        return struct.unpack_from(">H", self._data, off)[0]

    def _s16(self, off: int) -> int:
        return struct.unpack_from(">h", self._data, off)[0]

    def _u32(self, off: int) -> int:
        return struct.unpack_from(">I", self._data, off)[0]

    def _read_table_directory(self) -> Dict[str, Tuple[int, int]]:
        sfnt = self._u32(0)
        if sfnt not in (0x00010000, 0x74727565):
            raise ValueError(f"{self.path.name}: not a TrueType outline font (sfnt version {sfnt:#x})")
        count = self._u16(4)
        tables: Dict[str, Tuple[int, int]] = {}
        for i in range(count):
            tag, _checksum, off, length = struct.unpack_from(">4sIII", self._data, 12 + 16 * i)
            tables[tag.decode("latin-1")] = (off, length)
        return tables

    def _table(self, tag: str) -> int:
        if tag not in self._tables:
            raise ValueError(f"{self.path.name}: required table {tag!r} is missing")
        return self._tables[tag][0]

    # ------------------------------------------------------------------ metrics & cmap
    def _read_advances(self) -> List[int]:
        hmtx = self._table("hmtx")
        advances = [self._u16(hmtx + 4 * i) for i in range(self._num_hmetrics)]
        last = advances[-1]
        advances.extend([last] * (self.num_glyphs - self._num_hmetrics))
        return advances

    def _read_cmap(self) -> Dict[int, int]:
        cmap = self._table("cmap")
        num = self._u16(cmap + 2)
        sub_off = None
        for i in range(num):
            platform, encoding, off = struct.unpack_from(">HHI", self._data, cmap + 4 + 8 * i)
            if (platform, encoding) in ((3, 1), (0, 3)) and self._u16(cmap + off) == 4:
                sub_off = cmap + off
                break
        if sub_off is None:
            raise ValueError(f"{self.path.name}: no Unicode BMP cmap format 4 subtable")
        seg_x2 = self._u16(sub_off + 6)
        ends = sub_off + 14
        starts = ends + seg_x2 + 2
        deltas = starts + seg_x2
        ranges = deltas + seg_x2
        mapping: Dict[int, int] = {}
        for seg in range(seg_x2 // 2):
            end = self._u16(ends + 2 * seg)
            start = self._u16(starts + 2 * seg)
            delta = self._s16(deltas + 2 * seg)
            range_off = self._u16(ranges + 2 * seg)
            for code in range(start, end + 1):
                if code == 0xFFFF:
                    continue
                if range_off == 0:
                    gid = (code + delta) & 0xFFFF
                else:
                    glyph_addr = ranges + 2 * seg + range_off + 2 * (code - start)
                    gid = self._u16(glyph_addr)
                    if gid != 0:
                        gid = (gid + delta) & 0xFFFF
                if gid != 0:
                    mapping[code] = gid
        return mapping

    def _read_loca(self) -> List[int]:
        loca = self._table("loca")
        if self._loca_long:
            return [self._u32(loca + 4 * i) for i in range(self.num_glyphs + 1)]
        return [self._u16(loca + 2 * i) * 2 for i in range(self.num_glyphs + 1)]

    def glyph_id(self, char: str) -> int:
        code = ord(char)
        if code not in self._cmap:
            raise ValueError(f"{self.path.name}: character {char!r} (U+{code:04X}) has no glyph")
        return self._cmap[code]

    def advance(self, gid: int) -> int:
        return self._advances[gid]

    def kerning(self, left_gid: int, right_gid: int) -> int:
        return self._kern.get((left_gid, right_gid), 0)

    def _measure_cap_height(self) -> int:
        os2 = self._tables.get("OS/2")
        if os2 is not None:
            version = self._u16(os2[0])
            if version >= 2 and os2[1] >= 90:
                return self._s16(os2[0] + 88)
        _x0, _y0, _x1, y1 = self.glyph_bounds(self.glyph_id("H"))
        return y1

    # ------------------------------------------------------------------ GPOS kerning
    def _read_coverage(self, off: int) -> List[int]:
        fmt = self._u16(off)
        if fmt == 1:
            count = self._u16(off + 2)
            return [self._u16(off + 4 + 2 * i) for i in range(count)]
        if fmt == 2:
            count = self._u16(off + 2)
            glyphs: List[int] = []
            for i in range(count):
                start, end, _start_idx = struct.unpack_from(">HHH", self._data, off + 4 + 6 * i)
                glyphs.extend(range(start, end + 1))
            return glyphs
        raise ValueError(f"{self.path.name}: unsupported coverage format {fmt}")

    def _read_class_def(self, off: int) -> Dict[int, int]:
        fmt = self._u16(off)
        classes: Dict[int, int] = {}
        if fmt == 1:
            start = self._u16(off + 2)
            count = self._u16(off + 4)
            for i in range(count):
                classes[start + i] = self._u16(off + 6 + 2 * i)
        elif fmt == 2:
            count = self._u16(off + 2)
            for i in range(count):
                start, end, cls = struct.unpack_from(">HHH", self._data, off + 4 + 6 * i)
                for gid in range(start, end + 1):
                    classes[gid] = cls
        else:
            raise ValueError(f"{self.path.name}: unsupported class definition format {fmt}")
        return classes

    @staticmethod
    def _value_record_size(fmt: int) -> int:
        return 2 * bin(fmt & 0xFF).count("1")

    def _x_advance(self, off: int, fmt: int) -> int:
        """Returns the XAdvance field of a ValueRecord (0 when absent)."""
        if not fmt & 0x0004:
            return 0
        skip = bin(fmt & 0x0003).count("1")
        return self._s16(off + 2 * skip)

    def _read_pair_subtable(self, off: int, pairs: Dict[Tuple[int, int], int]) -> None:
        fmt = self._u16(off)
        coverage = self._read_coverage(off + self._u16(off + 2))
        vf1 = self._u16(off + 4)
        vf2 = self._u16(off + 6)
        size1 = self._value_record_size(vf1)
        size2 = self._value_record_size(vf2)
        if fmt == 1:
            set_count = self._u16(off + 8)
            for idx in range(set_count):
                first = coverage[idx]
                set_off = off + self._u16(off + 10 + 2 * idx)
                for p in range(self._u16(set_off)):
                    rec = set_off + 2 + p * (2 + size1 + size2)
                    second = self._u16(rec)
                    value = self._x_advance(rec + 2, vf1)
                    # Explicit zero pairs still count: the first subtable that lists a pair wins,
                    # so a zero exception must block later class-based kerning.
                    if (first, second) not in pairs:
                        pairs[(first, second)] = value
        elif fmt == 2:
            class1 = self._read_class_def(off + self._u16(off + 8))
            class2 = self._read_class_def(off + self._u16(off + 10))
            c1_count = self._u16(off + 12)
            c2_count = self._u16(off + 14)
            rec_size = size1 + size2
            matrix = off + 16
            seconds_by_class: Dict[int, List[int]] = {}
            for gid, cls in class2.items():
                seconds_by_class.setdefault(cls, []).append(gid)
            for first in coverage:
                c1 = class1.get(first, 0)
                if c1 >= c1_count:
                    continue
                for c2 in range(1, c2_count):
                    value = self._x_advance(matrix + (c1 * c2_count + c2) * rec_size, vf1)
                    if not value:
                        continue
                    for second in seconds_by_class.get(c2, []):
                        if (first, second) not in pairs:
                            pairs[(first, second)] = value

    def _read_gpos_kerning(self) -> Dict[Tuple[int, int], int]:
        pairs: Dict[Tuple[int, int], int] = {}
        if "GPOS" not in self._tables:
            return pairs
        gpos = self._table("GPOS")
        feature_list = gpos + self._u16(gpos + 6)
        lookup_list = gpos + self._u16(gpos + 8)
        lookup_ids: List[int] = []
        for i in range(self._u16(feature_list)):
            tag, f_off = struct.unpack_from(">4sH", self._data, feature_list + 2 + 6 * i)
            if tag != b"kern":
                continue
            feature = feature_list + f_off
            for j in range(self._u16(feature + 2)):
                lid = self._u16(feature + 4 + 2 * j)
                if lid not in lookup_ids:
                    lookup_ids.append(lid)
        for lid in sorted(lookup_ids):
            lookup = lookup_list + self._u16(lookup_list + 2 + 2 * lid)
            lookup_type = self._u16(lookup)
            for s in range(self._u16(lookup + 4)):
                sub = lookup + self._u16(lookup + 6 + 2 * s)
                sub_type = lookup_type
                if lookup_type == 9:
                    sub_type = self._u16(sub + 2)
                    sub = sub + self._u32(sub + 4)
                if sub_type == 2:
                    self._read_pair_subtable(sub, pairs)
        return pairs

    def _read_legacy_kern(self) -> Dict[Tuple[int, int], int]:
        pairs: Dict[Tuple[int, int], int] = {}
        if "kern" not in self._tables:
            return pairs
        kern = self._table("kern")
        off = kern + 4
        for _ in range(self._u16(kern + 2)):
            length = self._u16(off + 2)
            coverage = self._u16(off + 4)
            if coverage >> 8 == 0 and coverage & 0x1:
                n_pairs = self._u16(off + 6)
                for p in range(n_pairs):
                    left, right, value = struct.unpack_from(">HHh", self._data, off + 14 + 6 * p)
                    pairs[(left, right)] = value
            off += length
        return pairs

    # ------------------------------------------------------------------ glyph outlines
    def _glyph_points(self, gid: int, depth: int = 0) -> List[List[Tuple[float, float, bool]]]:
        if depth > 8:
            raise ValueError(f"{self.path.name}: composite glyph nesting too deep at gid {gid}")
        start = self._loca[gid]
        end = self._loca[gid + 1]
        if end <= start:
            return []
        g = self._table("glyf") + start
        num_contours = self._s16(g)
        if num_contours >= 0:
            return self._simple_glyph(g, num_contours)
        contours: List[List[Tuple[float, float, bool]]] = []
        off = g + 10
        while True:
            flags = self._u16(off)
            comp_gid = self._u16(off + 2)
            off += 4
            if flags & _ARG_WORDS:
                arg1, arg2 = struct.unpack_from(">hh", self._data, off)
                off += 4
            else:
                arg1, arg2 = struct.unpack_from(">bb", self._data, off)
                off += 2
            if not flags & _ARGS_XY:
                raise ValueError(f"{self.path.name}: point-matched composite components are unsupported")
            a, b, c, d = 1.0, 0.0, 0.0, 1.0
            if flags & _HAS_SCALE:
                a = d = self._s16(off) / 16384.0
                off += 2
            elif flags & _XY_SCALE:
                a = self._s16(off) / 16384.0
                d = self._s16(off + 2) / 16384.0
                off += 4
            elif flags & _TWO_BY_TWO:
                a = self._s16(off) / 16384.0
                b = self._s16(off + 2) / 16384.0
                c = self._s16(off + 4) / 16384.0
                d = self._s16(off + 6) / 16384.0
                off += 8
            for contour in self._glyph_points(comp_gid, depth + 1):
                contours.append(
                    [(a * x + c * y + arg1, b * x + d * y + arg2, on) for x, y, on in contour]
                )
            if not flags & _MORE_COMPONENTS:
                break
        return contours

    def _simple_glyph(self, g: int, num_contours: int) -> List[List[Tuple[float, float, bool]]]:
        end_pts = [self._u16(g + 10 + 2 * i) for i in range(num_contours)]
        n_points = end_pts[-1] + 1 if end_pts else 0
        instr_len = self._u16(g + 10 + 2 * num_contours)
        off = g + 12 + 2 * num_contours + instr_len
        flags: List[int] = []
        while len(flags) < n_points:
            flag = self._data[off]
            off += 1
            flags.append(flag)
            if flag & _REPEAT:
                repeat = self._data[off]
                off += 1
                flags.extend([flag] * repeat)
        xs: List[int] = []
        value = 0
        for flag in flags:
            if flag & _X_SHORT:
                delta = self._data[off]
                off += 1
                value += delta if flag & _X_SAME_OR_POS else -delta
            elif not flag & _X_SAME_OR_POS:
                value += self._s16(off)
                off += 2
            xs.append(value)
        ys: List[int] = []
        value = 0
        for flag in flags:
            if flag & _Y_SHORT:
                delta = self._data[off]
                off += 1
                value += delta if flag & _Y_SAME_OR_POS else -delta
            elif not flag & _Y_SAME_OR_POS:
                value += self._s16(off)
                off += 2
            ys.append(value)
        contours: List[List[Tuple[float, float, bool]]] = []
        first = 0
        for last in end_pts:
            contours.append(
                [(float(xs[i]), float(ys[i]), bool(flags[i] & _ON_CURVE)) for i in range(first, last + 1)]
            )
            first = last + 1
        return contours

    def glyph_outline(self, gid: int) -> List[Command]:
        """Returns the glyph outline as M/L/Q/Z commands in font units (y-up)."""
        if gid in self._outline_cache:
            return self._outline_cache[gid]
        commands: List[Command] = []
        for contour in self._glyph_points(gid):
            commands.extend(_contour_to_commands(contour))
        self._outline_cache[gid] = commands
        return commands

    def glyph_bounds(self, gid: int) -> Tuple[float, float, float, float]:
        pts = [(x, y) for contour in self._glyph_points(gid) for x, y, _on in contour]
        if not pts:
            return (0.0, 0.0, 0.0, 0.0)
        return (
            min(p[0] for p in pts),
            min(p[1] for p in pts),
            max(p[0] for p in pts),
            max(p[1] for p in pts),
        )


def _contour_to_commands(contour: Sequence[Tuple[float, float, bool]]) -> List[Command]:
    """Converts one TrueType quadratic contour (with implied on-curve points) to commands."""
    if not contour:
        return []
    pts = list(contour)
    # Rotate so the contour starts on an on-curve point (or a synthetic midpoint).
    start_idx = next((i for i, p in enumerate(pts) if p[2]), None)
    if start_idx is None:
        x0 = (pts[0][0] + pts[1][0]) / 2.0
        y0 = (pts[0][1] + pts[1][1]) / 2.0
        pts = [(x0, y0, True)] + pts[1:] + [pts[0]]
    else:
        pts = pts[start_idx:] + pts[:start_idx]
    commands: List[Command] = [("M", pts[0][0], pts[0][1])]
    pending = None
    for x, y, on in pts[1:] + [pts[0]]:
        if on:
            if pending is None:
                commands.append(("L", x, y))
            else:
                commands.append(("Q", pending[0], pending[1], x, y))
                pending = None
        else:
            if pending is not None:
                mx = (pending[0] + x) / 2.0
                my = (pending[1] + y) / 2.0
                commands.append(("Q", pending[0], pending[1], mx, my))
            pending = (x, y)
    commands.append(("Z",))
    return commands


def layout_runs(
    runs: Sequence[TextRun],
    size: float,
    x: float,
    baseline: float,
    letter_spacing_em: float = 0.0,
) -> Tuple[List[List[Command]], float]:
    """
    Lays out styled runs on one baseline and returns per-run commands in y-down user units.

    `size` is the em size in user units, `x` / `baseline` the pen origin, and
    `letter_spacing_em` an optional tracking adjustment (negative tightens, matching
    `.brand-title { letter-spacing: -0.01em }`). Kerning applies only inside a run because
    the two runs come from different font files. Returns `(run_commands, pen_x_end)`.
    """
    pen = x
    out: List[List[Command]] = []
    for run_idx, run in enumerate(runs):
        font = run.font
        scale = size / font.units_per_em
        cmds: List[Command] = []
        prev_gid = None
        for char in run.text:
            if char == " ":
                gid = font.glyph_id(" ")
                pen += font.advance(gid) * scale + letter_spacing_em * size
                prev_gid = None
                continue
            gid = font.glyph_id(char)
            if prev_gid is not None:
                pen += font.kerning(prev_gid, gid) * scale
            for cmd in font.glyph_outline(gid):
                cmds.append(_transform_command(cmd, scale, pen, baseline))
            pen += font.advance(gid) * scale + letter_spacing_em * size
            prev_gid = gid
        out.append(cmds)
        if run_idx == len(runs) - 1:
            pen -= letter_spacing_em * size
    return out, pen


def measure_runs(runs: Sequence[TextRun], size: float, letter_spacing_em: float = 0.0) -> float:
    """Returns the advance width of `runs` at `size` (same math as `layout_runs`)."""
    _cmds, end = layout_runs(runs, size, 0.0, 0.0, letter_spacing_em)
    return end


def _transform_command(cmd: Command, scale: float, dx: float, baseline: float) -> Command:
    op = cmd[0]
    if op == "Z":
        return cmd
    coords = cmd[1:]
    mapped: List[float] = []
    for i in range(0, len(coords), 2):
        mapped.append(dx + coords[i] * scale)
        mapped.append(baseline - coords[i + 1] * scale)
    return (op, *mapped)
