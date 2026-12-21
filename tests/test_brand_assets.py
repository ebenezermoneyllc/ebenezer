"""
Brand asset pipeline tests (`scripts/build_brand_assets.py` → `ebenezer/static/brand/`).

Covers determinism against the committed files (SVG / manifest byte-for-byte, PNG / ICO by
decoded pixels so a different zlib build cannot fail the check), raster/ICO container structure, token-only
SVG colors with zero live `<text>`, the web app manifest, the TrueType reader and rasterizer
math, the vendored Roboto license, and the `/favicon.ico` + `/static/brand/*` routes.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import struct
from typing import Dict, List, Tuple
import zlib

import pytest
from fastapi.testclient import TestClient

from scripts.brand.geometry import (
    FAN_INNER,
    FAN_OUTER,
    MASKABLE_SAFE_RADIUS,
    TILE_FAN_CENTER,
    TILE_INNER,
    TILE_MASKABLE,
    TILE_OUTER,
    parse_path,
)
from scripts.brand.layout import load_fonts
from scripts.brand.raster import (
    Canvas,
    asset_content_equal,
    coverage,
    decode_icns,
    decode_ico,
    decode_png,
    encode_icns,
    encode_ico,
    encode_png,
    icns_content_equal,
    png_chunks,
)
from scripts.build_brand_assets import DEFAULT_OUT_DIR, build_assets, stale_assets, write_assets
from ebenezer.viz_config import (
    ASSET_CLASS_TOKENS,
    CASH_FLOW_TOKENS,
    SEMANTIC_TOKENS,
    STRATEGY_SLOT_TOKENS,
    TAX_BUCKET_TOKENS,
    CONE_TOKENS,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
BRAND_DIR = REPO_ROOT / "ebenezer" / "static" / "brand"
FONT_DIR = REPO_ROOT / "scripts" / "brand" / "fonts"

EXPECTED_PNG_SIZES: Dict[str, Tuple[int, int]] = {
    "favicon-16.png": (16, 16),
    "favicon-32.png": (32, 32),
    "apple-touch-icon.png": (180, 180),
    "icon-192.png": (192, 192),
    "icon-512.png": (512, 512),
    "icon-maskable-512.png": (512, 512),
    "og-image.png": (1200, 630),
}
EXPECTED_SVGS = (
    "ebenezer-mark.svg",
    "ebenezer-mark-mono-dark.svg",
    "ebenezer-mark-mono-light.svg",
    "ebenezer-app-icon.svg",
    "ebenezer-logo-horizontal.svg",
    "ebenezer-logo-horizontal-dark.svg",
    "ebenezer-logo-stacked.svg",
    "ebenezer-logo-stacked-dark.svg",
    "favicon.svg",
    "brand-sheet.svg",
)


@pytest.fixture(scope="module")
def generated_assets() -> Dict[str, bytes]:
    return build_assets()


def _png_header(data: bytes) -> Tuple[int, int, int]:
    assert data[:8] == b"\x89PNG\r\n\x1a\n", "Missing PNG signature"
    length, tag = struct.unpack(">I4s", data[8:16])
    assert tag == b"IHDR" and length == 13
    width, height, bit_depth, color_type = struct.unpack(">IIBB", data[16:26])
    assert bit_depth == 8
    return width, height, color_type


def _png_pixels(data: bytes) -> Tuple[int, int, int, bytes]:
    ihdr, _tags, pixels = decode_png(data)
    return ihdr[0], ihdr[1], 4 if ihdr[3] == 6 else 3, pixels


def _idat_stream(data: bytes) -> bytes:
    return zlib.decompress(b"".join(p for t, p in png_chunks(data) if t == b"IDAT"))


def _recompress_png(data: bytes, level: int, filtered: bytes = b"") -> bytes:
    """Rebuilds a PNG (one IDAT) from its filtered scanlines (or `filtered`) at another zlib level."""
    out = data[:8]
    chunks = png_chunks(data)
    idat = zlib.compress(filtered or _idat_stream(data), level)
    for tag, payload in chunks:
        if tag == b"IDAT":
            if idat is None:
                continue
            payload, idat = idat, None
        out += struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)
    return out


def _token_colors() -> set:
    colors = set()
    for table in (SEMANTIC_TOKENS, TAX_BUCKET_TOKENS, ASSET_CLASS_TOKENS, STRATEGY_SLOT_TOKENS, CASH_FLOW_TOKENS):
        colors.update(v.lower() for v in table.values() if isinstance(v, str) and v.startswith("#"))
    colors.update(v.lower() for v in CONE_TOKENS.values() if isinstance(v, str) and v.startswith("#"))
    return colors


# ---------------------------------------------------------------------------
# 1. Determinism & zero stale assets
# ---------------------------------------------------------------------------
def test_generator_reproduces_committed_assets(generated_assets: Dict[str, bytes], tmp_path: Path) -> None:
    committed = sorted(p.name for p in BRAND_DIR.iterdir() if p.is_file())
    assert committed == sorted(generated_assets), (
        "ebenezer/static/brand/ must hold exactly the generator output "
        f"(extra={sorted(set(committed) - set(generated_assets))}, "
        f"missing={sorted(set(generated_assets) - set(committed))})"
    )
    # Text assets: exact bytes on every platform.
    for name, payload in generated_assets.items():
        if name.endswith((".svg", ".webmanifest")):
            assert (BRAND_DIR / name).read_bytes() == payload, f"{name} is stale; re-run scripts/build_brand_assets.py"
    # Raster assets: decoded IHDR + unfiltered scanlines (+ exact ICO directory), independent of zlib builds.
    changed, extra = stale_assets(BRAND_DIR, generated_assets)
    assert (changed, extra) == ([], []), (
        f"Stale brand assets; run `.venv/bin/python scripts/build_brand_assets.py`: changed={changed} extra={extra}"
    )

    out_dir = tmp_path / "brand"
    changed = write_assets(out_dir, generated_assets)
    assert sorted(changed) == sorted(generated_assets)
    assert write_assets(out_dir, generated_assets) == [], "Second write must be a no-op"
    (out_dir / "unrelated.txt").write_text("keep me", encoding="utf-8")
    write_assets(out_dir, generated_assets)
    assert (out_dir / "unrelated.txt").is_file(), "Non-default output directories must never be pruned"
    assert DEFAULT_OUT_DIR.resolve() == BRAND_DIR.resolve()


def test_second_build_is_byte_identical(generated_assets: Dict[str, bytes]) -> None:
    names = [
        "favicon.ico",
        "ebenezer.ico",
        "ebenezer.icns",
        "favicon-16.png",
        "icon-192.png",
        "ebenezer-logo-horizontal.svg",
        "site.webmanifest",
    ]
    again = build_assets(names)
    for name in names:
        assert again[name] == generated_assets[name], f"{name} is not deterministic"


# ---------------------------------------------------------------------------
# 2–3. Raster sizes & ICO directory
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name,size", sorted(EXPECTED_PNG_SIZES.items()))
def test_png_headers_report_exact_sizes(name: str, size: Tuple[int, int]) -> None:
    width, height, color_type = _png_header((BRAND_DIR / name).read_bytes())
    assert (width, height) == size
    assert color_type in (2, 6)


def test_full_bleed_icons_are_opaque_and_rounded_icons_keep_transparent_corners() -> None:
    for name in ("apple-touch-icon.png", "icon-maskable-512.png", "og-image.png", "brand-sheet.png"):
        _w, _h, color_type = _png_header((BRAND_DIR / name).read_bytes())
        assert color_type == 2, f"{name} must be fully opaque RGB (platform masks / social cards)"
    for name in ("icon-192.png", "icon-512.png", "favicon-16.png", "favicon-32.png"):
        width, _h, bpp, pixels = _png_pixels((BRAND_DIR / name).read_bytes())
        assert bpp == 4
        assert pixels[3] < 255, f"{name}: top-left corner should be (partly) transparent for the rounded tile"
        center = 4 * ((width // 2) * width + width // 2)
        assert pixels[center + 3] == 255


def test_brand_sheet_png_stays_reviewable() -> None:
    width, height, _ct = _png_header((BRAND_DIR / "brand-sheet.png").read_bytes())
    assert width <= 1600
    assert 600 <= height <= 2000


def test_favicon_ico_lists_16_32_48_png_entries() -> None:
    data = (BRAND_DIR / "favicon.ico").read_bytes()
    reserved, kind, count = struct.unpack("<HHH", data[:6])
    assert (reserved, kind, count) == (0, 1, 3)
    sizes: List[int] = []
    for i in range(count):
        w, h, colors, _res, planes, bpp, length, offset = struct.unpack("<BBBBHHII", data[6 + 16 * i : 22 + 16 * i])
        assert w == h and colors == 0 and planes == 1 and bpp == 32
        blob = data[offset : offset + length]
        assert _png_header(blob)[:2] == (w, h)
        sizes.append(w)
    assert sizes == [16, 32, 48]
    entries = decode_ico(data)
    assert asset_content_equal("x.png", entries[0][1], (BRAND_DIR / "favicon-16.png").read_bytes())
    assert asset_content_equal("x.png", entries[1][1], (BRAND_DIR / "favicon-32.png").read_bytes())


def test_png_and_ico_compare_by_content_across_zlib_compression_levels() -> None:
    """A different zlib build/level changes compressed bytes but must not flag the asset as stale."""
    original = (BRAND_DIR / "icon-192.png").read_bytes()
    recompressed = _recompress_png(original, level=1)
    assert recompressed != original, "Level-1 recompression should change the IDAT bytes"
    assert decode_png(recompressed) == decode_png(original)
    assert asset_content_equal("icon-192.png", original, recompressed)

    # A single changed pixel byte must still be caught.
    width = decode_png(original)[0][0]
    tampered_raw = bytearray(_idat_stream(original))
    tampered_raw[1 + 4 * (width // 2)] ^= 0x01  # first scanline, middle pixel, red channel
    tampered = _recompress_png(original, level=9, filtered=bytes(tampered_raw))
    assert not asset_content_equal("icon-192.png", original, tampered)

    # ICO: recompressed entries still match; the directory (count / order / sizes) stays exact.
    ico = (BRAND_DIR / "favicon.ico").read_bytes()
    entries = decode_ico(ico)
    recompressed_ico = encode_ico([(meta[0] or 256, _recompress_png(png, level=1)) for meta, png in entries])
    assert recompressed_ico != ico
    assert asset_content_equal("favicon.ico", ico, recompressed_ico)
    reordered = encode_ico([(meta[0] or 256, png) for meta, png in reversed(entries)])
    assert not asset_content_equal("favicon.ico", ico, reordered)
    assert not asset_content_equal("favicon.ico", ico, encode_ico([(meta[0], png) for meta, png in entries[:2]]))

    # Text assets never get the decoded-content allowance.
    svg = (BRAND_DIR / "favicon.svg").read_bytes()
    assert not asset_content_equal("favicon.svg", svg, svg.replace(b"\n", b"\r\n"))


def test_encode_ico_rejects_out_of_range_sizes() -> None:
    with pytest.raises(ValueError, match="outside 1..256"):
        encode_ico([(300, b"")])


def test_desktop_ebenezer_icns_and_ebenezer_ico_headers_and_content_equality() -> None:
    icns = (BRAND_DIR / "ebenezer.icns").read_bytes()
    assert icns[:4] == b"icns"
    (total_len,) = struct.unpack(">I", icns[4:8])
    assert total_len == len(icns)
    chunks = decode_icns(icns)
    expected_icns = [(b"ic07", 128), (b"ic08", 256), (b"ic09", 512), (b"ic10", 1024)]
    assert [tag for tag, _ in chunks] == [tag for tag, _ in expected_icns]
    for (tag, png), (_exp_tag, exp_px) in zip(chunks, expected_icns):
        w, h, ct = _png_header(png)
        assert (w, h, ct) == (exp_px, exp_px, 6), f"ICNS {tag!r} must be {exp_px}x{exp_px} RGBA"
    assert asset_content_equal("x.png", chunks[2][1], (BRAND_DIR / "icon-512.png").read_bytes())

    recompressed_icns = encode_icns([(tag, _recompress_png(png, level=1)) for tag, png in chunks])
    assert recompressed_icns != icns
    assert icns_content_equal(icns, recompressed_icns)
    assert asset_content_equal("ebenezer.icns", icns, recompressed_icns)
    assert not asset_content_equal("ebenezer.icns", icns, encode_icns(list(reversed(chunks))))

    with pytest.raises(ValueError):
        encode_icns([])
    with pytest.raises(ValueError):
        encode_icns([(b"bad", chunks[0][1])])
    with pytest.raises(ValueError):
        encode_icns([(b"ic07", b"not_a_png")])
    with pytest.raises(ValueError):
        decode_icns(b"bad!" + icns[4:])
    with pytest.raises(ValueError):
        decode_icns(icns[:-1])

    ico = (BRAND_DIR / "ebenezer.ico").read_bytes()
    reserved, kind, count = struct.unpack("<HHH", ico[:6])
    assert (reserved, kind, count) == (0, 1, 6)
    expected_ico_sizes = [16, 32, 48, 64, 128, 256]
    for idx, exp_px in enumerate(expected_ico_sizes):
        w, h, colors, _res, planes, bpp, length, offset = struct.unpack(
            "<BBBBHHII", ico[6 + 16 * idx : 22 + 16 * idx]
        )
        exp_dir_dim = 0 if exp_px == 256 else exp_px
        assert (w, h, colors, planes, bpp) == (exp_dir_dim, exp_dir_dim, 0, 1, 32)
        blob = ico[offset : offset + length]
        assert _png_header(blob) == (exp_px, exp_px, 6)
    ico_entries = decode_ico(ico)
    assert asset_content_equal("x.png", ico_entries[0][1], (BRAND_DIR / "favicon-16.png").read_bytes())
    assert asset_content_equal("x.png", ico_entries[1][1], (BRAND_DIR / "favicon-32.png").read_bytes())
    assert asset_content_equal("x.png", ico_entries[4][1], chunks[0][1])
    assert asset_content_equal("x.png", ico_entries[5][1], chunks[1][1])


# ---------------------------------------------------------------------------
# 4. SVG hygiene: outlines only, token colors only, approved geometry
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", EXPECTED_SVGS)
def test_svgs_have_no_text_elements_and_only_token_colors(name: str) -> None:
    svg = (BRAND_DIR / name).read_text(encoding="utf-8")
    assert svg.startswith('<svg xmlns="http://www.w3.org/2000/svg"')
    assert not re.search(r"<text[\s>]", svg), f"{name} must use glyph outlines, not live <text>"
    assert "font-family" not in svg and "@font-face" not in svg
    allowed = _token_colors()
    colors = {c.lower() for c in re.findall(r"#[0-9a-fA-F]{3,8}\b", svg)}
    assert colors, f"{name} has no colors"
    assert colors <= allowed, f"{name} uses non-token colors {sorted(colors - allowed)}"
    for ref in re.findall(r'url\(#([^)]+)\)', svg):
        assert f'id="{ref}"' in svg, f"{name}: dangling gradient reference {ref}"


def test_mark_and_tile_svgs_reproduce_the_approved_concept_paths() -> None:
    mark = (BRAND_DIR / "ebenezer-mark.svg").read_text(encoding="utf-8")
    for d in (FAN_OUTER, FAN_INNER):
        assert f'd="{d}"' in mark
    assert f'fill="{CONE_TOKENS["band_outer_fill"]}"' in mark
    assert f'fill="{CONE_TOKENS["band_inner_fill"]}" fill-opacity="0.55"' in mark
    assert f'stroke="{CONE_TOKENS["p50_median"]}" stroke-width="3.5" stroke-linecap="round"' in mark
    assert '<circle cx="6" cy="40" r="3.5"' in mark
    mark_paths = re.findall(r'<path[^>]*\bd="([^"]+)"', mark)
    assert len(mark_paths) == 3
    fan_med_end_x = parse_path(mark_paths[2])[-1][-2]
    assert fan_med_end_x + 3.5 / 2.0 == pytest.approx(58.0, abs=0.05), "Median endcap must sit flush at x=58"

    tile = (BRAND_DIR / "ebenezer-app-icon.svg").read_text(encoding="utf-8")
    for d in (TILE_OUTER, TILE_INNER):
        assert f'd="{d}"' in tile
    tile_paths = re.findall(r'<path[^>]*\bd="([^"]+)"', tile)
    assert len(tile_paths) == 3
    tile_med_end_x = parse_path(tile_paths[2])[-1][-2]
    assert tile_med_end_x + 3.5 / 2.0 == pytest.approx(54.0, abs=0.05), "Tile median endcap must sit flush at x=54"
    assert '<rect x="2" y="2" width="60" height="60" rx="14"' in tile
    assert 'x1="2" y1="2" x2="62" y2="62"' in tile, "Gradient must run top-left → bottom-right"
    stops = re.findall(r'stop offset="([\d.]+)" stop-color="(#[0-9a-f]+)"', tile)
    assert stops == [("0", CONE_TOKENS["p50_median"]), ("1", CONE_TOKENS["band_inner_fill"])]

    favicon = (BRAND_DIR / "favicon.svg").read_text(encoding="utf-8")
    assert 'stroke-width="5"' in favicon and 'r="4.5"' in favicon, "Small-size tile needs the heavier median and dot"


def test_maskable_fan_stays_inside_the_80_percent_safe_zone() -> None:
    k = TILE_MASKABLE.fan_scale
    cx, cy = TILE_FAN_CENTER
    worst = 0.0
    for d in (TILE_OUTER, TILE_INNER):
        for cmd in parse_path(d):
            coords = cmd[1:]
            for i in range(0, len(coords), 2):
                x = 32.0 + (coords[i] - cx) * k
                y = 32.0 + (coords[i + 1] - cy) * k
                worst = max(worst, ((x - 32.0) ** 2 + (y - 32.0) ** 2) ** 0.5)
    assert worst <= MASKABLE_SAFE_RADIUS, f"Maskable fan reaches {worst:.2f} > {MASKABLE_SAFE_RADIUS}"


def test_brand_pipeline_sources_hold_zero_hex_literals() -> None:
    for py in sorted((REPO_ROOT / "scripts" / "brand").glob("*.py")) + [REPO_ROOT / "scripts" / "build_brand_assets.py"]:
        text = py.read_text(encoding="utf-8")
        assert not re.search(r"#[0-9a-fA-F]{6}\b", text), f"{py.name}: colors must come from ebenezer.viz_config"


# ---------------------------------------------------------------------------
# 5. Web app manifest
# ---------------------------------------------------------------------------
def test_site_webmanifest_parses_and_references_existing_files() -> None:
    manifest = json.loads((BRAND_DIR / "site.webmanifest").read_text(encoding="utf-8"))
    assert manifest["name"] == "Ebenezer Money"
    assert manifest["short_name"] == "Ebenezer"
    assert manifest["start_url"] == "/"
    assert manifest["display"] == "standalone"
    assert manifest["theme_color"] == CONE_TOKENS["p50_median"]
    assert manifest["background_color"] == SEMANTIC_TOKENS["bg_page"]
    purposes = {icon["purpose"] for icon in manifest["icons"]}
    assert {"any", "maskable"} <= purposes
    for icon in manifest["icons"]:
        assert icon["src"].startswith("/static/brand/")
        target = BRAND_DIR / icon["src"].removeprefix("/static/brand/")
        assert target.is_file(), f"Manifest icon {icon['src']} is missing"
        if icon["type"] == "image/png":
            w, h, _ct = _png_header(target.read_bytes())
            assert icon["sizes"] == f"{w}x{h}"


# ---------------------------------------------------------------------------
# Font reader, rasterizer & license
# ---------------------------------------------------------------------------
def test_vendored_roboto_is_apache_2_and_reader_returns_sane_metrics() -> None:
    license_text = (FONT_DIR / "LICENSE").read_text(encoding="utf-8")
    assert "Apache License" in license_text and "Version 2.0, January 2004" in license_text
    fonts = load_fonts()
    for font in (fonts.medium, fonts.bold):
        assert font.units_per_em == 2048
        assert font.cap_height == 1456
        w, e = font.glyph_id("W"), font.glyph_id("e")
        assert font.kerning(w, e) < 0, "GPOS pair kerning should tighten W-e"
        assert font.advance(w) > font.advance(font.glyph_id("l"))
        outline = font.glyph_outline(font.glyph_id("o"))
        assert sum(1 for cmd in outline if cmd[0] == "M") == 2, "'o' has an outer contour and a counter"
        assert all(cmd[0] in "MLQZ" for cmd in outline)
    with pytest.raises(ValueError, match="has no glyph"):
        fonts.medium.glyph_id("\u4e2d")


def test_parse_path_rejects_relative_or_arc_commands() -> None:
    assert parse_path("M0 0 L1 2 Z") == (("M", 0.0, 0.0), ("L", 1.0, 2.0), ("Z",))
    for bad in ("m0 0 l1 1", "M0 0 A1 1 0 0 1 2 2", "M0 0 L1"):
        with pytest.raises(ValueError):
            parse_path(bad)


def test_rasterizer_coverage_is_exact_for_axis_aligned_and_diagonal_edges() -> None:
    half = coverage([[(1.5, 0.0), (3.0, 0.0), (3.0, 2.0), (1.5, 2.0)]], 4, 2)
    assert half is not None and (half.x0, half.x1) == (1, 3)
    assert list(half.rows[0]) == pytest.approx([0.5, 1.0])
    tri = coverage([[(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]], 1, 1)
    assert tri.rows[0][0] == pytest.approx(0.5, abs=1e-9)
    # Opposite-orientation overlap cancels (nonzero winding): a ring with a hole.
    ring = coverage(
        [[(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)], [(1.0, 1.0), (1.0, 3.0), (3.0, 3.0), (3.0, 1.0)]], 4, 4
    )
    assert list(ring.rows[1]) == pytest.approx([1.0, 0.0, 0.0, 1.0])


def test_png_encoder_round_trips_pixels() -> None:
    canvas = Canvas(3, 2)
    canvas.r[0], canvas.a[0] = 1.0, 1.0
    canvas.g[4], canvas.a[4] = 0.5, 0.5
    width, height, bpp, pixels = _png_pixels(encode_png(canvas))
    assert (width, height, bpp) == (3, 2, 4)
    assert pixels[0:4] == bytes([255, 0, 0, 255])
    assert pixels[16:20] == bytes([0, 255, 0, 128])
    assert pixels[4:8] == bytes([0, 0, 0, 0])


# ---------------------------------------------------------------------------
# 6. Routes & HTML wiring
# ---------------------------------------------------------------------------
def test_favicon_route_serves_generated_ico_and_brand_files(api_client: TestClient) -> None:
    fav = api_client.get("/favicon.ico")
    assert fav.status_code == 200
    assert fav.headers["content-type"] == "image/x-icon"
    assert fav.content == (BRAND_DIR / "favicon.ico").read_bytes()
    assert "max-age" in fav.headers["cache-control"]

    manifest = api_client.get("/static/brand/site.webmanifest")
    assert manifest.status_code == 200
    assert manifest.headers["content-type"].startswith("application/manifest+json")
    assert json.loads(manifest.content)["name"] == "Ebenezer Money"
    for name in ("favicon.svg", "apple-touch-icon.png", "ebenezer-mark.svg"):
        assert api_client.get(f"/static/brand/{name}").status_code == 200

    html = api_client.get("/").text
    assert '<link rel="icon" href="/favicon.ico" sizes="48x48">' in html
    assert '<link rel="icon" href="/static/brand/favicon.svg" type="image/svg+xml">' in html
    assert '<link rel="apple-touch-icon" href="/static/brand/apple-touch-icon.png">' in html
    assert '<link rel="manifest" href="/static/brand/site.webmanifest">' in html
    assert f'<meta name="theme-color" content="{CONE_TOKENS["p50_median"]}">' in html
    assert '<img class="brand-mark" src="/static/brand/ebenezer-mark.svg" alt=""' in html
    assert 'type="image/svg+xml" href="/favicon.ico"' not in html
