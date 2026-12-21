"""
Developer tool: regenerates every Ebenezer Money logo, icon and social asset.

Usage:
    .venv/bin/python scripts/build_brand_assets.py             # rewrite ebenezer/static/brand/
    .venv/bin/python scripts/build_brand_assets.py --check     # exit 1 if committed files drift
    .venv/bin/python scripts/build_brand_assets.py --out-dir /tmp/brand

How I change the logo and regenerate:

* Colors come from `ebenezer/viz_config.py` tokens (`CONE_TOKENS["band_outer_fill"]`,
  `["band_inner_fill"]`, `["p50_median"]`, `SEMANTIC_TOKENS["text_main"]`, `["text_muted"]`,
  `["on_accent"]`). The pipeline holds zero hex literals; edit a token and re-run.
* Mark geometry (Concept 1 "Fan Cone" and Concept 3 "App Tile"), variant opacities, median
  stroke widths and the small-size favicon correction live in `scripts/brand/geometry.py`.
* Lockup spacing, wordmark size, the Open Graph card and the review sheet live in
  `scripts/brand/layout.py`.
* Wordmark font: Roboto 2.138 (Apache-2.0) Medium for `Ebenezer` and Bold for `Money`, vendored in
  `scripts/brand/fonts/` and converted to vector outlines at build time by `scripts/brand/ttf.py`.
  The fonts never ship to the browser.

Output is deterministic: SVG and `site.webmanifest` files are byte-identical on every run, and
PNG/ICO files carry identical pixels (their compressed bytes match only under the same zlib
build). Staleness checks (`--check`, `write_assets`, `tests/test_brand_assets.py`) therefore
compare text assets byte-for-byte and PNG/ICO assets by decoded IHDR + unfiltered scanlines,
with the ICO directory compared exactly. The pipeline uses only the Python standard library
plus `ebenezer.viz_config`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Callable, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.brand.geometry import (  # noqa: E402
    BLUE,
    FAN_COLOR,
    INK,
    TILE_APPLE,
    TILE_MASKABLE,
    TILE_SMALL,
    TILE_STANDARD,
    WHITE,
    WORDMARK_DARK,
    WORDMARK_LIGHT,
    Scene,
    app_tile,
    fan_cone,
    fan_mono,
    icon_scene,
)
from scripts.brand.layout import brand_sheet, horizontal_lockup, og_image, stacked_lockup  # noqa: E402
from scripts.brand.raster import asset_content_equal, encode_icns, encode_ico, encode_png, render_scene  # noqa: E402
from scripts.brand.svg import render_svg  # noqa: E402

DEFAULT_OUT_DIR = REPO_ROOT / "ebenezer" / "static" / "brand"
BRAND_URL_PREFIX = "/static/brand/"


def _png(scene: Scene, width_px: int, opaque: bool = False) -> bytes:
    return encode_png(render_scene(scene, width_px), force_opaque=opaque)


def build_manifest() -> bytes:
    icons = [
        {"src": f"{BRAND_URL_PREFIX}icon-192.png", "sizes": "192x192", "type": "image/png", "purpose": "any"},
        {"src": f"{BRAND_URL_PREFIX}icon-512.png", "sizes": "512x512", "type": "image/png", "purpose": "any"},
        {
            "src": f"{BRAND_URL_PREFIX}icon-maskable-512.png",
            "sizes": "512x512",
            "type": "image/png",
            "purpose": "maskable",
        },
        {"src": f"{BRAND_URL_PREFIX}favicon.svg", "sizes": "any", "type": "image/svg+xml", "purpose": "any"},
    ]
    manifest = {
        "name": "Ebenezer Money",
        "short_name": "Ebenezer",
        "start_url": "/",
        "display": "standalone",
        "theme_color": BLUE,
        "background_color": WHITE,
        "icons": icons,
    }
    return (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def asset_builders() -> Dict[str, Callable[[], bytes]]:
    """Maps every output file name to a zero-argument builder returning its bytes."""
    mark = icon_scene(fan_cone(FAN_COLOR), label="Ebenezer Money")
    mono_dark = icon_scene(fan_cone(fan_mono(INK)), label="Ebenezer Money")
    mono_light = icon_scene(fan_cone(fan_mono(WHITE)), label="Ebenezer Money")
    tile = icon_scene(app_tile(TILE_STANDARD), label="Ebenezer Money")
    tile_small = icon_scene(app_tile(TILE_SMALL), label="Ebenezer Money")
    apple = icon_scene(app_tile(TILE_APPLE), label="Ebenezer Money")
    maskable = icon_scene(app_tile(TILE_MASKABLE), label="Ebenezer Money")

    def svg(scene: Scene) -> Callable[[], bytes]:
        return lambda: render_svg(scene).encode("utf-8")

    png_cache: Dict[Tuple[int, int, bool], bytes] = {}

    def cached_png(scene: Scene, width_px: int, opaque: bool = False) -> bytes:
        key = (id(scene), width_px, opaque)
        if key not in png_cache:
            png_cache[key] = _png(scene, width_px, opaque=opaque)
        return png_cache[key]

    def favicon_ico() -> bytes:
        return encode_ico(
            [
                (16, cached_png(tile_small, 16)),
                (32, cached_png(tile_small, 32)),
                (48, cached_png(tile, 48)),
            ]
        )

    def ebenezer_icns() -> bytes:
        return encode_icns(
            [
                (b"ic07", cached_png(tile, 128)),
                (b"ic08", cached_png(tile, 256)),
                (b"ic09", cached_png(tile, 512)),
                (b"ic10", cached_png(tile, 1024)),
            ]
        )

    def ebenezer_ico() -> bytes:
        return encode_ico(
            [
                (16, cached_png(tile_small, 16)),
                (32, cached_png(tile_small, 32)),
                (48, cached_png(tile, 48)),
                (64, cached_png(tile, 64)),
                (128, cached_png(tile, 128)),
                (256, cached_png(tile, 256)),
            ]
        )

    sheet_cache: Dict[str, Scene] = {}

    def sheet() -> Scene:
        if "scene" not in sheet_cache:
            sheet_cache["scene"] = brand_sheet()
        return sheet_cache["scene"]

    return {
        "ebenezer-mark.svg": svg(mark),
        "ebenezer-mark-mono-dark.svg": svg(mono_dark),
        "ebenezer-mark-mono-light.svg": svg(mono_light),
        "ebenezer-app-icon.svg": svg(tile),
        "ebenezer-logo-horizontal.svg": svg(horizontal_lockup(WORDMARK_LIGHT)),
        "ebenezer-logo-horizontal-dark.svg": svg(horizontal_lockup(WORDMARK_DARK)),
        "ebenezer-logo-stacked.svg": svg(stacked_lockup(WORDMARK_LIGHT)),
        "ebenezer-logo-stacked-dark.svg": svg(stacked_lockup(WORDMARK_DARK)),
        "favicon.svg": svg(tile_small),
        "favicon.ico": favicon_ico,
        "favicon-16.png": lambda: cached_png(tile_small, 16),
        "favicon-32.png": lambda: cached_png(tile_small, 32),
        "apple-touch-icon.png": lambda: cached_png(apple, 180, opaque=True),
        "icon-192.png": lambda: cached_png(tile, 192),
        "icon-512.png": lambda: cached_png(tile, 512),
        "icon-maskable-512.png": lambda: cached_png(maskable, 512, opaque=True),
        "ebenezer.icns": ebenezer_icns,
        "ebenezer.ico": ebenezer_ico,
        "site.webmanifest": build_manifest,
        "og-image.png": lambda: cached_png(og_image(), 1200, opaque=True),
        "brand-sheet.svg": lambda: render_svg(sheet()).encode("utf-8"),
        "brand-sheet.png": lambda: cached_png(sheet(), int(sheet().width), opaque=True),
    }


def build_assets(names: Optional[List[str]] = None) -> Dict[str, bytes]:
    builders = asset_builders()
    selected = names if names is not None else sorted(builders)
    unknown = sorted(set(selected) - set(builders))
    if unknown:
        raise ValueError(f"Unknown brand assets requested: {unknown}")
    return {name: builders[name]() for name in selected}


def write_assets(out_dir: Path, assets: Dict[str, bytes], prune: bool = False) -> List[str]:
    """
    Writes `assets` into `out_dir` and returns the changed names. With `prune=True` (only used for
    the default `ebenezer/static/brand/` directory) files the pipeline no longer emits are removed.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    changed: List[str] = []
    for name, payload in sorted(assets.items()):
        target = out_dir / name
        if not target.is_file() or not asset_content_equal(name, target.read_bytes(), payload):
            target.write_bytes(payload)
            changed.append(name)
    if not prune:
        return changed
    for stale in sorted(p for p in out_dir.iterdir() if p.is_file() and p.name not in assets):
        stale.unlink()
        changed.append(f"(removed) {stale.name}")
    return changed


def stale_assets(out_dir: Path, assets: Dict[str, bytes]) -> Tuple[List[str], List[str]]:
    """Returns `(changed, extra)` names comparing `assets` against the files in `out_dir`."""
    changed = [
        name for name, payload in sorted(assets.items())
        if not (out_dir / name).is_file() or not asset_content_equal(name, (out_dir / name).read_bytes(), payload)
    ]
    extra = sorted(p.name for p in out_dir.iterdir() if p.is_file() and p.name not in assets) if out_dir.is_dir() else []
    return changed, extra


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            __doc__.split("\n", 2)[1]
            if __doc__
            else "Build deterministic Ebenezer Money brand assets."
        )
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory")
    parser.add_argument("--check", action="store_true", help="Compare against --out-dir without writing")
    args = parser.parse_args(argv)

    assets = build_assets()
    if args.check:
        drift, extra = stale_assets(args.out_dir, assets)
        if drift or extra:
            print(f"Brand assets are stale: changed={drift} extra={extra}")
            return 1
        print(f"Brand assets up to date ({len(assets)} files in {args.out_dir}).")
        return 0

    prune = args.out_dir.resolve() == DEFAULT_OUT_DIR.resolve()
    changed = write_assets(args.out_dir, assets, prune=prune)
    print(f"Wrote {len(assets)} brand assets to {args.out_dir} ({len(changed)} changed).")
    for name in changed:
        print(f"  {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
