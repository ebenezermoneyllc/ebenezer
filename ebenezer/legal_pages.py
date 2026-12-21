"""
Standalone loader and safe semantic HTML renderer for Ebenezer Money's informational
and legal pages (`about`, `privacy`, `terms`, `disclaimer`).
"""

import copy
import functools
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple

from ebenezer.config import get_bundle_package_dir
from ebenezer.markdown_renderer import render_markdown_to_html

PACKAGE_DIR: Path = get_bundle_package_dir()
DEFAULT_LEGAL_DIR: Path = PACKAGE_DIR / "data" / "legal"

LEGAL_PAGE_SPECS: Tuple[Tuple[str, str, str], ...] = (
    ("about", "About Ebenezer Money", "About"),
    ("privacy", "Privacy Policy", "Privacy Policy"),
    ("terms", "Terms of Service & License", "Terms & License"),
    ("disclaimer", "Disclaimer", "Disclaimer"),
)

LEGAL_PAGE_SLUGS: Tuple[str, ...] = tuple(slug for slug, _, _ in LEGAL_PAGE_SPECS)
_LEGAL_SPEC_BY_SLUG: Dict[str, Tuple[str, str]] = {
    slug: (title, nav_label) for slug, title, nav_label in LEGAL_PAGE_SPECS
}

_SLUG_RE = re.compile(r"\A[a-z]{3,20}\Z", re.ASCII)


def validate_legal_slug(slug: str) -> str:
    """Validates `slug` against the strict legal page allowlist (`about`, `privacy`, `terms`, `disclaimer`)."""
    if isinstance(slug, bool) or not isinstance(slug, str):
        raise ValueError("Legal page slug must be a string.")
    clean = slug.strip().lower()
    if clean != slug or not _SLUG_RE.match(clean) or clean not in _LEGAL_SPEC_BY_SLUG:
        raise KeyError(f"Unknown legal page slug: {slug!r}")
    return clean


def render_legal_markdown_to_html(markdown_text: str) -> str:
    """Converts a legal/info Markdown document into clean, accessible semantic HTML."""
    return render_markdown_to_html(markdown_text, demote_headings=True)


def _load_legal_pages_from_dir(legal_dir: Path) -> Dict[str, Dict[str, str]]:
    if not legal_dir.is_dir() or legal_dir.is_symlink():
        raise RuntimeError(f"Legal pages directory is missing or invalid: {legal_dir}")
    resolved_dir = legal_dir.resolve()
    pages: Dict[str, Dict[str, str]] = {}
    for slug, title, nav_label in LEGAL_PAGE_SPECS:
        md_path = legal_dir / f"{slug}.md"
        if md_path.is_symlink() or not md_path.is_file():
            raise RuntimeError(f"Required legal page Markdown file is missing: {md_path}")
        if md_path.resolve().parent != resolved_dir:
            raise RuntimeError(f"Legal page path escapes legal directory: {md_path}")
        body_md = md_path.read_text(encoding="utf-8").strip()
        if not body_md:
            raise RuntimeError(f"Legal page '{slug}' cannot be empty.")
        pages[slug] = {
            "slug": slug,
            "title": title,
            "nav_label": nav_label,
            "body_markdown": body_md,
            "body_html": render_legal_markdown_to_html(body_md),
        }
    return pages


@functools.lru_cache(maxsize=1)
def _cached_default_legal_pages() -> Dict[str, Dict[str, str]]:
    return _load_legal_pages_from_dir(DEFAULT_LEGAL_DIR)


def list_legal_pages(legal_dir: Optional[Path] = None) -> List[Dict[str, str]]:
    """Returns ordered summary metadata (`slug`, `title`, `nav_label`) for all 4 legal/info pages."""
    pages_map = (
        _load_legal_pages_from_dir(Path(legal_dir))
        if legal_dir is not None
        else _cached_default_legal_pages()
    )
    return [
        {
            "slug": slug,
            "title": pages_map[slug]["title"],
            "nav_label": pages_map[slug]["nav_label"],
        }
        for slug in LEGAL_PAGE_SLUGS
    ]


def list_legal_pages_with_html(legal_dir: Optional[Path] = None) -> Dict[str, Dict[str, str]]:
    """Returns a deep copy of all 4 legal pages keyed by slug with pre-rendered `body_html`."""
    pages_map = (
        _load_legal_pages_from_dir(Path(legal_dir))
        if legal_dir is not None
        else _cached_default_legal_pages()
    )
    return copy.deepcopy(pages_map)


def get_legal_page(slug: str, legal_dir: Optional[Path] = None) -> Dict[str, str]:
    """Returns a single validated legal page (`slug`, `title`, `nav_label`, `body_markdown`, `body_html`)."""
    clean_slug = validate_legal_slug(slug)
    pages_map = (
        _load_legal_pages_from_dir(Path(legal_dir))
        if legal_dir is not None
        else _cached_default_legal_pages()
    )
    return copy.deepcopy(pages_map[clean_slug])
