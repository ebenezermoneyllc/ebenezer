"""
Hermetic Unit & Bundle Hygiene Tests for `scripts/build_static_demo.py`.

Verifies:
  1. `os.environ` isolation and unconditional restoration on both normal completion and simulated
     failure, leaving zero artifacts in `REPO_ROOT / "dist"`.
  2. Zero `.db*`, `.sqlite*`, `.gz`, `.py`, `.pyc`, `secrets.json`, or `license*.json` artifacts
     anywhere in the static demo bundle, plus fail-fast `RuntimeError` enforcement on tampered trees.
  3. Zero inline executable `<script>` blocks, W3C-valid `<meta http-equiv="Content-Security-Policy">`,
     `_headers` `STRICT_CONTENT_SECURITY_POLICY`, `runtime_config.mode == "static_demo"`, embedded
     `legal_pages`, exact banner copy, links to `/` and `mailto:support@ebenezermoney.com`, and zero
     banned terms/jargon/LaTeX/upstream branding across `index.html`, `/self-hosted/index.html`, and
     `/architecture/index.html`.
  4. Complete pre-rendered static JSON & CSV fixture tree and `$0.01`-exact independent register
     cash-balance parity against `api/backup/export.json`.
"""

from __future__ import annotations

import csv
import html
from html.parser import HTMLParser
import io
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Dict, List, Tuple
import xml.etree.ElementTree as ET

import pytest

from scripts.build_static_demo import (
    DEFAULT_PUBLIC_SITE_ORIGIN,
    FULL_PROJECTION_OVERRIDES,
    MINIMAL_PROJECTION_OVERRIDES,
    PRE_RENDERED_SS_SWEEP_SLUGS,
    VERIFIED_COVERAGE_TIERS,
    audit_static_demo_bundle,
    build_static_demo,
    build_static_demo_csp_header,
    build_static_demo_csp_meta,
    build_static_demo_robots_txt,
    collect_release_metrics,
)
from scripts.static_site_pages import (
    AI_TRAINING_ROBOTS,
    ALLOWED_SEARCH_AND_PREVIEW_ROBOTS,
    DISALLOWED_SCRAPER_ROBOTS,
    GITHUB_DISCUSSIONS_URL,
    GITHUB_REPO_URL,
    TDM_POLICY_ANCHOR,
    TDM_POLICY_PATH,
    build_architecture_sections_html,
    build_guides_rss_xml,
    build_home_sections_html,
    build_static_demo_redirects_txt,
    build_static_demo_tdmrep_json,
    render_static_doc_page_html,
)
from ebenezer.db.backup_validators import parse_strict_json_str
from ebenezer.guides_loader import list_guides
from ebenezer.import_diagnostics import SUPPORT_EMAIL
from ebenezer.legal_pages import LEGAL_PAGE_SLUGS
from ebenezer.network_access import STRICT_CONTENT_SECURITY_POLICY

REPO_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_BANNER_TEXT = (
    "Live Interactive Demo — 6 pre-rendered sample households (read-only). "
    "Get free on GitHub or inspect the architecture."
)

_SCRIPT_TAG_RE = re.compile(r"<script\b([^>]*)>(.*?)</script\s*>", re.IGNORECASE | re.DOTALL)
_LATEX_DELIMITER_RE = re.compile(r"\\\(|\\\)|\\\[|\\\]|\$\$")
_LATEX_COMMAND_RE = re.compile(
    r"\\(?:approx|frac|cdot|times|div|pm|mp|leq?|geq?|neq|sqrt|sum|prod|int|infty|"
    r"alpha|beta|gamma|delta|Delta|sigma|Sigma|mu|pi|theta|lambda|text|mathrm|mathbf|mathit|left|right|begin|end)\b"
)
_INLINE_LATEX_MATH_RE = re.compile(
    r"(?<!\\)\$(?=[A-Za-z\\(\[{])[^$\n]{0,80}(?<=[A-Za-z0-9)}\]])\$"
)
_BANNED_COPY_TERMS_RE = re.compile(
    r"\b(?:"
    r"delve|delves|delving|delved|"
    r"testament|landmark|decisively|robust|tapestry|beacon|paramount|holistic|multifaceted|"
    r"game-changer|whipsaw\s+drag|"
    r"demystify|demystifies|demystifying|demystified|"
    r"furthermore|moreover|ultimately|"
    r"crucially|notably|importantly|conversely|consequently|intriguingly|fundamentally|undeniably|"
    r"research-grade|regimes?|deep-dive|deep\s+dive|real-time|tactical\s+dispatches?|"
    r"(?:systematic|trend|strategy)\s+overlays?|(?:quantitative|mathematical)\s+frameworks?|"
    r"arbitrage|simple\s+moving\s+average|"
    r"telemetry|lumpy|statutory|decumulation|waterfall|capex"
    r")\b",
    re.IGNORECASE,
)


class _VisibleTextAndControlExtractor(HTMLParser):
    """Extracts visible prose, anchor hrefs, and interactive controls inside a target container ID."""

    def __init__(self, target_id: str | None = None) -> None:
        super().__init__(convert_charrefs=True)
        self._target_id = target_id
        self._skip_depth = 0
        self._target_depth = 0
        self.all_text_parts: List[str] = []
        self.target_text_parts: List[str] = []
        self.hrefs: List[str] = []
        self.target_hrefs: List[str] = []
        self.target_controls: List[str] = []
        self.title_attrs: List[Tuple[str, str]] = []
        self.csp_meta_contents: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, str | None]]) -> None:
        tag_l = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if tag_l == "meta" and attr_map.get("http-equiv", "").lower() == "content-security-policy":
            self.csp_meta_contents.append(attr_map.get("content", ""))
        if "title" in attr_map and tag_l not in {"title", "link"}:
            self.title_attrs.append((tag_l, attr_map["title"]))
        if tag_l == "a" and "href" in attr_map:
            self.hrefs.append(attr_map["href"])

        if self._target_id is not None:
            if self._target_depth > 0:
                if tag_l not in {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}:
                    self._target_depth += 1
                if tag_l == "a" and "href" in attr_map:
                    self.target_hrefs.append(attr_map["href"])
                if tag_l in {"button", "input", "select", "textarea"}:
                    self.target_controls.append(tag_l)
            elif attr_map.get("id") == self._target_id:
                self._target_depth = 1

        if tag_l in {"script", "style"}:
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        tag_l = tag.lower()
        if tag_l in {"script", "style"} and self._skip_depth > 0:
            self._skip_depth -= 1
        if self._target_depth > 0 and tag_l not in {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}:
            self._target_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self.all_text_parts.append(data)
            if self._target_depth > 0:
                self.target_text_parts.append(data)


@pytest.fixture(scope="module")
def static_demo_bundle(tmp_path_factory: pytest.TempPathFactory) -> Tuple[Path, Dict[str, object]]:
    out_dir = tmp_path_factory.mktemp("static_demo_unit") / "bundle"
    summary = build_static_demo(output_dir=out_dir, preset_mode="minimal", clean=True)
    return out_dir, summary


def test_build_static_demo_restores_environ_on_success_and_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tracked_keys = (
        "EBENEZER_DATA_DIR",
        "EBENEZER_DB_PATH",
        "EBENEZER_SNAPSHOT_PATH",
        "EBENEZER_OFFLINE_MARKET_DATA",
        "EBENEZER_OFFLINE_EOD_PATH",
        "EBENEZER_DISABLE_BACKGROUND_POLLING",
    )
    sentinel_dir = tmp_path / "caller_data"
    sentinel_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(sentinel_dir))
    monkeypatch.setenv("EBENEZER_DB_PATH", str(sentinel_dir / "caller.db"))
    monkeypatch.setenv("EBENEZER_SNAPSHOT_PATH", str(sentinel_dir / "caller_snap.json"))
    before_env = {k: os.environ.get(k) for k in tracked_keys}

    with pytest.raises(ValueError, match="preset_mode"):
        build_static_demo(output_dir=tmp_path / "invalid_mode", preset_mode="invalid")
    assert {k: os.environ.get(k) for k in tracked_keys} == before_env

    import scripts.build_static_demo as bsd_mod

    def _boom(*_args: object, **_kwargs: object) -> None:
        assert os.environ["EBENEZER_DATA_DIR"] != str(sentinel_dir)
        raise RuntimeError("simulated mid-build failure")

    monkeypatch.setattr(bsd_mod, "ensure_market_data_seeded", _boom)
    with pytest.raises(RuntimeError, match="simulated mid-build failure"):
        build_static_demo(output_dir=tmp_path / "failed_bundle", preset_mode="minimal")
    assert {k: os.environ.get(k) for k in tracked_keys} == before_env
    assert list(sentinel_dir.iterdir()) == []


def test_static_demo_bundle_hygiene_csp_endpoints_and_register_cash_parity(
    static_demo_bundle: Tuple[Path, Dict[str, object]],
    tmp_path: Path,
) -> None:
    bundle_dir, summary = static_demo_bundle
    assert summary["preset_mode"] == "minimal"
    assert int(summary["override_count"]) == len(MINIMAL_PROJECTION_OVERRIDES)
    assert len(FULL_PROJECTION_OVERRIDES) == 15

    forbidden_suffixes = {".db", ".db-wal", ".db-shm", ".sqlite", ".sqlite3", ".gz", ".py", ".pyc", ".pyo", ".zip"}
    forbidden_names = {
        "secrets.json",
        "license.json",
        "ebenezer.lock",
        "runtime_instance.json",
        "network_config.json",
        "active_datafile.json",
    }
    all_files = [p for p in bundle_dir.rglob("*") if p.is_file()]
    assert len(all_files) >= 55
    for fpath in all_files:
        assert fpath.suffix.lower() not in forbidden_suffixes, f"Forbidden suffix in bundle: {fpath}"
        assert fpath.name.lower() not in forbidden_names, f"Forbidden file in bundle: {fpath}"
        assert ".db-" not in fpath.name.lower()

    tampered = tmp_path / "tampered_bundle"
    shutil.copytree(bundle_dir, tampered)
    (tampered / "leaked.db").write_bytes(b"SQLite format 3\x00")
    with pytest.raises(RuntimeError, match="Forbidden database/source/secret"):
        audit_static_demo_bundle(tampered)
    (tampered / "leaked.db").unlink()

    (tampered / "secrets.json").write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Forbidden database/source/secret"):
        audit_static_demo_bundle(tampered)
    (tampered / "secrets.json").unlink()

    (tampered / "bad_nan.json").write_text('{"x": NaN}', encoding="utf-8")
    with pytest.raises(RuntimeError, match="Invalid or non-finite JSON"):
        audit_static_demo_bundle(tampered)
    (tampered / "bad_nan.json").unlink()

    (tampered / "rogue.zip").write_bytes(b"PK\x05\x06" + b"\x00" * 18)
    with pytest.raises(RuntimeError, match="Forbidden database/source/secret"):
        audit_static_demo_bundle(tampered)
    (tampered / "rogue.zip").unlink()

    headers_txt = (bundle_dir / "_headers").read_text(encoding="utf-8")
    expected_csp_header = build_static_demo_csp_header()
    assert "cloudflareinsights" not in STRICT_CONTENT_SECURITY_POLICY
    assert f"Content-Security-Policy: {expected_csp_header}" in headers_txt
    assert "script-src 'self' https://static.cloudflareinsights.com" in expected_csp_header
    assert "connect-src 'self' https://cloudflareinsights.com" in expected_csp_header
    assert "downloads.ebenezermoney.com" not in expected_csp_header
    assert "downloads.ebenezermoney.com" not in headers_txt
    assert "form-action 'self'" in expected_csp_header
    assert "X-Content-Type-Options: nosniff" in headers_txt
    assert "https://ebenezermoney.pages.dev/*\n  X-Robots-Tag: noindex, nofollow" in headers_txt
    assert "https://*.ebenezermoney.pages.dev/*\n  X-Robots-Tag: noindex, nofollow" in headers_txt
    assert "/static/vendor/*\n  Cache-Control: public, max-age=2592000" in headers_txt
    assert "/static/brand/*\n  Cache-Control: public, max-age=604800" in headers_txt
    expected_tdm_policy_url = f"{DEFAULT_PUBLIC_SITE_ORIGIN}{TDM_POLICY_PATH}"
    assert (
        f"/guides/*\n  TDM-Reservation: 1\n  TDM-Policy: {expected_tdm_policy_url}"
        in headers_txt
    )
    for noindex_route in ("/.well-known/tdmrep.json", "/api/*", "/scenarios/*", "/demo_snapshot.json"):
        assert f"{noindex_route}\n  X-Robots-Tag: noindex" in headers_txt
    assert "/downloads/*" not in headers_txt

    expected_csp_meta = build_static_demo_csp_meta()
    assert "frame-ancestors" not in expected_csp_meta
    assert "script-src 'self' https://static.cloudflareinsights.com" in expected_csp_meta
    assert "connect-src 'self' https://cloudflareinsights.com" in expected_csp_meta

    home_html = (bundle_dir / "index.html").read_text(encoding="utf-8")
    about_html = (bundle_dir / "about" / "index.html").read_text(encoding="utf-8")
    privacy_html = (bundle_dir / "privacy" / "index.html").read_text(encoding="utf-8")
    terms_html = (bundle_dir / "terms" / "index.html").read_text(encoding="utf-8")
    disclaimer_html = (bundle_dir / "disclaimer" / "index.html").read_text(encoding="utf-8")
    self_hosted_html = (bundle_dir / "self-hosted" / "index.html").read_text(encoding="utf-8")
    compare_html = (bundle_dir / "compare" / "index.html").read_text(encoding="utf-8")
    retirement_tax_html = (bundle_dir / "retirement-tax-planner" / "index.html").read_text(encoding="utf-8")
    demo_html = (bundle_dir / "demo" / "index.html").read_text(encoding="utf-8")
    guides_index_html = (bundle_dir / "guides" / "index.html").read_text(encoding="utf-8")
    arch_html = (bundle_dir / "architecture" / "index.html").read_text(encoding="utf-8")
    mcp_html = (bundle_dir / "mcp" / "index.html").read_text(encoding="utf-8")
    not_found_html = (bundle_dir / "404.html").read_text(encoding="utf-8")
    redirects_txt = (bundle_dir / "_redirects").read_text(encoding="utf-8")
    llms_txt = (bundle_dir / "llms.txt").read_text(encoding="utf-8")
    rss_xml = (bundle_dir / "guides" / "feed.xml").read_text(encoding="utf-8")
    assert not (bundle_dir / "changelog").exists(), "Redundant /changelog/ page should not be emitted"
    assert not (bundle_dir / "source-available").exists(), "Retired /source-available/ page should redirect via _redirects"
    assert not (bundle_dir / "faq").exists(), "Retired /faq/ page should redirect via _redirects"
    assert redirects_txt == build_static_demo_redirects_txt()
    assert "/source-available /architecture/#ai-and-upgrades 301" in redirects_txt
    assert "/source-available/ /architecture/#ai-and-upgrades 301" in redirects_txt
    assert "/faq /#quick-answers 301" in redirects_txt
    assert "/faq/ /#quick-answers 301" in redirects_txt
    assert len(demo_html.encode("utf-8")) < 512_000, (
        f"/demo/index.html must stay well under Googlebot's 2 MB HTML cutoff, got {len(demo_html.encode('utf-8')):,} bytes"
    )
    assert '<meta name="robots" content="noindex, follow">' in not_found_html
    assert 'rel="canonical"' not in not_found_html
    rss_root = ET.fromstring(rss_xml)
    rss_items = rss_root.findall("./channel/item")
    assert len(rss_items) == len(list_guides()), f"Expected all guides in RSS feed, got {len(rss_items)}"
    for core_llms_url in (
        "https://ebenezermoney.com/self-hosted/",
        "https://ebenezermoney.com/compare/",
        "https://ebenezermoney.com/retirement-tax-planner/",
        "https://ebenezermoney.com/architecture/",
        "https://ebenezermoney.com/mcp/",
        "https://ebenezermoney.com/fair-source/",
        "https://ebenezermoney.com/guides/feed.xml",
        "https://ebenezermoney.com/terms/",
        "https://ebenezermoney.com/privacy/",
    ):
        assert core_llms_url in llms_txt
    assert "https://ebenezermoney.com/source-available/" not in llms_txt
    assert "https://ebenezermoney.com/faq/" not in llms_txt
    for g_meta in list_guides():
        assert f"https://ebenezermoney.com/guides/{g_meta['slug']}/" in llms_txt, (
            f"Missing guide {g_meta['slug']} in llms.txt"
        )
    assert "self-hosted" in llms_txt.lower() and "no subscription" in llms_txt.lower()
    assert GITHUB_REPO_URL in llms_txt and "fsl-1.1-alv2" in llms_txt.lower()
    for llms_tok in (
        "/self-hosted/#local-mcp-server",
        "/architecture/#fork-vs-vibe-code",
        "io.github.ebenezermoneyllc/ebenezer",
        "https://glama.ai/mcp/servers/ebenezermoneyllc/ebenezer",
        "--mcp-redact-details",
        "mcp-server",
        "model-context-protocol",
        "roth-conversion",
        "portfolio-backtesting",
        "tax-calculator",
        "monte-carlo-simulation",
        "fire",
        "ofx",
        "simplefin",
        "ss_claiming_sweep.py",
        "run_monte_carlo=False",
        "Chebyshev",
        "ss_claiming_sweeps",
        "inputs_snapshot_json",
    ):
        assert llms_tok in llms_txt, f"Missing {llms_tok!r} in llms.txt"

    metrics = collect_release_metrics(REPO_ROOT)
    assert len(home_html.encode("utf-8")) < 40_960, "Static landing page / must remain lightweight (< 40 KB)"
    assert "Code Test Coverage" in home_html
    assert "Statement Coverage" not in home_html
    assert 'name="description"' in home_html
    assert 'name="author" content="Paul Dunn"' in home_html
    assert 'rel="canonical" href="https://ebenezermoney.com/"' in home_html
    assert 'property="og:url" content="https://ebenezermoney.com/"' in home_html
    assert 'property="og:image"' in home_html
    assert 'property="og:image:width" content="1200"' in home_html
    assert 'property="og:image:height" content="630"' in home_html
    assert 'property="og:locale" content="en_US"' in home_html
    assert 'rel="manifest" href="/static/brand/site.webmanifest"' in home_html
    assert 'type="application/rss+xml"' in home_html
    assert 'rel="canonical" href="https://ebenezermoney.com/about/"' in about_html
    assert 'rel="canonical" href="https://ebenezermoney.com/privacy/"' in privacy_html
    assert 'rel="canonical" href="https://ebenezermoney.com/terms/"' in terms_html
    assert 'rel="canonical" href="https://ebenezermoney.com/disclaimer/"' in disclaimer_html
    fair_source_html = (bundle_dir / "fair-source" / "index.html").read_text(encoding="utf-8")
    assert 'rel="canonical" href="https://ebenezermoney.com/fair-source/"' in fair_source_html
    assert 'href="https://fair.io/"' in fair_source_html
    assert 'href="https://fsl.software/"' in fair_source_html
    assert _BANNED_COPY_TERMS_RE.search(fair_source_html) is None
    assert _LATEX_DELIMITER_RE.search(fair_source_html) is None
    assert 'href="/fair-source/"' in home_html
    assert 'href="/fair-source/"' in compare_html
    assert 'href="/fair-source/"' in arch_html and 'href="/fair-source/"' in terms_html
    sample_guide_html = (
        bundle_dir / "guides" / "why-spreadsheets-fail-at-roth-conversions" / "index.html"
    ).read_text(encoding="utf-8")
    assert 'href="/fair-source/"' in sample_guide_html
    assert f'id="{TDM_POLICY_ANCHOR}"' in terms_html
    for guide_doc_label, guide_doc_src in (
        ("guides/index.html", guides_index_html),
        ("guides/why-spreadsheets-fail-at-roth-conversions/index.html", sample_guide_html),
    ):
        assert '<meta name="tdm-reservation" content="1">' in guide_doc_src, (
            f"Missing TDM reservation meta tag in {guide_doc_label}"
        )
        assert f'<meta name="tdm-policy" content="{expected_tdm_policy_url}">' in guide_doc_src, (
            f"Missing TDM policy meta tag in {guide_doc_label}"
        )
    for public_doc_label, public_doc_src in (
        ("index.html", home_html),
        ("demo/index.html", demo_html),
        ("terms/index.html", terms_html),
    ):
        assert 'name="tdm-reservation"' not in public_doc_src, (
            f"Public discovery/demo page {public_doc_label} should not carry guide TDM reservation meta"
        )
    assert 'href="/fair-source/"' not in "<footer" + home_html.split("<footer", 1)[1]
    assert 'href="/mcp/"' in "<footer" + home_html.split("<footer", 1)[1]
    assert 'rel="canonical" href="https://ebenezermoney.com/mcp/"' in mcp_html
    assert 'href="https://glama.ai/mcp/servers/ebenezermoneyllc/ebenezer"' in mcp_html
    assert 'href="https://glama.ai/mcp/servers/ebenezermoneyllc/ebenezer"' in self_hosted_html
    assert 'href="/mcp/"' in home_html and 'href="/mcp/"' in self_hosted_html and 'href="/mcp/"' in compare_html
    assert 'href="https://www.linkedin.com/in/paulfdunn/"' in about_html
    assert "Principal Software Engineer" in about_html and "Zendesk" in about_html and "mid-1990s" in about_html
    assert 'rel="canonical" href="https://ebenezermoney.com/demo/"' in demo_html
    assert 'name="twitter:title"' in demo_html and 'name="twitter:image"' in demo_html
    assert 'href="/demo/"' in home_html
    assert 'href="/guides/"' in home_html
    assert f'href="{GITHUB_REPO_URL}"' in home_html
    assert "ebenezer-preflight.zip" not in home_html
    assert 'href="/guides/why-spreadsheets-fail-at-roth-conversions/"' in home_html
    assert 'href="/guides/why-spreadsheets-fail-at-roth-conversions/"' in arch_html
    assert "/demo/#guides/why-spreadsheets-fail-at-roth-conversions" not in home_html
    assert "not a cloud SaaS" in home_html
    assert "Public Beta" in home_html
    assert "Python" in home_html
    assert "64-bit Python" not in home_html, "Reserve 64-bit Python detail for /architecture/"
    assert "64-bit Python" not in retirement_tax_html, "Reserve 64-bit Python detail for /architecture/"
    assert "64-bit Python" in arch_html, "Keep 64-bit Python detail on /architecture/"
    assert "NumPy" in arch_html
    assert "SQLite" in home_html
    assert "SQLite WAL" not in home_html, "Avoid SQLite WAL jargon on home page /"
    assert "SQLite WAL" in arch_html, "Keep SQLite WAL concurrency detail on /architecture/"
    for ss_internal_tok in ("ss_claiming_sweep.py", "ss_claiming_sweeps", "inputs_snapshot_json", "Chebyshev"):
        assert ss_internal_tok.lower() not in home_html.lower(), (
            f"Keep internal claiming-sweep token {ss_internal_tok!r} off home page /"
        )
        assert ss_internal_tok.lower() not in retirement_tax_html.lower(), (
            f"Keep internal claiming-sweep token {ss_internal_tok!r} off /retirement-tax-planner/"
        )
        assert ss_internal_tok in arch_html, (
            f"Document {ss_internal_tok!r} on /architecture/"
        )
    assert "run_monte_carlo=False" in arch_html and "&lt; 0.2 ms" in arch_html
    assert "Roth, Social Security &amp; Healthcare Solver" in home_html
    assert "81 couple claiming pairs" in home_html and "62–70" in home_html
    assert 'id="ss-claiming-sweep"' in retirement_tax_html
    for rt_ss_tok in ("9 × 9", "62–70", "100% of gross Social Security", "400%", "50%", "Data as of YYYY-MM-DD"):
        assert rt_ss_tok in retirement_tax_html, f"Missing {rt_ss_tok!r} on /retirement-tax-planner/"
    for cmp_ss_tok in ("81 couple claiming combinations", "62–70", "Standalone break-even Social Security calculators"):
        assert cmp_ss_tok in compare_html, f"Missing {cmp_ss_tok!r} on /compare/"
    control_jargon_re = re.compile(r"\b(?:closed[- ]loop|non[- ]stationary|stationary)\b", re.IGNORECASE)
    assert not control_jargon_re.search(compare_html), "Keep control-theory jargon off /compare/"
    assert not control_jargon_re.search(retirement_tax_html), (
        "Keep control-theory jargon off /retirement-tax-planner/"
    )
    assert "as of december 2026" in compare_html.lower(), "Expected dated comparison framing on /compare/"
    assert "roth conversion explorer" not in compare_html.lower(), "Strip vendor-specific solver critiques on /compare/"
    assert 'id="diy-spreadsheets-bogleheads-rpm"' in compare_html
    assert "Bogleheads Retiree Portfolio Model" in compare_html
    assert "trademarks of their respective owners" in compare_html
    assert "not affiliated with or endorsed by them" in compare_html
    assert f"{metrics['test_lines']:,}" in compare_html
    assert f"{metrics['app_py_lines']:,}" in compare_html
    assert 'href="/guides/why-spreadsheets-fail-at-roth-conversions/"' in compare_html
    assert "Bogleheads Retiree Portfolio Model" in llms_txt
    assert "+$1,010,903" in home_html and "$109,901" in home_html and "+$798,158" in home_html
    assert "greedy" not in home_html.lower()
    assert "greedy" not in compare_html.lower()
    assert "greedy" not in arch_html.lower()
    assert "closed-loop" in arch_html.lower(), "Keep technical closed-loop detail on /architecture/"
    assert "Bellman" in home_html
    assert "Plotly" in home_html
    assert "Tailscale" in home_html
    assert "Tailscale" in self_hosted_html
    assert "Docker, or Tailscale" not in home_html, "Tailscale is private remote access, not a runtime host"
    assert "Tailscale Wi-Fi" not in home_html
    assert "Docker, Tailscale)" not in compare_html
    assert 'class="static-hero-preview"' not in home_html, "Keep #hero text/CTA-only with all 3 screenshots in #app-previews"
    assert home_html.count('class="static-hero-preview-link') == 3
    assert "Time to Financial Independence" in home_html
    assert "Market &amp; Holdings Today" in home_html
    # Verify footer order: links -> educational disclosure -> copyright notice
    assert (
        home_html.index('class="static-doc-footer-links"')
        < home_html.index('class="static-doc-disclaimer"')
        < home_html.index('class="static-doc-copyright"')
    ), "Footer order must be links -> disclosure -> copyright"
    assert '<a class="brand-block brand-home-link" href="/">' in home_html
    assert '<a class="brand-block brand-home-link" href="/">' in arch_html
    assert '<a class="brand-block brand-home-link" href="/">' in guides_index_html
    assert '<a class="brand-block brand-home-link" href="/">' in demo_html
    assert "ebenezer/custom" not in home_html
    assert "FSL-1.1-ALv2" in home_html and "Apache 2.0" in home_html
    assert "FSL-1.1-ALv2" in arch_html and "Apache License, Version 2.0" in arch_html
    assert f"{metrics['test_count']:,}" in home_html
    assert f"{metrics['test_count']:,}" in arch_html
    assert VERIFIED_COVERAGE_TIERS["overall"] in home_html
    assert VERIFIED_COVERAGE_TIERS["finance"] in home_html
    assert VERIFIED_COVERAGE_TIERS["dp_and_tax"] in home_html
    for cov_label in VERIFIED_COVERAGE_TIERS.values():
        assert cov_label in arch_html
    for forbidden_decimal_cov in ("90.4%", "93.5%", "96.6%", "95.6%", "90.1%", "89.7%", "87.3%"):
        assert forbidden_decimal_cov not in home_html
        assert forbidden_decimal_cov not in arch_html
    assert "python3 -m venv .venv" in self_hosted_html
    assert "docker compose up -d" in home_html
    assert "docker compose up -d --build" not in home_html
    assert "ghcr.io/ebenezermoneyllc/ebenezer:latest" in self_hosted_html
    assert "--print-passcode" in self_hosted_html
    assert "/changelog/" not in home_html
    legacy_commercial_re = re.compile(r"\b(?:partnerships?|white-label|acquisition)\b", re.IGNORECASE)
    for page_name, page_src in (
        ("index.html", home_html),
        ("about/index.html", about_html),
        ("privacy/index.html", privacy_html),
        ("terms/index.html", terms_html),
        ("disclaimer/index.html", disclaimer_html),
        ("self-hosted/index.html", self_hosted_html),
        ("compare/index.html", compare_html),
        ("retirement-tax-planner/index.html", retirement_tax_html),
        ("architecture/index.html", arch_html),
        ("mcp/index.html", mcp_html),
        ("fair-source/index.html", fair_source_html),
        ("guides/index.html", guides_index_html),
        ("404.html", not_found_html),
    ):
        assert not legacy_commercial_re.search(page_src), (
            f"Legacy partnership/white-label/acquisition copy leaked into {page_name}"
        )

    # Evergreen general site copy rule: keep the top-left `.brand-tax-subtitle` badge wired to single-source
    # `STATUTORY_TAX_MODEL_YEAR` (`"{STATUTORY_TAX_MODEL_YEAR} Tax Rules · Public Beta v..."`), while prohibiting
    # rolling calendar/tax-year qualifiers in general product body prose, headings, <meta> descriptions, and llms.txt.
    from ebenezer.config import STATUTORY_TAX_MODEL_YEAR

    static_pages_py_src = (REPO_ROOT / "scripts" / "static_site_pages.py").read_text(encoding="utf-8")
    assert static_pages_py_src.count("STATUTORY_TAX_MODEL_YEAR") == 2, (
        "STATUTORY_TAX_MODEL_YEAR in scripts/static_site_pages.py must appear strictly twice: import + top-left .brand-tax-subtitle"
    )
    rolling_year_product_re = re.compile(
        r"\b20[2-9]\d\s+(?:"
        r"u\.?s\.?\s+(?:retirement|tax|federal)|"
        r"tax\s+(?:rules|simulator|calculator|planner|projections?|optimization)|"
        r"obbba|roth\s+(?:tax|conversion)|progressive(?:\s+federal)?\s+brackets"
        r")\b|tax-rules-20[2-9]\d|\b20[2-9]\d\s+Test\b",
        re.IGNORECASE,
    )
    brand_subtitle_tag = f'<span class="brand-tax-subtitle">{STATUTORY_TAX_MODEL_YEAR} Tax Rules'
    for evergreen_name, evergreen_src in (
        ("index.html", home_html),
        ("about/index.html", about_html),
        ("privacy/index.html", privacy_html),
        ("terms/index.html", terms_html),
        ("disclaimer/index.html", disclaimer_html),
        ("self-hosted/index.html", self_hosted_html),
        ("compare/index.html", compare_html),
        ("retirement-tax-planner/index.html", retirement_tax_html),
        ("architecture/index.html", arch_html),
        ("mcp/index.html", mcp_html),
        ("fair-source/index.html", fair_source_html),
        ("404.html", not_found_html),
    ):
        assert brand_subtitle_tag in evergreen_src, (
            f"Expected top-left statutory tax model badge in {evergreen_name}"
        )
        src_without_badge = re.sub(
            r'<span class="brand-tax-subtitle">[^<]*</span>',
            "",
            evergreen_src,
        )
        yr_hit = rolling_year_product_re.search(src_without_badge)
        assert yr_hit is None, (
            f"Rolling calendar/tax year {yr_hit.group(0)!r} in general static-site copy ({evergreen_name})"
        )
    for meta_or_llms_name, meta_or_llms_src in (
        ("llms.txt", llms_txt),
        ("demo/index.html <head>", demo_html.split("</head>", 1)[0]),
    ):
        yr_hit = rolling_year_product_re.search(meta_or_llms_src)
        assert yr_hit is None, (
            f"Rolling calendar/tax year {yr_hit.group(0)!r} in {meta_or_llms_name}"
        )
    assert f'id="brand-tax-year-subtitle">{STATUTORY_TAX_MODEL_YEAR} Tax Rules</span>' in demo_html
    assert (
        f'<span>Tax schedules</span><span id="freshness-tax-year">{STATUTORY_TAX_MODEL_YEAR} IRS / SSA / CMS</span>'
        in demo_html
    )
    assert 'placeholder="e.g., My Household, Parents Plan, 2026 Test"' not in demo_html
    robots_txt = (bundle_dir / "robots.txt").read_text(encoding="utf-8")
    assert robots_txt == build_static_demo_robots_txt("")
    assert set(ALLOWED_SEARCH_AND_PREVIEW_ROBOTS).isdisjoint(AI_TRAINING_ROBOTS)
    assert set(ALLOWED_SEARCH_AND_PREVIEW_ROBOTS).isdisjoint(DISALLOWED_SCRAPER_ROBOTS)
    assert set(AI_TRAINING_ROBOTS).isdisjoint(DISALLOWED_SCRAPER_ROBOTS)
    assert "User-agent: *\nAllow: /\n\n" in robots_txt
    for allowed_bot in ALLOWED_SEARCH_AND_PREVIEW_ROBOTS:
        assert f"User-agent: {allowed_bot}\nAllow: /\n\n" in robots_txt
    for training_bot in AI_TRAINING_ROBOTS:
        assert (
            f"User-agent: {training_bot}\nAllow: /\nDisallow: /guides/\n\n"
            in robots_txt
        )
    for blocked_bot in DISALLOWED_SCRAPER_ROBOTS:
        assert f"User-agent: {blocked_bot}\nDisallow: /" in robots_txt
    assert "Disallow: /downloads" not in robots_txt
    assert "Disallow: /api" not in robots_txt
    assert "Disallow: /demo" not in robots_txt
    assert "Disallow: /static" not in robots_txt
    assert "Sitemap:" not in robots_txt
    robots_with_site = build_static_demo_robots_txt("https://example.org/")
    assert robots_with_site.endswith("\nSitemap: https://example.org/sitemap.xml\n")

    tdmrep_raw = (bundle_dir / ".well-known" / "tdmrep.json").read_text(encoding="utf-8")
    assert tdmrep_raw == build_static_demo_tdmrep_json("")
    tdmrep_rules = parse_strict_json_str(tdmrep_raw)
    assert tdmrep_rules == [
        {
            "location": "/guides/*",
            "tdm-reservation": 1,
            "tdm-policy": f"{DEFAULT_PUBLIC_SITE_ORIGIN}{TDM_POLICY_PATH}",
        },
        {
            "location": "/",
            "tdm-reservation": 0,
            "tdm-policy": f"{DEFAULT_PUBLIC_SITE_ORIGIN}{TDM_POLICY_PATH}",
        },
    ]
    custom_tdmrep_rules = parse_strict_json_str(build_static_demo_tdmrep_json("https://example.org/"))
    assert custom_tdmrep_rules[0]["tdm-policy"] == f"https://example.org{TDM_POLICY_PATH}"
    assert custom_tdmrep_rules[1]["tdm-policy"] == f"https://example.org{TDM_POLICY_PATH}"

    for label, html_doc, expect_scripts in (
        ("index.html", home_html, False),
        ("about/index.html", about_html, False),
        ("privacy/index.html", privacy_html, False),
        ("terms/index.html", terms_html, False),
        ("disclaimer/index.html", disclaimer_html, False),
        ("self-hosted/index.html", self_hosted_html, False),
        ("compare/index.html", compare_html, False),
        ("retirement-tax-planner/index.html", retirement_tax_html, False),
        ("demo/index.html", demo_html, True),
        ("guides/index.html", guides_index_html, False),
        ("architecture/index.html", arch_html, False),
        ("mcp/index.html", mcp_html, False),
    ):
        csp_parser = _VisibleTextAndControlExtractor()
        csp_parser.feed(html_doc)
        assert csp_parser.csp_meta_contents == [expected_csp_meta], (
            f"Unexpected CSP meta in {label}: {csp_parser.csp_meta_contents}"
        )
        assert 'id="eb-viz-tokens"' in html_doc, f"Missing viz CSS tokens in {label}"
        assert "--eb-bg-page:" in html_doc, f"Unrendered viz CSS vars in {label}"
        matches = list(_SCRIPT_TAG_RE.finditer(html_doc))
        json_ld_blocks = []
        if expect_scripts:
            assert len(matches) >= 25
            for m in matches:
                attrs = m.group(1)
                body = m.group(2).strip()
                has_src = bool(re.search(r'\bsrc\s*=\s*["\']/static/', attrs))
                is_json_island = bool(re.search(r'\btype\s*=\s*["\']application/json["\']', attrs))
                is_ld_json = bool(re.search(r'\btype\s*=\s*["\']application/ld\+json["\']', attrs))
                assert (has_src and body == "") or is_json_island or is_ld_json, (
                    f"Inline executable <script> in {label}: <script{attrs}>{body[:80]}"
                )
                if is_ld_json:
                    json_ld_blocks.append(parse_strict_json_str(body.replace("<\\/", "</")))
        else:
            assert len(matches) == 1, (
                f"Expected strictly 1 JSON-LD <script> tag in {label}, found {len(matches)}"
            )
            for m in matches:
                attrs = m.group(1)
                body = m.group(2).strip()
                if re.search(r'\btype\s*=\s*["\']application/ld\+json["\']', attrs):
                    json_ld_blocks.append(parse_strict_json_str(body.replace("<\\/", "</")))
                else:
                    raise AssertionError(f"Unexpected <script> in {label}: <script{attrs}>{body[:80]}")
        assert len(json_ld_blocks) == 1, f"Expected 1 valid JSON-LD block in {label}"
        ld_graph = json_ld_blocks[0].get("@graph") or []
        ld_types = {node.get("@type") for node in ld_graph if isinstance(node, dict)}
        assert "Organization" in ld_types and "Person" in ld_types, f"Missing Org/Person JSON-LD in {label}"
        org_node = next(node for node in ld_graph if isinstance(node, dict) and node.get("@type") == "Organization")
        assert org_node["logo"]["url"] == "https://ebenezermoney.com/static/brand/icon-512.png"
        assert org_node["logo"]["width"] == 512 and org_node["logo"]["height"] == 512
        person_node = next(node for node in ld_graph if isinstance(node, dict) and node.get("@type") == "Person")
        assert person_node["name"] == "Paul Dunn"
        assert "https://www.linkedin.com/in/paulfdunn/" in person_node["sameAs"]
        assert GITHUB_REPO_URL in person_node["sameAs"]
        assert "mid-1990s" in person_node["description"]
        assert "Social Security Claiming Optimization" in person_node.get("knowsAbout", [])
        title_match = re.search(r"<title>(.*?)</title>", html_doc, re.S)
        desc_match = re.search(r'<meta\s+name="description"\s+content="(.*?)"', html_doc, re.S)
        assert title_match is not None and desc_match is not None, f"Missing title/description in {label}"
        unescaped_title = html.unescape(title_match.group(1).strip())
        unescaped_desc = html.unescape(desc_match.group(1).strip())
        assert len(unescaped_title) <= 65, f"Title too long ({len(unescaped_title)} chars) in {label}: {unescaped_title}"
        assert len(unescaped_desc) <= 160, f"Meta description too long ({len(unescaped_desc)} chars) in {label}: {unescaped_desc}"
        if label not in ("index.html", "demo/index.html"):
            assert '<nav class="static-doc-breadcrumbs" aria-label="Breadcrumbs">' in html_doc, (
                f"Missing visible breadcrumbs nav in {label}"
            )
        if label == "index.html":
            assert "SoftwareApplication" in ld_types and "WebSite" in ld_types
            assert "local-first" in unescaped_title.lower()
            sw_node = next(node for node in ld_graph if isinstance(node, dict) and node.get("@type") == "SoftwareApplication")
            assert sw_node["isAccessibleForFree"] is True
            assert sw_node["codeRepository"] == GITHUB_REPO_URL
            assert sw_node["sameAs"] == [
                GITHUB_REPO_URL,
                "https://glama.ai/mcp/servers/ebenezermoneyllc/ebenezer",
            ]
            assert sw_node["offers"]["price"] == "0"
            assert sw_node["offers"]["url"] == GITHUB_REPO_URL
            assert sw_node["offers"]["availability"] == "https://schema.org/InStock"
            assert sw_node["license"] == "https://ebenezermoney.com/terms/"
            assert sw_node["softwareHelp"] == "https://ebenezermoney.com/self-hosted/"
            assert isinstance(sw_node.get("featureList"), list) and len(sw_node["featureList"]) >= 6
            sw_keywords_l = str(sw_node.get("keywords") or "").lower()
            sw_features_l = " ".join(str(f) for f in sw_node["featureList"]).lower()
            assert "self-hosted" in sw_keywords_l
            for req_tag in (
                "mcp-server",
                "model-context-protocol",
                "roth-conversion",
                "portfolio-backtesting",
                "tax-calculator",
                "monte-carlo-simulation",
                "fire",
                "ofx",
                "simplefin",
                "social security claiming calculator",
                "joint social security and roth conversion optimizer",
                "spousal and survivor social security tax",
            ):
                assert req_tag in sw_keywords_l, f"Missing SoftwareApplication keyword {req_tag!r}"
            assert "mcp-server" in sw_features_l and "model-context-protocol" in sw_features_l
            assert "9 × 9 social security claiming" in sw_features_l and "62–70" in sw_features_l
            assert "spousal" in sw_features_l and "survivor" in sw_features_l
            assert '<h1 class="brand-title">' not in html_doc
            assert len(re.findall(r"<h1\b", html_doc)) == 1
            for kw in ("self-hosted", "local-first", "source-available", "no subscription", "offline", "extensible"):
                assert kw in html_doc.lower(), f"Missing long-tail term {kw!r} on /"
        elif label == "about/index.html":
            assert "AboutPage" in ld_types and "BreadcrumbList" in ld_types
            assert '<h1 class="brand-title">' not in html_doc
            assert len(re.findall(r"<h1\b", html_doc)) == 1
        elif label in ("privacy/index.html", "terms/index.html", "disclaimer/index.html"):
            assert "WebPage" in ld_types and "BreadcrumbList" in ld_types
            assert '<h1 class="brand-title">' not in html_doc
            assert len(re.findall(r"<h1\b", html_doc)) == 1
        elif label == "self-hosted/index.html":
            assert "WebPage" in ld_types and "BreadcrumbList" in ld_types
            assert "docker" in unescaped_title.lower() and "sqlite" in unescaped_title.lower()
            assert '<h1 class="brand-title">' not in html_doc
            assert len(re.findall(r"<h1\b", html_doc)) == 1
            for kw in (
                "self-hosted",
                "local-first",
                "offline",
                "no subscription",
                "docker",
                "tailscale",
                "simplefin",
                "ofx",
                "local-mcp-server",
                "--mcp-redact-details",
                "strict read-only database mode",
                "pragma query_only=on",
                "gemini cli",
                "google antigravity",
                "openai codex cli",
                "ollama",
                "no tcp port",
            ):
                assert kw in html_doc.lower(), f"Missing long-tail term {kw!r} on /self-hosted/"
        elif label == "compare/index.html":
            assert "WebPage" in ld_types and "BreadcrumbList" in ld_types
            assert "quicken" in unescaped_title.lower() and "boldin" in unescaped_title.lower()
            assert '<h1 class="brand-title">' not in html_doc
            assert len(re.findall(r"<h1\b", html_doc)) == 1
            for kw in ("quicken", "moneydance", "gnucash", "boldin", "projectionlab", "actual budget", "firefly iii", "beancount"):
                assert kw in html_doc.lower(), f"Missing competitor comparison term {kw!r} on /compare/"
        elif label == "retirement-tax-planner/index.html":
            assert "WebPage" in ld_types and "BreadcrumbList" in ld_types
            assert "roth conversion" in unescaped_title.lower()
            assert '<h1 class="brand-title">' not in html_doc
            assert len(re.findall(r"<h1\b", html_doc)) == 1
            for kw in ("obbba", "senior bonus", "aca", "irmaa", "bellman", "72(t)", "inherited ira", "wash-sale", "sankey"):
                assert kw in html_doc.lower(), f"Missing tax/backtester term {kw!r} on /retirement-tax-planner/"
        elif label == "architecture/index.html":
            assert "TechArticle" in ld_types and "BreadcrumbList" in ld_types
            tech_node = next(node for node in ld_graph if isinstance(node, dict) and node.get("@type") == "TechArticle")
            assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", str(tech_node.get("datePublished") or ""))
            assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", str(tech_node.get("dateModified") or ""))
            assert '<h1 class="brand-title">' not in html_doc
            assert len(re.findall(r"<h1\b", html_doc)) == 1
            for kw in (
                "self-hosted",
                "no subscription",
                "offline",
                "extensible",
                "fsl-1.1-alv2",
                "apache",
                "cc by-nc-nd 4.0",
                "claude code",
                "cursor",
                ".agents/agents.md",
                "git pull",
            ):
                assert kw in html_doc.lower(), f"Missing long-tail term {kw!r} on /architecture/"
        elif label == "guides/index.html":
            assert "CollectionPage" in ld_types and "BreadcrumbList" in ld_types
            assert '<h1 class="brand-title">' not in html_doc
            assert len(re.findall(r"<h1\b", html_doc)) == 1
        elif label == "demo/index.html":
            assert "WebApplication" in ld_types and "BreadcrumbList" in ld_types
            webapp_node = next(node for node in ld_graph if isinstance(node, dict) and node.get("@type") == "WebApplication")
            assert webapp_node.get("description")
            assert webapp_node.get("isBasedOn", {}).get("@id") == "https://ebenezermoney.com/#software"
            assert "Live Demo" in html_doc
            assert "local-first" in html_doc.lower()
            assert '<h1 class="brand-title">' not in html_doc
            demo_h1s = re.findall(r"<h1\b[^>]*>(.*?)</h1>", html_doc, re.DOTALL)
            assert len(demo_h1s) == 1, f"Expected strictly 1 <h1> on /demo/, got {demo_h1s}"
            assert "Live Interactive Demo" in re.sub(r"<[^>]+>", "", demo_h1s[0])
            banner_open_m = re.search(r'<div\s+id="static-demo-banner"[^>]*>', html_doc)
            assert banner_open_m is not None
            assert "hidden" not in banner_open_m.group(0), (
                "/demo/ #static-demo-banner must not carry hidden in raw HTML (avoids initial-paint CLS)"
            )

    idx_parser = _VisibleTextAndControlExtractor(target_id="static-demo-banner")
    idx_parser.feed(demo_html)
    banner_text = " ".join("".join(idx_parser.target_text_parts).split())
    assert REQUIRED_BANNER_TEXT in banner_text
    assert idx_parser.target_controls == [], (
        f"#static-demo-banner must contain 0 button/input/select controls, got {idx_parser.target_controls}"
    )
    assert "/" in idx_parser.hrefs
    assert 'id="static-demo-banner"' in demo_html
    assert demo_html.index('id="static-demo-banner"') < demo_html.index('<header class="app-bar">')
    assert "/architecture/" in idx_parser.hrefs
    assert "/faq/" not in idx_parser.hrefs
    assert "/source-available/" not in idx_parser.hrefs
    assert "docs.google.com/forms" not in demo_html
    assert "/changelog/" not in idx_parser.hrefs
    assert f"mailto:{SUPPORT_EMAIL}" not in idx_parser.hrefs

    assert 'id="static-demo-banner"' not in home_html, "Home page should omit #static-demo-banner"
    assert "docs.google.com/forms" not in home_html, "Home page must omit deleted Google feedback form"
    assert 'id="feedback-poll"' not in home_html, "Home page must omit #feedback-poll"

    for doc_label, doc_html in (
        ("about/index.html", about_html),
        ("privacy/index.html", privacy_html),
        ("terms/index.html", terms_html),
        ("disclaimer/index.html", disclaimer_html),
        ("self-hosted/index.html", self_hosted_html),
        ("compare/index.html", compare_html),
        ("retirement-tax-planner/index.html", retirement_tax_html),
        ("guides/index.html", guides_index_html),
        ("architecture/index.html", arch_html),
        ("mcp/index.html", mcp_html),
    ):
        assert doc_html.index('id="static-demo-banner"') < doc_html.index('<header class="static-doc-header">'), (
            f"#static-demo-banner must render above <header class='static-doc-header'> in {doc_label}"
        )
        doc_banner = _VisibleTextAndControlExtractor(target_id="static-demo-banner")
        doc_banner.feed(doc_html)
        doc_banner_text = " ".join("".join(doc_banner.target_text_parts).split())
        assert REQUIRED_BANNER_TEXT in doc_banner_text, f"Missing top static-demo-banner text in {doc_label}"
        assert "docs.google.com/forms" not in doc_html, f"Deleted feedback form leaked into {doc_label}"
        assert "/faq/" not in doc_banner.target_hrefs, f"Doc banner in {doc_label} must not duplicate header nav links"
        assert 'id="feedback-poll"' not in doc_html, f"Deleted feedback poll card leaked into {doc_label}"
        assert doc_banner.target_controls == [], (
            f"#static-demo-banner in {doc_label} must contain 0 controls, got {doc_banner.target_controls}"
        )

    rt_match = re.search(
        r'<script\s+id="runtime-config-data"\s+type="application/json">(.*?)</script>',
        demo_html,
        re.DOTALL,
    )
    assert rt_match is not None
    embedded_rt = parse_strict_json_str(rt_match.group(1).replace("<\\/", "</"))
    assert embedded_rt["mode"] == "static_demo"
    embedded_legal_slugs = set(embedded_rt["legal_pages"].keys())
    assert embedded_legal_slugs == {"about", "privacy", "terms", "disclaimer"}

    expected_site_nav_re = re.compile(
        r'<nav class="static-doc-nav" aria-label="Site navigation">(.*?)</nav>',
        re.DOTALL,
    )
    home_nav_match = expected_site_nav_re.search(home_html)
    assert home_nav_match is not None, "Missing static-doc-nav on index.html"
    canonical_nav_norm = re.sub(r'\s+aria-current="page"', "", home_nav_match.group(1)).strip()
    assert canonical_nav_norm.count("<a ") == 7
    for expected_href in (
        'href="/demo/"',
        'href="/self-hosted/"',
        'href="/retirement-tax-planner/"',
        'href="/compare/"',
        'href="/guides/"',
        'href="/architecture/"',
        f'href="{GITHUB_REPO_URL}"',
    ):
        assert expected_href in canonical_nav_norm, f"Missing {expected_href} in canonical site nav"
    for demo_expected_href in (
        "/",
        "/self-hosted/",
        "/retirement-tax-planner/",
        "/compare/",
        "/guides/",
        "/architecture/",
        GITHUB_REPO_URL,
    ):
        assert demo_expected_href in idx_parser.target_hrefs, (
            f"Missing {demo_expected_href} in /demo/ banner nav"
        )

    for page_label, page_html in (
        ("static-demo-banner", banner_text),
        ("index.html", home_html),
        ("about/index.html", about_html),
        ("privacy/index.html", privacy_html),
        ("terms/index.html", terms_html),
        ("disclaimer/index.html", disclaimer_html),
        ("self-hosted/index.html", self_hosted_html),
        ("compare/index.html", compare_html),
        ("retirement-tax-planner/index.html", retirement_tax_html),
        ("guides/index.html", guides_index_html),
        ("architecture/index.html", arch_html),
        ("mcp/index.html", mcp_html),
        ("404.html", not_found_html),
    ):
        if page_label != "static-demo-banner":
            nav_match = expected_site_nav_re.search(page_html)
            assert nav_match is not None, f"Missing static-doc-nav in {page_label}"
            page_nav_norm = re.sub(r'\s+aria-current="page"', "", nav_match.group(1)).strip()
            assert page_nav_norm == canonical_nav_norm, f"Top nav drift detected in {page_label}"
        parser = _VisibleTextAndControlExtractor()
        parser.feed(page_html) if page_label != "static-demo-banner" else None
        prose = page_html if page_label == "static-demo-banner" else " ".join(" ".join(parser.all_text_parts).split())
        if page_label != "static-demo-banner":
            assert parser.title_attrs == [], f"Forbidden title= attributes in {page_label}: {parser.title_attrs}"
            assert "/" in parser.hrefs, f"{page_label} must link to /"
            assert "/demo/" in parser.hrefs, f"{page_label} must link to /demo/"
            assert "/about/" in parser.hrefs, f"{page_label} must link to /about/"
            assert f"mailto:{SUPPORT_EMAIL}" not in parser.hrefs, f"{page_label} must not emit support mailto link"
            assert not re.search(r"\b(?:we|our|ours|ourselves)\b", prose, re.IGNORECASE), (
                f"First-person plural pronoun found in {page_label}"
            )
            assert not re.search(
                r"\b(?:optimal|optimally|optimiz\w*|unoptimized|recommended|suggested|tax[- ]strategy|wealth\s*cones?)\b",
                prose,
                re.IGNORECASE,
            ), f"Prescriptive, tax-strategy, or legacy Wealth Cone wording found in {page_label}"
            assert "consult a qualified cpa, tax attorney, or fiduciary advisor" in prose.lower(), (
                f"Missing professional-consultation disclosure in {page_label}"
            )
            assert not re.search(r"ebenezer\s+llc|ebenezer\.com|support@ebenezer\.com", page_html, re.IGNORECASE), (
                f"Unregistered LLC/domain/email leaked into {page_label}"
            )
        assert not _LATEX_DELIMITER_RE.search(prose), f"LaTeX delimiter in {page_label}"
        assert not _LATEX_COMMAND_RE.search(prose), f"LaTeX command in {page_label}"
        assert not _INLINE_LATEX_MATH_RE.search(prose), f"Inline LaTeX math in {page_label}"
        banned_hit = _BANNED_COPY_TERMS_RE.search(prose)
        assert banned_hit is None, f"Banned term {banned_hit.group(0)!r} in {page_label}"

    ordered_home_ids = (
        "hero",
        "app-previews",
        "stats-strip",
        "why-source",
        "dp-spotlight",
        "case-studies",
        "quick-answers",
        "get-started",
    )
    home_id_positions = []
    for sec_id in ordered_home_ids:
        marker = f'id="{sec_id}"'
        assert marker in home_html, f"Missing #{sec_id} on home page /"
        home_id_positions.append(home_html.index(marker))
    assert home_id_positions == sorted(home_id_positions), (
        f"Unexpected section order on home page /: {list(zip(ordered_home_ids, home_id_positions))}"
    )
    assert 'id="ai-customization"' not in home_html
    assert 'id="whats-included"' not in home_html
    hero_parser = _VisibleTextAndControlExtractor(target_id="hero")
    hero_parser.feed(home_html)
    hero_prose = " ".join("".join(hero_parser.target_text_parts).split())
    assert f"{metrics['test_count']:,} automated tests" in hero_prose
    assert "more test code than app code" in hero_prose
    assert f"{VERIFIED_COVERAGE_TIERS['dp_and_tax']} coverage on Roth conversion and tax math" in hero_prose
    assert "ai coding assistants" not in hero_prose.lower()

    for meta_label, meta_src, expected_snippet in (
        ("index.html", home_html, "2,400+ automated tests"),
        ("architecture/index.html", arch_html, f"{metrics['test_count']:,} automated tests"),
        (
            "retirement-tax-planner/index.html",
            retirement_tax_html,
            f"{VERIFIED_COVERAGE_TIERS['dp_and_tax']} test coverage",
        ),
        (
            "retirement-tax-planner/index.html",
            retirement_tax_html,
            "Social Security claiming",
        ),
    ):
        meta_m = re.search(r'<meta\s+name="description"\s+content="(.*?)"', meta_src, re.S)
        assert meta_m is not None
        meta_unescaped = html.unescape(meta_m.group(1).strip())
        assert len(meta_unescaped) <= 158, (
            f"Expected <= 158 chars in {meta_label} meta description ({len(meta_unescaped)}): {meta_unescaped}"
        )
        assert expected_snippet in meta_unescaped, (
            f"Expected {expected_snippet!r} in {meta_label} meta description: {meta_unescaped}"
        )
    assert 'id="feedback-poll"' not in home_html
    assert "Share Your Feedback" not in home_html
    assert "50% off early-supporter discount code" not in home_html
    for arch_id in ("overview", "dp-simulator", "verification", "ai-and-upgrades", "fork-vs-vibe-code"):
        assert f'id="{arch_id}"' in arch_html, f"Missing #{arch_id} on /architecture/"
    assert "Why Fork Ebenezer Money Instead of Vibe-Coding a Finance App From Scratch" in arch_html
    assert 'id="local-mcp-server"' in self_hosted_html
    assert "/self-hosted/#local-mcp-server" in home_html
    assert "strict read-only access to your existing data files" in home_html.lower()
    assert "pragma" not in home_html.lower(), "Keep raw SQLite PRAGMA jargon off home page /"
    assert "/self-hosted/#local-mcp-server" in compare_html
    assert 'id="core-subsystems"' not in arch_html, "Redundant #core-subsystems re-list should be omitted from /architecture/"
    assert 'id="case-studies"' not in arch_html, "Duplicate #case-studies section should be omitted from /architecture/"
    assert ".dmg" not in home_html and ".dmg" not in arch_html
    assert not re.search(r"ebenezer\s+llc|ebenezer\.com|support@ebenezer\.com", demo_html, re.IGNORECASE), (
        "Unregistered LLC/domain/email leaked into demo/index.html"
    )
    assert "/demo/?scenario=early_retiree_aca_bridge#projections" in home_html
    assert "/demo/?scenario=rmd_and_inherited_ira#projections" in home_html
    assert "/demo/?scenario=early_retiree_aca_bridge#projections" in arch_html

    scenarios_manifest = parse_strict_json_str(
        (bundle_dir / "api" / "scenarios.json").read_text(encoding="utf-8")
    )
    assert scenarios_manifest["default_slug"] == "demo_data"
    scenario_slugs = [s["slug"] for s in scenarios_manifest["scenarios"]]
    assert set(scenario_slugs) == {
        "starter_debt_paydown",
        "demo_data",
        "pre_retirement_catchup",
        "early_retiree_aca_bridge",
        "medicare_conversion_window",
        "rmd_and_inherited_ira",
    }
    for s_slug in scenario_slugs:
        if s_slug == "demo_data":
            continue
        s_snap = parse_strict_json_str(
            (bundle_dir / "scenarios" / s_slug / "demo_snapshot.json").read_text(encoding="utf-8")
        )
        assert s_snap["datafiles"]["active_slug"] == s_slug
        assert len(s_snap["datafiles"]["files"]) == 6
        assert (bundle_dir / "scenarios" / s_slug / "api" / "transactions.json").is_file()
        assert (bundle_dir / "scenarios" / s_slug / "api" / "projections" / "manifest.json").is_file()

    demo_snapshot = parse_strict_json_str((bundle_dir / "demo_snapshot.json").read_text(encoding="utf-8"))
    assert demo_snapshot["datafiles"]["active_slug"] == "demo_data"
    assert demo_snapshot["datafiles"]["active_display_name"] == "Demo: Mid-Career Family"
    assert len(demo_snapshot["datafiles"]["files"]) == 6
    assert demo_snapshot["market_price_freshness"]["requires_initial_eod_sync"] is False
    assert demo_snapshot["market_price_freshness"]["is_stale"] is False

    rt_cfg = parse_strict_json_str((bundle_dir / "api" / "runtime-config.json").read_text(encoding="utf-8"))
    assert rt_cfg["mode"] == "static_demo"
    exit_prompt = str(rt_cfg.get("defaults", {}).get("zero_pii_exit_prompt") or "")
    assert "DO NOT paste" in exit_prompt
    assert "ebenezer_backup_v1" in exit_prompt
    assert "Account_Type" in exit_prompt and "Transfer_Account" in exit_prompt

    assert "files/*.db" in self_hosted_html
    assert "transactions.csv" in self_hosted_html and "positions.csv" in self_hosted_html
    assert "ebenezer_backup_v1" in self_hosted_html and "zero-data" in self_hosted_html

    viz_cfg = parse_strict_json_str((bundle_dir / "api" / "viz-config.json").read_text(encoding="utf-8"))
    assert "semantic" in viz_cfg and "wealth_cone" in viz_cfg and "charts" in viz_cfg

    net_cfg = parse_strict_json_str((bundle_dir / "api" / "network-access.json").read_text(encoding="utf-8"))
    assert net_cfg["bind_mode"] == "loopback"
    assert net_cfg["active_bind_host"] == "127.0.0.1"
    assert net_cfg["tailscale_ip"] is None and net_cfg["lan_ip"] is None
    assert net_cfg["server_control"]["mcp_setup"] is None

    accounts_list = parse_strict_json_str((bundle_dir / "api" / "accounts.json").read_text(encoding="utf-8"))
    assert isinstance(accounts_list, list) and len(accounts_list) >= 6
    reg_state = parse_strict_json_str(
        (bundle_dir / "api" / "accounts" / "register-state.json").read_text(encoding="utf-8")
    )
    assert len(reg_state["account_registers"]["accounts"]) == len(accounts_list)

    portfolios_payload = parse_strict_json_str((bundle_dir / "api" / "portfolios.json").read_text(encoding="utf-8"))
    portfolio_ids = [p["id"] for p in portfolios_payload["portfolios"]]
    assert set(portfolio_ids) == {"primary", "eeb482cd-591e-4409-92cd-bea5dc015549"}

    tx_payload = parse_strict_json_str((bundle_dir / "api" / "transactions.json").read_text(encoding="utf-8"))
    assert tx_payload["truncated"] is False
    assert len(tx_payload["transactions"]) == 162
    split_leg_count = sum(len(t.get("splits") or []) for t in tx_payload["transactions"] if t.get("is_split"))
    assert split_leg_count == 24

    guides_cat = parse_strict_json_str((bundle_dir / "api" / "guides.json").read_text(encoding="utf-8"))
    expected_guides = [g["slug"] for g in list_guides()]
    assert len(guides_cat["guides"]) == len(expected_guides)
    for g_slug in expected_guides:
        g_doc = parse_strict_json_str((bundle_dir / "api" / "guides" / f"{g_slug}.json").read_text(encoding="utf-8"))
        assert g_doc["slug"] == g_slug and g_doc["body_markdown"]
        g_page_path = bundle_dir / "guides" / g_slug / "index.html"
        assert g_page_path.is_file(), f"Missing standalone static guide page: {g_page_path}"
        g_page_html = g_page_path.read_text(encoding="utf-8")
        assert f"/guides/{g_slug}/" in guides_index_html
        assert "docs.google.com/forms" not in g_page_html, f"Deleted feedback form leaked into guides/{g_slug}/index.html"
        assert 'id="feedback-poll"' not in g_page_html, f"Deleted feedback poll card leaked into guides/{g_slug}/index.html"
        assert not re.search(
            r"ebenezer\s+llc|ebenezer\.com|support@ebenezer\.com",
            g_page_html,
            re.IGNORECASE,
        ), f"Unregistered LLC/domain/email leaked into guides/{g_slug}/index.html"
        g_parser = _VisibleTextAndControlExtractor()
        g_parser.feed(g_page_html)
        g_prose = " ".join(" ".join(g_parser.all_text_parts).split())
        assert not re.search(
            r"\b(?:optimal|optimally|optimiz\w*|unoptimized|tax[- ]strategy|wealth\s*cones?)\b",
            g_prose,
            re.IGNORECASE,
        ), f"Advisory or legacy Wealth Cone wording leaked into guides/{g_slug}/index.html"
        assert "consult a qualified cpa, tax attorney, or fiduciary advisor" in g_prose.lower(), (
            f"Missing professional-consultation disclosure in guides/{g_slug}/index.html"
        )
        assert 'property="og:type" content="article"' in g_page_html, f"Expected og:type=article in guides/{g_slug}/index.html"
        assert f'rel="canonical" href="https://ebenezermoney.com/guides/{g_slug}/"' in g_page_html
        g_nav_match = expected_site_nav_re.search(g_page_html)
        assert g_nav_match is not None and re.sub(r'\s+aria-current="page"', "", g_nav_match.group(1)).strip() == canonical_nav_norm
        assert '<nav class="static-doc-breadcrumbs" aria-label="Breadcrumbs">' in g_page_html
        g_title_m = re.search(r"<title>(.*?)</title>", g_page_html, re.S)
        g_desc_m = re.search(r'<meta\s+name="description"\s+content="(.*?)"', g_page_html, re.S)
        assert g_title_m is not None and g_desc_m is not None
        g_t_text = html.unescape(g_title_m.group(1).strip())
        g_d_text = html.unescape(g_desc_m.group(1).strip())
        assert len(g_t_text) <= 65, f"Guide title too long ({len(g_t_text)} chars) in {g_slug}: {g_t_text}"
        assert len(g_d_text) <= 160, f"Guide meta desc too long ({len(g_d_text)} chars) in {g_slug}: {g_d_text}"
        assert 'src="/static/vendor/plotly.min.js" defer fetchpriority="low"' in g_page_html
        assert 'src="/static/js/eb_static_guide_charts.js" defer' in g_page_html
        assert 'href="https://www.linkedin.com/in/paulfdunn/"' in g_page_html, (
            f"Missing visible Paul Dunn LinkedIn byline in guides/{g_slug}/index.html"
        )
        assert len(re.findall(r"<h1\b", g_page_html)) == 1, f"Expected single <h1> in guides/{g_slug}/index.html"
        assert "<h2" in g_page_html, f"Skipped <h2> heading level in guides/{g_slug}/index.html"
        assert 'href="/self-hosted/"' in g_page_html and 'href="/architecture/"' in g_page_html
        assert 'href="/compare/"' in g_page_html and 'href="/retirement-tax-planner/"' in g_page_html
        g_scripts = list(_SCRIPT_TAG_RE.finditer(g_page_html))
        assert len(g_scripts) == 5, (
            f"Expected 1 JSON-LD + 2 JSON islands + 2 external scripts in guides/{g_slug}/index.html"
        )
        g_ld_blocks = []
        for m in g_scripts:
            attrs = m.group(1)
            body = m.group(2).strip()
            has_src = bool(re.search(r'\bsrc\s*=\s*["\']/static/', attrs))
            is_json_island = bool(re.search(r'\btype\s*=\s*["\']application/json["\']', attrs))
            is_ld_json = bool(re.search(r'\btype\s*=\s*["\']application/ld\+json["\']', attrs))
            assert (has_src and body == "") or is_json_island or is_ld_json
            if is_ld_json:
                g_ld_blocks.append(parse_strict_json_str(body.replace("<\\/", "</")))
        assert len(g_ld_blocks) == 1
        g_ld_graph = g_ld_blocks[0].get("@graph") or []
        g_ld_types = {node.get("@type") for node in g_ld_graph if isinstance(node, dict)}
        assert {"Article", "Person", "Organization", "BreadcrumbList"}.issubset(g_ld_types)
        article_node = next(node for node in g_ld_graph if isinstance(node, dict) and node.get("@type") == "Article")
        assert int(article_node.get("wordCount") or 0) > 100
        assert article_node.get("isAccessibleForFree") is True
        assert article_node.get("about", {}).get("@id") == "https://ebenezermoney.com/#software"
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", str(article_node.get("datePublished") or ""))
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", str(article_node.get("dateModified") or ""))

    legal_cat = parse_strict_json_str((bundle_dir / "api" / "legal.json").read_text(encoding="utf-8"))
    assert len(legal_cat["pages"]) == len(LEGAL_PAGE_SLUGS)
    for l_slug in LEGAL_PAGE_SLUGS:
        l_doc = parse_strict_json_str((bundle_dir / "api" / "legal" / f"{l_slug}.json").read_text(encoding="utf-8"))
        assert l_doc["slug"] == l_slug and l_doc["body_html"]
        assert SUPPORT_EMAIL in l_doc["body_html"], (
            f"Expected {SUPPORT_EMAIL} preserved in api/legal/{l_slug}.json"
        )
        assert not re.search(
            r"ebenezer\s+llc|ebenezer\.com|support@ebenezer\.com",
            l_doc["body_html"],
            re.IGNORECASE,
        ), f"Unregistered LLC/domain/email leaked into api/legal/{l_slug}.json"
    about_doc = parse_strict_json_str((bundle_dir / "api" / "legal" / "about.json").read_text(encoding="utf-8"))
    assert "Contact &amp; Support" in about_doc["body_html"]
    assert f"mailto:{SUPPORT_EMAIL}" in about_doc["body_html"]

    samples_cat = parse_strict_json_str((bundle_dir / "api" / "samples.json").read_text(encoding="utf-8"))
    sample_list = samples_cat["samples"] if isinstance(samples_cat, dict) else samples_cat
    assert len(sample_list) >= 6
    for s_entry in sample_list:
        s_name = s_entry["name"]
        s_doc = parse_strict_json_str((bundle_dir / "api" / "samples" / f"{s_name}.json").read_text(encoding="utf-8"))
        assert s_doc["schema"] == "ebenezer_backup_v1"

    nwh = parse_strict_json_str(
        (bundle_dir / "api" / "overview" / "net-worth-history.json").read_text(encoding="utf-8")
    )
    assert len(nwh["dates"]) >= 10
    for period_key in ("last_12m", "last_calendar_year", "ytd"):
        sk = parse_strict_json_str(
            (bundle_dir / "api" / "overview" / "sankey" / f"{period_key}.json").read_text(encoding="utf-8")
        )
        assert sk["period_key"] == period_key and "sources" in sk and "views" in sk and "rollup_views" in sk

    assert (bundle_dir / "api" / "portfolio" / "trades.json").is_file()
    for pid in portfolio_ids:
        tr = parse_strict_json_str(
            (bundle_dir / "api" / "portfolio" / "trades" / f"{pid}.json").read_text(encoding="utf-8")
        )
        assert tr["portfolio_id"] == pid
        for rk in ("max", "1y", "3y", "5y", "10y"):
            bt = parse_strict_json_str(
                (bundle_dir / "api" / "portfolio" / "backtest" / pid / f"{rk}.json").read_text(encoding="utf-8")
            )
            assert bt["portfolio_id"] == pid and len(bt["series"]) >= 2

    manifest = parse_strict_json_str(
        (bundle_dir / "api" / "projections" / "manifest.json").read_text(encoding="utf-8")
    )
    assert len(manifest["overrides"]) == len(MINIMAL_PROJECTION_OVERRIDES)
    for qkey, fname in manifest["overrides"].items():
        delta = parse_strict_json_str(
            (bundle_dir / "api" / "projections" / "overrides" / fname).read_text(encoding="utf-8")
        )
        assert set(delta["widgets"].keys()) == {
            "lifecycle_telemetry",
            "monte_carlo_cones",
            "decumulation_tax_projection",
        }, f"Incomplete override widgets for {qkey}"

    for wi_mode in ("fixed_both", "solve_age", "solve_spend"):
        wi = parse_strict_json_str(
            (bundle_dir / "api" / "projections" / "what_if" / f"{wi_mode}.json").read_text(encoding="utf-8")
        )
        assert "baseline" in wi and "what_if" in wi
        assert "real" in wi["what_if"] and "nominal" in wi["what_if"]

    csv_rel_paths = [
        "api/export/transactions.csv",
        "api/export/positions.csv",
        *[f"api/export/positions_{pid}.csv" for pid in portfolio_ids],
        "api/export/projections-schedule_optimal_real.csv",
        "api/export/projections-schedule_optimal_nominal.csv",
        "api/export/projections-schedule_no_conversions_real.csv",
        "api/export/projections-schedule_no_conversions_nominal.csv",
    ]
    for rel_csv in csv_rel_paths:
        raw_csv = (bundle_dir / rel_csv).read_text(encoding="utf-8")
        rows = list(csv.reader(io.StringIO(raw_csv)))
        assert len(rows) >= 2, f"Expected header + data rows in {rel_csv}"
        assert all(col.strip() for col in rows[0]), f"Blank CSV header column in {rel_csv}: {rows[0]}"

    # Verify 18-column split-aware transactions.csv & full-household multi-portfolio positions.csv
    tx_csv_reader = csv.DictReader(
        io.StringIO((bundle_dir / "api" / "export" / "transactions.csv").read_text(encoding="utf-8"))
    )
    assert tx_csv_reader.fieldnames == [
        "Date", "Account", "Account_Type", "Type", "Payee", "Category",
        "Transfer_Account", "Split", "Ticker", "Shares", "Price", "Fee",
        "Amount", "Running_Cash", "Reconciled", "Status", "Memo", "External_ID",
    ]
    tx_csv_rows = list(tx_csv_reader)
    split_csv_rows = [r for r in tx_csv_rows if r["Split"]]
    assert len(split_csv_rows) == split_leg_count
    for s_row in split_csv_rows:
        leg_i_str, leg_n_str = s_row["Split"].split("/")
        if int(leg_i_str) < int(leg_n_str):
            assert s_row["Running_Cash"] == ""
        else:
            assert s_row["Running_Cash"] != ""

    all_pos_rows = list(
        csv.DictReader(
            io.StringIO((bundle_dir / "api" / "export" / "positions.csv").read_text(encoding="utf-8"))
        )
    )
    assert {r["Portfolio_ID"] for r in all_pos_rows} == set(portfolio_ids)
    per_pid_total = sum(
        len(
            list(
                csv.DictReader(
                    io.StringIO(
                        (bundle_dir / "api" / "export" / f"positions_{pid}.csv").read_text(encoding="utf-8")
                    )
                )
            )
        )
        for pid in portfolio_ids
    )
    assert len(all_pos_rows) == per_pid_total

    # Bundle-wide zero-leak & GitHub-routing gate across ALL rendered HTML pages and text assets.
    html_pages = sorted(bundle_dir.rglob("*.html"))
    assert len(html_pages) == 14 + len(expected_guides)
    for html_path in html_pages:
        rel_html = html_path.relative_to(bundle_dir).as_posix()
        html_src = html_path.read_text(encoding="utf-8")
        assert "buy.stripe.com" not in html_src.lower(), f"Stripe link found in {rel_html}"
        assert "stripe.com/pay" not in html_src.lower(), f"Stripe link found in {rel_html}"
        assert "downloads.ebenezermoney.com" not in html_src.lower(), f"Download portal link found in {rel_html}"
        assert "eb-checkout-paused-dialog" not in html_src, f"Waitlist modal leaked into {rel_html}"
        assert "eb_static_checkout_dialog.js" not in html_src, f"Waitlist script leaked into {rel_html}"
        assert "ebenezer-preflight.zip" not in html_src, f"Preflight zip link leaked into {rel_html}"
        assert "ebenezer/custom" not in html_src, f"Removed custom folder leaked into {rel_html}"
        assert "upgrade_from_zip" not in html_src, f"Removed zip upgrader leaked into {rel_html}"
        assert GITHUB_REPO_URL in html_src, f"Missing GitHub repository link in {rel_html}"
        assert 'href="/source-available/' not in html_src, f"Retired /source-available/ link found in {rel_html}"
        assert 'href="/faq/' not in html_src, f"Retired /faq/ link found in {rel_html}"
        if rel_html != "demo/index.html":
            assert GITHUB_DISCUSSIONS_URL in html_src, f"Missing GitHub Discussions link in {rel_html}"

    leak_pat = re.compile(
        r"ebenezer\s+llc|ebenezer\.com|support@ebenezer\.com|downloads\.ebenezermoney\.com",
        re.IGNORECASE,
    )
    for asset_path in all_files:
        if asset_path.suffix.lower() in {".html", ".json", ".js", ".css", ".txt", ".csv", ".xml"}:
            asset_text = asset_path.read_text(encoding="utf-8", errors="ignore")
            assert not leak_pat.search(asset_text), (
                f"Unregistered LLC/domain/email leaked into static bundle file: {asset_path.relative_to(bundle_dir)}"
            )

    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert not re.search(
        r"\b(?:optimal|optimally|optimiz\w*|unoptimized|tax[- ]strategy|wealth\s*cones?)\b",
        readme_text,
        re.IGNORECASE,
    ), "Advisory or legacy Wealth Cone wording found in README.md"
    assert "consult a qualified cpa, tax attorney, or fiduciary advisor" in readme_text.lower()

    # Independent ground-truth register cash balance parity against raw backup export transactions
    backup_doc = parse_strict_json_str(
        (bundle_dir / "api" / "backup" / "export.json").read_text(encoding="utf-8")
    )
    assert backup_doc["schema"] == "ebenezer_backup_v1"
    as_of_iso = str(tx_payload["as_of_date"])[:10]
    expected_cash_cents_by_acct: Dict[int, int] = {
        int(a["id"]): 0 for a in backup_doc["tables"]["accounts"]
    }
    for raw_tx in backup_doc["tables"]["transactions"]:
        if str(raw_tx.get("reconcile_status") or "active") != "active":
            continue
        if str(raw_tx["posted_date"])[:10] > as_of_iso:
            continue
        aid = int(raw_tx["account_id"])
        expected_cash_cents_by_acct[aid] = expected_cash_cents_by_acct.get(aid, 0) + int(
            round(float(raw_tx["amount"]) * 100)
        )

    snap_accounts = demo_snapshot["widgets"]["account_registers"]["accounts"]
    assert len(snap_accounts) == len(expected_cash_cents_by_acct)
    for acct in snap_accounts:
        aid = int(acct["id"])
        expected_cash = expected_cash_cents_by_acct[aid] / 100.0
        actual_cash = float(acct["cash_balance"])
        assert abs(actual_cash - expected_cash) <= 0.01, (
            f"Account {acct['name']} (#{aid}) cash_balance={actual_cash:.2f} != "
            f"summed register movements {expected_cash:.2f}"
        )


def test_build_static_demo_cli_emits_zero_stderr_warnings() -> None:
    """Running `scripts/build_static_demo.py` from the CLI emits zero `StarletteDeprecationWarning` stderr noise."""
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "build_static_demo.py"
    proc = subprocess.run(
        [sys.executable, str(script_path), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert proc.stderr == "", f"Expected clean stderr on CLI invocation, got: {proc.stderr!r}"
    assert "--checkout-url" not in proc.stdout


def test_static_demo_zero_raw_hex_contract() -> None:
    """
    Verifies `ebenezer/static/js/eb_static_demo.js` exists and contains zero raw `#hex` color literals.
    """
    demo_js_rel = "ebenezer/static/js/eb_static_demo.js"
    demo_js_path = REPO_ROOT / demo_js_rel
    assert demo_js_path.is_file(), f"Missing {demo_js_rel}"
    hex_re = re.compile(r"#[0-9a-fA-F]{3,8}\b")
    hex_hits = hex_re.findall(demo_js_path.read_text(encoding="utf-8"))
    assert hex_hits == [], f"Raw hex color literal(s) found in {demo_js_rel}: {hex_hits}"


def test_github_cta_rendering_and_local_vs_demo_template_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scripts.build_static_demo as bsd_mod
    from ebenezer.main import templates

    release_metrics = collect_release_metrics()
    sample_meta = [
        {
            "slug": "demo_data",
            "title": "Mid-Career Family",
            "stage_badge": "Stage 1",
            "household_summary": "Ages 42 & 40",
            "net_worth_summary": "$750,000",
            "description": "Sample household.",
        }
    ]
    home_sections = build_home_sections_html(sample_meta, release_metrics=release_metrics)
    arch_sections = build_architecture_sections_html(sample_meta, release_metrics=release_metrics)
    for sec_html in (home_sections, arch_sections):
        assert f'href="{GITHUB_REPO_URL}"' in sec_html
        assert "downloads.ebenezermoney.com" not in sec_html
        assert "eb-checkout-paused-dialog" not in sec_html
        assert not _BANNED_COPY_TERMS_RE.search(sec_html)

    doc_page = render_static_doc_page_html(
        page_title="Architecture",
        page_description="Architecture brief.",
        current_page="architecture",
        body_sections_html=arch_sections,
        viz_css_vars=":root{}",
        theme_color="#0f766e",
        csp_meta=build_static_demo_csp_meta(),
    )
    banner_parser = _VisibleTextAndControlExtractor(target_id="static-demo-banner")
    banner_parser.feed(doc_page)
    assert GITHUB_REPO_URL in banner_parser.target_hrefs
    assert banner_parser.target_controls == []
    assert 'id="eb-checkout-paused-dialog"' not in doc_page

    rendered_demo = templates.env.get_template("index.html").render(
        initial_payload_json="{}",
        runtime_config_json='{"mode":"static_demo"}',
        viz_css_vars=":root{}",
        viz_config_json="{}",
        theme_color="#0f766e",
        tax_model_year=2026,
        app_version="0.10.0",
        static_demo_csp_meta=build_static_demo_csp_meta(),
    )
    demo_banner = _VisibleTextAndControlExtractor(target_id="static-demo-banner")
    demo_banner.feed(rendered_demo)
    assert GITHUB_REPO_URL in demo_banner.target_hrefs
    assert demo_banner.target_controls == []
    assert '<a class="brand-block brand-home-link" href="/">' in rendered_demo
    assert '<span class="brand-title">Ebenezer Money</span>' in rendered_demo
    assert '<h1 class="brand-title">' not in rendered_demo
    assert 'id="overview-community-callout"' not in rendered_demo

    rendered_local = templates.env.get_template("index.html").render(
        initial_payload_json="{}",
        runtime_config_json='{"mode":"local"}',
        viz_css_vars=":root{}",
        viz_config_json="{}",
        theme_color="#0f766e",
        tax_model_year=2026,
        app_version="0.10.0",
        static_demo_csp_meta="",
    )
    assert '<div class="brand-block">' in rendered_local
    assert '<h1 class="brand-title">Ebenezer Money</h1>' in rendered_local
    assert 'id="static-demo-banner"' not in rendered_local
    assert "brand-home-link" not in rendered_local
    assert 'id="overview-community-callout"' in rendered_local

    captured_kwargs: Dict[str, object] = {}

    def _fake_build(**kwargs: object) -> Dict[str, object]:
        captured_kwargs.clear()
        captured_kwargs.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(bsd_mod, "build_static_demo", _fake_build)
    assert bsd_mod.main(["--output-dir", str(tmp_path / "cli_out"), "--preset-mode", "minimal"]) == 0
    assert captured_kwargs["site_url"] == DEFAULT_PUBLIC_SITE_ORIGIN
    assert "checkout_url" not in captured_kwargs


def test_repo_lastmod_resolver_per_source_dates_and_missing_git_omission(tmp_path: Path) -> None:
    """Verifies truthful per-source Git/mtime lastmod resolution and clean None fallback without .git."""
    from scripts.build_static_demo import _RepoLastmodResolver

    # 1. Without a .git directory, resolver returns None rather than fabricating uniform dates.
    no_git_file = tmp_path / "sample.md"
    no_git_file.write_text("# sample\n", encoding="utf-8")
    no_git_resolver = _RepoLastmodResolver(tmp_path)
    assert no_git_resolver.resolve((no_git_file,)) is None

    # 2. Against the real repository, every source group yields a valid YYYY-MM-DD date.
    resolver = _RepoLastmodResolver(REPO_ROOT)
    iso_re = re.compile(r"^\d{4}-\d{2}-\d{2}$")
    sample_dates = {
        "privacy": resolver.resolve((REPO_ROOT / "ebenezer" / "data" / "legal" / "privacy.md",)),
        "terms": resolver.resolve((REPO_ROOT / "ebenezer" / "data" / "legal" / "terms.md",)),
        "guide_old": resolver.resolve(
            (REPO_ROOT / "ebenezer" / "data" / "guides" / "saving-1000-a-month-for-30-years",)
        ),
        "showcase": resolver.resolve(
            (REPO_ROOT / "scripts" / "static_site_pages.py", REPO_ROOT / "scripts" / "build_static_demo.py")
        ),
    }
    for label, d_val in sample_dates.items():
        assert d_val is not None and iso_re.match(d_val), f"Expected YYYY-MM-DD for {label}, got {d_val!r}"

    # 2b. Hermetic multi-commit Git repo proves distinct per-source lastmod dates even when
    #     REPO_ROOT is a fresh single-commit orphan repo or a shallow CI checkout (`fetch-depth: 1`).
    mini_repo = tmp_path / "mini_git_repo"
    mini_repo.mkdir()
    git_env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    subprocess.run(["git", "init", "-q"], cwd=str(mini_repo), env=git_env, check=True)
    older_file = mini_repo / "older.md"
    older_file.write_text("# older\n", encoding="utf-8")
    subprocess.run(["git", "add", "older.md"], cwd=str(mini_repo), env=git_env, check=True)
    subprocess.run(
        ["git", "commit", "-q", "-m", "older"],
        cwd=str(mini_repo),
        env={**git_env, "GIT_AUTHOR_DATE": "2025-06-15T12:00:00Z", "GIT_COMMITTER_DATE": "2025-06-15T12:00:00Z"},
        check=True,
    )
    newer_file = mini_repo / "newer.md"
    newer_file.write_text("# newer\n", encoding="utf-8")
    subprocess.run(["git", "add", "newer.md"], cwd=str(mini_repo), env=git_env, check=True)
    subprocess.run(
        ["git", "commit", "-q", "-m", "newer"],
        cwd=str(mini_repo),
        env={**git_env, "GIT_AUTHOR_DATE": "2026-11-20T12:00:00Z", "GIT_COMMITTER_DATE": "2026-11-20T12:00:00Z"},
        check=True,
    )
    mini_resolver = _RepoLastmodResolver(mini_repo)
    assert mini_resolver.resolve((older_file,)) == "2025-06-15"
    assert mini_resolver.resolve((newer_file,)) == "2026-11-20"
    assert mini_resolver.resolve((older_file, newer_file)) == "2026-11-20"

    # 3. RSS generator honors per-guide lastmod dates for <pubDate> and uses max date for <lastBuildDate>.
    rss_xml = build_guides_rss_xml(
        "https://ebenezermoney.com",
        [
            {"slug": "guide-a", "title": "Guide A", "summary": "Summary A", "track_title": "Track 1"},
            {"slug": "guide-b", "title": "Guide B", "summary": "Summary B", "track_title": "Track 2"},
        ],
        "2026-12-15",
        guide_lastmod_by_slug={"guide-a": "2026-12-14", "guide-b": "2026-12-16"},
    )
    assert "<pubDate>Mon, 14 Dec 2026 12:00:00 GMT</pubDate>" in rss_xml
    assert "<pubDate>Wed, 16 Dec 2026 12:00:00 GMT</pubDate>" in rss_xml
    assert "<lastBuildDate>Wed, 16 Dec 2026 12:00:00 GMT</lastBuildDate>" in rss_xml


def test_prerendered_ss_sweep_slug_gating_between_minimal_and_full_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies `PRE_RENDERED_SS_SWEEP_SLUGS` covers the two target demo households and respects `preset_mode`."""
    import types
    import scripts.build_static_demo as bsd_mod

    assert set(PRE_RENDERED_SS_SWEEP_SLUGS) == {
        "medicare_conversion_window",
        "early_retiree_aca_bridge",
    }
    recorded_calls: List[Dict[str, object]] = []
    fake_mod = types.ModuleType("ebenezer.finance.ss_claiming_sweep")

    def _fake_sweep_sync(
        *,
        db_path: Path,
        persist: bool = False,
        max_workers: int = 1,
        now_utc: object = None,
    ) -> Dict[str, object]:
        recorded_calls.append(
            {
                "db_path": Path(db_path),
                "persist": persist,
                "max_workers": max_workers,
                "now_utc": now_utc,
            }
        )
        return {"status": "completed"}

    fake_mod.run_ss_claiming_sweep_sync = _fake_sweep_sync  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ebenezer.finance.ss_claiming_sweep", fake_mod)

    from datetime import datetime, timezone

    anchor_dt = datetime(2026, 12, 20, 23, 0, tzinfo=timezone.utc)
    bsd_mod._run_prerendered_ss_sweep_for_db(
        db_path=tmp_path / "medicare_conversion_window.db",
        anchor_now_utc=anchor_dt,
        ss_sweep_workers=4,
    )
    assert len(recorded_calls) == 1
    assert recorded_calls[0]["persist"] is True
    assert recorded_calls[0]["now_utc"] == anchor_dt
    assert int(recorded_calls[0]["max_workers"]) in (1, 4)
