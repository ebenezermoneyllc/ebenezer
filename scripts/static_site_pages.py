#!/usr/bin/env python3
"""
Static Showcase HTML, Structured Data (JSON-LD), RSS, `llms.txt`, and `robots.txt` Builders
(`scripts/static_site_pages.py`).

Maintainer-only companion module imported by `scripts/build_static_demo.py` to keep the
zero-backend `ebenezermoney.com` generator modular and under the 3,500-line cohesion cap.
All rendered prose enforces plain-English, non-prescriptive, first-person singular copy with
zero LaTeX, zero raw hex color literals, and strict `<title>` / `<meta name="description">`
SERP budgets.
"""

from __future__ import annotations

from datetime import datetime, timezone
from email.utils import format_datetime
import html
from html.parser import HTMLParser
import json
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ebenezer.config import APP_NAME, APP_VERSION, STATUTORY_TAX_MODEL_YEAR
from ebenezer.legal_pages import get_legal_page
from ebenezer.markdown_renderer import render_markdown_to_html

PRIMARY_SCENARIO_SLUG: str = "demo_data"
DEFAULT_PUBLIC_SITE_ORIGIN: str = "https://ebenezermoney.com"
GITHUB_ORG_URL: str = "https://github.com/ebenezermoneyllc"
GITHUB_REPO_URL: str = f"{GITHUB_ORG_URL}/ebenezer"
GITHUB_DISCUSSIONS_URL: str = f"{GITHUB_REPO_URL}/discussions"
GITHUB_ISSUES_URL: str = f"{GITHUB_REPO_URL}/issues"

# Author & Publisher E-E-A-T identity synced with `ebenezer/data/legal/about.md`
PUBLISHER_NAME: str = "Ebenezer Money LLC"
PUBLISHER_SUPPORT_EMAIL: str = "support@ebenezermoney.com"
AUTHOR_NAME: str = "Paul Dunn"
AUTHOR_JOB_TITLE: str = "Founder & Principal Software Engineer"
AUTHOR_LINKEDIN_URL: str = "https://www.linkedin.com/in/paulfdunn/"
AUTHOR_SAME_AS_URLS: Tuple[str, ...] = (AUTHOR_LINKEDIN_URL, GITHUB_REPO_URL)
AUTHOR_SHORT_BIO: str = (
    "Founder of Ebenezer Money, building personal investment software since the mid-1990s; "
    "former Principal Software Engineer (Hewlett Packard Enterprise) and Senior Manager of "
    "Foundation Data Analytics (Zendesk)."
)
OG_IMAGE_WIDTH: int = 1200
OG_IMAGE_HEIGHT: int = 630
OG_IMAGE_ALT: str = (
    "Ebenezer Money — Self-Hosted, Local-First Personal Finance in Free Fair Source Python and SQLite"
)
CONTENT_PUBLISHED_DATE: str = "2026-12-20"

ALLOWED_SEARCH_AND_PREVIEW_ROBOTS: Tuple[str, ...] = (
    # Search engines
    "Googlebot",
    "Google-InspectionTool",
    "GoogleOther",
    "Bingbot",
    "Applebot",
    "DuckDuckBot",
    # Live AI search & user-triggered citation retrieval
    "OAI-SearchBot",
    "ChatGPT-User",
    "Claude-SearchBot",
    "Claude-User",
    "Claude-Web",
    "PerplexityBot",
    "Perplexity-User",
    # Social & link-preview card unfurlers
    "LinkedInBot",
    "facebookexternalhit",
    "Twitterbot",
    "Slackbot",
)

# Foundation-model training crawlers: allowed on public product/marketing pages so base models
# learn Ebenezer Money's positioning, while keeping long-form `/guides/` disallowed.
AI_TRAINING_ROBOTS: Tuple[str, ...] = (
    "GPTBot",
    "ClaudeBot",
    "anthropic-ai",
    "Google-Extended",
    "Applebot-Extended",
    "meta-externalagent",
    "Amazonbot",
    "cohere-ai",
    "MistralBot",
    "CCBot",
)

# Bulk commercial SEO & non-search HTTP scrapers (disallowed site-wide)
DISALLOWED_SCRAPER_ROBOTS: Tuple[str, ...] = (
    "Bytespider",
    "Diffbot",
    "PetalBot",
    "DataForSeoBot",
    "SemrushBot",
    "AhrefsBot",
    "MJ12bot",
    "Dotbot",
    "SeekportBot",
    "Go-http-client",
)

_TRAILING_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "as",
        "at",
        "by",
        "for",
        "from",
        "in",
        "into",
        "of",
        "on",
        "or",
        "the",
        "to",
        "vs",
        "vs.",
        "with",
        "&",
        "—",
        "–",
        "-",
        ":",
    }
)


def build_static_demo_robots_txt(site_url: str = "") -> str:
    """
    Builds `robots.txt` under RFC 9309:
      1. Search engines, live AI citation/search retrieval, and social link-preview unfurlers:
         `Allow: /` (leaving `/api/` and `/scenarios/` crawlable so Googlebot can hydrate `/demo/`
         while `_headers` sends `X-Robots-Tag: noindex`).
      2. Foundation-model training crawlers (`AI_TRAINING_ROBOTS`): `Allow: /` on public product
         pages while disallowing `/guides/`.
      3. Bulk commercial SEO and HTTP scrapers (`DISALLOWED_SCRAPER_ROBOTS`): `Disallow: /`.
    """
    clean_site_url = str(site_url or "").strip().rstrip("/")
    lines: List[str] = [
        "# Default rule: allow standard browsers, link checkers, and unlisted search crawlers",
        "User-agent: *",
        "Allow: /",
        "",
        "# Search engines, live AI citation/search retrieval, and social link-preview unfurlers",
    ]
    for bot in ALLOWED_SEARCH_AND_PREVIEW_ROBOTS:
        lines.extend((f"User-agent: {bot}", "Allow: /", ""))

    lines.append("# AI model-training crawlers (allow public product pages; protect long-form guides)")
    for bot in AI_TRAINING_ROBOTS:
        lines.extend((f"User-agent: {bot}", "Allow: /", "Disallow: /guides/", ""))

    lines.append("# Bulk commercial SEO and HTTP scrapers (disallowed)")
    for bot in DISALLOWED_SCRAPER_ROBOTS:
        lines.extend((f"User-agent: {bot}", "Disallow: /", ""))

    if clean_site_url:
        lines.append(f"Sitemap: {clean_site_url}/sitemap.xml")
    else:
        while lines and lines[-1] == "":
            lines.pop()
    return "\n".join(lines) + "\n"


def sanitize_static_showcase_legal_html(raw_html: str) -> str:
    """Strips stray legacy domain/entity typos from static demo legal HTML while preserving `support@ebenezermoney.com`."""
    out = str(raw_html or "")
    out = re.sub(r"<a[^>]*https?://ebenezer\.com[^>]*>.*?</a>", "this site", out, flags=re.IGNORECASE | re.DOTALL)
    out = re.sub(r"<code>\s*ebenezer\.com\s*</code>", "this site", out, flags=re.IGNORECASE)
    out = re.sub(r"\bhttps?://ebenezer\.com\b", "this site", out, flags=re.IGNORECASE)
    out = re.sub(r"\bebenezer\.com\b", "this site", out, flags=re.IGNORECASE)
    out = re.sub(r"\bEBENEZER\s+LLC\b", "EBENEZER MONEY LLC", out)
    out = re.sub(r"<a[^>]*mailto:support@ebenezer\.com[^>]*>.*?</a>", "", out, flags=re.IGNORECASE | re.DOTALL)
    out = re.sub(r"\bsupport@ebenezer\.com\b", "", out, flags=re.IGNORECASE)
    return out


def sanitize_static_showcase_legal_doc(doc: Dict[str, Any]) -> Dict[str, Any]:
    cleaned = dict(doc)
    if "body_html" in cleaned:
        cleaned["body_html"] = sanitize_static_showcase_legal_html(str(cleaned.get("body_html") or ""))
    if "body_markdown" in cleaned:
        md = str(cleaned.get("body_markdown") or "")
        md = re.sub(r"\[https://ebenezer\.com\]\(https://ebenezer\.com\)", "this site", md, flags=re.IGNORECASE)
        md = re.sub(r"`ebenezer\.com`|https?://ebenezer\.com|\bebenezer\.com\b", "this site", md, flags=re.IGNORECASE)
        md = re.sub(r"\bEBENEZER\s+LLC\b", "EBENEZER MONEY LLC", md)
        md = re.sub(r"mailto:support@ebenezer\.com|support@ebenezer\.com", "", md, flags=re.IGNORECASE)
        cleaned["body_markdown"] = md
    return cleaned


def _trim_at_word_boundary(text: str, max_len: int, *, strip_stopwords: bool = True) -> str:
    clean = " ".join(str(text or "").split())
    if len(clean) <= max_len:
        return clean
    clipped = clean[:max_len].rsplit(" ", 1)[0].rstrip(" ,;:-—–")
    if strip_stopwords:
        parts = clipped.split()
        while len(parts) > 2 and parts[-1].lower().rstrip(",;:-—–") in _TRAILING_STOPWORDS:
            parts.pop()
        clipped = " ".join(parts).rstrip(" ,;:-—–")
    return clipped or clean[:max_len].strip()


# Hand-tuned SERP titles (<= 65 chars including brand suffix) and complete-sentence meta
# descriptions (<= 158 chars) for all guides so search snippets never clip mid-phrase.
GUIDE_SEO_METADATA: Dict[str, Tuple[str, str]] = {
    "hope-is-not-a-strategy-retirement-takes-planning": (
        "Retirement Planning vs. Relying on Hope — Ebenezer Money",
        "Forward and backward retirement planning with 500-path Monte Carlo cones connecting today's savings rate directly to sustainable retirement income.",
    ),
    "saving-1000-a-month-for-30-years": (
        "How $1,000/Month Compounds Over 30 Years — Ebenezer Money",
        "Saving $1,000/month in inflation-adjusted dollars across all 69 complete 30-year U.S. market cohorts since 1928 shows how sequence luck shapes wealth.",
    ),
    "cost-of-delaying-retirement-savings": (
        "The Compounding Cost of Delaying Savings — Ebenezer Money",
        "Why waiting 10 to 20 years to save for retirement outpaces mid-career raises, forcing a 5× jump in monthly contributions to reach the same $2.5M goal.",
    ),
    "can-you-afford-an-investment-advisor": (
        "How 1% Advisor Fee Drag Erodes Wealth — Ebenezer Money",
        "Simulating a 1.0% annual AUM advisor fee across 30 saving years and 30 retirement years shows its compounding drag on income and ending estate value.",
    ),
    "average-return-its-not-what-you-think": (
        "Arithmetic vs. Geometric Return Drag — Ebenezer Money",
        "Why arithmetic return averages overstate portfolio growth, testing g ≈ μ - σ² / 2 across 10,000 simulated 30-year return sequences.",
    ),
    "understanding-safe-withdrawal-rate": (
        "Understanding Safe Withdrawal Rate (SWR) — Ebenezer Money",
        "How Safe Withdrawal Rate (SWR) turns a portfolio into inflation-adjusted annual income and why volatility pulls sustainable withdrawals below averages.",
    ),
    "understanding-sequence-of-returns-risk": (
        "Understanding Sequence of Returns Risk — Ebenezer Money",
        "Why the calendar order of market gains and losses matters more than average returns in retirement, turning identical returns into a $600,000 wealth gap.",
    ),
    "safe-withdrawal-rate-failure": (
        "Safe Withdrawal Rate Failure Explained — Ebenezer Money",
        "Testing 827 historical 30-year retirement cohorts since 1928 shows when 5% and 6% withdrawals depleted, why inflation hurts most, and the Year-15 check.",
    ),
    "does-safe-withdrawal-rate-leave-you-broke": (
        "Does a Safe Withdrawal Rate Leave You Broke? — Ebenezer Money",
        "Testing whether a 4.0% Safe Withdrawal Rate drains a nest egg to zero shows why worst-case calibration leaves most retirees wealthier after 30 years.",
    ),
    "safe-withdrawal-rate-for-shorter-retirements": (
        "Safe Withdrawal Rates for 10–25 Year Horizons — Ebenezer Money",
        "How Safe Withdrawal Rates scale across 10, 15, 20, and 25-year horizons, showing why shorter bridges until Social Security sustain 4.5% to 7.0%+ draws.",
    ),
    "static-4-percent-vs-flexible-guardrails": (
        "Static 4% Withdrawals vs. Flexible Guardrails — Ebenezer Money",
        "Comparing rigid inflation-indexed 4% rules against Flexible Guardrails shows how dynamic spending raises median retirement income without extra risk.",
    ),
    "why-max-drawdown-dictates-retirement-longevity": (
        "Why Max Drawdown Dictates Retirement Longevity | Ebenezer",
        "How deep market drawdowns interact with retirement withdrawals, comparing Buy & Hold vs. Multi-Moving Average (MMA) trend rules across 7 ETF sleeves.",
    ),
    "why-volatility-hurts-withdrawals-stocks-vs-tips": (
        "Why Volatility Hurts Withdrawals: Stocks vs. TIPS | Ebenezer",
        "How much extra real return volatile stocks need to match a TIPS ladder's 30-year survival odds, comparing a guaranteed spending floor vs. equity upside.",
    ),
    "worst-case-drawdowns-beyond-us-history": (
        "Worst-Case Drawdowns Beyond U.S. History — Ebenezer Money",
        "How U.S. survivorship bias masks multi-decade stagnation risk, tested with 1985–2014 retirement withdrawals through Japan's 34-year Nikkei 225 drawdown.",
    ),
    "roth-vs-traditional-ira-part-1-marginal-vs-effective-tax": (
        "Roth vs. Traditional IRA (Part 1): Tax Rates — Ebenezer Money",
        "Why comparing your current bracket to your retirement bracket misprices Roth vs. Traditional savings, and how bottom-up withdrawals create a tax spread.",
    ),
    "roth-vs-traditional-ira-part-2-full-lifetime-plan": (
        "Roth vs. Traditional IRA (Part 2): Lifetime Plan | Ebenezer",
        "A career-to-age-95 simulation with 401(k) caps, taxable spillover, ACA credits, age-67 Social Security, and age-75 RMDs comparing Roth vs. Traditional.",
    ),
    "why-spreadsheets-fail-at-roth-conversions": (
        "Why Spreadsheets Fail at Roth Conversions — Ebenezer Money",
        "Why row-by-row retirement spreadsheets such as Bogleheads Retiree Portfolio Model (RPM) miss coupled ACA, Medicare IRMAA, and RMD conversion windows.",
    ),
    "early-retirement-aca-healthcare-planning": (
        "Early Retirement ACA Healthcare Subsidies — Ebenezer Money",
        "How early retirees manage MAGI between the 138% Medicaid floor and 400% FPL cliff to capture up to $26,970/year in ACA credits before Medicare at 65.",
    ),
    "capital-gains-tax-impacts-on-trend-rules": (
        "Capital Gains Tax Drag on Trend Rules — Ebenezer Money",
        "Testing 35% short-term and 20% long-term capital gains taxes across 127 stock ETFs and 72 bond ETFs shows why trend sleeves fit retirement accounts.",
    ),
    "index-fund-concentration-risk": (
        "Is Your S&P 500 Index Fund Diversified? — Ebenezer Money",
        "How market-cap weighting concentrates S&P 500 and Nasdaq 100 funds in mega-cap tech, and how equal-weight (RSP) and MMA trend rules alter drawdowns.",
    ),
    "why-60-40-struggled-in-inflation-shocks": (
        "Why 60/40 Struggled in Inflation Shocks — Ebenezer Money",
        "Testing 73 years of Treasury and corporate bonds (1953–2026) shows why inflation flips stock-bond correlation positive and how TIPS and MMA behave.",
    ),
    "historical-stock-vs-bond-mean-reversion": (
        "Stocks vs. Bonds Mean Reversion (1928–2026) — Ebenezer Money",
        "Nearly a century of dividend-reinvested U.S. stock and bond returns (1928–2026) testing spread mean reversion, volatility collapse, and Sharpe parity.",
    ),
    "why-bond-choice-can-break-the-4-percent-rule": (
        "Why Bond Choice Can Break the 4% Rule — Ebenezer Money",
        "Testing 682 rolling 40-year retirement cohorts (1930–1986) at 4% withdrawals across 5-year vs. 20-year bonds, credit tiers, and MMA trend rules.",
    ),
    "how-tips-ladders-change-safe-withdrawal-math": (
        "How TIPS Ladders Change Safe Withdrawal Math — Ebenezer Money",
        "How held-to-maturity TIPS ladders remove sequence-of-returns risk and reshape guaranteed inflation-adjusted spending across 10-to-30-year retirements.",
    ),
    "buying-insurance-against-yesterdays-crash": (
        "Buying Insurance Against Yesterday's Crash? — Ebenezer Money",
        "50 years of consensus portfolio mixes show why static weights fight the last crash and how Multi-Moving Average (MMA) trend rules adjust risk exposure.",
    ),
    "defending-savings-against-severe-downturns": (
        "Defending Savings Against Severe Downturns — Ebenezer Money",
        "Backtesting 50/200-Day MA, Single Moving Average (SMA), and Multi-Moving Average (MMA) trend rules across 127 stock ETFs to cut peak-to-trough losses.",
    ),
    "retiring-on-100-percent-stocks-with-trend-rules": (
        "Can You Safely Retire on 100% Stocks? — Ebenezer Money",
        "Replicating William Bengen's rule across 802 30-year U.S. cohorts (1930–1996) and Japan's 1989 crash to test 100% stocks with MMA trend rules.",
    ),
}


def build_concise_seo_title(
    raw_title: str,
    *,
    slug: str = "",
    brand: str = APP_NAME,
    max_len: int = 65,
) -> str:
    """
    Returns a SERP-safe `<title>` (`<= max_len` chars). Uses curated `GUIDE_SEO_METADATA` when
    `slug` matches, otherwise preserves ` — Ebenezer Money` or trims cleanly on a clause/word
    boundary without unclosed parentheses.
    """
    if slug and slug in GUIDE_SEO_METADATA:
        curated = GUIDE_SEO_METADATA[slug][0]
        if len(curated) <= max_len:
            return curated
    clean = " ".join(str(raw_title or "").split())
    full_suffix = f" — {brand}"
    if len(clean) + len(full_suffix) <= max_len:
        return f"{clean}{full_suffix}"

    short_suffix = " | Ebenezer"
    if len(clean) + len(short_suffix) <= max_len:
        return f"{clean}{short_suffix}"

    for sep in (":", "? "):
        if sep in clean:
            head = clean.split(sep, 1)[0].strip()
            if sep == "? ":
                head = f"{head}?"
            if len(head) >= 24:
                if len(head) + len(full_suffix) <= max_len:
                    return f"{head}{full_suffix}"
                if len(head) + len(short_suffix) <= max_len:
                    return f"{head}{short_suffix}"

    budget = max_len - len(short_suffix)
    trimmed = _trim_at_word_boundary(clean, budget)
    if trimmed.count("(") > trimmed.count(")"):
        trimmed = trimmed.rsplit("(", 1)[0].rstrip(" ,;:-—–")
    return f"{trimmed}{short_suffix}"


def build_concise_meta_description(
    raw_summary: str,
    *,
    slug: str = "",
    max_len: int = 158,
) -> str:
    """
    Returns a SERP-safe `<meta name="description">` (`<= max_len` chars). Uses curated
    `GUIDE_SEO_METADATA` when `slug` matches, otherwise trims cleanly on a sentence/clause
    boundary (never splitting on abbreviations like `U.S.` or `vs.`).
    """
    if slug and slug in GUIDE_SEO_METADATA:
        curated = GUIDE_SEO_METADATA[slug][1]
        if len(curated) <= max_len:
            return curated
    clean = " ".join(str(raw_summary or "").split())
    if len(clean) <= max_len:
        return clean

    window = clean[: max_len - 1]
    for match in reversed(list(re.finditer(r"(?<!\bU\.S)(?<!\bvs)\.\s+", window))):
        if match.start() >= int(max_len * 0.55):
            candidate = window[: match.start() + 1].strip()
            if len(candidate) <= max_len:
                return candidate

    trimmed = _trim_at_word_boundary(clean, max_len - 1)
    if trimmed.endswith((".", "!", "?")):
        return trimmed
    return f"{trimmed}…"


class _FaqQaExtractor(HTMLParser):
    """
    Extracts visible `<h3>` FAQ questions (ending in `?`) and sibling `<p>` answer paragraphs for
    `FAQPage` JSON-LD, skipping instructional non-question headings (such as OS install snippets).
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._in_h3 = False
        self._in_p = False
        self._h3_parts: List[str] = []
        self._p_parts: List[str] = []
        self._current_question: Optional[str] = None
        self._current_answers: List[str] = []
        self.pairs: List[Tuple[str, str]] = []

    def _flush(self) -> None:
        if self._current_question and self._current_answers:
            self.pairs.append((self._current_question, " ".join(self._current_answers)))
        self._current_question = None
        self._current_answers = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        del attrs
        t = tag.lower()
        if t == "h3":
            self._flush()
            self._in_h3 = True
            self._h3_parts = []
        elif t in ("h2", "h4"):
            self._flush()
        elif t == "p" and self._current_question is not None:
            self._in_p = True
            self._p_parts = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "h3" and self._in_h3:
            self._in_h3 = False
            q = " ".join("".join(self._h3_parts).split())
            self._current_question = q if q.endswith("?") else None
            self._current_answers = []
        elif t == "p" and self._in_p:
            self._in_p = False
            ans = " ".join("".join(self._p_parts).split())
            if ans:
                self._current_answers.append(ans)
        elif t == "section":
            self._flush()

    def handle_data(self, data: str) -> None:
        if self._in_h3:
            self._h3_parts.append(data)
        elif self._in_p:
            self._p_parts.append(data)


def extract_faq_qa_pairs(faq_sections_html: str) -> List[Tuple[str, str]]:
    parser = _FaqQaExtractor()
    parser.feed(faq_sections_html)
    parser._flush()
    return parser.pairs


def serialize_json_ld(payload: Dict[str, Any]) -> str:
    return json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).replace("</", "<\\/")


def build_org_and_author_nodes(origin: str) -> List[Dict[str, Any]]:
    base = origin.rstrip("/")
    return [
        {
            "@type": "Organization",
            "@id": f"{base}/#organization",
            "name": PUBLISHER_NAME,
            "url": f"{base}/",
            "email": PUBLISHER_SUPPORT_EMAIL,
            "sameAs": [GITHUB_ORG_URL, GITHUB_REPO_URL],
            "logo": {
                "@type": "ImageObject",
                "url": f"{base}/static/brand/icon-512.png",
                "width": 512,
                "height": 512,
            },
            "founder": {"@id": f"{base}/#author"},
        },
        {
            "@type": "Person",
            "@id": f"{base}/#author",
            "name": AUTHOR_NAME,
            "url": f"{base}/about/",
            "sameAs": list(AUTHOR_SAME_AS_URLS),
            "jobTitle": AUTHOR_JOB_TITLE,
            "description": AUTHOR_SHORT_BIO,
            "worksFor": {"@id": f"{base}/#organization"},
            "knowsAbout": [
                "Personal Finance Software",
                "Local-First Software",
                "Self-Hosted Software",
                "SQLite",
                "Python",
                "Portfolio Backtesting",
                "Retirement Tax Modeling",
                "Bellman Dynamic Programming",
            ],
        },
    ]


def build_breadcrumb_node(origin: str, items: Sequence[Tuple[str, str]]) -> Dict[str, Any]:
    base = origin.rstrip("/")
    return {
        "@type": "BreadcrumbList",
        "itemListElement": [
            {
                "@type": "ListItem",
                "position": idx,
                "name": name,
                "item": f"{base}{path}",
            }
            for idx, (name, path) in enumerate(items, start=1)
        ],
    }


def _render_breadcrumbs_nav_html(breadcrumbs: Sequence[Tuple[str, str]]) -> str:
    if len(breadcrumbs) < 2:
        return ""
    lis: List[str] = []
    last_idx = len(breadcrumbs) - 1
    for idx, (label, path) in enumerate(breadcrumbs):
        esc_label = html.escape(label)
        esc_path = html.escape(path, quote=True)
        current_attr = ' aria-current="page"' if idx == last_idx else ""
        lis.append(f'        <li><a href="{esc_path}"{current_attr}>{esc_label}</a></li>')
    items_html = "\n".join(lis)
    return f"""    <nav class="static-doc-breadcrumbs" aria-label="Breadcrumbs">
      <ol>
{items_html}
      </ol>
    </nav>"""


def render_static_doc_page_html(
    *,
    page_title: str,
    page_description: str,
    current_page: str,
    body_sections_html: str,
    viz_css_vars: str,
    theme_color: str,
    csp_meta: str,
    site_url: str = "",
    canonical_path: str = "/",
    og_type: str = "website",
    article_meta: Optional[Dict[str, str]] = None,
    json_ld_payload: Optional[Dict[str, Any]] = None,
    include_top_banner: bool = True,
    extra_body_tail_html: str = "",
    breadcrumbs: Optional[Sequence[Tuple[str, str]]] = None,
    full_title_override: Optional[str] = None,
    robots_meta: Optional[str] = None,
    include_canonical: bool = True,
) -> str:
    esc_title = html.escape(page_title, quote=True)
    esc_desc = html.escape(page_description, quote=True)
    esc_app = html.escape(APP_NAME, quote=True)
    esc_ver = html.escape(APP_VERSION, quote=True)
    esc_csp = html.escape(csp_meta, quote=True)
    esc_theme = html.escape(theme_color, quote=True)
    clean_base = site_url.rstrip("/")
    effective_origin = clean_base or DEFAULT_PUBLIC_SITE_ORIGIN
    norm_path = canonical_path if canonical_path.startswith("/") else f"/{canonical_path}"
    canonical_url = f"{effective_origin}{norm_path}"
    esc_canonical = html.escape(canonical_url, quote=True)
    esc_og_type = html.escape(og_type or "website", quote=True)
    esc_author = html.escape(AUTHOR_NAME, quote=True)
    esc_github = html.escape(GITHUB_REPO_URL, quote=True)
    esc_discussions = html.escape(GITHUB_DISCUSSIONS_URL, quote=True)
    og_image_url = html.escape(f"{effective_origin}/static/brand/og-image.png", quote=True)
    esc_og_alt = html.escape(OG_IMAGE_ALT, quote=True)
    full_title = (
        html.escape(full_title_override, quote=True)
        if full_title_override
        else f"{esc_title} — {esc_app}"
    )

    def _cur(page_key: str) -> str:
        return ' aria-current="page"' if current_page == page_key else ""

    robots_line = (
        f'\n  <meta name="robots" content="{html.escape(robots_meta, quote=True)}">'
        if robots_meta
        else ""
    )
    canonical_lines = (
        f'\n  <link rel="canonical" href="{esc_canonical}">\n  <meta property="og:url" content="{esc_canonical}">'
        if include_canonical
        else ""
    )

    article_meta_lines: List[str] = []
    if og_type == "article" and isinstance(article_meta, dict):
        if article_meta.get("author_url"):
            article_meta_lines.append(
                f'  <meta property="article:author" content="{html.escape(article_meta["author_url"], quote=True)}">'
            )
        if article_meta.get("section"):
            article_meta_lines.append(
                f'  <meta property="article:section" content="{html.escape(article_meta["section"], quote=True)}">'
            )
        if article_meta.get("published_time"):
            article_meta_lines.append(
                f'  <meta property="article:published_time" content="{html.escape(article_meta["published_time"], quote=True)}">'
            )
        if article_meta.get("modified_time"):
            article_meta_lines.append(
                f'  <meta property="article:modified_time" content="{html.escape(article_meta["modified_time"], quote=True)}">'
            )
    article_meta_html = ("\n" + "\n".join(article_meta_lines)) if article_meta_lines else ""
    json_ld_html = (
        f'\n  <script type="application/ld+json">{serialize_json_ld(json_ld_payload)}</script>'
        if isinstance(json_ld_payload, dict)
        else ""
    )

    top_banner_html = (
        f"""  <div id="static-demo-banner" class="static-demo-banner" role="region" aria-label="Live interactive demo notice">
    <div class="static-demo-banner-inner">
      <p class="static-demo-banner-copy"><strong>Live Interactive Demo</strong> — 6 pre-rendered sample households (read-only). <a href="{esc_github}" target="_blank" rel="noopener noreferrer">Get free on GitHub</a> or <a href="/architecture/">inspect the architecture</a>.</p>
      <nav class="static-demo-banner-links" aria-label="Live demo resources">
        <a class="static-feedback-pill" href="{esc_github}" target="_blank" rel="noopener noreferrer">Get Free on GitHub →</a>
      </nav>
    </div>
  </div>
"""
        if include_top_banner
        else ""
    )
    breadcrumbs_html = _render_breadcrumbs_nav_html(breadcrumbs or ())
    breadcrumbs_block = f"{breadcrumbs_html}\n" if breadcrumbs_html else ""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <meta http-equiv="Content-Security-Policy" content="{esc_csp}">
  <title>{full_title}</title>
  <meta name="description" content="{esc_desc}">
  <meta name="author" content="{esc_author}">{robots_line}{canonical_lines}
  <link rel="alternate" type="application/rss+xml" title="{esc_app} Financial Guides" href="/guides/feed.xml">
  <meta property="og:site_name" content="{esc_app}">
  <meta property="og:locale" content="en_US">
  <meta property="og:type" content="{esc_og_type}">
  <meta property="og:title" content="{full_title}">
  <meta property="og:description" content="{esc_desc}">
  <meta property="og:image" content="{og_image_url}">
  <meta property="og:image:width" content="{OG_IMAGE_WIDTH}">
  <meta property="og:image:height" content="{OG_IMAGE_HEIGHT}">
  <meta property="og:image:alt" content="{esc_og_alt}">{article_meta_html}
  <meta name="twitter:card" content="summary_large_image">
  <meta name="twitter:title" content="{full_title}">
  <meta name="twitter:description" content="{esc_desc}">
  <meta name="twitter:image" content="{og_image_url}">
  <link rel="icon" href="/favicon.ico" sizes="48x48">
  <link rel="icon" href="/static/brand/favicon.svg" type="image/svg+xml">
  <link rel="apple-touch-icon" href="/static/brand/apple-touch-icon.png">
  <link rel="manifest" href="/static/brand/site.webmanifest">
  <meta name="theme-color" content="{esc_theme}">{json_ld_html}
  <style id="eb-viz-tokens">{viz_css_vars}</style>
  <link rel="stylesheet" href="/static/css/styles.css">
</head>
<body>
{top_banner_html}  <header class="static-doc-header">
    <div class="static-doc-header-inner">
      <a class="brand-block brand-home-link" href="/">
        <img class="brand-mark" src="/static/brand/ebenezer-mark.svg" alt="" width="28" height="28" aria-hidden="true">
        <div class="brand-text-stack">
          <span class="brand-title">{esc_app}</span>
          <span class="brand-tax-subtitle">{STATUTORY_TAX_MODEL_YEAR} Tax Rules · Public Beta v{esc_ver}</span>
        </div>
      </a>
      <nav class="static-doc-nav" aria-label="Site navigation">
        <a href="/"{_cur("home")}>Home</a>
        <a href="/demo/">Demo</a>
        <a href="/self-hosted/"{_cur("self_hosted")}>Self-Hosted</a>
        <a href="/compare/"{_cur("compare")}>Compare</a>
        <a href="/source-available/"{_cur("source_available")}>Source</a>
        <a href="/retirement-tax-planner/"{_cur("retirement_tax")}>Tax Planner</a>
        <a href="/architecture/"{_cur("architecture")}>Architecture</a>
        <a href="/guides/"{_cur("guides")}>Guides</a>
        <a href="/faq/"{_cur("faq")}>FAQ</a>
        <a href="{esc_github}" target="_blank" rel="noopener noreferrer">GitHub</a>
      </nav>
    </div>
  </header>

  <main class="static-doc-shell">
{breadcrumbs_block}{body_sections_html}
    <footer class="static-doc-footer">
      <nav class="static-doc-footer-links" aria-label="Legal and information links">
        <a href="/">Home</a>
        <a href="/demo/">Live Demo</a>
        <a href="/self-hosted/">Self-Hosted</a>
        <a href="/compare/">Compare</a>
        <a href="/source-available/">Source-Available</a>
        <a href="/retirement-tax-planner/">Retirement Tax</a>
        <a href="/architecture/">Architecture</a>
        <a href="/guides/">Financial Guides</a>
        <a href="/guides/feed.xml">RSS Feed</a>
        <a href="/faq/">FAQ</a>
        <a href="{esc_github}" target="_blank" rel="noopener noreferrer">GitHub</a>
        <a href="{esc_discussions}" target="_blank" rel="noopener noreferrer">Discussions</a>
        <a href="/about/">About</a>
        <a href="/privacy/">Privacy Policy</a>
        <a href="/terms/">Terms &amp; License</a>
        <a href="/disclaimer/">Disclaimer</a>
      </nav>
      <p class="static-doc-disclaimer">Educational local software and mathematical simulations only — not financial, investment, legal, or tax advice. Always consult a qualified CPA, tax attorney, or fiduciary advisor before making financial or tax decisions.</p>
      <p class="static-doc-copyright">Copyright © 2026 Ebenezer Money LLC. Software code licensed under FSL-1.1-ALv2; financial guides under CC BY-NC-ND 4.0.</p>
    </footer>
  </main>{extra_body_tail_html}
</body>
</html>
"""


def _build_compact_scenario_links_html(scenarios_meta: Sequence[Dict[str, Any]]) -> str:
    links_html_parts: List[str] = []
    for item in scenarios_meta:
        slug = str(item.get("slug") or "")
        esc_slug = html.escape(slug, quote=True)
        esc_title = html.escape(str(item.get("title") or slug))
        esc_badge = html.escape(str(item.get("stage_badge") or ""))
        esc_hh = html.escape(str(item.get("household_summary") or ""))
        esc_nw = html.escape(str(item.get("net_worth_summary") or ""))
        href_proj = (
            "/demo/#projections"
            if slug == PRIMARY_SCENARIO_SLUG
            else f"/demo/?scenario={esc_slug}#projections"
        )
        links_html_parts.append(
            f"""        <a class="static-doc-scenario-link" href="{href_proj}">
          <span class="static-doc-case-badge">{esc_badge}</span>
          <span class="static-doc-scenario-title">{esc_title} →</span>
          <span class="static-doc-scenario-sub">{esc_hh} · {esc_nw}</span>
        </a>"""
        )
    return "\n".join(links_html_parts)


def _render_standard_cta_html() -> str:
    esc_github = html.escape(GITHUB_REPO_URL, quote=True)
    return f"""      <div class="static-doc-download-actions">
        <a class="btn btn-primary" href="/demo/">Try Live Demo →</a>
        <a class="btn btn-primary" href="{esc_github}" target="_blank" rel="noopener noreferrer">Get Free on GitHub →</a>
        <a class="btn" href="/architecture/">Inspect Architecture &amp; Tests</a>
      </div>"""


def build_home_sections_html(
    scenarios_meta: Sequence[Dict[str, Any]],
    release_metrics: Optional[Dict[str, Any]] = None,
) -> str:
    if release_metrics is None:
        raise ValueError("release_metrics is required for build_home_sections_html")
    metrics = release_metrics
    cov = metrics["coverage_tiers"]
    esc_ver = html.escape(APP_VERSION, quote=True)
    esc_github = html.escape(GITHUB_REPO_URL, quote=True)
    scenario_links_html = _build_compact_scenario_links_html(scenarios_meta)
    hero_actions_html = _render_standard_cta_html()

    return f"""    <section class="static-doc-card" id="hero">
      <h1>Free, Self-Hosted, Local-First Personal Finance &amp; US Retirement Tax Software</h1>
      <p>Ebenezer Money Public Beta (v{esc_ver}) combines a local account register, portfolio backtester, and US retirement tax simulator in one offline-capable Python and SQLite app — published free on GitHub under the Fair Source <strong>FSL-1.1-ALv2</strong> license (not a cloud SaaS rental, no subscription). Run it privately on macOS, Windows, Linux, Docker, or Tailscale, backed by <strong>{metrics["test_count"]:,} automated tests</strong> — more test code than app code, with <strong>{cov["dp_and_tax"]}</strong> coverage on Roth conversion and tax math — so you can verify every number and safely customize your own copy.</p>
{hero_actions_html}
      <div class="static-hero-preview">
        <a class="static-hero-preview-link" href="/demo/#projections">
          <picture>
            <source srcset="/static/screenshots/projections-cone.webp" type="image/webp">
            <img src="/static/screenshots/projections-cone.png" alt="Ebenezer Money Projections tab showing a Time-to-FI accumulation projection cone crossing the Target FI threshold alongside a Monte Carlo years-to-FI distribution histogram" width="1320" height="710" fetchpriority="high" decoding="async">
          </picture>
          <div class="static-hero-preview-caption">
            <span><strong>Time-to-FI &amp; Tax Projections</strong> — Accumulation cone, years-to-FI distribution, plus retirement Roth, ACA &amp; IRMAA modeling</span>
            <span class="static-hero-preview-cta">Open Interactive Demo →</span>
          </div>
        </a>
      </div>
    </section>

    <section class="static-doc-stats-grid" id="stats-strip" aria-label="Verified codebase metrics">
      <article class="static-doc-stat-card">
        <span class="static-doc-stat-value">{metrics["test_count"]:,}</span>
        <span class="static-doc-stat-label">Automated Tests Included</span>
        <p class="static-doc-stat-detail">{metrics["test_lines"]:,} lines of checks across {metrics["test_files"]} test suites — more test code than app code.</p>
      </article>
      <article class="static-doc-stat-card">
        <span class="static-doc-stat-value">{cov["overall"]}</span>
        <span class="static-doc-stat-label">Code Test Coverage</span>
        <p class="static-doc-stat-detail">{cov["finance"]} across financial calculators · {cov["dp_and_tax"]} on Roth conversion &amp; tax math.</p>
      </article>
      <article class="static-doc-stat-card">
        <span class="static-doc-stat-value">$0</span>
        <span class="static-doc-stat-label">Free Fair Source</span>
        <p class="static-doc-stat-detail">Public GitHub repo under FSL-1.1-ALv2 (converting to Apache 2.0 after 2 years).</p>
      </article>
      <article class="static-doc-stat-card">
        <span class="static-doc-stat-value">0</span>
        <span class="static-doc-stat-label">Cloud Lock-In</span>
        <p class="static-doc-stat-detail">100% local SQLite files, Docker &amp; Tailscale ready, open JSON &amp; CSV exports.</p>
      </article>
    </section>

    <section class="static-hero-secondary-grid" id="app-previews" aria-label="Additional application screenshots">
      <a class="static-hero-preview-link" href="/demo/#portfolios">
        <picture>
          <source srcset="/static/screenshots/portfolios-backtest.webp" type="image/webp">
          <img src="/static/screenshots/portfolios-backtest.png" alt="Ebenezer Money Portfolios tab comparing historical strategy growth and underwater drawdowns against S&amp;P 500, Classic 60/40, Boglehead 3-Fund, and Permanent Portfolio benchmarks" width="1320" height="715" loading="lazy" decoding="async">
        </picture>
        <div class="static-hero-preview-caption">
          <span><strong>Portfolio Backtester</strong> — Growth &amp; drawdowns vs. benchmarks</span>
          <span class="static-hero-preview-cta">Explore Portfolios →</span>
        </div>
      </a>
      <a class="static-hero-preview-link" href="/demo/#accounts">
        <picture>
          <source srcset="/static/screenshots/accounts-register.webp" type="image/webp">
          <img src="/static/screenshots/accounts-register.png" alt="Ebenezer Money Accounts and Register tab listing investment, HSA, savings, and checking accounts with big-purchase reserve pacing and reconciliation actions" width="1320" height="715" loading="lazy" decoding="async">
        </picture>
        <div class="static-hero-preview-caption">
          <span><strong>Accounts &amp; Register</strong> — Local ledger, reconciliation &amp; imports</span>
          <span class="static-hero-preview-cta">Explore Accounts →</span>
        </div>
      </a>
    </section>

    <section class="static-doc-card" id="why-source">
      <h2>Why Run Local Fair Source Software Instead of Renting Cloud SaaS?</h2>
      <div tabindex="0" role="region" aria-labelledby="why-source-caption" class="static-doc-table-wrap">
        <table class="static-doc-table">
          <caption id="why-source-caption">Comparison of source-available Fair Source Ebenezer Money against cloud finance subscriptions and DIY spreadsheets</caption>
          <thead>
            <tr>
              <th scope="col">Capability</th>
              <th scope="col">Ebenezer Money (GitHub)</th>
              <th scope="col">Cloud SaaS ($150–$300/yr)</th>
              <th scope="col">DIY Spreadsheet / Script</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <th scope="row">Data Privacy &amp; Lock-In</th>
              <td data-label="Ebenezer Money (GitHub)">100% local SQLite + open JSON &amp; CSV</td>
              <td data-label="Cloud SaaS ($150–$300/yr)">Third-party cloud server &amp; bank credentials</td>
              <td data-label="DIY Spreadsheet / Script">Local, manual copy-paste imports</td>
            </tr>
            <tr>
              <th scope="row">Roth / ACA / IRMAA Solver</th>
              <td data-label="Ebenezer Money (GitHub)">Multi-year backward tax solver + US federal &amp; 50-state rules</td>
              <td data-label="Cloud SaaS ($150–$300/yr)">Closed heuristics behind paywalls</td>
              <td data-label="DIY Spreadsheet / Script">Forward-only rows &amp; <code>#REF!</code> loops</td>
            </tr>
            <tr>
              <th scope="row">5-Year Cost</th>
              <td data-label="Ebenezer Money (GitHub)">$0 free Fair Source (no subscription)</td>
              <td data-label="Cloud SaaS ($150–$300/yr)">$750–$1,500+ recurring, locked if canceled</td>
              <td data-label="DIY Spreadsheet / Script">Hundreds of maintenance hours</td>
            </tr>
            <tr>
              <th scope="row">Extensibility &amp; Inspection</th>
              <td data-label="Ebenezer Money (GitHub)">Readable Python + {metrics["skill_count"]} AI domain guides</td>
              <td data-label="Cloud SaaS ($150–$300/yr)">Zero code access; wait on vendor roadmap</td>
              <td data-label="DIY Spreadsheet / Script">Fragile formulas with no test suite</td>
            </tr>
            <tr>
              <th scope="row">Verification &amp; Upgrades</th>
              <td data-label="Ebenezer Money (GitHub)">{metrics["test_count"]:,} automated tests + clean Git pulls</td>
              <td data-label="Cloud SaaS ($150–$300/yr)">Unannounced UI or formula changes</td>
              <td data-label="DIY Spreadsheet / Script">Manual spot checks</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p class="static-doc-meta">Explore how it runs and compares: <a href="/self-hosted/">Self-Hosted Docker &amp; Offline SQLite</a> · <a href="/compare/">Compare vs. Quicken, Moneydance, Boldin, ProjectionLab &amp; Actual Budget</a> · <a href="/source-available/">Source-Available Fair Source Details</a>.</p>
    </section>

    <section class="static-doc-card static-doc-spotlight" id="dp-spotlight">
      <span class="static-doc-case-badge">Core Engine Spotlight · Multi-Year Tax Planning</span>
      <h2>Multi-Year Roth Conversion &amp; Tax Cliff Simulator</h2>
      <p>Row-by-row retirement spreadsheets calculate strictly forward from year 1 to year 36. They cannot see age-75 Required Minimum Distributions coming, trip over circular <code>#REF!</code> loops when Modified Adjusted Gross Income sets pre-65 ACA credits, and cannot search <code>20³⁵</code> path-dependent conversion combinations.</p>
      <p>Ebenezer Money solves the full lifetime plan backward from age 95 using dynamic programming (Two-Stage Bellman DP), then refines tax-cliff boundaries down to <code>$1,000</code> or <code>$250</code> steps. In a hypothetical Colorado benchmark — a married couple retiring at age 60 with <strong>$2.15M</strong> investable assets ($1.8M Traditional IRA + $350K taxable brokerage at 75% basis, $0 Roth), $105K/yr real spending, $72K/yr combined Social Security at age 67, 4.4% state tax, and a constant 5% real return through age 95 — compared against a zero-conversion spreadsheet:</p>
      <div class="static-doc-spotlight-metrics">
        <div class="static-doc-metric-pill"><strong>+$1,010,903</strong><span>Age-95 after-tax estate gain (+27.2%, 24% heir rate)</span></div>
        <div class="static-doc-metric-pill"><strong>$109,901</strong><span>Pre-65 ACA credits captured</span></div>
        <div class="static-doc-metric-pill"><strong>$0</strong><span>Lifetime Medicare IRMAA</span></div>
        <div class="static-doc-metric-pill"><strong>71.2% lower</strong><span>Peak forced RMDs ($61,591 vs. $213,761)</span></div>
      </div>
      <p class="static-doc-meta"><em>Same $2.15M benchmark against tighter baselines: <strong>+$798,158</strong> (+20.3%) ahead of a 1-year-at-a-time 22%-bracket-fill spreadsheet, <strong>+$100,032</strong> ahead of a 2-phase manual spreadsheet (10% pre-65, IRMAA cap 65+), and <strong>+$320,868</strong> higher own-lifetime spendable value when ignoring heir taxes. Educational math illustration only — not tax or financial advice.</em></p>
      <div class="static-doc-download-actions">
        <a class="btn btn-primary" href="/guides/why-spreadsheets-fail-at-roth-conversions/">Read the Full Bellman DP Guide →</a>
        <a class="btn" href="/retirement-tax-planner/">Retirement Tax &amp; Backtester</a>
        <a class="btn" href="/demo/?scenario=early_retiree_aca_bridge#projections">Explore ACA Bridge in Live Demo</a>
      </div>
    </section>

    <section class="static-doc-card" id="ai-customization">
      <h2>Extensible Python Codebase Ready for Git &amp; AI Coding Tools</h2>
      <p>Clone the public repository and inspect or adapt your personal build with Claude Code, Cursor, Codex, Antigravity, or a local LLM without guessing hidden rules:</p>
      <ol>
        <li><strong>Built-In Domain Guides:</strong> Project rules and {metrics["skill_count"]} focused engineering guides document the app's SQLite safety, accounting precision, and US tax rules for human and AI contributors alike.</li>
        <li><strong>Fast Multi-Core Verification:</strong> Run the included affected-test runner after any edit to check accounting, tax, and browser tests automatically across your CPU cores.</li>
        <li><strong>Clean Git Upgrades:</strong> Pull new releases straight from GitHub while automatic pre-migration database backups protect your local SQLite household files.</li>
      </ol>
      <p class="static-doc-meta">See <a href="/source-available/">Source-Available Fair Source Details</a> or <a href="/architecture/">Architecture</a>.</p>
    </section>

    <section class="static-doc-card" id="case-studies">
      <h2>Try the Live Demo Across All Five Life Stages</h2>
      <p>Jump straight into any pre-rendered household below to see dashboards adapt from early saving through RMDs and Inherited IRAs, or switch between all six anytime from the top-bar dropdown inside the <a href="/demo/">Live Demo</a>:</p>
      <div class="static-doc-scenario-grid">
{scenario_links_html}
      </div>
    </section>

    <section class="static-doc-card" id="whats-included">
      <h2>Everything Inside the Public GitHub Repository</h2>
      <ul>
        <li><strong>Complete Local Household App (Python &amp; SQLite):</strong> Unified multi-account register, Big Purchases sinking funds, 6 read-only statement importers (CSV/TSV, OFX/QFX, Quicken, Moneydance, SimpleFIN Bridge), empirical portfolio backtester, and {STATUTORY_TAX_MODEL_YEAR} US federal &amp; 50-state tax calculators (USD).</li>
        <li><strong>One-Time Setup, Click-to-Open Desktop Icon:</strong> Run a single setup command once to create a native macOS Applications icon, Windows Start Menu/Desktop shortcut, or Linux app launcher — with optional background start at login, zero OS security warnings, no terminal window needed day-to-day, and one-click Restart/Stop controls inside Settings.</li>
        <li><strong>Responsive 7-Tab Browser Interface:</strong> Interactive Plotly charts, customizable <strong>Market &amp; Holdings Today</strong> watchlist, <strong>Time to Financial Independence</strong> projection cones, Cash-Flow Sankey, 5 built-in accounting and tax <strong>Reports</strong> (including Capital Gains), and mobile/tablet access over Tailscale or home Wi-Fi.</li>
        <li><strong>Full Automated Verification Suite ({metrics["test_count"]:,} Tests):</strong> Comprehensive accounting, tax, and browser test suites ({cov["overall"]} code test coverage) running on every pull request via GitHub Actions CI.</li>
        <li><strong>Docker, Documentation &amp; {metrics["guide_count"]} Plain-English Guides:</strong> Ready-to-run Docker Compose setup, {metrics["docs_count"]} reference specs, {metrics["scenario_count"]} Stage 1–5 sample households, and all {metrics["guide_count"]} interactive guides offline (<a href="/guides/">read all {metrics["guide_count"]} free online</a>).</li>
      </ul>
      <p class="static-doc-meta">Looking for module counts, solver internals, and the subsystem test coverage matrix? <a href="/architecture/">Inspect the Architecture page</a>.</p>
    </section>

    <section class="static-doc-card static-doc-pricing-card" id="get-started">
      <span class="static-doc-case-badge">Free Fair Source (FSL-1.1-ALv2) · Public Beta (v{esc_ver})</span>
      <h2>Download From GitHub and Run Locally in Two Minutes</h2>
      <p>Ebenezer Money is free for personal, household, educational, and internal use under the <strong>Functional Source License, Version 1.1, ALv2 Future License (FSL-1.1-ALv2)</strong>, with each release automatically converting to Apache 2.0 two years after release. Tax schedules model <strong>U.S. federal and state rules in USD</strong>.</p>
      <p><strong>No Git or GitHub account needed:</strong> Open <a href="{esc_github}" target="_blank" rel="noopener noreferrer">GitHub</a>, click <strong><code>&lt;&gt; Code → Download ZIP</code></strong>, unzip it into a permanent folder (not <code>Downloads</code>), open a terminal there, and run <code>python3 scripts/install_launcher.py --setup</code> (<code>py -3 scripts\\install_launcher.py --setup</code> on Windows). Or clone with Git:</p>
      <pre class="static-doc-code"><code>git clone {esc_github}.git
cd ebenezer
python3 scripts/install_launcher.py --setup   # or: docker compose up -d --build</code></pre>
{hero_actions_html}
      <p class="static-doc-meta"><strong>Educational software only:</strong> Strictly local, read-only personal organization and mathematical simulation software — Ebenezer Money LLC provides zero financial, investment, legal, or tax advice, zero trade execution, and zero funds transfer. Always consult a qualified CPA, tax attorney, or fiduciary advisor before making financial or tax decisions (see <a href="/terms/">Terms &amp; License</a> and <a href="/disclaimer/">Disclaimer</a>).</p>
    </section>"""


def build_self_hosted_sections_html(
    release_metrics: Optional[Dict[str, Any]] = None,
) -> str:
    if release_metrics is None:
        raise ValueError("release_metrics is required for build_self_hosted_sections_html")
    metrics = release_metrics
    esc_ver = html.escape(APP_VERSION, quote=True)
    esc_github = html.escape(GITHUB_REPO_URL, quote=True)
    cta_html = _render_standard_cta_html()

    return f"""    <section class="static-doc-card" id="self-hosted-overview">
      <h1>Self-Hosted, Offline &amp; Local-First Personal Finance Software (Docker, Tailscale &amp; SQLite)</h1>
      <p>Ebenezer Money Public Beta (v{esc_ver}) is a free, local-first personal finance register, empirical portfolio backtester, and multi-year US retirement tax simulator designed to run entirely on hardware you own — with zero cloud accounts, zero tracking, and no subscription. Every account balance, split transaction, Average Cost lot, and tax assumption lives inside standard unencrypted SQLite files (<code>files/*.db</code>) on your laptop, desktop, or home server.</p>
{cta_html}
    </section>

    <section class="static-doc-card" id="deployment-modes">
      <h2>Deployment Options: Native Desktop, Docker Compose &amp; Tailscale Private VPN</h2>
      <ul>
        <li><strong>Native Desktop App Launcher (macOS, Windows, Linux — Python 3.12+):</strong> Open Ebenezer Money day-to-day from a real native app icon (<code>/Applications/Ebenezer Money.app</code> on macOS, Start Menu and optional Desktop shortcut on Windows, or Applications menu on Linux) with optional quiet background start at login, no open terminal window, and zero Gatekeeper or SmartScreen warnings because the launcher is built locally on your computer. It runs directly against your cloned Git folder with one-click <strong>Restart Server</strong> and <strong>Stop Server</strong> right inside Settings.</li>
        <li><strong>Direct Command-Line Launch (Isolated <code>.venv</code>):</strong> Prefer running straight from a terminal? Clone <code>{esc_github}</code>, create an isolated <code>.venv</code> with <code>python3 -m venv .venv</code>, install pinned dependencies from <code>requirements.lock</code>, and run <code>.venv/bin/python -m ebenezer</code>. By default, Ebenezer Money binds strictly to <code>127.0.0.1</code> (loopback) with an OS single-instance lock and automatic free-port fallback.</li>
        <li><strong>Source-Preserving Docker Compose (Home Server, NAS, Raspberry Pi):</strong> Deploy using the bundled two-stage <code>Dockerfile</code> and <code>docker-compose.yml</code> running as non-root user <code>ebenezer</code> (UID 1000) with <code>0700</code> permissions on <code>/data/files/*.db</code>.</li>
        <li><strong>Private Multi-Device Access Over Tailscale or Home LAN:</strong> Keep one authoritative SQLite database at home and reach the responsive 7-tab browser interface from a phone, tablet, or second laptop over a private <strong>Tailscale</strong> (<code>100.x.y.z</code>) network or home Wi-Fi — protected by an HMAC-SHA256 passcode session cookie, sliding-window brute-force throttling, and strict Content Security Policy with zero open router ports.</li>
      </ul>
      <h4>Download ZIP (No Git or GitHub Account Needed) or Clone &amp; Run Setup</h4>
      <p><strong>Without Git:</strong> Click <strong><code>&lt;&gt; Code → Download ZIP</code></strong> on <a href="{esc_github}" target="_blank" rel="noopener noreferrer">GitHub</a>, extract the folder to a permanent location outside <code>Downloads</code> (for example, <code>~/ebenezer</code> or <code>C:\\Users\\&lt;YourName&gt;\\ebenezer</code>), open Terminal / PowerShell in that folder, and run the one-time setup command below.</p>
      <pre class="static-doc-code"><code># Or clone with Git:
git clone {esc_github}.git
cd ebenezer

# macOS / Linux (Python 3.12+)
python3 scripts/install_launcher.py --setup

# Windows PowerShell (Python 3.12+)
py -3 scripts\\install_launcher.py --setup</code></pre>
    </section>

    <section class="static-doc-card" id="offline-and-imports">
      <h2>Air-Gapped Offline Mode &amp; Read-Only Bank Imports (OFX/QFX, CSV, SimpleFIN)</h2>
      <p>Your account registers, split reconciliation, cash-flow analytics, historical portfolio backtests, and retirement tax simulations execute 100% offline once installed. Setting <code>EBENEZER_OFFLINE_MARKET_DATA=1</code> disables outbound market-quote traffic completely at the network boundary.</p>
      <ul>
        <li><strong>Read-Only Statement Imports (Zero Bank Passwords Stored):</strong> Import <code>OFX</code>/<code>QFX</code> bank and brokerage files (including investment positions and transactions), <code>CSV</code>/<code>TSV</code> statements with automatic header fingerprinting (Fidelity, Charles Schwab, Vanguard, Citi, Bank of America, and generic CSV), multi-account <strong>Quicken</strong> CSV/TSV exports, and <strong>Moneydance</strong> JSON archives — all protected by deterministic SHA-256 duplicate fingerprints.</li>
        <li><strong>Optional SimpleFIN Bridge Sync:</strong> If you want automated read-only transaction pulls without handing credentials to a cloud aggregator app, paste a SimpleFIN access token in Settings so your local server connects directly over HTTPS with zero trade execution or funds-transfer permissions.</li>
        <li><strong>Settled End-of-Day Market Quotes:</strong> Optional quote refreshes pull settled NYSE daily closing prices (after 4:20 PM ET) and 13-week Treasury yields without transmitting personal balances or account identifiers.</li>
      </ul>
    </section>

    <section class="static-doc-card" id="data-portability">
      <h2>Zero Data Hostage Guarantee: Open SQLite, CSV &amp; JSON Exit Paths</h2>
      <p>Local-first personal finance means you never lose access to decades of household history:</p>
      <ul>
        <li><strong>Unencrypted Local SQLite (<code>files/*.db</code>):</strong> Query your accounts, transactions, splits, and price history directly with <code>sqlite3</code>, Python, R, or DB Browser for SQLite.</li>
        <li><strong>Itemized UTF-8 CSV Exports:</strong> Export split-aware 18-column <code>transactions.csv</code> (with transfer counterparts and running balances), full-household <code>positions.csv</code>, built-in accounting and Capital Gains report CSVs, and year-by-year <code>projections-schedule.csv</code>.</li>
        <li><strong>Lossless <code>ebenezer_backup_v1</code> JSON Archives:</strong> Create complete or account-selective JSON backups documented in <code>docs/BACKUP_JSON_SPEC.md</code>, paired with a zero-data AI converter script prompt in Settings for migrating to Monarch Money, YNAB, Actual Budget, Quicken Classic, or Beancount without pasting personal rows into any chatbot.</li>
      </ul>
    </section>

    <section class="static-doc-card" id="self-hosted-next">
      <h2>Explore Next</h2>
      <div class="static-doc-download-actions">
        <a class="btn btn-primary" href="/compare/">Compare vs. Quicken, Boldin &amp; Actual Budget →</a>
        <a class="btn" href="/source-available/">Fair Source &amp; Git Workflow</a>
        <a class="btn" href="/architecture/">Architecture &amp; {metrics["test_count"]:,} Tests</a>
        <a class="btn" href="{esc_github}" target="_blank" rel="noopener noreferrer">View Source on GitHub</a>
      </div>
    </section>"""


def build_compare_sections_html(
    release_metrics: Optional[Dict[str, Any]] = None,
) -> str:
    if release_metrics is None:
        raise ValueError("release_metrics is required for build_compare_sections_html")
    metrics = release_metrics
    cta_html = _render_standard_cta_html()

    return f"""    <section class="static-doc-card" id="compare-overview">
      <h1>Compare Local-First Personal Finance Software: Quicken, Moneydance, Boldin, ProjectionLab &amp; Open-Source Tools</h1>
      <p>Different personal finance tools solve different jobs. As of December 2026, cloud budgeting apps prioritize automated mobile bank aggregation, hosted retirement SaaS tools focus on long-range forecasting without a local checkbook register, and open-source self-hosted tools specialize in envelope budgeting or plain-text double-entry bookkeeping. This page summarizes durable, high-level architectural differences (as of December 2026) so you can decide which model fits your household.</p>
{cta_html}
    </section>

    <section class="static-doc-card" id="comparison-matrix">
      <h2>High-Level Architectural Matrix (As of December 2026)</h2>
      <div tabindex="0" role="region" aria-labelledby="compare-matrix-caption" class="static-doc-table-wrap">
        <table class="static-doc-table">
          <caption id="compare-matrix-caption">High-level architectural comparison across local-first, self-hosted, open-source, and cloud personal finance software as of December 2026</caption>
          <thead>
            <tr>
              <th scope="col">Software Category</th>
              <th scope="col">Data Storage</th>
              <th scope="col">Pricing &amp; License</th>
              <th scope="col">Source Access</th>
              <th scope="col">Primary Architectural Scope</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <th scope="row"><strong>Ebenezer Money (Public Beta)</strong></th>
              <td data-label="Data Storage">Local SQLite (macOS, Windows, Linux, Docker, Tailscale)</td>
              <td data-label="Pricing &amp; License">Free Fair Source (<code>FSL-1.1-ALv2</code> → Apache 2.0 after 2 yrs), no subscription</td>
              <td data-label="Source Access">Public GitHub Python &amp; JS repo + {metrics["test_count"]:,} automated tests</td>
              <td data-label="Primary Architectural Scope">Unified register (Quicken, Moneydance, OFX, CSV, SimpleFIN) + portfolio backtester + US tax &amp; Bellman DP simulator</td>
            </tr>
            <tr>
              <th scope="row">Cloud Budgeting &amp; Net-Worth SaaS (Quicken Simplifi, Monarch Money, YNAB)</th>
              <td data-label="Data Storage">Vendor cloud servers</td>
              <td data-label="Pricing &amp; License">Recurring monthly / annual SaaS subscription</td>
              <td data-label="Source Access">Closed-source hosted web &amp; mobile apps</td>
              <td data-label="Primary Architectural Scope">Automated cloud bank feeds, household collaboration, and monthly spending budgets</td>
            </tr>
            <tr>
              <th scope="row">Cloud Retirement Planners (Boldin, ProjectionLab)</th>
              <td data-label="Data Storage">Vendor cloud / browser SaaS</td>
              <td data-label="Pricing &amp; License">Recurring annual SaaS subscription</td>
              <td data-label="Source Access">Closed-source hosted web apps</td>
              <td data-label="Primary Architectural Scope">Long-range retirement and tax scenario forecasting without a local checkbook and split-transaction register</td>
            </tr>
            <tr>
              <th scope="row">Local Desktop Registers (Quicken Classic, Moneydance, GnuCash)</th>
              <td data-label="Data Storage">Local file (or optional vendor cloud sync)</td>
              <td data-label="Pricing &amp; License">Annual subscription (Quicken), paid binary license (Moneydance), or free GPL open source (GnuCash)</td>
              <td data-label="Source Access">Closed desktop binary (Quicken/Moneydance) or C/GTK codebase (GnuCash)</td>
              <td data-label="Primary Architectural Scope">Mature multi-account desktop accounting, reconciliation, and statement imports</td>
            </tr>
            <tr>
              <th scope="row">Open-Source Self-Hosted Budgeters (Actual Budget, Firefly III)</th>
              <td data-label="Data Storage">Self-hosted SQLite / Postgres / MySQL</td>
              <td data-label="Pricing &amp; License">Free open source</td>
              <td data-label="Source Access">Public GitHub open-source repositories</td>
              <td data-label="Primary Architectural Scope">Zero-based envelope budgeting (Actual Budget) and self-hosted multi-currency expense ledgers (Firefly III)</td>
            </tr>
            <tr>
              <th scope="row">Plain-Text Accounting (Beancount, hledger, Ledger)</th>
              <td data-label="Data Storage">Local plain-text ledger files + Git</td>
              <td data-label="Pricing &amp; License">Free open source</td>
              <td data-label="Source Access">Public open-source CLI &amp; Python/Haskell tools</td>
              <td data-label="Primary Architectural Scope">Strict double-entry audit trails in plain-text journals extensible via custom scripts</td>
            </tr>
            <tr>
              <th scope="row">Free DIY Retirement Spreadsheets (Bogleheads Retiree Portfolio Model)</th>
              <td data-label="Data Storage">Local Excel workbook (<code>.xlsm</code> with VBA macros)</td>
              <td data-label="Pricing &amp; License">Free community download</td>
              <td data-label="Source Access">Inspectable worksheet formulas &amp; macros; 0 automated unit or GUI tests</td>
              <td data-label="Primary Architectural Scope">40-year deterministic cash-flow &amp; manual 1-year-at-a-time bracket tables without a transaction register, taxable cost-basis ledger, or backward solver</td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>

    <section class="static-doc-card" id="quicken-alternative">
      <h2>Quicken Classic &amp; Simplifi Alternative (No Subscription, Local SQLite)</h2>
      <p>As of December 2026, Quicken Classic and Simplifi require recurring annual subscriptions. Households exploring Ebenezer Money usually want a free, local-first exit path where decades of transaction history stay readable offline without renewal gates:</p>
      <ul>
        <li><strong>Multi-Account Quicken CSV/TSV Migration:</strong> Built-in read-only importer previews accounts, pairs inter-account transfers across checking, credit card, and brokerage registers, and stamps SHA-256 fingerprints so re-imports never create duplicate rows (legacy <code>.QIF</code> is excluded due to ambiguous dates and missing IDs).</li>
        <li><strong>Open Local SQLite Ownership:</strong> Your database lives in unencrypted SQLite (<code>files/*.db</code>) with full UTF-8 CSV and documented JSON exports.</li>
      </ul>
    </section>

    <section class="static-doc-card" id="moneydance-gnucash-alternative">
      <h2>Moneydance &amp; GnuCash Complement or Alternative (Readable Python + Tailscale Browser Access)</h2>
      <p>Moneydance and GnuCash are long-standing local desktop registers (as of December 2026, Moneydance ships as a paid desktop binary and GnuCash as a free C/GTK desktop app). Households pairing or replacing them with Ebenezer Money typically look for inspectable Python source code, a responsive browser UI reachable across phones and tablets over private Tailscale VPN, and an integrated US retirement tax and ETF trend backtesting engine wired directly to register balances.</p>
      <p>For Moneydance users, Ebenezer Money includes a read-only JSON archive previewer and selective account importer that preserves verbatim <code>Parent: Subcategory</code> hierarchies.</p>
    </section>

    <section class="static-doc-card" id="boldin-projectionlab-alternative">
      <h2>Boldin &amp; ProjectionLab Alternative (Free Local Python &amp; SQLite Wired to Your Register)</h2>
      <p>As of December 2026, Boldin and ProjectionLab operate as hosted cloud subscriptions focused on interactive retirement forecasting without a local day-to-day bank and brokerage transaction register. Ebenezer Money takes a local-first architectural approach for DIY households who prefer running unencrypted Python and SQLite on their own machine:</p>
      <ul>
        <li><strong>Direct Register-to-Planner Wiring:</strong> Checking, taxable brokerage (with Average Cost basis), Traditional IRA/401(k), Roth IRA, and HSA balances — plus register mortgage interest, property taxes, charitable gifts, and medical outlays for Schedule A itemization — flow straight from your local SQLite register into the US tax simulator without re-typing account totals into a cloud form.</li>
        <li><strong>Algorithmic Contrast — Backward Bellman DP vs. Fixed Single-Bracket Sweeps:</strong> Across retirement planning tools and spreadsheets generally, a fixed single-bracket conversion sweep tests one uniform tax ceiling across every retirement year, whereas Two-Stage Bellman dynamic programming solves backward from the end of the plan so target conversion ceilings can shift across pre-65 ACA healthcare years, post-65 Medicare IRMAA windows, and age-73/75 Required Minimum Distribution phases.</li>
        <li><strong>Inspectable Math &amp; Local Tests:</strong> Every bracket, phaseout, and backward-induction step lives in readable Python modules (<code>tax_engine.py</code>, <code>state_tax_tables.py</code>, <code>dp_backward_optimizer.py</code>) verified by {metrics["test_count"]:,} automated tests on GitHub.</li>
      </ul>
    </section>

    <section class="static-doc-card" id="open-source-comparison">
      <h2>Actual Budget, Firefly III, Beancount &amp; hledger: Where Each Tool Fits Best</h2>
      <p>Open-source tools deserve direct credit: as of December 2026, if your primary goal is zero-based monthly envelope budgeting, <strong>Actual Budget</strong> is a great fit; if you need multi-currency self-hosted expense tracking, <strong>Firefly III</strong> is mature; if you prefer strict double-entry text journals in Git, <strong>Beancount</strong> and <strong>hledger</strong> excel.</p>
      <p>Ebenezer Money focuses on the intersection those projects leave open: a unified US household cash + investment register (with Average Cost basis, TWR/XIRR, wash-sale cooling-off flags, built-in Capital Gains and tax-prep reports, and Big Purchases sinking funds), historical ETF/bond trend backtesting, and a US federal/state retirement tax simulator in one local Python codebase.</p>
    </section>

    <section class="static-doc-card" id="diy-spreadsheets-bogleheads-rpm">
      <h2>Free DIY Retirement Spreadsheets &amp; Bogleheads Retiree Portfolio Model (RPM)</h2>
      <p>Community-built Excel workbooks such as the <strong>Bogleheads Retiree Portfolio Model (RPM)</strong> deserve real credit for giving DIY index investors a free offline spreadsheet to sketch retirement cash flows. As of December 2026, volunteer spreadsheets and Ebenezer Money take two distinct engineering approaches:</p>
      <ul>
        <li><strong>1-Year-at-a-Time Manual Sheets vs. Register-Wired Backward Solver:</strong> Community retirement spreadsheets evaluate one year at a time using manual bracket inputs, without a day-to-day transaction register, a taxable brokerage cost-basis ledger, or pre-65 Affordable Care Act (ACA) subsidy dollar calculations. Ebenezer Money wires your local SQLite cash and brokerage cost-basis register directly into a multi-year backward dynamic-programming solver across federal and 50-state brackets, ACA 400% FPL cliffs, 2-year Medicare IRMAA lookbacks, and age-73/75 Required Minimum Distributions.</li>
        <li><strong>Automated Software Verification vs. Untested Worksheet Formulas:</strong> A 16-tab, 40-column macro workbook ships with zero automated unit or UI tests, leaving multi-column worksheet formulas exposed whenever annual tax rules change. Ebenezer Money includes <strong>{metrics["test_lines"]:,} lines of automated test code</strong> (exceeding its {metrics["app_py_lines"]:,} lines of Python application code) across <strong>{metrics["test_count"]:,} automated function and headless Chrome GUI tests</strong>, maintaining <strong>{metrics["coverage_tiers"]["dp_and_tax"]}</strong> code test coverage on the tax and dynamic-programming engine.</li>
      </ul>
      <div class="static-doc-download-actions">
        <a class="btn" href="/guides/why-spreadsheets-fail-at-roth-conversions/">Read the Spreadsheet &amp; RPM v26.2 Case Study →</a>
      </div>
    </section>

    <section class="static-doc-card" id="compare-next">
      <h2>Explore Next</h2>
      <div class="static-doc-download-actions">
        <a class="btn btn-primary" href="/demo/">Explore All 6 Households in Live Demo →</a>
        <a class="btn" href="/self-hosted/">Self-Hosted Desktop, Docker &amp; Offline Setup</a>
        <a class="btn" href="/retirement-tax-planner/">Retirement Tax &amp; Backtester</a>
        <a class="btn" href="/source-available/">Fair Source FSL-1.1-ALv2 Details</a>
      </div>
      <p class="static-doc-meta"><em>All third-party product, company, and index names are trademarks of their respective owners; Ebenezer Money LLC is independent and not affiliated with or endorsed by them.</em></p>
    </section>"""


def build_source_available_sections_html(
    release_metrics: Optional[Dict[str, Any]] = None,
) -> str:
    if release_metrics is None:
        raise ValueError("release_metrics is required for build_source_available_sections_html")
    metrics = release_metrics
    cov = metrics["coverage_tiers"]
    esc_ver = html.escape(APP_VERSION, quote=True)
    esc_github = html.escape(GITHUB_REPO_URL, quote=True)
    cta_html = _render_standard_cta_html()

    return f"""    <section class="static-doc-card" id="source-available-overview">
      <h1>Source-Available Fair Source Personal Finance — Free Python &amp; SQLite on GitHub</h1>
      <p>Ebenezer Money Public Beta (v{esc_ver}) ships free on GitHub (<a href="{esc_github}" target="_blank" rel="noopener noreferrer"><code>ebenezermoneyllc/ebenezer</code></a>) as readable 64-bit Python ({metrics["app_py_files"]} modules, {metrics["app_py_lines"]:,} lines) and zero-build vanilla JavaScript ({metrics["js_files"]} modules, {metrics["js_lines"]:,} lines) under the Fair Source <strong>Functional Source License, Version 1.1, ALv2 Future License (FSL-1.1-ALv2)</strong> — with no subscription and automatic conversion of each release to Apache 2.0 after two years.</p>
{cta_html}
    </section>

    <section class="static-doc-card" id="why-source-available">
      <h2>How the Fair Source FSL-1.1-ALv2 License Works</h2>
      <ul>
        <li><strong>Free for Personal, Household, Educational &amp; Internal Use:</strong> Clone, inspect, run locally across macOS, Windows, Linux, Docker, NAS, or Tailscale hardware, modify for your own household, and share bug fixes or non-competing forks free of charge.</li>
        <li><strong>Two-Year Competing Use Restriction → Apache 2.0 Open Source:</strong> During a release's first two years, third parties may not wrap the code into a competing commercial product or hosted service. On the second anniversary of each release, that release automatically converts to the permissive <strong>Apache License, Version 2.0</strong>.</li>
        <li><strong>Trademarks &amp; Permissive Dependency Tree:</strong> The <strong>Ebenezer Money</strong> name and projection-cone brand marks remain reserved under <code>TRADEMARKS.md</code> so public forks rebrand cleanly. All {metrics["pinned_package_count"]} pinned runtime packages in <code>requirements.lock</code> use permissive licenses audited in <code>docs/THIRD_PARTY_LICENSES.md</code> with zero GPL, AGPL, LGPL, or SSPL dependencies.</li>
        <li><strong>Editorial Financial Guides (<code>CC BY-NC-ND 4.0</code>):</strong> Software code is governed by <code>FSL-1.1-ALv2</code>, while the {metrics["guide_count"]} written financial guides in <code>ebenezer/data/guides/*</code> are licensed separately under <strong>Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 (<code>CC BY-NC-ND 4.0</code>)</strong> — free to read locally and share unmodified non-commercially with attribution, without converting to Apache 2.0 for commercial republication.</li>
      </ul>
    </section>

    <section class="static-doc-card" id="ai-coding-kit">
      <h2>Structured for Clean Git Forks &amp; AI Coding Assistants</h2>
      <p>Modifying financial software safely requires clear invariants and automated regression checks. The public repository includes the same guardrails and test runner used to build Ebenezer Money:</p>
      <ol>
        <li><strong>Domain Engineering Guides (<code>.agents/AGENTS.md</code>):</strong> Repository rules and {metrics["skill_count"]} domain skills under <code>.agents/skills/*/SKILL.md</code> document SQLite write locking, 64-bit financial precision, US tax rules, and visual tokens for Claude Code, Cursor, Codex, Antigravity, and human contributors.</li>
        <li><strong>Declarative Built-In Reports Architecture:</strong> All 5 built-in reports (Spending by Category, Cash Flow by Period, Payee Summary, Tax Deductions &amp; Contributions, and Capital Gains in <code>ebenezer/reports/builtin/</code>) follow a single typed contract documented in <code>docs/CUSTOM_REPORTS_SPEC.md</code>.</li>
        <li><strong>Fast Verification Across {metrics["test_count"]:,} Automated Tests:</strong> The repository ships {metrics["test_files"]} test modules ({cov["overall"]} overall code test coverage; {cov["dp_and_tax"]} on Bellman DP and tax engines), GitHub Actions CI (<code>.github/workflows/ci.yml</code>), and <code>scripts/run_affected_tests.py</code> for AST-selected multi-core local runs.</li>
      </ol>
    </section>

    <section class="static-doc-card" id="git-upgrades">
      <h2>Straightforward <code>git pull</code> Upgrades &amp; Pre-Migration SQLite Backups</h2>
      <ul>
        <li><strong>Standard Git Workflow:</strong> Upgrade anytime with <code>git pull</code> inside your cloned repository (and click <strong>Restart Server</strong> in Settings if using the local desktop app icon, or run <code>docker compose up -d --build</code> under Docker).</li>
        <li><strong>Automatic SQLite Safety Snapshots:</strong> Whenever a post-launch release updates the SQLite schema, <code>init_database()</code> writes an atomic <code>&lt;datafile&gt;.db.bak.&lt;prior_version&gt;</code> backup before applying migrations so your household ledger stays protected.</li>
        <li><strong>Future-Year IRS &amp; State Tax Updates:</strong> Federal brackets, standard deductions, 50-state tax tables, ACA poverty-level schedules, and Medicare IRMAA tiers live in readable Python modules (<code>ebenezer/config.py</code>, <code>ebenezer/finance/tax_engine.py</code>, <code>ebenezer/finance/state_tax_tables.py</code>) you can inspect and update forever.</li>
      </ul>
    </section>

    <section class="static-doc-card" id="source-available-next">
      <h2>Explore Next</h2>
      <div class="static-doc-download-actions">
        <a class="btn btn-primary" href="{esc_github}" target="_blank" rel="noopener noreferrer">Clone on GitHub →</a>
        <a class="btn" href="/architecture/">Inspect Architecture &amp; Coverage Matrix</a>
        <a class="btn" href="/terms/">Read Full Terms &amp; FSL-1.1-ALv2 Summary</a>
      </div>
    </section>"""


def build_retirement_tax_sections_html(
    scenarios_meta: Sequence[Dict[str, Any]],
    release_metrics: Optional[Dict[str, Any]] = None,
) -> str:
    del scenarios_meta
    if release_metrics is None:
        raise ValueError("release_metrics is required for build_retirement_tax_sections_html")
    metrics = release_metrics
    cov = metrics["coverage_tiers"]
    cta_html = _render_standard_cta_html()

    return f"""    <section class="static-doc-card" id="retirement-tax-overview">
      <h1>Local US Retirement Tax, Roth Conversion &amp; Portfolio Backtesting Software</h1>
      <p>Most self-hosted personal finance tools stop at transaction tracking, while dedicated retirement tax planners require recurring cloud subscriptions and manual balance re-entry. Ebenezer Money wires your local SQLite household register directly into {metrics["finance_py_files"]} built-in 64-bit Python financial, portfolio backtesting, and US tax simulation modules ({cov["dp_and_tax"]} code test coverage on Bellman DP and tax rules).</p>
{cta_html}
    </section>

    <section class="static-doc-card" id="tax-rules-2026">
      <h2>{STATUTORY_TAX_MODEL_YEAR} US Federal &amp; 50-State Retirement Tax Rules Modeled Locally</h2>
      <ul>
        <li><strong>{STATUTORY_TAX_MODEL_YEAR} OBBBA Federal Brackets, Schedule A + $40,000 SALT &amp; Senior Bonus:</strong> Models {STATUTORY_TAX_MODEL_YEAR} progressive federal brackets, <code>max(standard, itemized)</code> deductions with the P.L. 119-21 §70120 <code>$40,000</code> SALT cap (<code>$40,400</code> in 2026, 30% phase-down above <code>$500k</code> indexed, optional post-2029 extension) fed directly from register mortgage interest (prorated to the <code>$750k</code> IRC §163(h)(3) cap), property taxes, charity, and medical outlays (7.5% AGI floor), plus the additive age-65+ <code>$6,000</code> Senior Bonus deduction across all four filing statuses.</li>
        <li><strong>50-State + DC Progressive Brackets, Planned Relocation, LTCG &amp; NIIT:</strong> Evaluates {STATUTORY_TAX_MODEL_YEAR} progressive brackets across all 50 states plus DC (including WA capital-gains tiers, MA millionaire surtax, 8 zero-tax states, state retirement/SS exemptions, additive local tax rates, and planned retirement state moves), stacks long-term capital gains and empirical Taxable equity qualified dividends above ordinary income, applies the <code>3.8%</code> NIIT, and computes IRC §86 Social Security taxation.</li>
        <li><strong>Pre-65 ACA §36B Cliffs, Constant-Risk Tax Location, HSA &amp; 2-Year IRMAA:</strong> Shelters ordinary-income bonds inside Traditional accounts while holding growth stocks in Roth and Taxable accounts with zero household risk drift, counts empirical Taxable stock dividends and spilled bond interest toward the <code>138%–400%</code> FPL ACA cliff and 2-year Medicare Part B/D IRMAA lookbacks, and applies a dedicated HSA medical-first sub-ledger (IRC §223(f)).</li>
        <li><strong>Pre-60 5-Year Ladders, SECURE 2.0 RMDs, Rule 72(t) SEPP, 10-Year Inherited IRAs &amp; 40% Estate Tax:</strong> Models pre-age-60 5-year Roth conversion ladders (IRC §408A(d)(3)(F) 5-year cash runway check and oldest-first seasoning rules), non-aggregated 401(k) vs. IRA RMDs (including IRS Joint Life Table II for spouses <code>&gt; 10</code> years younger), Rule 72(t) SEPP, 10-year Inherited IRA schedules, MFJ-to-Single survivor transitions, and the <code>40%</code> IRC §2001/§691(c) federal estate tax above <code>$15M</code> Single / <code>$30M</code> MFJ.</li>
      </ul>
    </section>

    <section class="static-doc-card static-doc-spotlight" id="bellman-dp-engine">
      <span class="static-doc-case-badge">Backward Dynamic Programming · Adaptive Monte Carlo</span>
      <h2>Two-Stage Bellman DP Roth Conversion Simulator</h2>
      <p>Forward-only spreadsheets and single-bracket sweep planners cannot hold MAGI inside ACA limits before age 65 and step up afterward, and they break on circular <code>#REF!</code> healthcare loops. Ebenezer Money solves the full lifetime backward from age 95 in vectorized 64-bit NumPy across Traditional, Roth, Taxable, and Beneficiary IRA balances (including pre-60 ladders and low-income working years), refines each year's cliff edges to <code>$1,000</code> (Standard) or <code>$250</code> (High-Precision), and adapts conversions each year during market downturns across Monte Carlo paths so bear markets can convert more discounted shares.</p>
      <div class="static-doc-download-actions">
        <a class="btn btn-primary" href="/guides/why-spreadsheets-fail-at-roth-conversions/">Why Spreadsheets Fail at Roth Conversions →</a>
        <a class="btn" href="/guides/early-retirement-aca-healthcare-planning/">Early Retirement ACA Planning</a>
        <a class="btn" href="/guides/roth-vs-traditional-ira-part-1-marginal-vs-effective-tax/">Roth vs. Traditional IRA (Part 1)</a>
        <a class="btn" href="/guides/roth-vs-traditional-ira-part-2-full-lifetime-plan/">Full-Lifetime Roth Plan (Part 2)</a>
      </div>
    </section>

    <section class="static-doc-card" id="portfolio-backtesting-and-cashflow">
      <h2>Local Portfolio Tracker, Empirical Backtester &amp; Cash-Flow Planning</h2>
      <ul>
        <li><strong>Actual Returns &amp; Tax-Aware Position Ledger:</strong> Computes live Time-Weighted Return (TWR), Money-Weighted Return (XIRR), Average Cost basis, allocation drift, and 30-day wash-sale cooling-off flags directly from your unified SQLite register.</li>
        <li><strong>Next-Day Open (<code>t + 1</code>) Trend Rule Backtesting:</strong> Compares Buy &amp; Hold allocations against 50/200-Day Moving Average (MA), Single Moving Average (SMA), and Multi-Moving Average (MMA) trend rules sliced strictly to common empirical date overlaps — never synthetic pre-inception fills.</li>
        <li><strong>Monte Carlo Projection Cones &amp; Time to Financial Independence:</strong> Visualizes 500-path 10th–90th percentile wealth bands, flexible guardrails, and Sequence of Returns Risk stress shocks in today's real purchasing power or future nominal dollars.</li>
        <li><strong>Big Purchases Sinking Funds &amp; Conserved Cash-Flow Sankey:</strong> Separates recurring living expenses from irregular big-ticket replacements (roofs, vehicles, appliances) with pro-rata sinking-fund reserves, monthly checking-cushion metrics, and conserved Cash-Flow Sankey diagrams.</li>
      </ul>
      <div class="static-doc-download-actions">
        <a class="btn" href="/guides/static-4-percent-vs-flexible-guardrails/">Static 4% vs. Flexible Guardrails</a>
        <a class="btn" href="/guides/defending-savings-against-severe-downturns/">Trend Rules &amp; Severe Downturns</a>
      </div>
    </section>

    <section class="static-doc-card" id="live-tax-scenarios">
      <h2>Try Retirement Tax Scenarios in the Live Demo</h2>
      <div class="static-doc-download-actions">
        <a class="btn btn-primary" href="/demo/?scenario=early_retiree_aca_bridge#projections">Explore ACA Bridge in Live Demo →</a>
        <a class="btn" href="/demo/?scenario=medicare_conversion_window#projections">Medicare Conversion Window</a>
        <a class="btn" href="/demo/?scenario=rmd_and_inherited_ira#projections">RMDs &amp; Inherited IRA</a>
        <a class="btn" href="/demo/">All 6 Households in Live Demo</a>
      </div>
    </section>"""


def build_architecture_sections_html(
    scenarios_meta: Sequence[Dict[str, Any]],
    release_metrics: Optional[Dict[str, Any]] = None,
) -> str:
    del scenarios_meta
    if release_metrics is None:
        raise ValueError("release_metrics is required for build_architecture_sections_html")
    metrics = release_metrics
    cov = metrics["coverage_tiers"]
    esc_ver = html.escape(APP_VERSION, quote=True)
    esc_github = html.escape(GITHUB_REPO_URL, quote=True)
    overview_cta_html = f"""
      <div class="static-doc-download-actions">
        <a class="btn btn-primary" href="{esc_github}" target="_blank" rel="noopener noreferrer">Get Free on GitHub →</a>
        <a class="btn" href="/demo/">Try Live Demo →</a>
      </div>"""

    return f"""    <section class="static-doc-card" id="overview">
      <h1>Ebenezer Money Public Beta (v{esc_ver}) — Self-Hosted Architecture, Bellman DP &amp; Extensible Test Suite</h1>
      <p>Ebenezer Money is a 100% self-contained, offline-capable, self-hosted and local-first Python and SQLite personal finance codebase published free on GitHub under <strong>FSL-1.1-ALv2</strong> (no subscription). Designed to be read, audited, tested, and extended across macOS, Windows, Linux, Docker, or a home server over Tailscale, it pairs a single-worker FastAPI + SQLite WAL household register with a decoupled, stateless 64-bit Python and NumPy simulation library (<code>ebenezer/finance/*</code>) and a zero-build vanilla JavaScript frontend.</p>
      <ul>
        <li><strong>Python Backend:</strong> {metrics["app_py_files"]} modules totaling {metrics["app_py_lines"]:,} lines (including {metrics["finance_py_files"]} modules / {metrics["finance_py_lines"]:,} lines in <code>ebenezer/finance/</code> and {metrics["db_py_files"]} modules / {metrics["db_py_lines"]:,} lines in <code>ebenezer/db/</code>).</li>
        <li><strong>Browser UI:</strong> {metrics["js_files"]} zero-build JavaScript modules ({metrics["js_lines"]:,} lines) plus a single token-driven stylesheet and vendored Plotly charts — zero Node build chain or npm bundler required.</li>
        <li><strong>Dependency Closure:</strong> {metrics["pinned_package_count"]} pinned permissive packages in <code>requirements.lock</code> (zero GPL/AGPL/LGPL/SSPL dependencies; full license ledger in <code>docs/THIRD_PARTY_LICENSES.md</code>).</li>
      </ul>{overview_cta_html}
    </section>

    <section class="static-doc-card static-doc-spotlight" id="dp-simulator">
      <span class="static-doc-case-badge">Numerical Architecture · Backward Dynamic Programming</span>
      <h2>Two-Stage Bellman DP &amp; Closed-Loop Stochastic Simulator</h2>
      <p>Multi-decade retirement tax modeling breaks 1-year-at-a-time rules and fixed bracket sweeps because current-year Roth conversions shift future Required Minimum Distributions, pre-65 ACA §36B 400% FPL subsidy eligibility, 50-state SALT itemization, and two-year Medicare IRMAA lookbacks simultaneously. Ebenezer Money models this end-to-end across dedicated dynamic programming, tax-location, and stochastic modules (<code>dp_*.py</code>, <code>state_tax_tables.py</code>, <code>asset_location.py</code>, <code>stochastic_tax_engine.py</code>):</p>
      <ul>
        <li><strong>Stage 1 — Vectorized Backward Induction (<code>dp_stage1_tensor.py</code> &amp; <code>dp_beneficiary_window.py</code>):</strong> Builds tight reachable state envelopes quantized to <code>$250k</code> across <code>3D</code> (Traditional, Roth, Taxable) or <code>4D</code> (+ Beneficiary IRA) balance grids — including pre-60 <code>B_5yr</code> conversion-ladder gates, working-year conversions, 50-state bracket knees, and Constant-Risk Household Tax Location — in vectorized 64-bit NumPy with sticky Stage-1 tensor caching.</li>
        <li><strong>Stage 2 — Forward Cliff Refinement, Form 8606 FIFO &amp; HSA Sub-Ledger:</strong> Re-solves each year along the backward value surface at <code>$1,000</code> (Standard) or <code>$250</code> (High-Precision) conversion steps plus exact federal and state cliff edges (138%/200%/400% FPL, state knees, SALT phaseouts, and IRMAA Tier 1–5), tracking exact 5-year FIFO conversion vintages and medical-first HSA offsets.</li>
        <li><strong>Closed-Loop Monte Carlo Replay &amp; Accounting Oracle (<code>stochastic_tax_engine.py</code>, <code>verify_trajectory_invariants</code>):</strong> Queries cached 3D/4D policy surfaces closed-loop at each Monte Carlo path's realized balances to adapt conversions during bear-market drawdowns, while verifying dollar-for-dollar cash conservation, non-negative balances, and cost-basis bounds on every path.</li>
      </ul>
      <div class="static-doc-download-actions">
        <a class="btn btn-primary" href="/guides/why-spreadsheets-fail-at-roth-conversions/">Read the Full Bellman DP Guide →</a>
        <a class="btn" href="/retirement-tax-planner/">Retirement Tax Overview</a>
        <a class="btn" href="/demo/?scenario=early_retiree_aca_bridge#projections">Inspect Live ACA Bridge Plan</a>
      </div>
    </section>

    <section class="static-doc-card" id="verification">
      <h2>Verification &amp; Code Test Coverage Matrix</h2>
      <p>The public GitHub repository includes {metrics["test_count"]:,} automated tests across {metrics["test_files"]} test files ({metrics["test_lines"]:,} lines — including {metrics["e2e_files"]} headless Chrome CDP end-to-end suites), free public GitHub Actions CI (<code>.github/workflows/ci.yml</code>), and <code>scripts/run_affected_tests.py</code> for fast AST-selected multi-core runs. Code test coverage (Python statement coverage) below was measured across all non-E2E suites with <code>pytest --cov=ebenezer</code> (rounded to durable integer floor tiers):</p>
      <div tabindex="0" role="region" aria-labelledby="coverage-matrix-caption" class="static-doc-table-wrap">
        <table class="static-doc-table">
          <caption id="coverage-matrix-caption">Public repository subsystem code test coverage tiers and verification scope</caption>
          <thead>
            <tr>
              <th scope="col">Subsystem</th>
              <th scope="col">Code Test Coverage</th>
              <th scope="col">Scope &amp; Oracles</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <th scope="row">Overall Python Package (<code>ebenezer/**/*.py</code>)</th>
              <td class="num-col" data-label="Code Test Coverage"><strong>{cov["overall"]}</strong></td>
              <td data-label="Scope &amp; Oracles">{metrics["app_py_files"]} modules ({metrics["app_py_lines"]:,} lines) across ledger, API, importers, reports, and finance</td>
            </tr>
            <tr>
              <th scope="row">Financial, Tax &amp; Simulation Engines (<code>ebenezer/finance/*</code>)</th>
              <td class="num-col" data-label="Code Test Coverage"><strong>{cov["finance"]}</strong></td>
              <td data-label="Scope &amp; Oracles">{metrics["finance_py_files"]} modules covering backtests, Monte Carlo cones, RMDs, SEPP, and taxes</td>
            </tr>
            <tr>
              <th scope="row">Two-Stage Bellman DP &amp; Tax Engine (<code>dp_*</code>, <code>tax_engine.py</code>, <code>state_tax_tables.py</code>, <code>asset_location.py</code>)</th>
              <td class="num-col" data-label="Code Test Coverage"><strong>{cov["dp_and_tax"]}</strong></td>
              <td data-label="Scope &amp; Oracles">Scalar/tensor parity, 50-state brackets, Schedule A SALT, ACA/IRMAA cliffs, pre-60 ladders, closed-loop MC</td>
            </tr>
            <tr>
              <th scope="row">FastAPI, Snapshots &amp; SQLite WAL Ledger (<code>ebenezer/db/*</code>)</th>
              <td class="num-col" data-label="Code Test Coverage"><strong>{cov["api_and_db"]}</strong></td>
              <td data-label="Scope &amp; Oracles">{metrics["db_py_files"]} DB modules, optimistic <code>version</code> locking, 4-mode backup round-trips</td>
            </tr>
            <tr>
              <th scope="row">Read-Only Statement Importers</th>
              <td class="num-col" data-label="Code Test Coverage"><strong>{cov["importers"]}</strong></td>
              <td data-label="Scope &amp; Oracles">CSV/TSV, OFX/QFX, Quicken, Moneydance, SimpleFIN Bridge, SHA-256 deduplication</td>
            </tr>
            <tr>
              <th scope="row">Headless Chrome CDP End-to-End Suites</th>
              <td class="num-col" data-label="Code Test Coverage"><strong>{metrics["e2e_files"]} suites</strong></td>
              <td data-label="Scope &amp; Oracles">Responsive layout (375px–1440px), zero console errors, interactive dialogs &amp; charts</td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>

    <section class="static-doc-card" id="ai-and-upgrades">
      <h2>Extensible Architecture, Domain Guides &amp; Safe Schema Upgrades</h2>
      <ul>
        <li><strong>Domain Engineering Guides (<code>.agents/AGENTS.md</code>):</strong> Ships with {metrics["skill_count"]} focused domain skills under <code>.agents/skills/*/SKILL.md</code> plus {metrics["docs_count"]} reference specifications in <code>docs/*.md</code> covering SQLite concurrency, CSV/backup schemas, declarative built-in reports, and visual tokens.</li>
        <li><strong>Declarative Built-In Reports (<code>ebenezer/reports/</code>):</strong> Serves 5 built-in accounting and tax reports backed by SQLite view <code>v_cashflow_entries</code>, unified <code>category_rules</code> tax attribution, and chronological lot replay in <code>capital_gains.py</code>.</li>
        <li><strong>Clean <code>git pull</code> Upgrades &amp; Pre-Migration Backups:</strong> Starts from a clean <code>0.10.0</code> public schema baseline while preserving automatic <code>.bak.&lt;prior_version&gt;</code> SQLite backups inside <code>init_database()</code> for all post-launch migrations.</li>
      </ul>
      <p class="static-doc-meta">See <a href="/source-available/">Source-Available Fair Source Details</a> and <a href="{esc_github}/blob/main/CONTRIBUTING.md" target="_blank" rel="noopener noreferrer">CONTRIBUTING.md</a> for contributor guidelines.</p>
    </section>

    <section class="static-doc-card" id="core-subsystems">
      <h2>Core Accounting, Portfolio &amp; Tax Subsystems</h2>
      <ul>
        <li><strong>Single-Register SQLite WAL Ledger &amp; Statement Reconciliation:</strong> Tracks 10 account types with multi-leg split entries, paired transfers, Average Cost basis, 30-day wash-sale cooling-off flags, statement reconciliation, and 6 read-only import adapters with SHA-256 duplicate protection.</li>
        <li><strong>Portfolio Backtesting &amp; Actual Account Returns:</strong> Compares Buy &amp; Hold sleeves against Next-Day Open (<code>t + 1</code>) 50/200-Day Moving Average (MA), Single Moving Average (SMA), and Multi-Moving Average (MMA) trend rules sliced strictly to common empirical date windows alongside actual TWR and XIRR.</li>
        <li><strong>{STATUTORY_TAX_MODEL_YEAR} Federal &amp; 50-State Tax Engine:</strong> Models {STATUTORY_TAX_MODEL_YEAR} OBBBA brackets, pure-register Schedule A with the $40,000 SALT cap and additive age-65+ $6,000 Senior Bonus, 50-state + DC progressive brackets and planned relocation, Constant-Risk Household Tax Location with empirical Taxable stock dividends, LTCG stacking, 3.8% NIIT, IRC §86 Social Security, pre-65 ACA §36B subsidies, two-year Medicare IRMAA, pre-60 5-year conversion ladders, HSA medical-first offsets, Rule 72(t) SEPP, SECURE 2.0 RMDs (Table III &amp; Joint Life Table II), 4D 10-year Inherited IRAs, and 40% IRC §2001/§691(c) federal estate tax.</li>
      </ul>{overview_cta_html}
    </section>"""


def build_faq_sections_html(
    release_metrics: Optional[Dict[str, Any]] = None,
) -> str:
    if release_metrics is None:
        raise ValueError("release_metrics is required for build_faq_sections_html")
    metrics = release_metrics
    esc_ver = html.escape(APP_VERSION, quote=True)
    esc_github = html.escape(GITHUB_REPO_URL, quote=True)
    cta_html = _render_standard_cta_html()

    return f"""    <section class="static-doc-card" id="pricing-and-license">
      <h1>Frequently Asked Questions — Free Fair Source Personal Finance &amp; Self-Hosted Setup</h1>
      <h2>Free Fair Source (FSL-1.1-ALv2) License, GitHub Access &amp; US Tax Scope</h2>
      <h3>Is Ebenezer Money completely free to download and run?</h3>
      <p>Yes. Ebenezer Money Public Beta (v{esc_ver}) is free to clone, inspect, run locally, and modify from <a href="{esc_github}" target="_blank" rel="noopener noreferrer"><code>github.com/ebenezermoneyllc/ebenezer</code></a> with zero recurring subscription, zero cloud account, and zero paid feature tiers. You receive the full Python and vanilla JavaScript source code ({metrics["app_py_files"]} Python modules, {metrics["js_files"]} JS modules, {metrics["test_count"]:,} automated tests, Docker Compose setup, and all {metrics["guide_count"]} guides).</p>
      <h3>How does the Fair Source FSL-1.1-ALv2 license differ from MIT or GPL?</h3>
      <p>Ebenezer Money is published by <strong>Ebenezer Money LLC</strong> (a Colorado limited liability company) under the <strong>Functional Source License, Version 1.1, ALv2 Future License (FSL-1.1-ALv2)</strong>. You can use, modify, and redistribute the software for any Permitted Purpose — including personal and household finance, internal use, non-commercial education, and research — while third parties cannot offer it as a competing commercial product or hosted service. Two years after each release is published, that software release automatically converts to the permissive <strong>Apache License, Version 2.0</strong>, while the {metrics["guide_count"]} written financial guides in <code>ebenezer/data/guides/*</code> remain licensed separately under <code>CC BY-NC-ND 4.0</code> for non-commercial reading and sharing (see <a href="/terms/">Terms &amp; License</a> and <a href="/source-available/">Fair Source overview</a>).</p>
      <h3>Which countries, tax rules, and currencies does Ebenezer Money model?</h3>
      <p>Ebenezer Money models <strong>U.S. federal and 50-state (plus Washington, D.C.) tax rules in U.S. dollars (USD)</strong>, including {STATUTORY_TAX_MODEL_YEAR} OBBBA brackets, Schedule A SALT caps, Social Security IRC §86 taxation, pre-65 ACA §36B health credits, 2-year Medicare IRMAA lookbacks, SECURE 2.0 RMDs, Rule 72(t) SEPP, and 10-year Inherited IRAs.</p>
{cta_html}
    </section>

    <section class="static-doc-card" id="preflight">
      <h2>Local Installation, Desktop App Icon &amp; Docker Compose</h2>
      <h3>How do I install and run Ebenezer Money on macOS, Windows, Linux, or Docker?</h3>
      <p><strong>Without Git or a GitHub account:</strong> Open <a href="{esc_github}" target="_blank" rel="noopener noreferrer">GitHub</a>, click the green <strong><code>&lt;&gt; Code</code></strong> button → <strong>Download ZIP</strong> (or download a release <code>.zip</code>), unzip it into a permanent folder outside <code>Downloads</code>, open Terminal or PowerShell in that folder, and run the one-command desktop setup below (<code>python3 scripts/install_launcher.py --setup</code> on macOS/Linux, or <code>py -3 scripts\\install_launcher.py --setup</code> on Windows).</p>
      <p><strong>Or clone with Git</strong> and run either Python 3.12+ inside an isolated <code>.venv</code> (never touching your system Python) or Docker Compose:</p>
      <h4>macOS / Linux (Python 3.12+ isolated <code>.venv</code>)</h4>
      <pre class="static-doc-code"><code>git clone {esc_github}.git &amp;&amp; cd ebenezer
python3 --version   # Must be 3.12+ (on macOS, use python3.12 / python3.13 if python3 is 3.9)
python3 -m venv .venv
.venv/bin/pip install --no-deps -r requirements.lock
.venv/bin/python -m ebenezer</code></pre>
      <h4>Windows PowerShell (Python 3.12+ isolated <code>.venv</code>)</h4>
      <pre class="static-doc-code"><code>git clone {esc_github}.git
cd ebenezer
py -3 --version   # Must be 3.12+
py -3 -m venv .venv
.venv\\Scripts\\pip install --no-deps -r requirements.lock
.venv\\Scripts\\python -m ebenezer</code></pre>
      <h4>Docker Compose</h4>
      <pre class="static-doc-code"><code>git clone {esc_github}.git &amp;&amp; cd ebenezer
mkdir -p ~/.ebenezer
docker compose up -d --build</code></pre>
      <p class="static-doc-meta">If Docker fails pulling <code>python:3.12-slim</code> with <code>401 Unauthorized</code> (common with stale Docker Hub credentials in macOS Keychain / Colima), run <code>docker logout</code> and retry.</p>
      <h3>Do I need to open a terminal every time I want to use Ebenezer Money?</h3>
      <p>No. Run one local setup command once after cloning — it creates your isolated Python environment, builds a native app icon in macOS Applications, Windows Start Menu, or Linux Applications (with optional Desktop shortcut and quiet background start at login), and triggers zero Gatekeeper or SmartScreen security warnings because the launcher is created locally on your computer. From then on, click the icon to open Ebenezer Money in your browser, and use <strong>Settings → Restart Server</strong> or <strong>Stop Server</strong> whenever you pull updates or want to shut down cleanly:</p>
      <pre class="static-doc-code"><code># macOS / Linux (Python 3.12+)
python3 scripts/install_launcher.py --setup

# Windows PowerShell (Python 3.12+)
py -3 scripts\\install_launcher.py --setup</code></pre>
    </section>

    <section class="static-doc-card" id="ai-and-upgrades">
      <h2>Upgrades, AI Coding Tools &amp; Contributing</h2>
      <h3>How do I upgrade when a new version is released on GitHub?</h3>
      <p>Your SQLite household files live in your OS application-data folder outside the code folder, so updating never touches your data. <strong>If you downloaded the ZIP:</strong> download the latest ZIP from GitHub, extract it to replace your <code>ebenezer</code> folder, and re-run <code>scripts/install_launcher.py --setup</code>. <strong>If you cloned with Git:</strong> run <code>git pull</code> inside your <code>ebenezer</code> folder and re-run <code>.venv/bin/pip install --no-deps -r requirements.lock</code> (or <code>docker compose up -d --build</code> under Docker). Whenever a new release updates the SQLite schema, Ebenezer Money automatically writes a <code>&lt;datafile&gt;.db.bak.&lt;prior_version&gt;</code> backup in your data folder before migrating. Click <strong>Watch → Custom → Releases</strong> on GitHub if you want email notifications when new releases ship.</p>
      <h3>How do AI coding assistants work with the codebase?</h3>
      <p>Open the cloned repository in Claude Code, Cursor, Codex, Antigravity, or a local LLM workflow. <code>.agents/AGENTS.md</code> and {metrics["skill_count"]} domain skills under <code>.agents/skills/*/SKILL.md</code> document SQLite concurrency, 64-bit financial math, US tax rules, and UI tokens, while <code>.venv/bin/python scripts/run_affected_tests.py</code> runs affected tests in parallel across your CPU cores.</p>
      <h3>What happens in future years when IRS tax brackets change, and can I contribute fixes?</h3>
      <p>Your local install runs indefinitely with zero license server. All federal brackets, standard deductions, 50-state tax tables, ACA FPL schedules, and Medicare IRMAA thresholds live in documented Python modules inside <code>ebenezer/config.py</code> and <code>ebenezer/finance/</code>. Bug-fix pull requests (especially bank CSV/OFX edge cases or IRS/state tax citations) are welcome anytime under <code>CONTRIBUTING.md</code>; new feature proposals require maintainer sign-off in a GitHub Issue first.</p>
    </section>

    <section class="static-doc-card" id="privacy-and-methodology">
      <h2>Privacy, Local Storage, Exports &amp; Methodology</h2>
      <h3>Does Ebenezer Money upload my financial data or require cloud accounts?</h3>
      <p>No. This <a href="/demo/">Live Demo</a> serves pre-rendered fictional sample households only, with zero server database. In the full local application, every account, transaction, split, and tax setting stays inside local SQLite files (<code>files/*.db</code>) on hardware you control (see <a href="/privacy/">Privacy Policy</a>).</p>
      <h3>Can I access my local instance from a phone, tablet, or laptop?</h3>
      <p>Yes. Because the interface runs in any modern browser and supports passcode-protected home Wi-Fi access and <strong>Tailscale</strong> (a private VPN free for personal use), you can keep your database on one computer or home NAS and reach it securely across devices with zero third-party cloud storage.</p>
      <h3>Can I export everything cleanly with zero lock-in?</h3>
      <p>Yes. Ebenezer Money provides three open exit paths: (1) unencrypted local <code>files/*.db</code> SQLite files readable by <code>sqlite3</code>, Python, R, or DB Browser; (2) itemized UTF-8 <code>.csv</code> exports (<code>transactions.csv</code> with split legs and transfer counterparts, <code>positions.csv</code>, report CSV exports, and <code>projections-schedule.csv</code>); and (3) lossless <code>ebenezer_backup_v1</code> <code>.json</code> archives paired with a built-in zero-data AI converter prompt in <strong>Settings</strong> that generates a local Python converter script for Monarch Money, YNAB, Actual Budget, Quicken Classic, or Beancount without pasting personal rows into any chatbot.</p>
      <h3>How do bank imports, daily quotes, and tax simulations work?</h3>
      <p>All statement importers (<code>CSV</code>/<code>TSV</code>, <code>OFX</code>/<code>QFX</code>, <code>Quicken</code>, <code>Moneydance</code>, and optional <code>SimpleFIN Bridge</code>) are strictly read-only with SHA-256 deduplication and zero trade or funds-transfer permissions. Optional market refreshes fetch settled NYSE daily closing prices (after 4:20 PM ET) and 3-month Treasury yields without transmitting personal balances. All projections and Roth schedules — including the <a href="/guides/why-spreadsheets-fail-at-roth-conversions/">Two-Stage Bellman DP scenario simulator</a> — are educational mathematical simulations conditioned on your inputs, not personalized investment, legal, or tax advice (see <a href="/retirement-tax-planner/">Retirement Tax Planner</a> and <a href="/disclaimer/">Disclaimer</a>).</p>
    </section>

    <section class="static-doc-card" id="self-hosting-and-comparisons">
      <h2>Self-Hosting, Offline Use &amp; How Ebenezer Money Compares</h2>
      <h3>How does Ebenezer Money compare to Quicken, Moneydance, Boldin, ProjectionLab, or Actual Budget?</h3>
      <p>As of December 2026, cloud subscriptions such as Quicken, Boldin, and ProjectionLab require recurring annual fees, while open-source envelope tools like Actual Budget focus on monthly budgeting rather than multi-decade US retirement tax simulation, and desktop tools like Moneydance ship closed binaries. Ebenezer Money combines a local offline SQLite register (with read-only Quicken, Moneydance, OFX/QFX, CSV, and SimpleFIN imports), historical portfolio backtesting, and a 2026 US retirement tax and Two-Stage Bellman DP Roth conversion simulator inside one extensible, Fair Source Python codebase with no subscription — see the <a href="/compare/">Comparison page</a> and <a href="/self-hosted/">Self-Hosted overview</a>.</p>
      <h3>Can I self-host Ebenezer Money offline on Docker, Linux, macOS, Windows, or a home NAS?</h3>
      <p>Yes. Ebenezer Money runs locally as a single-process Python web app or inside the included <code>Dockerfile</code> and <code>docker-compose.yml</code> on macOS, Windows, Linux, or any home server/NAS, with optional passcode-protected LAN or Tailscale access across your devices. Your register, historical backtests, and retirement simulations work fully offline once installed; only optional daily NYSE close refreshes or SimpleFIN statement pulls connect to the internet.</p>
      <h3>How extensible is the codebase for personal household edge cases?</h3>
      <p>Because the entire Python backend, declarative Reports engine (<code>ebenezer/reports/</code>), CSV institution profiles (<code>ebenezer/csv_profiles.py</code>), and 2026 US tax modules live in a standard Git repository backed by {metrics["test_count"]:,} automated tests, you can fork or branch locally for custom credit-union CSV formats, bespoke reports, or household tax scenarios and verify every change with <code>scripts/run_affected_tests.py</code>.</p>
    </section>"""


def build_legal_page_sections_html(slug: str) -> str:
    """Renders standalone static HTML for `about`, `privacy`, `terms`, or `disclaimer`."""
    legal_page = get_legal_page(slug)
    raw_md = str(legal_page.get("body_markdown") or "")
    sanitized_md = re.sub(
        r"\[support@ebenezermoney\.com\]\(mailto:support@ebenezermoney\.com\)",
        "`support@ebenezermoney.com`",
        raw_md,
        flags=re.IGNORECASE,
    )
    body_html = sanitize_static_showcase_legal_html(
        render_markdown_to_html(sanitized_md, demote_headings=False)
    )
    badge_by_slug = {
        "about": f"Founder &amp; Methodology · {html.escape(PUBLISHER_NAME)}",
        "privacy": f"100% Local SQLite Privacy · {html.escape(PUBLISHER_NAME)}",
        "terms": f"Fair Source FSL-1.1-ALv2 License · {html.escape(PUBLISHER_NAME)}",
        "disclaimer": f"Educational Software Disclosure · {html.escape(PUBLISHER_NAME)}",
    }
    badge = badge_by_slug.get(slug, html.escape(PUBLISHER_NAME))
    esc_github = html.escape(GITHUB_REPO_URL, quote=True)
    extra_btn = (
        f'        <a class="btn" href="{html.escape(AUTHOR_LINKEDIN_URL, quote=True)}" target="_blank" rel="noopener noreferrer">Paul Dunn on LinkedIn →</a>\n'
        if slug == "about"
        else '        <a class="btn" href="/source-available/">Fair Source Overview</a>\n'
        if slug == "terms"
        else '        <a class="btn" href="/self-hosted/">Self-Hosted Privacy &amp; Setup</a>\n'
    )
    return f"""    <article class="static-doc-card guide-markdown-body" id="{html.escape(slug, quote=True)}-page">
      <span class="static-doc-case-badge">{badge}</span>
{body_html}
      <div class="static-doc-download-actions">
        <a class="btn btn-primary" href="{esc_github}" target="_blank" rel="noopener noreferrer">Get Free on GitHub →</a>
        <a class="btn" href="/demo/">Try Live Demo →</a>
        <a class="btn" href="/guides/">Read All {len(GUIDE_SEO_METADATA)} Guides</a>
{extra_btn}      </div>
    </article>"""


def build_404_sections_html() -> str:
    guide_count = len(GUIDE_SEO_METADATA)
    esc_github = html.escape(GITHUB_REPO_URL, quote=True)
    return f"""    <section class="static-doc-card" id="not-found">
      <span class="static-doc-case-badge">HTTP 404 · Page Not Found</span>
      <h1>That Page Does Not Exist on Ebenezer Money</h1>
      <p>The link you followed may have moved or been mistyped. Use the core pages below to explore Ebenezer Money's free, local-first personal finance software, live browser demo, or {guide_count} financial guides.</p>
      <div class="static-doc-download-actions">
        <a class="btn btn-primary" href="/">Go to Home Page →</a>
        <a class="btn" href="/demo/">Try Live Demo</a>
        <a class="btn" href="{esc_github}" target="_blank" rel="noopener noreferrer">GitHub Repository</a>
        <a class="btn" href="/self-hosted/">Self-Hosted Setup</a>
        <a class="btn" href="/compare/">Compare Alternatives</a>
        <a class="btn" href="/guides/">All {guide_count} Guides</a>
        <a class="btn" href="/faq/">FAQ</a>
      </div>
    </section>"""


def build_guides_index_sections_html(
    tracks: Sequence[Dict[str, Any]],
    guides: Sequence[Dict[str, Any]],
) -> str:
    by_track: Dict[str, List[Dict[str, Any]]] = {}
    for g in guides:
        tid = str(g.get("track_id") or "")
        by_track.setdefault(tid, []).append(g)

    track_sections: List[str] = []
    for tr in tracks:
        tid = str(tr.get("track_id") or "")
        t_order = int(tr.get("track_order") or 0)
        t_title = html.escape(str(tr.get("track_title") or tid))
        items = sorted(by_track.get(tid, []), key=lambda item: (int(item.get("order") or 0), str(item.get("slug") or "")))
        if not items:
            continue
        cards: List[str] = []
        for g in items:
            slug = str(g.get("slug") or "")
            esc_slug = html.escape(slug, quote=True)
            esc_title = html.escape(str(g.get("title") or slug))
            esc_summary = html.escape(str(g.get("summary") or ""))
            mins = int(g.get("reading_minutes") or 5)
            cards.append(
                f"""        <article class="static-doc-case-card">
          <span class="static-doc-case-badge">Track {t_order} · {mins} min read</span>
          <h3><a href="/guides/{esc_slug}/">{esc_title}</a></h3>
          <p>{esc_summary}</p>
          <div class="static-doc-download-actions">
            <a class="btn btn-primary" href="/guides/{esc_slug}/">Read Guide →</a>
          </div>
        </article>"""
            )
        track_sections.append(
            f"""    <section class="static-doc-card" id="track-{html.escape(tid, quote=True)}">
      <h2>Track {t_order}: {t_title}</h2>
      <div class="static-doc-case-grid">
{chr(10).join(cards)}
      </div>
    </section>"""
        )

    intro = f"""    <section class="static-doc-card" id="guides-overview">
      <h1>Financial Guides ({len(guides)} Plain-English Guides With Interactive Charts)</h1>
      <p>Plain-English guides backed by historical market data and multi-year tax math, organized into four progressive tracks — from saving and compounding to safe withdrawal rates, Roth conversions, healthcare, bonds, and trend rules.</p>
      <div class="static-doc-download-actions">
        <a class="btn btn-primary" href="/demo/">Launch Interactive Showcase →</a>
        <a class="btn" href="/retirement-tax-planner/">Retirement Tax App</a>
        <a class="btn" href="/guides/feed.xml">Subscribe via RSS</a>
        <a class="btn" href="/">Back to Home</a>
      </div>
    </section>"""
    return "\n\n".join([intro, *track_sections])


def build_guide_article_sections_html(
    guide_detail: Dict[str, Any],
    prev_guide: Optional[Dict[str, Any]],
    next_guide: Optional[Dict[str, Any]],
) -> str:
    esc_title = html.escape(str(guide_detail.get("title") or ""))
    esc_track = html.escape(str(guide_detail.get("track_title") or ""))
    mins = int(guide_detail.get("reading_minutes") or 5)
    related_tab = str(guide_detail.get("related_tab") or "overview").strip().lower()
    if related_tab not in {"overview", "accounts", "portfolios", "projections", "reports", "guides", "settings"}:
        related_tab = "overview"
    charts_map = guide_detail.get("charts") if isinstance(guide_detail.get("charts"), dict) else {}

    def _render_chart_placeholder(chart_id: str) -> str:
        spec = charts_map.get(chart_id)
        if not isinstance(spec, dict):
            return ""
        esc_cid = html.escape(chart_id, quote=True)
        esc_ctitle = html.escape(str(spec.get("title") or ""))
        esc_csub = html.escape(str(spec.get("subtitle") or ""))
        caption = (
            f'<figcaption class="guide-chart-caption">'
            f"{f'<strong class=\"guide-chart-title\">{esc_ctitle}</strong>' if esc_ctitle else ''}"
            f"{f'<span class=\"guide-chart-subtitle\">{esc_csub}</span>' if esc_csub else ''}"
            f"</figcaption>"
            if (esc_ctitle or esc_csub)
            else ""
        )
        return (
            f'<figure class="guide-chart-figure">{caption}'
            f'<div class="guide-chart-host" data-guide-chart-id="{esc_cid}"></div>'
            f"</figure>"
        )

    body_html = render_markdown_to_html(
        str(guide_detail.get("body_markdown") or ""),
        demote_headings=False,
        chart_renderer=_render_chart_placeholder,
        table_region_label="Guide reference table",
    )

    guide_count = len(GUIDE_SEO_METADATA)
    nav_links: List[str] = [f'<a class="btn" href="/guides/">← All {guide_count} Guides</a>']
    if prev_guide:
        p_slug = html.escape(str(prev_guide.get("slug") or ""), quote=True)
        p_title = html.escape(str(prev_guide.get("title") or "Previous guide"))
        nav_links.append(f'<a class="btn" href="/guides/{p_slug}/">← {p_title}</a>')
    if next_guide:
        n_slug = html.escape(str(next_guide.get("slug") or ""), quote=True)
        n_title = html.escape(str(next_guide.get("title") or "Next guide"))
        nav_links.append(f'<a class="btn" href="/guides/{n_slug}/">{n_title} →</a>')
    nav_links.append(
        f'<a class="btn btn-primary" href="/demo/#{html.escape(related_tab, quote=True)}">Open in Interactive Showcase →</a>'
    )

    return f"""    <article class="static-doc-card guide-markdown-body" id="guide-article">
      <div class="static-doc-download-actions">
        <a class="btn" href="/guides/">← All {guide_count} Guides</a>
        <a class="btn btn-primary" href="/demo/#{html.escape(related_tab, quote=True)}">Explore in Interactive Showcase →</a>
      </div>
      <span class="static-doc-case-badge">{esc_track} · {mins} min read</span>
      <h1>{esc_title}</h1>
      <p class="static-doc-meta">By <a href="{html.escape(AUTHOR_LINKEDIN_URL, quote=True)}" target="_blank" rel="noopener noreferrer">{html.escape(AUTHOR_NAME)}</a> · Founder, {html.escape(APP_NAME)} (<a href="/about/">About &amp; Methodology</a>) · Updated {html.escape(CONTENT_PUBLISHED_DATE)}</p>
{body_html}
      <p class="static-doc-meta"><strong>Educational guide only:</strong> All calculations and charts illustrate historical data or hypothetical mathematical models conditioned on stated assumptions — not personalized investment, legal, or tax advice. Consult a qualified CPA, tax attorney, or fiduciary advisor before acting.</p>
      <p class="static-doc-meta">Run these models privately on your own machine with <a href="/">Ebenezer Money's free, local-first, self-hosted Python &amp; SQLite personal finance software</a> — explore the <a href="/retirement-tax-planner/">retirement tax &amp; backtester</a>, inspect the <a href="/architecture/">extensible architecture</a>, read <a href="/source-available/">Fair Source FSL-1.1-ALv2 details</a>, or see <a href="/compare/">how local software compares to cloud subscriptions</a> (<a href="/self-hosted/">Docker &amp; offline setup</a>).</p>
      <hr>
      <div class="static-doc-download-actions">
        {chr(10).join("        " + link for link in nav_links)}
      </div>
    </article>"""


def build_guides_rss_xml(
    site_url: str,
    ordered_guides: Sequence[Dict[str, Any]],
    published_iso: str,
    guide_lastmod_by_slug: Optional[Mapping[str, str]] = None,
) -> str:
    """Generates a valid RSS 2.0 feed at `/guides/feed.xml` covering all financial guides."""
    origin = site_url.rstrip("/") or DEFAULT_PUBLIC_SITE_ORIGIN
    default_iso = published_iso[:10]

    def _to_rfc822(iso_date: str) -> str:
        dt = datetime.fromisoformat(f"{iso_date[:10]}T12:00:00+00:00").astimezone(timezone.utc)
        return format_datetime(dt, usegmt=True)

    items_xml: List[str] = []
    item_dates: List[str] = [default_iso]
    for g in ordered_guides:
        slug = str(g.get("slug") or "").strip()
        if not slug:
            continue
        item_iso = (
            str(guide_lastmod_by_slug.get(slug) or "").strip()[:10]
            if guide_lastmod_by_slug
            else ""
        ) or default_iso
        item_dates.append(item_iso)
        link = f"{origin}/guides/{slug}/"
        title = html.escape(str(g.get("title") or slug))
        desc = html.escape(str(g.get("summary") or ""))
        cat = html.escape(str(g.get("track_title") or "Financial Guides"))
        items_xml.append(
            "    <item>\n"
            f"      <title>{title}</title>\n"
            f"      <link>{html.escape(link)}</link>\n"
            f'      <guid isPermaLink="true">{html.escape(link)}</guid>\n'
            f"      <description>{desc}</description>\n"
            f"      <category>{cat}</category>\n"
            f"      <pubDate>{_to_rfc822(item_iso)}</pubDate>\n"
            "    </item>"
        )
    channel_build_rfc822 = _to_rfc822(max(item_dates))
    joined_items = "\n".join(items_xml)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<rss version="2.0" xmlns:atom="http://www.w3.org/2005/Atom">\n'
        "  <channel>\n"
        f"    <title>{html.escape(APP_NAME)} — Financial Guides</title>\n"
        f"    <link>{html.escape(origin)}/guides/</link>\n"
        f'    <atom:link href="{html.escape(origin)}/guides/feed.xml" rel="self" type="application/rss+xml" />\n'
        "    <description>Plain-English personal finance, safe withdrawal rate, Roth conversion, ACA, Medicare IRMAA, TIPS, and portfolio trend guides backed by historical market data.</description>\n"
        "    <language>en-us</language>\n"
        f"    <lastBuildDate>{channel_build_rfc822}</lastBuildDate>\n"
        f"{joined_items}\n"
        "  </channel>\n"
        "</rss>\n"
    )


def build_static_demo_llms_txt(
    site_url: str,
    release_metrics: Dict[str, Any],
    tracks: Sequence[Dict[str, Any]],
    ordered_guides: Sequence[Dict[str, Any]],
) -> str:
    origin = site_url.rstrip("/") or DEFAULT_PUBLIC_SITE_ORIGIN
    by_track: Dict[str, List[Dict[str, Any]]] = {}
    for g in ordered_guides:
        if g.get("slug"):
            by_track.setdefault(str(g.get("track_id") or ""), []).append(g)

    guide_sections: List[str] = []
    for tr in tracks:
        tid = str(tr.get("track_id") or "")
        t_order = int(tr.get("track_order") or 0)
        t_title = str(tr.get("track_title") or tid)
        items = by_track.get(tid, [])
        if not items:
            continue
        guide_sections.append(f"### Track {t_order}: {t_title}")
        for g in items:
            slug = str(g.get("slug") or "")
            title = str(g.get("title") or slug)
            summary = str(g.get("summary") or "").strip()
            guide_sections.append(f"- [{title}]({origin}/guides/{slug}/): {summary}")
        guide_sections.append("")

    return "\n".join(
        [
            f"# {APP_NAME}",
            "",
            (
                f"> Free, self-hosted, local-first, offline-capable personal finance register, portfolio backtester, "
                f"and US retirement tax scenario simulator (Public Beta v{APP_VERSION}) written "
                f"in 64-bit Python and SQLite. Published on GitHub ({GITHUB_REPO_URL}) under the Fair Source FSL-1.1-ALv2 "
                f"license (no subscription, converting each release to Apache 2.0 after 2 years) with Docker, Tailscale, "
                f"and {release_metrics['test_count']:,} automated tests."
            ),
            "",
            "## Core Pages",
            f"- [Home]({origin}/): Product overview, verified metrics, and quick-start GitHub / Docker setup.",
            f"- [Live Interactive Demo]({origin}/demo/): Zero-signup browser demo across 6 Stage 1–5 fictional households.",
            f"- [Self-Hosted Docker & Offline SQLite]({origin}/self-hosted/): Native desktop launcher, Docker Compose, Tailscale VPN, air-gapped offline mode, read-only OFX/CSV/SimpleFIN imports, and open SQLite/CSV/JSON exports.",
            f"- [Compare Alternatives]({origin}/compare/): Dated high-level architectural comparison and migration notes vs. Quicken Classic/Simplifi, Moneydance, GnuCash, Boldin, ProjectionLab, Actual Budget, Firefly III, Beancount, hledger, Monarch Money, YNAB, and free DIY retirement spreadsheets (Bogleheads Retiree Portfolio Model).",
            f"- [Source-Available Fair Source (FSL-1.1-ALv2)]({origin}/source-available/): Fair Source FSL-1.1-ALv2 terms, `.agents/` domain guides for AI coding assistants, built-in declarative Reports, and `git pull` upgrades.",
            f"- [Retirement Tax & Portfolio Backtester]({origin}/retirement-tax-planner/): {STATUTORY_TAX_MODEL_YEAR} OBBBA brackets, Senior Bonus, ACA 400% FPL cliffs, 2-year Medicare IRMAA, SECURE 2.0 RMDs, Rule 72(t) SEPP, Inherited IRAs, Two-Stage Bellman DP, and TWR/XIRR/MA/SMA/MMA backtesting.",
            f"- [Architecture & Code Test Coverage]({origin}/architecture/): 64-bit Python/NumPy solver design, Two-Stage Bellman DP, {release_metrics['test_count']:,} tests, and GitHub Actions CI.",
            f"- [FAQ & Setup]({origin}/faq/): Free FSL-1.1-ALv2 licensing, US tax/USD scope, Docker & launcher setup, `git pull` upgrades, and open SQLite/CSV/JSON exports.",
            f"- [About & Founder]({origin}/about/): Founder Paul Dunn, mid-1990s personal investment software lineage, engineering background, and methodology.",
            f"- [All {release_metrics['guide_count']} Financial Guides]({origin}/guides/) ([RSS Feed]({origin}/guides/feed.xml)): Free plain-English guides with interactive historical charts.",
            f"- [GitHub Repository]({GITHUB_REPO_URL}) · [Discussions]({GITHUB_DISCUSSIONS_URL}) · [Issues]({GITHUB_ISSUES_URL})",
            f"- [Privacy Policy]({origin}/privacy/) · [Terms & FSL-1.1-ALv2 License]({origin}/terms/) · [Educational Disclaimer]({origin}/disclaimer/)",
            "",
            f"## All {release_metrics['guide_count']} Financial Guides",
            "",
            *guide_sections,
            "## Key Technical Facts",
            f"- Public Source & License: {GITHUB_REPO_URL} — software code under FSL-1.1-ALv2 (free for Permitted Purposes; converts to Apache-2.0 after 2 years); editorial financial guides in ebenezer/data/guides/* under CC BY-NC-ND 4.0.",
            "- Platforms: macOS, Windows, Linux (isolated Python 3.12+ `.venv` with one-command local native desktop app launcher), Docker, and private home server / NAS over LAN or Tailscale.",
            "- Storage & Exit Paths: Unencrypted local SQLite (`files/*.db`), itemized UTF-8 CSV exports, and documented `ebenezer_backup_v1` JSON archives.",
            "- Read-Only Imports: CSV/TSV, OFX/QFX, Quicken, Moneydance, and optional SimpleFIN Bridge (zero trade execution or funds transfer).",
            f"- Tax & Retirement Scope: {STATUTORY_TAX_MODEL_YEAR} US federal & 50-state + DC tax schedules in USD (OBBBA brackets, Senior Bonus, LTCG stacking, NIIT, Social Security §86, pre-65 ACA §36B cliffs, 2-year Medicare IRMAA lookback, SECURE 2.0 RMDs, Rule 72(t) SEPP, 10-year Inherited IRAs, and Two-Stage Bellman DP).",
            "- Educational Software Only: Mathematical simulation and personal household organization only — not financial, investment, legal, or tax advice.",
            "",
        ]
    )
