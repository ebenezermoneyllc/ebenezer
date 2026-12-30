"""
Canonical schema validator and filesystem loader for Ebenezer Money's empirical financial guides.

Directory layout under `PACKAGE_DIR / "data" / "guides" / "<slug>"`:
- `guide.json`:
  `slug`, `title`, `track_id`, `track_title`, `order`, `summary`,
  `reading_minutes`, `related_tab`
- `guide.md`:
  Human-readable GitHub-Flavored Markdown article prose (`{{chart:<id>}}` placeholders)
- `charts.json`:
  `{ "<chart_id>": { "title": str, "subtitle": str, "data": list, "layout": dict } }`
"""

import json
import math
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from ebenezer.config import get_bundle_package_dir
from ebenezer.markdown_renderer import INTERNAL_GUIDE_HREF_RE, slugify_heading

PACKAGE_DIR: Path = get_bundle_package_dir()
DEFAULT_GUIDES_DIR: Path = PACKAGE_DIR / "data" / "guides"

CANONICAL_GUIDE_TRACKS: Tuple[Dict[str, Any], ...] = (
    {
        "track_id": "saving_and_compounding",
        "track_order": 1,
        "track_title": "Saving & Compounding",
    },
    {
        "track_id": "safe_withdrawals_and_guardrails",
        "track_order": 2,
        "track_title": "Safe Withdrawals & Guardrails",
    },
    {
        "track_id": "taxes_roth_and_healthcare",
        "track_order": 3,
        "track_title": "Taxes, Roth Conversions & Early-Retirement Healthcare",
    },
    {
        "track_id": "diversification_bonds_and_trend_rules",
        "track_order": 4,
        "track_title": "Portfolio Diversification, Bonds, TIPS & Trend Rules",
    },
)

VALID_RELATED_TABS: Set[str] = {
    "overview",
    "accounts",
    "portfolios",
    "projections",
    "guides",
    "settings",
}

REQUIRED_GUIDE_KEYS: Tuple[str, ...] = (
    "slug",
    "title",
    "track_id",
    "track_title",
    "order",
    "summary",
    "reading_minutes",
    "related_tab",
    "body_markdown",
)

REQUIRED_CHART_KEYS: Tuple[str, ...] = (
    "title",
    "subtitle",
    "data",
    "layout",
)

SLUG_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
CHART_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_ANY_CHART_BRACE_RE = re.compile(r"\{\{\s*chart:([^}]*)\}\}")

# Assembled from tuple parts so this validator module never contains the forbidden brand token itself.
_UPSTREAM_BRAND_PARTS: Tuple[str, str] = ("algorithmic", "fire")
_UPSTREAM_BRAND_RE = re.compile(
    _UPSTREAM_BRAND_PARTS[0] + r"\s*" + _UPSTREAM_BRAND_PARTS[1],
    re.IGNORECASE,
)

# Enforces strict vendor neutrality inside `/guides/` (compare methodologies generically).
_EXTERNAL_VENDOR_RE = re.compile(
    r"\b(?:"
    r"quicken|"
    r"moneydance|"
    r"boldin|"
    r"newretirement|"
    r"projectionlab|"
    r"monarch(?:\s+money)?|"
    r"ynab|"
    r"actual\s+budget|"
    r"gnucash|"
    r"firefly\s+iii|"
    r"beancount|"
    r"hledger"
    r")\b",
    re.IGNORECASE,
)

# LaTeX math delimiters and commands forbidden across Ebenezer Money prose and chart labels.
# Currency (`$1,000`, `$50,000/yr`) and Plotly value tokens (`$%{y:,.0f}`, `"$"`) are permitted.
_LATEX_DELIMITER_RE = re.compile(r"\\\(|\\\)|\\\[|\\\]|\$\$")
_LATEX_COMMAND_RE = re.compile(
    r"\\(?:approx|frac|cdot|times|div|pm|mp|leq?|geq?|neq|sqrt|sum|prod|int|infty|"
    r"alpha|beta|gamma|delta|Delta|sigma|Sigma|mu|pi|theta|lambda|text|mathrm|mathbf|mathit|left|right|begin|end)\b"
)
_INLINE_LATEX_MATH_RE = re.compile(
    r"(?<!\\)\$(?=[A-Za-z\\(\[{])[^$\n]{0,80}(?<=[A-Za-z0-9)}\]])\$"
)

# Validation blocklist enforcing plain-English UI rules and banning AI clichés / jargon in guide prose.
_BANNED_GUIDE_TERMS_RE = re.compile(
    r"\b(?:"
    r"delve|delves|delving|delved|"
    r"testament|landmark|decisively|robust|tapestry|beacon|paramount|holistic|multifaceted|"
    r"game-changer|whipsaw\s+drag|"
    r"demystify|demystifies|demystifying|demystified|"
    r"furthermore|moreover|ultimately|"
    r"crucially|notably|importantly|conversely|consequently|intriguingly|fundamentally|undeniably|"
    r"research-grade|"
    r"regimes?|"
    r"deep-dive|deep\s+dive|"
    r"tactical\s+dispatches?|"
    r"(?:systematic|trend|strategy)\s+overlays?|"
    r"(?:quantitative|mathematical)\s+frameworks?|"
    r"arbitrage|"
    r"simple\s+moving\s+average|"
    r"telemetry|lumpy|statutory|decumulation|waterfall|capex|"
    r"closed[- ]loop|open[- ]loop|"
    r"non[- ]stationary|nonstationary|"
    r"stationary\s+1d|stationary\s+bracket|"
    r"policy\s+surfaces?|"
    r"trilinear\s+interpolation|"
    r"form\s+8606\s+fifo|"
    r"total\s+friction|"
    r"stage[- ]?1|stage[- ]?2|"
    r"3d/4d"
    r")\b",
    re.IGNORECASE,
)

# Forbids leaked internal code identifiers and repo paths inside public guide prose and chart labels.
_LEAKED_CODE_IDENTIFIER_RE = re.compile(
    r"\b(?:B_5yr|T_grown|R_grown|C_grown|tax_efficient|from_register)\b|"
    r"(?<![A-Za-z0-9_])(?:ebenezer/|scripts/)"
)

# Rejects back-to-back `{{chart:...}}` placeholders with zero intervening prose.
_STACKED_CHART_PLACEHOLDER_RE = re.compile(
    r"(\{\{chart:[A-Za-z0-9_-]+\}\})[ \t]*\n\s*(\{\{chart:[A-Za-z0-9_-]+\}\})"
)

_FIRST_PERSON_PLURAL_RE = re.compile(r"\b(?:we|our|ours|ourselves)\b", re.IGNORECASE)

_SEARCH_STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
    "can", "could", "did", "do", "does", "for", "from", "had", "has", "have",
    "how", "i", "if", "in", "into", "is", "it", "its", "may", "me", "might",
    "my", "no", "not", "of", "on", "or", "should", "so", "than", "that", "the",
    "their", "them", "then", "there", "these", "they", "this", "those", "to",
    "up", "versus", "vs", "was", "were", "what", "when", "where", "which",
    "while", "who", "why", "will", "with", "would", "you", "your",
}

_SEARCH_SYNONYM_MAP: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\baca\b"), "obamacare marketplace healthcare subsidy ptc"),
    (re.compile(r"\birmaa\b"), "medicare surcharge part-b part-d"),
    (re.compile(r"\b(?:sepp|72\(t\)|72t)\b"), "72t sepp early-withdrawal penalty-free"),
    (re.compile(r"\brmds?\b"), "rmd required-minimum-distribution"),
    (re.compile(r"\bswr\b"), "safe-withdrawal-rate 4%-rule withdrawal"),
    (re.compile(r"\btips\b"), "inflation-protected treasury ladder"),
    (re.compile(r"\bcagr\b"), "compound-growth geometric-return"),
)

_HEADING_LINE_RE = re.compile(r"^\s*#{1,6}\s+(.+?)\s*$", re.MULTILINE)
_WORD_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[%/&-][a-z0-9%]+)*%?")
_MD_LINK_TOKEN_RE = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")
_MD_LINK_KEEP_LABEL_RE = re.compile(r"\[([^\]]+)\]\([^)\s]+\)")

CANONICAL_TREND_RULES_SLUG = "defending-savings-against-severe-downturns"
CANONICAL_TREND_RULES_ANCHOR = "2-how-ebenezer-moneys-three-trend-rules-work"

# Tier 1–3 acronyms requiring first-use expansion in `guide.md` (and before any chart using them).
# Everyday Tier 4 U.S. finance terms (`IRA`, `401(k)`, `IRS`, `CPA`, `S&P 500`, `ETF`, `HSA`) are exempt.
_MONITORED_ACRONYMS: Tuple[Tuple[str, re.Pattern[str], re.Pattern[str]], ...] = (
    ("MMA", re.compile(r"\bMMA\b"), re.compile(r"multi-moving\s+average\s*\(`?MMA`?\)", re.IGNORECASE)),
    ("SMA", re.compile(r"\bSMA\b"), re.compile(r"single\s+moving\s+average\s*\(`?SMA`?\)", re.IGNORECASE)),
    ("SWR", re.compile(r"\bSWR\b"), re.compile(r"safe\s+withdrawal\s+rates?\s*\(`?SWR`?\)", re.IGNORECASE)),
    ("SORR", re.compile(r"\bSORR\b"), re.compile(r"sequence\s+of\s+returns\s+risk\s*\(`?SORR`?\)", re.IGNORECASE)),
    ("CAGR", re.compile(r"\bCAGR\b"), re.compile(r"compound\s+annual\s+growth\s+rate\s*\(`?CAGR`?\)", re.IGNORECASE)),
    ("TIPS", re.compile(r"\bTIPS\b"), re.compile(r"treasury\s+inflation-protected\s+securities\s*\(`?TIPS`?\)", re.IGNORECASE)),
    ("ACA", re.compile(r"\bACA\b"), re.compile(r"affordable\s+care\s+act\s*\(`?ACA`?\)", re.IGNORECASE)),
    ("MAGI", re.compile(r"\bMAGI\b"), re.compile(r"modified\s+adjusted\s+gross\s+income\s*\(`?MAGI`?\)", re.IGNORECASE)),
    ("FPL", re.compile(r"\bFPL\b"), re.compile(r"federal\s+poverty\s+level\s*\(`?FPL`?\)", re.IGNORECASE)),
    ("IRMAA", re.compile(r"\bIRMAA\b"), re.compile(r"income-related\s+monthly\s+adjustment\s+amount\s*\(`?IRMAA`?\)", re.IGNORECASE)),
    ("RMD", re.compile(r"\bRMDs?\b"), re.compile(r"required\s+minimum\s+distributions?\s*\(`?RMDs?`?\)", re.IGNORECASE)),
    ("SEPP", re.compile(r"\bSEPP\b"), re.compile(r"substantially\s+equal\s+periodic\s+payments?\s*\(`?SEPP`?\)", re.IGNORECASE)),
    ("CSR", re.compile(r"\bCSR\b"), re.compile(r"cost-sharing\s+reductions?\s*\(`?CSR`?\)", re.IGNORECASE)),
    ("PTC", re.compile(r"\bPTC\b"), re.compile(r"premium\s+tax\s+credits?\s*\(`?PTC`?\)", re.IGNORECASE)),
    ("CPI", re.compile(r"\bCPI(?:-U)?\b"), re.compile(r"consumer\s+price\s+index\s*\(`?CPI(?:-U)?`?\)", re.IGNORECASE)),
    ("AUM", re.compile(r"\bAUM\b"), re.compile(r"assets\s+under\s+management\s*\(`?AUM`?\)", re.IGNORECASE)),
    ("DP", re.compile(r"\bDP\b"), re.compile(r"dynamic\s+programming\s*\(`?DP`?\)", re.IGNORECASE)),
    ("GFC", re.compile(r"\bGFC\b"), re.compile(r"global\s+financial\s+crisis\s*\(`?GFC`?\)", re.IGNORECASE)),
    ("CAPM", re.compile(r"\bCAPM\b"), re.compile(r"capital\s+asset\s+pricing\s+model\s*\(`?CAPM`?\)", re.IGNORECASE)),
    ("FRED", re.compile(r"\bFRED\b"), re.compile(r"federal\s+reserve\s+economic\s+data\s*\(`?FRED`?\)", re.IGNORECASE)),
    ("NBER", re.compile(r"\bNBER\b"), re.compile(r"national\s+bureau\s+of\s+economic\s+research\s*\(`?NBER`?\)", re.IGNORECASE)),
    ("OID", re.compile(r"\b(?:1099-)?OID\b"), re.compile(r"original\s+issue\s+discount", re.IGNORECASE)),
    ("FRA", re.compile(r"\bFRA\b"), re.compile(r"full\s+retirement\s+age\s*\(`?FRA`?\)", re.IGNORECASE)),
    ("PV", re.compile(r"\bPV\b"), re.compile(r"present\s+value\s*\(`?PV`?\)", re.IGNORECASE)),
    ("FV", re.compile(r"\bFV\b"), re.compile(r"future\s+value\s*\(`?FV`?\)", re.IGNORECASE)),
    ("bps", re.compile(r"\bbps\b"), re.compile(r"basis\s+points\s*\(`?bps`?\)", re.IGNORECASE)),
)
_BANNED_SHORTHAND_RE = re.compile(r"\bMax\s+DD\b")
_SUMMARY_BANNED_TICKER_RE = re.compile(r"\b(?:SPY|AGG|TLT|IEF|BND|SHY|BIL|RSP|QQQ|VTI|VXUS|VTIP)\b")

_TRACK_ORDER_LOOKUP: Dict[str, int] = {
    "saving_and_compounding": 1,
    "saving-and-compounding": 1,
    "track_1": 1,
    "track-1": 1,
    "1": 1,
    "safe_withdrawals_and_guardrails": 2,
    "safe-withdrawals-and-guardrails": 2,
    "track_2": 2,
    "track-2": 2,
    "2": 2,
    "taxes_roth_and_healthcare": 3,
    "taxes-roth-and-healthcare": 3,
    "taxes_and_roth_conversions": 3,
    "track_3": 3,
    "track-3": 3,
    "3": 3,
    "diversification_bonds_and_trend_rules": 4,
    "diversification-bonds-and-trend-rules": 4,
    "portfolio_diversification": 4,
    "track_4": 4,
    "track-4": 4,
    "4": 4,
}

_TRACK_TITLE_ORDER_LOOKUP: Dict[str, int] = {
    item["track_title"].lower(): int(item["track_order"]) for item in CANONICAL_GUIDE_TRACKS
}


def _resolve_guides_dir(guides_dir: Optional[Path]) -> Path:
    return Path(guides_dir) if guides_dir is not None else DEFAULT_GUIDES_DIR


def _resolve_track_order(track_id: str, track_title: str = "") -> Tuple[int, str]:
    clean_id = (track_id or "").strip().lower()
    if clean_id in _TRACK_ORDER_LOOKUP:
        return _TRACK_ORDER_LOOKUP[clean_id], clean_id
    num_match = re.match(r"^(?:track[_-]?)?(\d+)(?:[_-].*)?$", clean_id)
    if num_match:
        return int(num_match.group(1)), clean_id
    clean_title = (track_title or "").strip().lower()
    if clean_title in _TRACK_TITLE_ORDER_LOOKUP:
        return _TRACK_TITLE_ORDER_LOOKUP[clean_title], clean_id
    return 999, clean_id


def _validate_slug(slug: Any) -> str:
    if not isinstance(slug, str):
        raise ValueError(f"Guide slug must be a string, got {type(slug).__name__}.")
    clean = slug.strip()
    if not clean or clean != slug or not SLUG_RE.match(clean):
        raise ValueError(
            f"Unsafe or malformed guide slug {slug!r}. Expected lowercase kebab-case matching {SLUG_RE.pattern}."
        )
    return clean


def _validate_text_hygiene(text: str, field_label: str, *, check_plural_voice: bool = True) -> None:
    """Enforces zero upstream branding, vendor neutrality, zero LaTeX syntax, zero banned clichés/jargon, and 1st-person singular voice."""
    if _UPSTREAM_BRAND_RE.search(text):
        raise ValueError(f"Forbidden external branding found in {field_label}.")

    vendor_match = _EXTERNAL_VENDOR_RE.search(text)
    if vendor_match:
        raise ValueError(
            f"Forbidden external vendor name {vendor_match.group(0)!r} found in {field_label}; compare methodologies generically."
        )

    for pat in (_LATEX_DELIMITER_RE, _LATEX_COMMAND_RE, _INLINE_LATEX_MATH_RE):
        match = pat.search(text)
        if match:
            raise ValueError(
                f"Forbidden LaTeX math syntax {match.group(0)!r} found in {field_label}; use native Unicode symbols."
            )

    jargon_match = _BANNED_GUIDE_TERMS_RE.search(text)
    if jargon_match:
        raise ValueError(
            f"Banned cliché or jargon term {jargon_match.group(0)!r} found in {field_label}."
        )

    code_id_match = _LEAKED_CODE_IDENTIFIER_RE.search(text)
    if code_id_match:
        raise ValueError(
            f"Leaked internal code identifier {code_id_match.group(0)!r} found in {field_label}; describe concepts in plain English."
        )

    if check_plural_voice:
        plural_match = _FIRST_PERSON_PLURAL_RE.search(text)
        if plural_match:
            raise ValueError(
                f"First-person plural pronoun {plural_match.group(0)!r} found in {field_label}; write in 1st-person singular ('I')."
            )


def _walk_and_validate_chart_node(node: Any, path_label: str) -> None:
    """Recursively validates that every chart number is finite and every chart string passes copy hygiene."""
    if node is None or isinstance(node, bool):
        return
    if isinstance(node, (int, float)):
        if not math.isfinite(node):
            raise ValueError(f"Non-finite numeric value {node!r} at {path_label}.")
        return
    if hasattr(node, "dtype") and hasattr(node, "item"):
        # Handle numpy scalar values if passed directly to validate_guide_dict in producer tests
        scalar_val = node.item()
        _walk_and_validate_chart_node(scalar_val, path_label)
        return
    if isinstance(node, str):
        if not path_label.endswith(".type"):
            _validate_text_hygiene(node, path_label, check_plural_voice=False)
        return
    if isinstance(node, (list, tuple)):
        for idx, item in enumerate(node):
            _walk_and_validate_chart_node(item, f"{path_label}[{idx}]")
        return
    if isinstance(node, dict):
        for k, v in node.items():
            if not isinstance(k, str):
                raise ValueError(f"Chart dictionary keys must be strings at {path_label}, got {type(k).__name__}.")
            _walk_and_validate_chart_node(v, f"{path_label}.{k}")
        return
    raise ValueError(f"Unsupported non-JSON value type {type(node).__name__} at {path_label}.")


def extract_heading_anchors(body_markdown: str) -> Set[str]:
    """Returns the exact set of HTML heading anchor IDs rendered for `body_markdown`."""
    anchors: Set[str] = set()
    seen: Dict[str, int] = {}
    in_code_fence = False
    for raw_line in str(body_markdown or "").splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("```"):
            in_code_fence = not in_code_fence
            continue
        if in_code_fence or not stripped.startswith("#"):
            continue
        hashes = len(stripped) - len(stripped.lstrip("#"))
        heading_text = stripped[hashes:].strip()
        if not heading_text:
            continue
        base_id = slugify_heading(heading_text)
        if not base_id:
            continue
        count = seen.get(base_id, 0) + 1
        seen[base_id] = count
        anchors.add(base_id if count == 1 else f"{base_id}-{count}")
    return anchors


def extract_internal_guide_links(body_markdown: str) -> List[Tuple[str, str, Optional[str]]]:
    """Extracts `(label, target_slug, target_anchor)` for every `/guides/...` link in `body_markdown`."""
    links: List[Tuple[str, str, Optional[str]]] = []
    in_code_fence = False
    for raw_line in str(body_markdown or "").splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("```"):
            in_code_fence = not in_code_fence
            continue
        if in_code_fence:
            continue
        for match in _MD_LINK_TOKEN_RE.finditer(raw_line):
            label, href = match.group(1), match.group(2).strip()
            if not href.startswith("/guides/"):
                continue
            parsed = INTERNAL_GUIDE_HREF_RE.match(href)
            if not parsed:
                raise ValueError(
                    f"Malformed internal guide link {href!r}; expected '/guides/<slug>/' or '/guides/<slug>/#<anchor>'."
                )
            links.append((label, parsed.group(1), parsed.group(2)))
    return links


def _chart_visible_text(spec: Dict[str, Any]) -> str:
    parts: List[str] = [str(spec.get("title") or ""), str(spec.get("subtitle") or "")]
    for trace in spec.get("data") or ():
        if isinstance(trace, dict) and trace.get("name"):
            parts.append(str(trace["name"]))
    layout = spec.get("layout") if isinstance(spec.get("layout"), dict) else {}
    for axis_key in ("xaxis", "yaxis", "yaxis2"):
        axis = layout.get(axis_key)
        if isinstance(axis, dict):
            title = axis.get("title")
            if isinstance(title, dict) and title.get("text"):
                parts.append(str(title["text"]))
            elif isinstance(title, str) and title:
                parts.append(title)
    return " | ".join(parts)


def _validate_acronym_and_link_hygiene(
    slug: str,
    summary: str,
    body_markdown: str,
    charts: Dict[str, Any],
) -> None:
    """Enforces first-use acronym expansion, chart-before-use clarity, plain summaries, and MMA/SMA anchor attribution."""
    if _BANNED_SHORTHAND_RE.search(summary) or _BANNED_SHORTHAND_RE.search(body_markdown):
        raise ValueError(
            f"Shorthand 'Max DD' found in guide '{slug}'; write 'Max Drawdown' in plain English."
        )

    ticker_in_summary = _SUMMARY_BANNED_TICKER_RE.search(summary)
    if ticker_in_summary:
        raise ValueError(
            f"Unexplained ETF ticker {ticker_in_summary.group(0)!r} found in guide[{slug!r}].summary; use plain English."
        )

    for name, use_re, def_re in _MONITORED_ACRONYMS:
        if use_re.search(summary):
            if name in ("MMA", "SMA") and slug != CANONICAL_TREND_RULES_SLUG:
                raise ValueError(
                    f"Proprietary strategy acronym '{name}' found in guide[{slug!r}].summary; "
                    f"use plain English (e.g. 'trend-following rules') in catalog summaries."
                )
            if not def_re.search(summary):
                raise ValueError(
                    f"Unexplained acronym '{name}' found in guide[{slug!r}].summary; expand or use plain English."
                )

    # Strip Markdown link URLs so `/guides/.../#...` slugs never masquerade as prose mentions.
    prose_only = _MD_LINK_KEEP_LABEL_RE.sub(r"\1", body_markdown)
    def_positions: Dict[str, int] = {}

    for name, use_re, def_re in _MONITORED_ACRONYMS:
        m_use = use_re.search(prose_only)
        if not m_use:
            continue
        m_def = def_re.search(prose_only)
        if not m_def:
            raise ValueError(
                f"Acronym '{name}' used in guide '{slug}' without an inline plain-English definition."
            )
        if m_use.start() < m_def.start():
            raise ValueError(
                f"Acronym '{name}' used in guide '{slug}' before its first inline definition."
            )
        def_positions[name] = m_def.start()

    # Verify every monitored short token used in a chart title/subtitle/trace/axis was defined before that chart.
    for chart_id, spec in charts.items():
        if not isinstance(spec, dict):
            continue
        placeholder = f"{{{{chart:{chart_id}}}}}"
        ph_pos = prose_only.find(placeholder)
        chart_blob = _chart_visible_text(spec)
        if _BANNED_SHORTHAND_RE.search(chart_blob):
            raise ValueError(
                f"Shorthand 'Max DD' found in guide '{slug}' chart '{chart_id}'; write 'Max Drawdown'."
            )
        for name, use_re, def_re in _MONITORED_ACRONYMS:
            if not use_re.search(chart_blob):
                continue
            if def_re.search(chart_blob):
                continue
            dpos = def_positions.get(name)
            if dpos is None or (ph_pos >= 0 and dpos > ph_pos):
                raise ValueError(
                    f"Chart '{chart_id}' in guide '{slug}' uses '{name}' before it is defined in guide.md."
                )

    # Validate internal `/guides/...` syntax and reject self-links.
    internal_links = extract_internal_guide_links(body_markdown)
    for _label, target_slug, _target_anchor in internal_links:
        if target_slug == slug:
            raise ValueError(f"Guide '{slug}' links to itself via '/guides/{target_slug}/'.")


def extract_chart_placeholders(body_markdown: str) -> List[str]:
    """Extracts ordered `{{chart:<id>}}` IDs from `body_markdown`, raising `ValueError` on malformed tags."""
    raw_matches = list(_ANY_CHART_BRACE_RE.finditer(body_markdown))
    chart_ids: List[str] = []
    for match in raw_matches:
        full_token = match.group(0)
        inner_id = match.group(1)
        if not CHART_ID_RE.match(inner_id) or full_token != f"{{{{chart:{inner_id}}}}}":
            raise ValueError(
                f"Malformed chart placeholder {full_token!r} in body_markdown. Expected '{{{{chart:<id>}}}}'."
            )
        chart_ids.append(inner_id)
    return chart_ids


def validate_guide_dict(guide: Dict[str, Any], charts: Dict[str, Any]) -> None:
    """
    Validates a guide metadata/prose dict and its companion Plotly `charts` dict:
    1. Required schema fields, strict slug format, positive integer `order` and `reading_minutes`,
       and valid `related_tab`.
    2. Zero forbidden external branding, zero LaTeX syntax, zero banned clichés/jargon, and
       1st-person singular voice across guide prose and chart labels.
    3. Strict finite numbers (`math.isfinite`) across all Plotly chart traces and layouts.
    4. Exact matching between `{{chart:<id>}}` placeholders in `body_markdown` and keys in `charts`.
    """
    if not isinstance(guide, dict):
        raise ValueError(f"guide must be a dict, got {type(guide).__name__}.")
    if not isinstance(charts, dict):
        raise ValueError(f"charts must be a dict, got {type(charts).__name__}.")

    missing_keys = [k for k in REQUIRED_GUIDE_KEYS if k not in guide or guide[k] is None]
    if missing_keys:
        raise ValueError(f"Missing required guide.json field(s): {missing_keys}.")

    slug = _validate_slug(guide["slug"])

    for str_key in ("title", "track_id", "track_title", "summary", "body_markdown"):
        val = guide[str_key]
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"Field '{str_key}' in guide '{slug}' must be a non-empty string.")

    for int_key in ("order", "reading_minutes"):
        val = guide[int_key]
        if isinstance(val, bool) or not isinstance(val, int) or val < 1:
            raise ValueError(f"Field '{int_key}' in guide '{slug}' must be a positive integer, got {val!r}.")

    related_tab = guide["related_tab"]
    if not isinstance(related_tab, str) or related_tab.strip() not in VALID_RELATED_TABS:
        raise ValueError(
            f"Invalid related_tab {related_tab!r} in guide '{slug}'. Expected one of {sorted(VALID_RELATED_TABS)}."
        )

    if "keywords" in guide and guide["keywords"] is not None:
        kws = guide["keywords"]
        if not isinstance(kws, list) or any(not isinstance(it, str) or not it.strip() for it in kws):
            raise ValueError(f"Optional 'keywords' in guide '{slug}' must be a list of non-empty strings.")

    # Validate copy hygiene across all string fields in guide.json
    for key, val in guide.items():
        if key in ("slug", "track_id", "related_tab"):
            continue
        if isinstance(val, str):
            _validate_text_hygiene(val, f"guide[{slug!r}].{key}", check_plural_voice=True)
        elif isinstance(val, list):
            for idx, item in enumerate(val):
                if isinstance(item, str):
                    _validate_text_hygiene(item, f"guide[{slug!r}].{key}[{idx}]", check_plural_voice=True)

    placeholder_list = extract_chart_placeholders(guide["body_markdown"])
    if len(placeholder_list) != len(set(placeholder_list)):
        seen: Set[str] = set()
        dupes = [cid for cid in placeholder_list if cid in seen or seen.add(cid)]  # type: ignore[func-returns-value]
        raise ValueError(f"Duplicate {{chart:<id>}} placeholder(s) in guide '{slug}': {dupes}.")

    placeholder_set = set(placeholder_list)
    chart_key_set = set(charts.keys())

    missing_charts = sorted(placeholder_set - chart_key_set)
    if missing_charts:
        raise ValueError(
            f"Placeholder(s) in guide '{slug}' body_markdown missing from charts.json: {missing_charts}."
        )

    orphan_charts = sorted(chart_key_set - placeholder_set)
    if orphan_charts:
        raise ValueError(
            f"Chart ID(s) in guide '{slug}' charts.json not referenced in body_markdown: {orphan_charts}."
        )

    stacked_match = _STACKED_CHART_PLACEHOLDER_RE.search(guide["body_markdown"])
    if stacked_match:
        raise ValueError(
            f"Stacked chart placeholders {stacked_match.group(1)!r} and {stacked_match.group(2)!r} "
            f"in guide '{slug}' require intervening prose."
        )

    for chart_id, spec in charts.items():
        if not isinstance(chart_id, str) or not CHART_ID_RE.match(chart_id):
            raise ValueError(f"Invalid chart_id {chart_id!r} in guide '{slug}'.")
        if not isinstance(spec, dict):
            raise ValueError(f"Chart '{chart_id}' in guide '{slug}' must be a dict, got {type(spec).__name__}.")

        missing_chart_keys = [ck for ck in REQUIRED_CHART_KEYS if ck not in spec or spec[ck] is None]
        if missing_chart_keys:
            raise ValueError(
                f"Chart '{chart_id}' in guide '{slug}' is missing required key(s): {missing_chart_keys}."
            )

        if not isinstance(spec["title"], str) or not spec["title"].strip():
            raise ValueError(f"Chart '{chart_id}' in guide '{slug}' must have a non-empty string 'title'.")
        if not isinstance(spec["subtitle"], str):
            raise ValueError(f"Chart '{chart_id}' in guide '{slug}' must have a string 'subtitle'.")
        if not isinstance(spec["data"], list) or len(spec["data"]) == 0:
            raise ValueError(f"Chart '{chart_id}' in guide '{slug}' must have a non-empty list 'data'.")
        for t_idx, trace in enumerate(spec["data"]):
            if not isinstance(trace, dict):
                raise ValueError(
                    f"Chart '{chart_id}' trace[{t_idx}] in guide '{slug}' must be a dict, got {type(trace).__name__}."
                )
        if not isinstance(spec["layout"], dict):
            raise ValueError(f"Chart '{chart_id}' in guide '{slug}' must have a dict 'layout'.")

        _walk_and_validate_chart_node(spec, f"charts[{chart_id!r}]")

    _validate_acronym_and_link_hygiene(slug, guide["summary"], guide["body_markdown"], charts)


def _load_strict_json(path: Path) -> Any:
    """Loads JSON while rejecting non-standard NaN/Infinity tokens at parse time."""

    def _reject_non_finite(token: str) -> None:
        raise ValueError(f"Non-finite JSON constant {token!r} found in {path}.")

    try:
        raw_text = path.read_text(encoding="utf-8")
        return json.loads(raw_text, parse_constant=_reject_non_finite)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Failed to read JSON from {path}: {exc}") from exc


def load_guide_metadata_and_markdown(guide_dir: Path) -> Dict[str, Any]:
    """
    Loads `guide.json` metadata and `guide.md` prose from `guide_dir`, returning
    a dictionary containing `body_markdown` ready for `validate_guide_dict`.
    """
    guide_json_path = guide_dir / "guide.json"
    if not guide_json_path.is_file():
        raise KeyError(f"Guide not found: '{guide_dir.name}'")

    guide_md_path = guide_dir / "guide.md"
    if not guide_md_path.is_file():
        raise ValueError(f"Missing required guide.md for guide '{guide_dir.name}' at {guide_md_path}.")

    guide_data = _load_strict_json(guide_json_path)
    if not isinstance(guide_data, dict):
        raise ValueError(f"guide.json for '{guide_dir.name}' must contain a JSON object.")
    if "body_markdown" in guide_data:
        raise ValueError(
            f"guide.json for '{guide_dir.name}' must not embed 'body_markdown'; store prose in guide.md."
        )

    merged_meta = dict(guide_data)
    merged_meta["body_markdown"] = guide_md_path.read_text(encoding="utf-8")
    return merged_meta


def get_guide(slug: str, guides_dir: Optional[Path] = None) -> Dict[str, Any]:
    """
    Loads, validates, and returns a full guide payload (`guide.json` + `guide.md` + `"charts"`).

    Raises:
    - `ValueError` if `slug` is unsafe/malformed, `guide.md` or `charts.json` is missing/corrupt, or validation fails.
    - `KeyError` if no guide exists for `slug`.
    """
    clean_slug = _validate_slug(slug)
    base_dir = _resolve_guides_dir(guides_dir)
    if not base_dir.is_dir():
        raise KeyError(f"Guide not found: '{clean_slug}'")

    base_resolved_str = os.path.normpath(str(base_dir.resolve()))
    guide_resolved_str = os.path.normpath(str((Path(base_resolved_str) / clean_slug).resolve()))
    if (
        not guide_resolved_str.startswith(base_resolved_str + os.sep)
        or os.path.dirname(guide_resolved_str) != base_resolved_str
    ):
        raise KeyError(f"Guide not found: '{clean_slug}'")
    guide_dir = Path(guide_resolved_str)
    if not guide_dir.is_dir():
        raise KeyError(f"Guide not found: '{clean_slug}'")

    guide_data = load_guide_metadata_and_markdown(guide_dir)

    charts_json_path = guide_dir / "charts.json"
    if not charts_json_path.is_file():
        raise ValueError(f"Missing required charts.json for guide '{clean_slug}' at {charts_json_path}.")

    charts_data = _load_strict_json(charts_json_path)

    if guide_data.get("slug") != clean_slug:
        raise ValueError(
            f"Directory slug '{clean_slug}' does not match guide.json slug {guide_data.get('slug')!r}."
        )

    validate_guide_dict(guide_data, charts_data)

    merged = dict(guide_data)
    merged["charts"] = charts_data
    return merged


def _extract_guide_search_fields(full_guide: Dict[str, Any]) -> Dict[str, str]:
    """
    Pre-indexes compact lowercase `headings_text` and deduplicated `search_terms`
    (from `guide.md` headings/body, chart titles/subtitles, optional `keywords`, and
    canonical synonym aliases) for fast ranked keyword filtering in `list_guides()`.
    """
    body_md = str(full_guide.get("body_markdown") or "")
    raw_headings = [m.group(1) for m in _HEADING_LINE_RE.finditer(body_md)]
    clean_headings = " ".join(
        re.sub(r"[`*_~]+", "", h).strip().lower() for h in raw_headings if h.strip()
    )

    chart_text_parts: List[str] = []
    for spec in (full_guide.get("charts") or {}).values():
        if isinstance(spec, dict):
            if spec.get("title"):
                chart_text_parts.append(str(spec["title"]))
            if spec.get("subtitle"):
                chart_text_parts.append(str(spec["subtitle"]))

    explicit_kws = " ".join(str(k) for k in (full_guide.get("keywords") or []))
    combined_lower = " ".join(
        [
            str(full_guide.get("title") or ""),
            str(full_guide.get("summary") or ""),
            str(full_guide.get("track_title") or ""),
            explicit_kws,
            body_md,
            " ".join(chart_text_parts),
        ]
    ).lower()
    # Normalize digit commas (`1,000` -> `1000`) and parenthetical tokens (`72(t)` -> `72t`, `401(k)` -> `401k`)
    normalized_corpus = re.sub(r"(?<=\d),(?=\d)", "", combined_lower)
    normalized_corpus = re.sub(r"(\d+)\(([a-z])\)", r"\1\2", normalized_corpus)

    synonym_parts: List[str] = []
    for syn_re, syn_words in _SEARCH_SYNONYM_MAP:
        if syn_re.search(normalized_corpus):
            synonym_parts.append(syn_words)
    if synonym_parts:
        normalized_corpus = f"{normalized_corpus} {' '.join(synonym_parts)}"

    unique_terms: List[str] = []
    seen_terms: Set[str] = set()
    for match in _WORD_TOKEN_RE.finditer(normalized_corpus):
        tok = match.group(0).strip("-/&")
        if not tok or tok in _SEARCH_STOPWORDS:
            continue
        if len(tok) == 1 and not tok.isdigit():
            continue
        if tok not in seen_terms:
            seen_terms.add(tok)
            unique_terms.append(tok)

    return {
        "headings_text": clean_headings,
        "search_terms": " ".join(unique_terms),
    }


def list_guides(guides_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    """
    Lists all guides under `guides_dir` sorted by `(track_order, order, slug)`,
    omitting raw `body_markdown` and `charts` while including pre-indexed
    `headings_text` and `search_terms` for ranked multi-keyword filtering.
    """
    base_dir = _resolve_guides_dir(guides_dir)
    if not base_dir.is_dir():
        return []

    catalog_entries: List[Tuple[Tuple[int, str, int, str], Dict[str, Any]]] = []
    seen_orders: Set[Tuple[str, int]] = set()
    anchors_by_slug: Dict[str, Set[str]] = {}
    links_by_slug: Dict[str, List[Tuple[str, str, Optional[str]]]] = {}
    prose_by_slug: Dict[str, str] = {}

    for entry in sorted(base_dir.iterdir(), key=lambda p: p.name):
        if not entry.is_dir() or entry.name.startswith(".") or entry.name == "__pycache__":
            continue
        if not (entry / "guide.json").is_file():
            continue

        full_guide = get_guide(entry.name, guides_dir=base_dir)
        slug_str = str(full_guide["slug"])
        anchors_by_slug[slug_str] = extract_heading_anchors(full_guide["body_markdown"])
        links_by_slug[slug_str] = extract_internal_guide_links(full_guide["body_markdown"])
        prose_by_slug[slug_str] = _MD_LINK_KEEP_LABEL_RE.sub(r"\1", full_guide["body_markdown"])
        track_id = str(full_guide["track_id"])
        order = int(full_guide["order"])
        order_key = (track_id, order)
        if order_key in seen_orders:
            raise ValueError(
                f"Duplicate guide order {order} within track '{track_id}' (guide '{entry.name}')."
            )
        seen_orders.add(order_key)

        track_num, track_norm = _resolve_track_order(track_id, str(full_guide.get("track_title", "")))
        summary_item = {
            k: v for k, v in full_guide.items() if k not in ("body_markdown", "charts")
        }
        summary_item["chart_count"] = len(full_guide["charts"])
        summary_item.update(_extract_guide_search_fields(full_guide))
        sort_key = (track_num, track_norm, order, full_guide["slug"])
        catalog_entries.append((sort_key, summary_item))

    has_canonical_trend_guide = CANONICAL_TREND_RULES_SLUG in anchors_by_slug
    for src_slug, link_items in links_by_slug.items():
        for _label, target_slug, target_anchor in link_items:
            if target_slug not in anchors_by_slug:
                raise ValueError(
                    f"Guide '{src_slug}' links to unknown guide '/guides/{target_slug}/'."
                )
            if target_anchor and target_anchor not in anchors_by_slug[target_slug]:
                raise ValueError(
                    f"Guide '{src_slug}' links to missing anchor '#{target_anchor}' in guide '{target_slug}'."
                )
        if (
            has_canonical_trend_guide
            and src_slug != CANONICAL_TREND_RULES_SLUG
            and re.search(r"\b(?:MMA|SMA)\b", prose_by_slug[src_slug]) is not None
        ):
            has_trend_anchor = any(
                t_slug == CANONICAL_TREND_RULES_SLUG and t_anchor == CANONICAL_TREND_RULES_ANCHOR
                for _lbl, t_slug, t_anchor in link_items
            )
            if not has_trend_anchor:
                raise ValueError(
                    f"Guide '{src_slug}' mentions MMA/SMA without linking to "
                    f"'/guides/{CANONICAL_TREND_RULES_SLUG}/#{CANONICAL_TREND_RULES_ANCHOR}'."
                )

    catalog_entries.sort(key=lambda pair: pair[0])
    return [item for _, item in catalog_entries]
