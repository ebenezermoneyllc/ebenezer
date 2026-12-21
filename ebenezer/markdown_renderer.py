"""
Canonical safe Markdown-to-HTML renderer and link sanitizer for Ebenezer Money (`DRY-29`, `MF-13`).

Shared by `ebenezer/legal_pages.py` and verified against `eb_guides_legal.js` fallback rendering.
Enforces strict HTML escaping, allowlisted `https://` and `mailto:` hrefs, bounded `h1`..`h6`
headings (never spinning on `#####` or empty `#` lines), blockquotes, lists, and paragraphs.
"""

import html
import re
from typing import Callable, List, Optional

INTERNAL_GUIDE_HREF_RE = re.compile(
    r"\A/guides/([a-z0-9]+(?:-[a-z0-9]+)*)/(?:#([a-z0-9]+(?:-[a-z0-9]+)*))?\Z"
)
ALLOWED_SAFE_HREF_RE = re.compile(
    r"\A(?:https://[A-Za-z0-9._~:/?#\[\]@!$&'()*+,;=%-]+|"
    r"mailto:[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|"
    r"/guides/[a-z0-9]+(?:-[a-z0-9]+)*/(?:#[a-z0-9]+(?:-[a-z0-9]+)*)?)\Z"
)
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")
_ORDERED_ITEM_RE = re.compile(r"^\d+\.\s+(.+)$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?[\s:-]+\|[\s|:-]*$")
_CHART_TAG_LINE_RE = re.compile(r"^\{\{chart:([A-Za-z0-9_-]+)\}\}$")
_CHART_TAG_INLINE_RE = re.compile(r"\{\{chart:([A-Za-z0-9_-]+)\}\}")


def slugify_heading(heading_text: str) -> str:
    """Returns a deterministic lowercase kebab-case anchor ID matching `eb_guides_legal.js`."""
    plain = _MD_LINK_RE.sub(r"\1", str(heading_text or ""))
    plain = re.sub(r"[`*_~]+", "", plain)
    plain = plain.replace("'", "").replace("\u2019", "")
    return re.sub(r"[^a-z0-9]+", "-", plain.lower()).strip("-")


def _split_gfm_table_row(line: str) -> List[str]:
    clean = str(line or "").strip()
    if clean.startswith("|"):
        clean = clean[1:]
    if clean.endswith("|"):
        clean = clean[:-1]
    return [cell.strip() for cell in clean.split("|")]


def sanitize_safe_href(raw_href: str) -> Optional[str]:
    """Returns stripped `raw_href` strictly for `https://`, `mailto:`, or `/guides/<slug>/[#anchor]`, else `None`."""
    if not isinstance(raw_href, str):
        return None
    clean = raw_href.strip()
    if not clean or not ALLOWED_SAFE_HREF_RE.match(clean):
        return None
    return clean


def format_inline_markdown(raw_text: str) -> str:
    """Renders inline code, safe `https://`/`mailto:` links, bold, and italics with strict HTML escaping."""
    tokens: List[str] = []

    def _stash(html_fragment: str) -> str:
        idx = len(tokens)
        tokens.append(html_fragment)
        return f"\x00TOK_{idx}\x00"

    # 1. Tokenize inline backtick code spans first so contents are never parsed as links/emphasis
    text = re.sub(
        r"`([^`]+)`",
        lambda m: _stash(f"<code>{html.escape(m.group(1), quote=True)}</code>"),
        str(raw_text),
    )

    # 2. Tokenize allowlisted Markdown links (`https://...` and `mailto:...`)
    def _replace_link(match: re.Match[str]) -> str:
        label_raw = match.group(1)
        href_clean = sanitize_safe_href(match.group(2))
        if href_clean is None:
            return html.escape(match.group(0), quote=True)
        safe_href = html.escape(href_clean, quote=True)
        safe_label = html.escape(label_raw, quote=True)
        safe_label = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", safe_label)
        if href_clean.startswith("https://"):
            return _stash(
                f'<a href="{safe_href}" target="_blank" rel="noopener noreferrer">{safe_label}</a>'
            )
        return _stash(f'<a href="{safe_href}">{safe_label}</a>')

    text = _MD_LINK_RE.sub(_replace_link, text)

    # 3. Escape all remaining raw text, then apply bold and italic markers
    escaped = html.escape(text, quote=True)
    escaped = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"(^|[^*])\*([^*]+)\*(?!\*)", r"\1<em>\2</em>", escaped)

    # 4. Restore stashed `<code>` and `<a>` fragments
    return re.sub(
        r"\x00TOK_(\d+)\x00",
        lambda m: tokens[int(m.group(1))],
        escaped,
    )


def render_markdown_to_html(
    markdown_text: str,
    *,
    demote_headings: bool = True,
    chart_renderer: Optional[Callable[[str], str]] = None,
    table_region_label: str = "Reference table",
) -> str:
    """
    Converts Markdown prose into clean semantic HTML (headings, fenced code blocks,
    GFM tables, blockquotes, lists, paragraphs, and optional `{{chart:<id>}}` figures).

    When `demote_headings=True`, Markdown `#`..`#####+` map to `<h2>`..`<h6>` so `.app-bar`
    retains the sole page `<h1>`. Empty `#` lines advance `idx` cleanly (`MF-13`).
    """
    lines = str(markdown_text or "").splitlines()
    blocks: List[str] = []
    seen_heading_ids: dict[str, int] = {}
    idx = 0
    n = len(lines)
    esc_table_label = html.escape(str(table_region_label or "Reference table"), quote=True)

    while idx < n:
        raw_line = lines[idx]
        stripped = raw_line.strip()

        if not stripped:
            idx += 1
            continue

        if stripped in ("---", "***", "___"):
            blocks.append("<hr>")
            idx += 1
            continue

        if stripped.startswith("```"):
            idx += 1
            code_lines: List[str] = []
            while idx < n and not lines[idx].strip().startswith("```"):
                code_lines.append(lines[idx])
                idx += 1
            if idx < n and lines[idx].strip().startswith("```"):
                idx += 1
            blocks.append(f"<pre><code>{html.escape(chr(10).join(code_lines))}</code></pre>")
            continue

        if chart_renderer is not None:
            m_chart = _CHART_TAG_LINE_RE.match(stripped)
            if m_chart:
                blocks.append(str(chart_renderer(m_chart.group(1))))
                idx += 1
                continue

        if stripped.startswith("#"):
            hashes = len(stripped) - len(stripped.lstrip("#"))
            heading_text = stripped[hashes:].strip()
            if not heading_text:
                idx += 1
                continue
            clamped_hashes = min(max(1, hashes), 6)
            tag_level = min(6, clamped_hashes + 1) if demote_headings else clamped_hashes
            base_id = slugify_heading(heading_text)
            id_attr = ""
            if base_id:
                count = seen_heading_ids.get(base_id, 0) + 1
                seen_heading_ids[base_id] = count
                final_id = base_id if count == 1 else f"{base_id}-{count}"
                id_attr = f' id="{html.escape(final_id, quote=True)}"'
            blocks.append(
                f"<h{tag_level}{id_attr}>{format_inline_markdown(heading_text)}</h{tag_level}>"
            )
            idx += 1
            continue

        if "|" in stripped and idx + 1 < n and _TABLE_SEP_RE.match(lines[idx + 1]):
            headers = _split_gfm_table_row(stripped)
            idx += 2
            body_rows: List[List[str]] = []
            while idx < n:
                cur_row = lines[idx].strip()
                if not cur_row or "|" not in cur_row:
                    break
                body_rows.append(_split_gfm_table_row(cur_row))
                idx += 1
            th_html = "".join(f"<th>{format_inline_markdown(h)}</th>" for h in headers)
            tr_html_parts: List[str] = []
            for row_cells in body_rows:
                padded = row_cells + [""] * max(0, len(headers) - len(row_cells))
                tds = "".join(f"<td>{format_inline_markdown(c)}</td>" for c in padded[: len(headers)])
                tr_html_parts.append(f"<tr>{tds}</tr>")
            blocks.append(
                f'<div tabindex="0" role="region" aria-label="{esc_table_label}" class="table-wrapper">'
                f'<table class="data-table"><thead><tr>{th_html}</tr></thead>'
                f"<tbody>{''.join(tr_html_parts)}</tbody></table></div>"
            )
            continue

        if stripped.startswith(">"):
            quote_parts: List[str] = []
            while idx < n and lines[idx].strip().startswith(">"):
                q_line = lines[idx].strip()[1:].strip()
                if q_line:
                    quote_parts.append(format_inline_markdown(q_line))
                idx += 1
            if quote_parts:
                blocks.append(
                    f'<blockquote class="guide-blockquote">{" ".join(quote_parts)}</blockquote>'
                )
            continue

        if stripped.startswith(("* ", "- ")):
            ul_items: List[str] = []
            while idx < n:
                s_item = lines[idx].strip()
                if not s_item.startswith(("* ", "- ")):
                    break
                ul_items.append(f"<li>{format_inline_markdown(s_item[2:].strip())}</li>")
                idx += 1
            blocks.append(f"<ul>{''.join(ul_items)}</ul>")
            continue

        m_ol = _ORDERED_ITEM_RE.match(stripped)
        if m_ol:
            ol_items: List[str] = []
            while idx < n:
                m_cur = _ORDERED_ITEM_RE.match(lines[idx].strip())
                if not m_cur:
                    break
                ol_items.append(f"<li>{format_inline_markdown(m_cur.group(1).strip())}</li>")
                idx += 1
            blocks.append(f"<ol>{''.join(ol_items)}</ol>")
            continue

        para_parts: List[str] = []
        while idx < n:
            cur = lines[idx].strip()
            if (
                not cur
                or cur in ("---", "***", "___")
                or cur.startswith("#")
                or cur.startswith("```")
                or cur.startswith(">")
                or cur.startswith(("* ", "- "))
                or _ORDERED_ITEM_RE.match(cur)
                or (chart_renderer is not None and _CHART_TAG_LINE_RE.match(cur))
                or ("|" in cur and idx + 1 < n and _TABLE_SEP_RE.match(lines[idx + 1]))
            ):
                break
            para_parts.append(format_inline_markdown(cur))
            idx += 1
        if para_parts:
            joined = " ".join(para_parts)
            if chart_renderer is not None and _CHART_TAG_INLINE_RE.search(joined):
                joined = _CHART_TAG_INLINE_RE.sub(
                    lambda m: f"</p>{chart_renderer(m.group(1))}<p>",
                    joined,
                )
            blocks.append(f"<p>{joined}</p>".replace("<p></p>", ""))

    return "\n".join(blocks)
