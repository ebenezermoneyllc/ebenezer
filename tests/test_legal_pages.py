"""
Unit and copy-parity tests for `ebenezer/legal_pages.py` and `ebenezer/data/legal/*.md`.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ebenezer.legal_pages import (
    DEFAULT_LEGAL_DIR,
    LEGAL_PAGE_SLUGS,
    get_legal_page,
    list_legal_pages,
    list_legal_pages_with_html,
    render_legal_markdown_to_html,
    validate_legal_slug,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_validate_legal_slug_rejects_bool_non_str_and_unknown_slugs() -> None:
    for slug in LEGAL_PAGE_SLUGS:
        assert validate_legal_slug(slug) == slug

    for bad_type in (True, False, None, 42, 3.14, ["about"], {"slug": "privacy"}):
        with pytest.raises(ValueError, match="must be a string"):
            validate_legal_slug(bad_type)  # type: ignore[arg-type]

    for bad_slug in ("", " about", "about ", "ABOUT", "../about", "faq", "a/b", "priv\x00acy"):
        with pytest.raises(KeyError):
            validate_legal_slug(bad_slug)


def test_render_legal_markdown_ordered_lists_headings_and_safe_links() -> None:
    md = "\n".join(
        [
            "# Privacy Overview",
            "",
            "1. Local `SQLite` storage on your machine.",
            "2. Optional **read-only** statement imports.",
            "3. Contact [support@ebenezermoney.com](mailto:support@ebenezermoney.com) or [Ebenezer Money](https://ebenezermoney.com).",
            "",
            "Unsafe link: [click](javascript:alert(1)) and <script>alert(1)</script>.",
        ]
    )
    rendered = render_legal_markdown_to_html(md)

    # Top-level Markdown `#` renders as `<h2>` with a deterministic anchor `id` so `.app-bar` keeps sole page `<h1>`
    assert '<h2 id="privacy-overview">Privacy Overview</h2>' in rendered
    assert "<ol>" in rendered and "</ol>" in rendered
    assert "<li>Local <code>SQLite</code> storage on your machine.</li>" in rendered
    assert "<li>Optional <strong>read-only</strong> statement imports.</li>" in rendered
    assert '<a href="mailto:support@ebenezermoney.com">support@ebenezermoney.com</a>' in rendered
    assert (
        '<a href="https://ebenezermoney.com" target="_blank" rel="noopener noreferrer">Ebenezer Money</a>'
        in rendered
    )
    assert "javascript:alert(1)" in rendered
    assert 'href="javascript:' not in rendered
    assert "<script>" not in rendered
    assert "&lt;script&gt;" in rendered


def test_legal_dir_rejects_symlinks_missing_files_and_empty_markdown(tmp_path: Path) -> None:
    valid_dir = tmp_path / "legal_ok"
    valid_dir.mkdir()
    for slug in LEGAL_PAGE_SLUGS:
        (valid_dir / f"{slug}.md").write_text(f"# {slug.title()}\n\nBody for {slug}.\n", encoding="utf-8")

    listed = list_legal_pages(legal_dir=valid_dir)
    assert [row["slug"] for row in listed] == list(LEGAL_PAGE_SLUGS)
    pages_html = list_legal_pages_with_html(legal_dir=valid_dir)
    pages_html["about"]["title"] = "Mutated Copy"
    assert get_legal_page("about", legal_dir=valid_dir)["title"] == "About Ebenezer Money"

    # 1. Missing directory
    with pytest.raises(RuntimeError, match="missing or invalid"):
        list_legal_pages(legal_dir=tmp_path / "does_not_exist")

    # 2. Symlinked directory rejected
    dir_link = tmp_path / "legal_dir_symlink"
    dir_link.symlink_to(valid_dir)
    with pytest.raises(RuntimeError, match="missing or invalid"):
        list_legal_pages(legal_dir=dir_link)

    # 3. Empty / whitespace-only Markdown file rejected
    empty_dir = tmp_path / "legal_empty"
    empty_dir.mkdir()
    for slug in LEGAL_PAGE_SLUGS:
        content = "   \n\t  " if slug == "privacy" else f"# {slug}\n\nNon-empty."
        (empty_dir / f"{slug}.md").write_text(content, encoding="utf-8")
    with pytest.raises(RuntimeError, match="cannot be empty"):
        get_legal_page("privacy", legal_dir=empty_dir)

    # 4. Symlinked Markdown file pointing outside `legal_dir` rejected
    outside_md = tmp_path / "outside_secret.md"
    outside_md.write_text("# Secret\n\nOutside legal dir.", encoding="utf-8")
    escape_dir = tmp_path / "legal_escape"
    escape_dir.mkdir()
    for slug in LEGAL_PAGE_SLUGS:
        target = escape_dir / f"{slug}.md"
        if slug == "terms":
            target.symlink_to(outside_md)
        else:
            target.write_text(f"# {slug}\n\nValid body.", encoding="utf-8")
    with pytest.raises(RuntimeError, match="missing"):
        get_legal_page("terms", legal_dir=escape_dir)


def test_privacy_policy_settings_labels_match_index_html() -> None:
    privacy_page = get_legal_page("privacy", legal_dir=DEFAULT_LEGAL_DIR)
    privacy_md = privacy_page["body_markdown"]
    index_html = (REPO_ROOT / "ebenezer" / "templates" / "index.html").read_text(encoding="utf-8")

    expected_settings_labels = (
        "Refresh prices",
        "Only when I press Refresh",
        "Intraday quote refresh (market hours)",
        "Manual only (on Refresh)",
    )
    for label in expected_settings_labels:
        assert label in privacy_md, f"Expected Settings label {label!r} in privacy.md"
        assert label in index_html, f"Privacy Policy Settings label {label!r} missing from index.html"

    assert "set to `Disabled`" not in privacy_md
    assert "to Disabled in Settings" not in privacy_md


def test_terms_and_license_colorado_llc_and_governing_law_parity() -> None:
    terms_page = get_legal_page("terms", legal_dir=DEFAULT_LEGAL_DIR)
    terms_md = terms_page["body_markdown"]
    privacy_md = get_legal_page("privacy", legal_dir=DEFAULT_LEGAL_DIR)["body_markdown"]
    about_md = get_legal_page("about", legal_dir=DEFAULT_LEGAL_DIR)["body_markdown"]
    license_text = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")

    assert "Functional Source License, Version 1.1, ALv2 Future License" in license_text
    assert "FSL-1.1-ALv2" in license_text
    assert "Copyright © 2026 Ebenezer Money LLC" in license_text
    assert "Apache License, Version 2.0" in license_text
    assert "Competing Use" in license_text
    assert "EBENEZER LLC" not in license_text

    assert "Ebenezer Money LLC" in terms_md
    assert "Colorado limited liability company" in terms_md
    assert "FSL-1.1-ALv2" in terms_md
    assert "https://github.com/ebenezermoneyllc/ebenezer" in terms_md
    assert "Governing Law" in terms_md
    assert "laws of the State of Colorado" in terms_md
    assert "EBENEZER LLC" not in terms_md
    assert "Source-Available Personal License" not in terms_md

    assert "FSL-1.1-ALv2" in privacy_md
    assert "Cloudflare D1" not in privacy_md
    assert "Interest Waitlist" not in privacy_md

    assert "mid-1990s" in about_md
    assert "https://github.com/ebenezermoneyllc/ebenezer" in about_md
    assert "2,400+ automated tests" in about_md
    assert "more lines of test code than application code" in about_md
    assert "90%+" in about_md and "95%+" in about_md
    assert "cent-exact split and paired-transfer conservation" in about_md
    assert "headless Chrome GUI suites" in about_md

    disclaimer_md = get_legal_page("disclaimer", legal_dir=DEFAULT_LEGAL_DIR)["body_markdown"]
    assert "trademarks of their respective owners" in disclaimer_md
    assert "not affiliated with or endorsed by them" in disclaimer_md


def test_notice_tdmrep_and_terms_tdm_reservation_parity() -> None:
    from ebenezer.db.backup_validators import parse_strict_json_str

    expected_policy_anchor = "4-text-and-data-mining-tdm-ai-training-reservation"
    expected_policy_url = f"https://ebenezermoney.com/terms/#{expected_policy_anchor}"

    notice_path = REPO_ROOT / "NOTICE"
    assert notice_path.is_file()
    notice_text = notice_path.read_text(encoding="utf-8")
    for required_token in (
        "Copyright © 2026 Ebenezer Money LLC",
        "FSL-1.1-ALv2",
        "CC BY-NC-ND 4.0",
        "Directive (EU) 2019/790",
        "Regulation (EU) 2024/1689",
        "tdm-reservation: 1",
        expected_policy_url,
        ".agents/AGENTS.md",
        "python -m ebenezer --mcp",
        "Permitted Purpose",
    ):
        assert required_token in notice_text, f"Missing {required_token!r} in NOTICE"

    repo_tdmrep_path = REPO_ROOT / ".well-known" / "tdmrep.json"
    assert repo_tdmrep_path.is_file()
    repo_tdmrep = parse_strict_json_str(repo_tdmrep_path.read_text(encoding="utf-8"))
    assert repo_tdmrep == [
        {
            "location": "/",
            "tdm-reservation": 1,
            "tdm-policy": expected_policy_url,
        }
    ]

    terms_page = get_legal_page("terms", legal_dir=DEFAULT_LEGAL_DIR)
    assert f'id="{expected_policy_anchor}"' in terms_page["body_html"]
    assert "Directive (EU) 2019/790" in terms_page["body_markdown"]
    assert "TDMRep" in terms_page["body_markdown"]
    assert ".agents/AGENTS.md" in terms_page["body_markdown"]
    assert "python -m ebenezer --mcp" in terms_page["body_markdown"]
