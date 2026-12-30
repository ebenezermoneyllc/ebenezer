"""
Hermetic schema, security, hygiene, and catalog ordering tests for `ebenezer.guides_loader`.
"""

import json
from pathlib import Path
from typing import Any, Dict

import pytest

from ebenezer.guides_loader import (
    DEFAULT_GUIDES_DIR,
    get_guide,
    list_guides,
    validate_guide_dict,
)


def _sample_guide(
    slug: str = "compounding-thousand-monthly",
    track_id: str = "saving_and_compounding",
    track_title: str = "Saving & Compounding",
    order: int = 2,
    body_markdown: str = (
        "## Why Monthly Consistency Wins\n\n"
        "I model saving $1,000/month into a $50,000 starting portfolio using g ≈ μ - σ² / 2.\n\n"
        "{{chart:wealth_curve}}\n"
    ),
) -> Dict[str, Any]:
    return {
        "slug": slug,
        "title": "How $1,000/Month Compounds Over 30 Years",
        "track_id": track_id,
        "track_title": track_title,
        "order": order,
        "summary": "I trace 30-year real wealth growth when saving $1,000 per month across market cycles.",
        "reading_minutes": 6,
        "related_tab": "projections",
        "body_markdown": body_markdown,
    }


def _sample_charts() -> Dict[str, Any]:
    return {
        "wealth_curve": {
            "title": "30-Year Real Balance Growth ($1,000/Month)",
            "subtitle": "Inflation-adjusted portfolio growth with Single Moving Average (SMA) comparison",
            "data": [
                {
                    "type": "scatter",
                    "mode": "lines",
                    "name": "S&P 500 Buy & Hold",
                    "x": [0, 10, 20, 30],
                    "y": [50000.0, 245000.0, 610000.0, 1285000.0],
                    "hovertemplate": "Year %{x}: $%{y:,.0f}<extra></extra>",
                }
            ],
            "layout": {
                "xaxis": {"title": "Years Invested"},
                "yaxis": {"title": "Real Portfolio Value ($)", "tickprefix": "$", "type": "log"},
            },
        }
    }


def _write_guide_bundle(base_dir: Path, guide: Dict[str, Any], charts: Dict[str, Any]) -> Path:
    gdir = base_dir / str(guide["slug"])
    gdir.mkdir(parents=True, exist_ok=True)
    meta_only = {k: v for k, v in guide.items() if k != "body_markdown"}
    (gdir / "guide.json").write_text(json.dumps(meta_only, indent=2), encoding="utf-8")
    (gdir / "guide.md").write_text(str(guide["body_markdown"]), encoding="utf-8")
    (gdir / "charts.json").write_text(json.dumps(charts, indent=2), encoding="utf-8")
    return gdir


def test_empty_or_nonexistent_guides_dir_returns_empty_list(tmp_path: Path):
    """Verifies `list_guides` returns `[]` cleanly when directory does not exist yet or is empty."""
    assert DEFAULT_GUIDES_DIR.name == "guides"
    missing_dir = tmp_path / "does_not_exist"
    assert list_guides(guides_dir=missing_dir) == []

    empty_dir = tmp_path / "empty_guides"
    empty_dir.mkdir()
    assert list_guides(guides_dir=empty_dir) == []


def test_list_guides_track_ordering_and_get_guide_roundtrip(tmp_path: Path):
    """Verifies `list_guides` sorts by `(track_order, order)` and omits heavy body/chart payloads."""
    _write_guide_bundle(
        tmp_path,
        _sample_guide(
            slug="bond-duration-choice",
            track_id="diversification_bonds_and_trend_rules",
            track_title="Portfolio Diversification, Bonds, TIPS & Trend Rules",
            order=3,
        ),
        _sample_charts(),
    )
    _write_guide_bundle(
        tmp_path,
        _sample_guide(
            slug="delaying-savings-cost",
            track_id="saving_and_compounding",
            track_title="Saving & Compounding",
            order=3,
        ),
        _sample_charts(),
    )
    _write_guide_bundle(
        tmp_path,
        _sample_guide(
            slug="compounding-thousand-monthly",
            track_id="saving_and_compounding",
            track_title="Saving & Compounding",
            order=2,
        ),
        _sample_charts(),
    )
    _write_guide_bundle(
        tmp_path,
        _sample_guide(
            slug="swr-basics",
            track_id="safe_withdrawals_and_guardrails",
            track_title="Safe Withdrawals & Guardrails",
            order=1,
        ),
        _sample_charts(),
    )

    catalog = list_guides(guides_dir=tmp_path)
    assert [g["slug"] for g in catalog] == [
        "compounding-thousand-monthly",
        "delaying-savings-cost",
        "swr-basics",
        "bond-duration-choice",
    ]
    for item in catalog:
        assert "body_markdown" not in item
        assert "charts" not in item
        assert item["chart_count"] == 1
        assert "why monthly consistency wins" in item["headings_text"]
        assert "1000/month" in item["search_terms"]
        assert "50000" in item["search_terms"]

    loaded = get_guide("compounding-thousand-monthly", guides_dir=tmp_path)
    assert loaded["slug"] == "compounding-thousand-monthly"
    assert "wealth_curve" in loaded["charts"]
    assert loaded["charts"]["wealth_curve"]["data"][0]["y"][-1] == 1285000.0


def test_get_guide_slug_security_and_missing_errors(tmp_path: Path):
    """Verifies unsafe slugs raise `ValueError`, missing slugs raise `KeyError`, and missing charts.json raises `ValueError`."""
    _write_guide_bundle(tmp_path, _sample_guide(), _sample_charts())

    for bad_slug in ("", "../secret", "a/b", "Upper-Case", "has space", " leading", "trailing-"):
        with pytest.raises(ValueError, match="slug"):
            get_guide(bad_slug, guides_dir=tmp_path)

    with pytest.raises(KeyError, match="Guide not found"):
        get_guide("nonexistent-guide", guides_dir=tmp_path)

    # Missing guide.md raises ValueError
    no_md_dir = tmp_path / "missing-md"
    no_md_dir.mkdir()
    sample_no_md = {k: v for k, v in _sample_guide(slug="missing-md").items() if k != "body_markdown"}
    (no_md_dir / "guide.json").write_text(json.dumps(sample_no_md), encoding="utf-8")
    (no_md_dir / "charts.json").write_text(json.dumps(_sample_charts()), encoding="utf-8")
    with pytest.raises(ValueError, match="Missing required guide.md"):
        get_guide("missing-md", guides_dir=tmp_path)

    # Embedded body_markdown inside guide.json raises ValueError
    inline_md_dir = tmp_path / "inline-md"
    inline_md_dir.mkdir()
    (inline_md_dir / "guide.json").write_text(json.dumps(_sample_guide(slug="inline-md")), encoding="utf-8")
    (inline_md_dir / "guide.md").write_text("## Intro\n\n{{chart:wealth_curve}}\n", encoding="utf-8")
    (inline_md_dir / "charts.json").write_text(json.dumps(_sample_charts()), encoding="utf-8")
    with pytest.raises(ValueError, match="must not embed 'body_markdown'"):
        get_guide("inline-md", guides_dir=tmp_path)

    # Missing charts.json raises ValueError
    broken_dir = tmp_path / "missing-charts"
    broken_dir.mkdir()
    sample_mc = _sample_guide(slug="missing-charts")
    (broken_dir / "guide.json").write_text(
        json.dumps({k: v for k, v in sample_mc.items() if k != "body_markdown"}),
        encoding="utf-8",
    )
    (broken_dir / "guide.md").write_text(str(sample_mc["body_markdown"]), encoding="utf-8")
    with pytest.raises(ValueError, match="Missing required charts.json"):
        get_guide("missing-charts", guides_dir=tmp_path)

    # Slug mismatch between directory and guide.json raises ValueError
    mismatch_dir = tmp_path / "folder-slug"
    mismatch_dir.mkdir()
    sample_mm = _sample_guide(slug="other-slug")
    (mismatch_dir / "guide.json").write_text(
        json.dumps({k: v for k, v in sample_mm.items() if k != "body_markdown"}),
        encoding="utf-8",
    )
    (mismatch_dir / "guide.md").write_text(str(sample_mm["body_markdown"]), encoding="utf-8")
    (mismatch_dir / "charts.json").write_text(json.dumps(_sample_charts()), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match guide.json slug"):
        get_guide("folder-slug", guides_dir=tmp_path)


def test_validate_guide_dict_rejects_branding_latex_jargon_and_plural_voice():
    """Verifies copy hygiene guards catch forbidden branding, LaTeX, clichés, jargon, and plural pronouns."""
    # Valid currency ($1,000 + $50,000 on same line), Markdown ($) table headers,
    # native Unicode math, and Plotly trace type="waterfall" + $%{y:,.0f} pass cleanly.
    g_valid_table = _sample_guide(
        body_markdown=(
            "| Starting Balance ($) | Ending Balance ($) |\n"
            "| :--- | :--- |\n"
            "| $50,000 | $1,285,000 |\n\n"
            "I compare compounding using g ≈ μ - σ² / 2.\n\n"
            "{{chart:wealth_curve}}\n"
        )
    )
    c_valid_waterfall = _sample_charts()
    c_valid_waterfall["wealth_curve"]["data"][0]["type"] = "waterfall"
    validate_guide_dict(g_valid_table, c_valid_waterfall)

    # 1. External branding & commercial personal-finance vendor neutrality
    forbidden_brand = "Algorithmic" + "FIRE"
    g_brand = _sample_guide()
    g_brand["summary"] = f"Ported from {forbidden_brand} analysis."
    with pytest.raises(ValueError, match="Forbidden external branding"):
        validate_guide_dict(g_brand, _sample_charts())

    for vendor_sentence in (
        "Users migrating from Quicken track recurring bills differently.",
        "Unlike Moneydance or GnuCash, this model simulates taxes.",
        "Comparing Boldin and NewRetirement bracket sweeps.",
        "Tools like ProjectionLab run Monte Carlo projections.",
        "Monthly trackers such as Monarch, YNAB, and Actual Budget drift over time.",
    ):
        g_vendor = _sample_guide(body_markdown=f"{vendor_sentence}\n\n{{{{chart:wealth_curve}}}}\n")
        with pytest.raises(ValueError, match="Forbidden external vendor name"):
            validate_guide_dict(g_vendor, _sample_charts())

    # 2. LaTeX delimiters and commands
    for latex_snippet in (
        r"The drag formula is \( g = \mu \) per year.",
        r"Block equation: $$ r = 0.04 $$",
        r"Approximate drag \approx 1.1% per year.",
        r"Fraction \frac{1}{12} of annual budget.",
        "Inline math $g = mu - sigma^2 / 2$ in prose.",
    ):
        g_tex = _sample_guide(body_markdown=f"{latex_snippet}\n\n{{{{chart:wealth_curve}}}}\n")
        with pytest.raises(ValueError, match="Forbidden LaTeX"):
            validate_guide_dict(g_tex, _sample_charts())

    # 3. Banned clichés, terminology, and UI jargon
    for banned_phrase in (
        "I delve into historical stock returns.",
        "This creates a robust retirement plan.",
        "Across shifting market regimes, bonds struggled.",
        "Roth tax arbitrage lowers lifetime taxes.",
        "Using a 200-day Simple Moving Average rule.",
        "A research-grade simulation of bond yields.",
        "Portfolio decumulation requires discipline.",
        "Track lumpy replacement outlays carefully.",
    ):
        g_jargon = _sample_guide(body_markdown=f"{banned_phrase}\n\n{{{{chart:wealth_curve}}}}\n")
        with pytest.raises(ValueError, match="Banned cliché or jargon"):
            validate_guide_dict(g_jargon, _sample_charts())

    # 4. First-person plural drift
    g_plural = _sample_guide(body_markdown="Here we compare stocks and bonds.\n\n{{chart:wealth_curve}}\n")
    with pytest.raises(ValueError, match="First-person plural"):
        validate_guide_dict(g_plural, _sample_charts())

    # 5. Control-theory / solver jargon banned in public guides
    for solver_jargon in (
        "Closed-loop Monte Carlo replay adjusts conversions each year.",
        "Open-loop schedules break during downturns.",
        "A non-stationary withdrawal rule adapts across phases.",
        "A stationary 1D sweep checks one bracket ceiling.",
        "Querying the cached 3D/4D policy surface during bear markets.",
        "Stage-1 maps the grid and Stage-2 refines cliffs.",
        "Exact Form 8606 FIFO ordering tracks conversion vintages.",
        "Total friction sums taxes and healthcare.",
    ):
        g_solver = _sample_guide(body_markdown=f"{solver_jargon}\n\n{{{{chart:wealth_curve}}}}\n")
        with pytest.raises(ValueError, match="Banned cliché or jargon"):
            validate_guide_dict(g_solver, _sample_charts())

    # 6. Leaked internal code identifiers and repo paths
    for leaked_id in (
        "The runway gate B_5yr enforces 5 years of cash.",
        "Hold T_grown + R_grown + C_grown constant.",
        "Enable tax_efficient placement by default.",
        "Loaded via from_register balances.",
        "Implemented inside ebenezer/finance/tax_engine.py.",
        "Run scripts/guides/generate_charts.py to refresh.",
    ):
        g_code = _sample_guide(body_markdown=f"{leaked_id}\n\n{{{{chart:wealth_curve}}}}\n")
        with pytest.raises(ValueError, match="Leaked internal code identifier"):
            validate_guide_dict(g_code, _sample_charts())

    # 7. Stacked back-to-back chart placeholders without intervening prose
    two_charts = _sample_charts()
    two_charts["second_curve"] = dict(two_charts["wealth_curve"])
    g_stacked = _sample_guide(
        body_markdown="Intro paragraph.\n\n{{chart:wealth_curve}}\n\n{{chart:second_curve}}\n"
    )
    with pytest.raises(ValueError, match="Stacked chart placeholders"):
        validate_guide_dict(g_stacked, two_charts)

    # Intervening prose between charts passes cleanly
    g_spaced = _sample_guide(
        body_markdown=(
            "Intro paragraph.\n\n"
            "{{chart:wealth_curve}}\n\n"
            "Explanatory prose between charts.\n\n"
            "{{chart:second_curve}}\n"
        )
    )
    validate_guide_dict(g_spaced, two_charts)


def test_validate_guide_dict_chart_placeholders_and_finite_numbers(tmp_path: Path):
    """Verifies placeholder-to-chart matching and strict rejection of NaN/Infinity values."""
    # Missing chart in charts.json
    g_missing = _sample_guide(
        body_markdown="Intro text.\n\n{{chart:wealth_curve}}\n\n{{chart:drawdown_curve}}\n"
    )
    with pytest.raises(ValueError, match="missing from charts.json"):
        validate_guide_dict(g_missing, _sample_charts())

    # Orphan chart in charts.json not referenced in body_markdown
    extra_charts = _sample_charts()
    extra_charts["unused_chart"] = dict(extra_charts["wealth_curve"])
    with pytest.raises(ValueError, match="not referenced in body_markdown"):
        validate_guide_dict(_sample_guide(), extra_charts)

    # Malformed placeholder syntax
    g_malformed = _sample_guide(body_markdown="Intro.\n\n{{chart: bad space }}\n")
    with pytest.raises(ValueError, match="Malformed chart placeholder"):
        validate_guide_dict(g_malformed, _sample_charts())

    # Non-finite float (NaN / Inf) in chart data or layout
    for bad_num in (float("nan"), float("inf"), float("-inf")):
        bad_charts = _sample_charts()
        bad_charts["wealth_curve"]["data"][0]["y"] = [100.0, bad_num]
        with pytest.raises(ValueError, match="Non-finite numeric value"):
            validate_guide_dict(_sample_guide(), bad_charts)

    # Raw JSON NaN on disk rejected by get_guide strict JSON parser
    nan_dir = tmp_path / "nan-guide"
    nan_dir.mkdir()
    sample_nan = _sample_guide(slug="nan-guide")
    (nan_dir / "guide.json").write_text(
        json.dumps({k: v for k, v in sample_nan.items() if k != "body_markdown"}),
        encoding="utf-8",
    )
    (nan_dir / "guide.md").write_text(str(sample_nan["body_markdown"]), encoding="utf-8")
    (nan_dir / "charts.json").write_text(
        '{"wealth_curve": {"title": "T", "subtitle": "S", "data": [{"y": [1.0, NaN]}], "layout": {}}}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Non-finite JSON constant"):
        get_guide("nan-guide", guides_dir=tmp_path)


def test_chart_helpers_cone_builders_cli_parser_and_viz_palette_validator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies `_chart_helpers.py` cone builders, `--end-date` parser, palette scanner, and offline `end_date` slicing."""
    from scripts.guides._chart_helpers import (
        CONE_BAND_INNER_RGBA,
        CONE_BAND_OUTER_RGBA,
        CONE_P50_MEDIAN,
        build_dual_cone_traces,
        build_wealth_cone_traces,
        find_non_viz_config_colors,
        parse_guide_cli_args,
    )
    from ebenezer.market_data import load_in_memory_eod_dataset

    cone = build_wealth_cone_traces(
        x=[0, 1, 2],
        p10=[100.0, 95.0, 90.0],
        p25=[100.0, 102.0, 104.0],
        p50=[100.0, 108.0, 116.0],
        p75=[100.0, 114.0, 130.0],
        p90=[100.0, 122.0, 148.0],
    )
    assert len(cone) == 5
    assert cone[1]["fillcolor"] == CONE_BAND_OUTER_RGBA
    assert cone[3]["fillcolor"] == CONE_BAND_INNER_RGBA
    assert cone[4]["line"]["color"] == CONE_P50_MEDIAN
    assert find_non_viz_config_colors({"demo": {"data": cone, "layout": {}}}) == []

    dual = build_dual_cone_traces(
        x=[0, 1],
        lower=[90.0, 95.0],
        upper=[110.0, 120.0],
        median=[100.0, 107.0],
        role="optimal",
        upper_name="Opt 75th",
        band_name="Opt 25th-75th",
        median_name="Opt Median",
    )
    assert len(dual) == 3
    assert find_non_viz_config_colors({"demo": {"data": dual, "layout": {}}}) == []

    off_palette = find_non_viz_config_colors(
        {"bad": {"data": [{"line": {"color": "#991b1b"}}], "layout": {"font": {"color": "#1e293b"}}}}
    )
    assert len(off_palette) == 2

    assert parse_guide_cli_args("test", []) is None
    assert parse_guide_cli_args("test", ["--end-date", "2026-11-25"]) == "2026-11-25"
    with pytest.raises(ValueError, match="Invalid --end-date"):
        parse_guide_cli_args("test", ["--end-date", "2026-13-45"])
    with pytest.raises(ValueError, match="--fred-api-key cannot be empty"):
        parse_guide_cli_args("test", ["--fred-api-key", "   "])

    import httpx
    from ebenezer.finance.historical_data import (
        clear_historical_memory_cache,
        load_fred_public_data,
        set_fred_api_key,
    )

    captured_fred_calls: list[tuple[str, dict]] = []

    class _FakeFredResp:
        status_code = 200

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"observations": [{"date": "2024-01-01", "value": "4.12"}]}

    def _fake_fred_get(self, url: str, params: dict | None = None, **kwargs):
        del self, kwargs
        captured_fred_calls.append((url, dict(params or {})))
        return _FakeFredResp()

    try:
        monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "0")
        monkeypatch.setattr(httpx.Client, "get", _fake_fred_get)
        parsed_end = parse_guide_cli_args(
            "test",
            ["--fred-api-key", "  cli_key_123  ", "--end-date", "2026-11-25"],
        )
        assert parsed_end == "2026-11-25"
        df_cli = load_fred_public_data("GS5", force_refresh=True)
        assert len(df_cli) == 1
        assert captured_fred_calls == [
            (
                "https://api.stlouisfed.org/fred/series/observations",
                {"series_id": "GS5", "api_key": "cli_key_123", "file_type": "json"},
            )
        ]
    finally:
        set_fred_api_key(None)
        clear_historical_memory_cache()

    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    sliced = load_in_memory_eod_dataset(["SPY", "QQQ"], end_date="2024-12-31")
    assert set(sliced["tickers"].keys()) == {"SPY", "QQQ"}
    assert all(str(row[0])[:10] <= "2024-12-31" for row in sliced["tickers"]["SPY"])
    assert all(str(ym)[:7] <= "2024-12" for ym in sliced["rf_by_month"].keys())
    with pytest.raises(ValueError, match="Invalid end_date"):
        load_in_memory_eod_dataset(["SPY"], end_date="not-a-date")


def test_all_committed_guide_charts_use_viz_config_palette() -> None:
    """Asserts every hex/rgba color across all 27 committed `charts.json` files comes strictly from `viz_config.py`."""
    from scripts.guides._chart_helpers import find_non_viz_config_colors

    catalog = list_guides()
    assert len(catalog) == 27
    chart_files = sorted(DEFAULT_GUIDES_DIR.glob("*/charts.json"))
    assert len(chart_files) == 27
    all_violations = []
    for cpath in chart_files:
        payload = json.loads(cpath.read_text(encoding="utf-8"))
        all_violations.extend(find_non_viz_config_colors(payload, path_prefix=cpath.parent.name))
    assert all_violations == [], f"Off-palette colors found in guide charts: {all_violations[:10]}"


def test_guide_chart_scripts_import_semantic_tokens_not_raw_hex() -> None:
    """AST-scans all 27 `scripts/guides/*/generate_charts.py` scripts for zero raw hexes or legacy hue imports."""
    import ast
    import re

    repo_root = Path(__file__).resolve().parent.parent
    scripts = sorted((repo_root / "scripts" / "guides").glob("*/generate_charts.py"))
    assert len(scripts) == 27
    hex_literal_re = re.compile(r"#[0-9a-fA-F]{3}(?:[0-9a-fA-F]{3})?\b")
    banned_legacy_names = {
        "COLOR_AMBER",
        "COLOR_AMBER_BRIGHT",
        "COLOR_BLUE",
        "COLOR_BLUE_LIGHT",
        "COLOR_GREEN",
        "COLOR_GREEN_DARK",
        "COLOR_GREEN_LIGHT",
        "COLOR_GREEN_MID",
        "COLOR_PURPLE",
        "COLOR_RED",
        "COLOR_RED_DARK",
        "COLOR_RED_SOFT",
        "COLOR_SKY",
        "COLOR_SLATE",
        "COLOR_TEAL",
    }

    for spath in scripts:
        tree = ast.parse(spath.read_text(encoding="utf-8"), filename=str(spath))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "scripts.guides._chart_helpers":
                imported = {alias.name for alias in node.names}
                overlap = sorted(imported & banned_legacy_names)
                assert not overlap, f"{spath.parent.name} imports banned legacy hue aliases: {overlap}"
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                s = node.value.strip()
                if hex_literal_re.fullmatch(s):
                    raise AssertionError(f"{spath.parent.name} embeds raw hex literal {s!r}")


def test_markdown_renderer_heading_anchors_and_internal_guide_links() -> None:
    """Verifies deterministic heading IDs, deduplication, and safe same-tab `/guides/<slug>/[#anchor]` links."""
    from ebenezer.markdown_renderer import (
        render_markdown_to_html,
        sanitize_safe_href,
        slugify_heading,
    )

    assert slugify_heading("2. How Ebenezer Money's Three Trend Rules Work") == (
        "2-how-ebenezer-moneys-three-trend-rules-work"
    )
    assert slugify_heading("What Safe Withdrawal Rate (SWR) Means in Practice") == (
        "what-safe-withdrawal-rate-swr-means-in-practice"
    )
    assert sanitize_safe_href("/guides/defending-savings-against-severe-downturns/") == (
        "/guides/defending-savings-against-severe-downturns/"
    )
    assert sanitize_safe_href(
        "/guides/defending-savings-against-severe-downturns/#2-how-ebenezer-moneys-three-trend-rules-work"
    ) is not None
    for bad in (
        "/guides/missing-slash",
        "/guides/../etc/passwd/",
        "/guides/UpperCase/",
        "/guides/valid/#BadAnchor",
        "javascript:alert(1)",
    ):
        assert sanitize_safe_href(bad) is None

    rendered = render_markdown_to_html(
        "## Overview\n\nSee [MMA](/guides/defending-savings-against-severe-downturns/#2-how-ebenezer-moneys-three-trend-rules-work).\n\n## Overview\n",
        demote_headings=False,
    )
    assert '<h2 id="overview">Overview</h2>' in rendered
    assert '<h2 id="overview-2">Overview</h2>' in rendered
    assert (
        '<a href="/guides/defending-savings-against-severe-downturns/#2-how-ebenezer-moneys-three-trend-rules-work">MMA</a>'
        in rendered
    )
    assert 'target="_blank"' not in rendered


def test_acronym_first_use_chart_order_and_cross_guide_anchor_validation(tmp_path: Path) -> None:
    """Verifies first-use acronym expansion, Tier 4 allowlist, chart ordering, and cross-guide anchor validation."""
    # Everyday Tier 4 U.S. finance acronyms (`IRA`, `401(k)`, `IRS`, `CPA`, `S&P 500`, `ETF`, `HSA`) pass unexpanded.
    g_tier4 = _sample_guide(
        body_markdown=(
            "## Tax-Advantaged Accounts\n\n"
            "I compare an IRA, 401(k), and HSA holding S&P 500 ETFs under IRS rules with a CPA.\n\n"
            "{{chart:wealth_curve}}\n"
        )
    )
    validate_guide_dict(g_tier4, _sample_charts())

    # Undefined and late-defined monitored acronyms raise ValueError
    g_undef_cagr = _sample_guide(
        body_markdown="## Intro\n\nThis portfolio delivered 8.5% CAGR.\n\n{{chart:wealth_curve}}\n"
    )
    with pytest.raises(ValueError, match="Acronym 'CAGR' used.*without an inline"):
        validate_guide_dict(g_undef_cagr, _sample_charts())

    g_late_swr = _sample_guide(
        body_markdown=(
            "## Intro\n\nA 4.0% SWR survived. Later I define Safe Withdrawal Rate (SWR).\n\n"
            "{{chart:wealth_curve}}\n"
        )
    )
    with pytest.raises(ValueError, match="Acronym 'SWR' used.*before its first inline definition"):
        validate_guide_dict(g_late_swr, _sample_charts())

    # Shorthand `Max DD` and unexplained summary acronyms are rejected
    g_max_dd = _sample_guide(
        body_markdown="## Intro\n\nMax DD was -20%.\n\n{{chart:wealth_curve}}\n"
    )
    with pytest.raises(ValueError, match="Shorthand 'Max DD'"):
        validate_guide_dict(g_max_dd, _sample_charts())

    g_bad_summary = _sample_guide()
    g_bad_summary["summary"] = "I compare Buy & Hold against Multi-Moving Average (MMA) trend rules."
    with pytest.raises(ValueError, match="Proprietary strategy acronym 'MMA'"):
        validate_guide_dict(g_bad_summary, _sample_charts())

    # Chart using short token BEFORE guide.md defines it is rejected
    g_chart_early = _sample_guide(
        body_markdown=(
            "## Intro\n\n{{chart:wealth_curve}}\n\n"
            "Compound Annual Growth Rate (CAGR) appears after the chart.\n"
        )
    )
    c_early = _sample_charts()
    c_early["wealth_curve"]["title"] = "30-Year Real CAGR Comparison"
    with pytest.raises(ValueError, match="uses 'CAGR' before it is defined"):
        validate_guide_dict(g_chart_early, c_early)

    # Corpus cross-link checks: missing target anchor and missing MMA attribution link fail
    trend_dir = tmp_path / "corpus_anchors"
    _write_guide_bundle(
        trend_dir,
        _sample_guide(
            slug="defending-savings-against-severe-downturns",
            track_id="diversification_bonds_and_trend_rules",
            track_title="Portfolio Diversification, Bonds, TIPS & Trend Rules",
            order=1,
            body_markdown=(
                "## 2. How Ebenezer Money's Three Trend Rules Work\n\n"
                "Multi-Moving Average (MMA) rotates into Treasury bills.\n\n"
                "{{chart:wealth_curve}}\n"
            ),
        ),
        _sample_charts(),
    )
    _write_guide_bundle(
        trend_dir,
        _sample_guide(
            slug="drawdown-test",
            order=1,
            body_markdown=(
                "## Intro\n\n"
                "See [Multi-Moving Average (MMA)](/guides/defending-savings-against-severe-downturns/#wrong-anchor).\n\n"
                "{{chart:wealth_curve}}\n"
            ),
        ),
        _sample_charts(),
    )
    with pytest.raises(ValueError, match="missing anchor '#wrong-anchor'"):
        list_guides(guides_dir=trend_dir)

    # Replace bad anchor with missing link altogether -> triggers mandatory MMA attribution error
    (trend_dir / "drawdown-test" / "guide.md").write_text(
        "## Intro\n\nMulti-Moving Average (MMA) cuts drawdowns.\n\n{{chart:wealth_curve}}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="mentions MMA/SMA without linking"):
        list_guides(guides_dir=trend_dir)

    # Valid anchor link passes cleanly
    (trend_dir / "drawdown-test" / "guide.md").write_text(
        "## Intro\n\n"
        "[Multi-Moving Average (MMA)](/guides/defending-savings-against-severe-downturns/#2-how-ebenezer-moneys-three-trend-rules-work) cuts drawdowns.\n\n"
        "{{chart:wealth_curve}}\n",
        encoding="utf-8",
    )
    assert len(list_guides(guides_dir=trend_dir)) == 2

