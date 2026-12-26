"""
Hermetic schema, hygiene, offline chart-reproduction, and financial-invariant tests
for Shard 4 financial guides (`taxes_roth_and_healthcare`, orders 1..5).
"""

import importlib.util
import json
from pathlib import Path
from typing import Any, Dict, FrozenSet, Tuple

import pytest

from scripts.guides._chart_helpers import (
    BUCKET_ROTH,
    BUCKET_TAXABLE,
    BUCKET_TRADITIONAL,
    find_non_viz_config_colors,
)
from ebenezer.config import FALLBACK_RISK_FREE_RATE
from ebenezer.finance.strategy_config import load_strategies
import ebenezer.market_data as market_data
from ebenezer.guides_loader import get_guide, validate_guide_dict

REPO_ROOT = Path(__file__).resolve().parent.parent

EXPECTED_SHARD_4_GUIDES: Tuple[Tuple[str, int, str, str], ...] = (
    (
        "roth-vs-traditional-ira-part-1-marginal-vs-effective-tax",
        1,
        "projections",
        "Roth vs. Traditional IRA (Part 1): Why Marginal vs. Effective Tax Rates Matter",
    ),
    (
        "roth-vs-traditional-ira-part-2-full-lifetime-plan",
        2,
        "projections",
        "Roth vs. Traditional IRA (Part 2): Full-Lifetime Conversions & Required Distributions",
    ),
    (
        "why-spreadsheets-fail-at-roth-conversions",
        3,
        "projections",
        "Why Retirement Spreadsheets Fail at Multi-Year Roth Conversions",
    ),
    (
        "early-retirement-aca-healthcare-planning",
        4,
        "projections",
        "Planning Early Retirement Around ACA Healthcare Subsidies",
    ),
    (
        "capital-gains-tax-impacts-on-trend-rules",
        5,
        "portfolios",
        "Capital Gains Tax Drag on Trend Rules: Taxable vs. Retirement Accounts",
    ),
)

EXPECTED_TRACK_ID = "taxes_roth_and_healthcare"
EXPECTED_TRACK_TITLE = "Taxes, Roth Conversions & Early-Retirement Healthcare"

PURE_STATUTORY_SHARD_4_SLUGS: FrozenSet[str] = frozenset(
    {
        "roth-vs-traditional-ira-part-1-marginal-vs-effective-tax",
        "roth-vs-traditional-ira-part-2-full-lifetime-plan",
        "why-spreadsheets-fail-at-roth-conversions",
        "early-retirement-aca-healthcare-planning",
    }
)


def _load_generator_module(slug: str) -> Any:
    script_path = REPO_ROOT / "scripts" / "guides" / slug / "generate_charts.py"
    assert script_path.is_file(), f"Missing chart generator script: {script_path}"
    spec = importlib.util.spec_from_file_location(f"guide_gen_{slug.replace('-', '_')}", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("slug,expected_order,expected_tab,expected_title", EXPECTED_SHARD_4_GUIDES)
def test_shard_4_guide_schema_voice_and_takeaways(
    slug: str,
    expected_order: int,
    expected_tab: str,
    expected_title: str,
) -> None:
    """Verifies every Shard 4 guide passes `get_guide` validation and structural rules."""
    loaded = get_guide(slug)
    assert loaded["slug"] == slug
    assert loaded["title"] == expected_title
    assert loaded["track_id"] == EXPECTED_TRACK_ID
    assert loaded["track_title"] == EXPECTED_TRACK_TITLE
    assert loaded["order"] == expected_order
    assert loaded["related_tab"] == expected_tab
    assert isinstance(loaded["reading_minutes"], int) and loaded["reading_minutes"] >= 2
    assert find_non_viz_config_colors(loaded["charts"]) == []

    body = loaded["body_markdown"].lstrip()
    assert body.startswith("## Key Takeaways\n"), f"{slug} must open with '## Key Takeaways'"

    # Extract bullets in the opening Key Takeaways section (3-4 concise bullets)
    after_header = body.split("## Key Takeaways\n", 1)[1]
    next_section = after_header.split("\n## ", 1)[0]
    takeaway_bullets = [ln for ln in next_section.splitlines() if ln.strip().startswith("* ")]
    assert 3 <= len(takeaway_bullets) <= 4, (
        f"{slug} Key Takeaways must have 3-4 bullets, got {len(takeaway_bullets)}"
    )

    charts = loaded["charts"]
    assert isinstance(charts, dict) and len(charts) >= 3


@pytest.mark.parametrize("slug,_order,_tab,_title", EXPECTED_SHARD_4_GUIDES)
def test_shard_4_offline_chart_producers_match_committed_json(
    slug: str,
    _order: int,
    _tab: str,
    _title: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Dynamically imports each `generate_charts.py` with `EBENEZER_OFFLINE_MARKET_DATA=1`,
    blocks live downloads, and verifies `build_charts()` reproduces finite JSON-serializable
    charts matching committed `charts.json` and log-scale positivity invariants.
    """
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")

    def _forbid_network(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError(f"Unexpected network call during offline chart build for {slug}")

    monkeypatch.setattr(market_data, "download_ticker_data", _forbid_network)

    committed = get_guide(slug)
    committed_charts: Dict[str, Any] = committed["charts"]
    assert find_non_viz_config_colors(committed_charts) == []
    guide_only = {k: v for k, v in committed.items() if k != "charts"}

    mod = _load_generator_module(slug)
    assert hasattr(mod, "build_charts") and callable(mod.build_charts)
    assert hasattr(mod, "main") and callable(mod.main)

    live_charts = mod.build_charts()
    assert isinstance(live_charts, dict) and len(live_charts) > 0
    assert set(live_charts.keys()) == set(committed_charts.keys())

    # Strict JSON serialization check (rejects NaN, Infinity, and raw numpy ndarrays)
    serialized = json.dumps(live_charts, allow_nan=False)
    reparsed = json.loads(serialized)
    assert find_non_viz_config_colors(reparsed) == []
    validate_guide_dict(guide_only, reparsed)

    if slug in PURE_STATUTORY_SHARD_4_SLUGS:
        assert reparsed == committed_charts
    else:
        assert slug == "capital-gains-tax-impacts-on-trend-rules"
        inv_cfg = load_strategies()["investing"]
        stock_set = {str(t).strip().upper() for t in inv_cfg["stock-etfs"]["tickers"] if str(t).strip()}
        bond_set = {str(t).strip().upper() for t in inv_cfg["bond-etfs"]["tickers"] if str(t).strip()}
        assert f"Across {len(stock_set)} Stock ETFs" in committed_charts["stock_etfs_cagr_comparison"]["title"]
        assert f"Across {len(stock_set)} Stock ETFs" in committed_charts["stock_etfs_drawdown_comparison"]["title"]
        assert f"Across {len(bond_set)} Bond ETFs" in committed_charts["bond_etfs_cagr_comparison"]["title"]
        assert f"Across {len(bond_set)} Bond ETFs" in committed_charts["bond_etfs_drawdown_comparison"]["title"]

        offline_bundle = market_data.load_in_memory_eod_dataset(sorted(stock_set | bond_set))
        off_avail = set(offline_bundle["tickers"])
        off_stock_n = len(stock_set & off_avail)
        off_bond_n = len(bond_set & off_avail)
        assert f"Across {off_stock_n} Stock ETFs" in reparsed["stock_etfs_cagr_comparison"]["title"]
        assert f"Across {off_stock_n} Stock ETFs" in reparsed["stock_etfs_drawdown_comparison"]["title"]
        assert f"Across {off_bond_n} Bond ETFs" in reparsed["bond_etfs_cagr_comparison"]["title"]
        assert f"Across {off_bond_n} Bond ETFs" in reparsed["bond_etfs_drawdown_comparison"]["title"]

        sliced = mod.build_charts(end_date="2024-12-31")
        spy_dates = sliced["spy_growth_retirement_vs_taxable"]["data"][0]["x"]
        assert spy_dates[-1] <= "2024-12-31"

    # Verify trace names, equal x/y trace lengths, and strict log-scale positivity invariants
    for payload in (committed_charts, reparsed):
        for chart_id, spec in payload.items():
            assert [t["name"] for t in spec["data"]] == [
                t["name"] for t in committed_charts[chart_id]["data"]
            ]
            yaxis = spec.get("layout", {}).get("yaxis", {})
            is_log = yaxis.get("type") == "log"
            for trace in spec["data"]:
                x_vals = trace.get("x", [])
                y_vals = trace.get("y", [])
                assert len(x_vals) > 0 and len(x_vals) == len(y_vals), (
                    f"Chart {slug}:{chart_id} trace {trace.get('name')!r} has mismatched x/y lengths "
                    f"({len(x_vals)} vs {len(y_vals)})"
                )
                if is_log:
                    assert all(isinstance(v, (int, float)) and v > 0.0 for v in y_vals), (
                        f"Log-scale chart {slug}:{chart_id} trace {trace.get('name')!r} has non-positive y values"
                    )


def test_shard_4_financial_domination_and_domain_invariants(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies core economic and optimizer domination invariants across Shard 4 charts."""
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")

    # Guide 1: Traditional net spendable 30-year value exceeds Roth for $115k Single earner,
    # and Roth uses canonical green BUCKET_ROTH while Traditional uses BUCKET_TRADITIONAL.
    g1 = get_guide("roth-vs-traditional-ira-part-1-marginal-vs-effective-tax")
    c1_by_name = {t["name"]: t for t in g1["charts"]["equal_effort_30yr_compounding"]["data"]}
    assert (
        c1_by_name["Traditional IRA — Net Spendable Value (5% Draw Effective Tax)"]["y"][-1]
        > c1_by_name["Roth IRA — Tax-Free Balance"]["y"][-1]
    )
    assert c1_by_name["Traditional IRA — Pre-Tax Balance"]["line"]["color"] == BUCKET_TRADITIONAL
    assert c1_by_name["Roth IRA — Tax-Free Balance"]["line"]["color"] == BUCKET_ROTH

    # Guide 2: Traditional sustainable spending exceeds pure Roth at Age 65 across modeled cohorts
    g2 = get_guide("roth-vs-traditional-ira-part-2-full-lifetime-plan")
    c2_by_name = {t["name"]: t for t in g2["charts"]["sustainable_spending_age65"]["data"]}
    assert c2_by_name["Traditional — Portfolio Only ($0 SS)"]["line"]["color"] == BUCKET_TRADITIONAL
    assert c2_by_name["Roth — Portfolio Only ($0 SS)"]["line"]["color"] == BUCKET_ROTH
    for trad_v, roth_v in zip(
        c2_by_name["Traditional — Portfolio Only ($0 SS)"]["y"],
        c2_by_name["Roth — Portfolio Only ($0 SS)"]["y"],
    ):
        assert trad_v > roth_v

    # Guide 3: Full-Lifetime Backward Plan strictly dominates all three spreadsheet/single-bracket baselines at Age 95
    g3 = get_guide("why-spreadsheets-fail-at-roth-conversions")
    assert set(g3["charts"].keys()) == {
        "magi_across_aca_irmaa_rmd_cliffs",
        "cumulative_tax_and_healthcare_outlays",
        "after_tax_wealth_trajectories",
    }
    assert "greedy" not in g3["body_markdown"].lower()
    assert "greedy" not in g3["summary"].lower()
    assert "greedy" not in json.dumps(g3["charts"]).lower()
    assert "bogleheads retiree portfolio model" in g3["body_markdown"].lower()
    assert "rpm v26.2" in g3["body_markdown"].lower()
    c3_traces = {t["name"]: t["y"] for t in g3["charts"]["after_tax_wealth_trajectories"]["data"]}
    assert set(c3_traces.keys()) == {
        "Taxable-First Spreadsheet ($0 Early Conversions)",
        "Single-Bracket Planner (Pre-Tax Balance Goal)",
        "1-Year-at-a-Time Spreadsheet (Fill 22% Bracket)",
        "Full-Lifetime Backward Plan",
    }
    dp_end = c3_traces["Full-Lifetime Backward Plan"][-1]
    naive_end = c3_traces["Taxable-First Spreadsheet ($0 Early Conversions)"][-1]
    sweep_end = c3_traces["Single-Bracket Planner (Pre-Tax Balance Goal)"][-1]
    one_year_22_end = c3_traces["1-Year-at-a-Time Spreadsheet (Fill 22% Bracket)"][-1]
    assert dp_end > naive_end + 500_000.0
    assert dp_end > sweep_end + 500_000.0
    assert dp_end > one_year_22_end

    # Guide 4: Multi-year DP Traditional plan finishes with higher Age-95 wealth than baseline draws
    g4 = get_guide("early-retirement-aca-healthcare-planning")
    c4_traces = {t["name"]: t["y"] for t in g4["charts"]["aca_case_wealth_trajectories"]["data"]}
    assert (
        c4_traces["Case 3: $1.20M Traditional (Multi-Year DP Model)"][-1]
        > c4_traces["Case 1: $1.20M Traditional Only (Baseline Draws)"][-1]
    )

    # Guide 5: Symmetric Stock & Bond CAGR + Max Drawdown grouped box-and-whisker charts
    import statistics

    g5 = get_guide("capital-gains-tax-impacts-on-trend-rules")
    for cid in (
        "stock_etfs_cagr_comparison",
        "stock_etfs_drawdown_comparison",
        "bond_etfs_cagr_comparison",
        "bond_etfs_drawdown_comparison",
    ):
        box_chart = g5["charts"][cid]
        assert box_chart["layout"].get("boxmode") == "group"
        box_traces = box_chart["data"]
        assert box_traces[0]["type"] == "box"
        assert box_traces[1]["type"] == "box"
        assert box_traces[0]["marker"]["color"] == BUCKET_TRADITIONAL
        assert box_traces[1]["marker"]["color"] == BUCKET_TAXABLE

    for dd_cid in ("stock_etfs_drawdown_comparison", "bond_etfs_drawdown_comparison"):
        for trace in g5["charts"][dd_cid]["data"]:
            bh_vals = [y for x, y in zip(trace["x"], trace["y"]) if x == "Buy & Hold"]
            mma_vals = [y for x, y in zip(trace["x"], trace["y"]) if x == "Multi-Moving Average (MMA)"]
            assert statistics.median(mma_vals) > statistics.median(bh_vals)

    # Guide 5: Risk-free yield lookup delegates to lookup_rf_rate (zero 0.02 dummy fallback)
    g5_mod = _load_generator_module("capital-gains-tax-impacts-on-trend-rules")
    df_rf = g5_mod._build_ticker_df(
        "SPY",
        "stock-etfs",
        [["2099-01-05", 100.0, 101.0, 101.0]],
        {"2026-01": 0.0435},
    )
    expected_rf_pct = market_data.lookup_rf_rate("2099-01-05", {"2026-01": 0.0435}, FALLBACK_RISK_FREE_RATE) * 100.0
    assert float(df_rf["risk_free_interest_rate"].iloc[0]) == pytest.approx(expected_rf_pct)
