"""
Hermetic validation, offline chart-producer parity, app-locked palette enforcement,
and financial math tests for Shard 6 guides (Track 4B: `diversification_bonds_and_trend_rules`, orders 5..8).
"""

import importlib.util
import json
import math
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, Tuple

import httpx
import pytest

from scripts.guides._chart_helpers import find_non_viz_config_colors
from tests.eod_test_fixture import load_offline_eod_fixture
from tests.historical_mock_fixtures import install_mock_historical_upstream
from ebenezer.config import CASH_TICKERS
from ebenezer.finance.core import calculate_guaranteed_swr
from ebenezer.finance.decumulation_cone_engine import calculate_zero_vol_breakeven_cagr
from ebenezer.finance.strategy_config import load_strategies
from ebenezer.guides_loader import (
    DEFAULT_GUIDES_DIR,
    get_guide,
    list_guides,
    load_guide_metadata_and_markdown,
    validate_guide_dict,
)
import ebenezer.market_data as market_data

REPO_ROOT: Path = Path(__file__).resolve().parent.parent

EXPECTED_SHARD_6_GUIDES: Tuple[Dict[str, Any], ...] = (
    {
        "slug": "how-tips-ladders-change-safe-withdrawal-math",
        "order": 5,
        "related_tab": "projections",
        "title": "How TIPS Ladders Change Safe Withdrawal Math",
        "log_charts": (),
    },
    {
        "slug": "buying-insurance-against-yesterdays-crash",
        "order": 6,
        "related_tab": "portfolios",
        "title": "Are You Buying Insurance Against Yesterday's Market Crash?",
        "log_charts": ("growth_of_100k_across_eras",),
    },
    {
        "slug": "defending-savings-against-severe-downturns",
        "order": 7,
        "related_tab": "portfolios",
        "title": "Defending Your Savings Against Severe Market Downturns",
        "log_charts": ("qqq_cumulative_growth", "qqq_sma_defensive_cash_windows"),
    },
    {
        "slug": "retiring-on-100-percent-stocks-with-trend-rules",
        "order": 8,
        "related_tab": "portfolios",
        "title": "Can You Safely Retire on a 100% Stock Portfolio?",
        "log_charts": ("wealth_paths_1966_stagflation", "wealth_paths_1989_nikkei"),
    },
)

TRACK_ID: str = "diversification_bonds_and_trend_rules"
TRACK_TITLE: str = "Portfolio Diversification, Bonds, TIPS & Trend Rules"


def _load_chart_generator_module(slug: str) -> ModuleType:
    script_path = REPO_ROOT / "scripts" / "guides" / slug / "generate_charts.py"
    assert script_path.is_file(), f"Missing standalone chart producer script: {script_path}"
    mod_name = f"guide_chart_gen_{slug.replace('-', '_')}"
    spec = importlib.util.spec_from_file_location(mod_name, script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _assert_all_numbers_finite_json_native(node: Any, path_label: str) -> None:
    if node is None or isinstance(node, (bool, str)):
        return
    if isinstance(node, (int, float)):
        assert not hasattr(node, "dtype"), f"Raw numpy scalar leaked into chart payload at {path_label}"
        assert math.isfinite(node), f"Non-finite number {node!r} at {path_label}"
        return
    if isinstance(node, list):
        for idx, item in enumerate(node):
            _assert_all_numbers_finite_json_native(item, f"{path_label}[{idx}]")
        return
    if isinstance(node, dict):
        for k, v in node.items():
            assert isinstance(k, str)
            _assert_all_numbers_finite_json_native(v, f"{path_label}.{k}")
        return
    raise AssertionError(f"Non-JSON-native object {type(node).__name__} found at {path_label}")


@pytest.mark.parametrize("spec", EXPECTED_SHARD_6_GUIDES, ids=lambda s: s["slug"])
def test_shard_6_guide_schema_voice_palette_and_log_axis_contracts(spec: Dict[str, Any]) -> None:
    """Validates guide metadata, Key Takeaways structure, app-locked palette, and log-scale compounding axes."""
    slug = spec["slug"]
    loaded = get_guide(slug)

    assert loaded["slug"] == slug
    assert loaded["title"] == spec["title"]
    assert loaded["track_id"] == TRACK_ID
    assert loaded["track_title"] == TRACK_TITLE
    assert loaded["order"] == spec["order"]
    assert loaded["related_tab"] == spec["related_tab"]
    assert isinstance(loaded["reading_minutes"], int) and loaded["reading_minutes"] >= 2

    body = loaded["body_markdown"]
    assert body.startswith("## Key Takeaways\n"), f"{slug} must open with '## Key Takeaways'"
    first_section = body.split("\n---\n", 1)[0]
    takeaway_bullets = [ln for ln in first_section.splitlines() if ln.strip().startswith("* ")]
    assert 3 <= len(takeaway_bullets) <= 4, f"{slug} Key Takeaways must have 3–4 bullets, got {len(takeaway_bullets)}"

    charts = loaded["charts"]
    assert len(charts) >= 3
    assert find_non_viz_config_colors(charts) == [], f"Off-palette colors found in committed {slug}/charts.json"

    if slug == "defending-savings-against-severe-downturns":
        full_stock_tickers = {
            str(sym).strip().upper()
            for sym in (load_strategies()["investing"]["stock-etfs"].get("tickers") or [])
            if str(sym).strip() and str(sym).strip().upper() not in CASH_TICKERS
        }
        dd_chart = charts["stock_etf_max_drawdown_boxplot"]
        cagr_chart = charts["stock_etf_cagr_boxplot"]
        sh_chart = charts["stock_etf_sharpe_boxplot"]
        assert len(dd_chart["data"][0]["y"]) == len(full_stock_tickers)
        assert len(cagr_chart["data"][0]["y"]) == len(full_stock_tickers)
        assert len(sh_chart["data"][0]["y"]) == len(full_stock_tickers)
        assert str(len(full_stock_tickers)) in dd_chart["title"]
        assert str(len(full_stock_tickers)) in cagr_chart["title"]
        assert str(len(full_stock_tickers)) in sh_chart["title"]

    for log_cid in spec["log_charts"]:
        assert log_cid in charts, f"Expected log-scale chart {log_cid!r} in {slug}"
        yaxis = charts[log_cid]["layout"].get("yaxis", {})
        assert yaxis.get("type") == "log", f"Chart {log_cid!r} in {slug} must use logarithmic y-axis"
        for trace in charts[log_cid]["data"]:
            y_vals = trace.get("y", [])
            assert len(y_vals) > 0
            assert all(float(v) > 0.0 for v in y_vals), f"Log-scale trace {trace.get('name')} has non-positive y value"
            # Verify depleted log traces never flatten into multi-point horizontal floor clamps
            if len(y_vals) >= 4:
                min_v = min(float(v) for v in y_vals)
                assert sum(1 for v in y_vals if float(v) == min_v) <= 2, (
                    f"Log-scale trace {trace.get('name')} in {slug} contains a clamped flat floor at {min_v}"
                )


@pytest.mark.parametrize("spec", EXPECTED_SHARD_6_GUIDES, ids=lambda s: s["slug"])
def test_shard_6_offline_chart_producers_and_end_date_slicing(
    spec: Dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies each `generate_charts.py` executes hermetically offline (default and `--end-date`) with app-locked colors."""
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    assert not (REPO_ROOT / "ebenezer" / "data" / "historical").exists()

    def _forbid_network(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Guide chart producer attempted an outbound network request in offline mode!")

    monkeypatch.setattr(market_data, "download_ticker_data", _forbid_network)
    monkeypatch.setattr(httpx.Client, "get", _forbid_network)

    slug = spec["slug"]
    if slug != "defending-savings-against-severe-downturns":
        install_mock_historical_upstream(monkeypatch)

    module = _load_chart_generator_module(slug)
    assert hasattr(module, "build_charts") and callable(module.build_charts)
    assert hasattr(module, "main") and callable(module.main)

    live_charts = module.build_charts()
    assert isinstance(live_charts, dict) and len(live_charts) >= 3
    _assert_all_numbers_finite_json_native(live_charts, f"live_charts[{slug}]")
    assert find_non_viz_config_colors(live_charts) == []
    assert not (REPO_ROOT / "ebenezer" / "data" / "historical").exists()

    guide_disk = load_guide_metadata_and_markdown(DEFAULT_GUIDES_DIR / slug)
    committed_charts = json.loads((DEFAULT_GUIDES_DIR / slug / "charts.json").read_text(encoding="utf-8"))

    validate_guide_dict(guide_disk, live_charts)
    assert set(live_charts.keys()) == set(committed_charts.keys())
    for cid in committed_charts:
        assert len(live_charts[cid]["data"]) == len(committed_charts[cid]["data"])

    if slug == "defending-savings-against-severe-downturns":
        full_stock_tickers = {
            str(sym).strip().upper()
            for sym in (load_strategies()["investing"]["stock-etfs"].get("tickers") or [])
            if str(sym).strip() and str(sym).strip().upper() not in CASH_TICKERS
        }
        offline_fixture_tickers = set(load_offline_eod_fixture()["tickers"].keys())
        expected_offline_stock_count = len(full_stock_tickers & offline_fixture_tickers)
        assert expected_offline_stock_count >= 15
        dd_offline = live_charts["stock_etf_max_drawdown_boxplot"]
        assert len(dd_offline["data"][0]["y"]) == expected_offline_stock_count
        assert str(expected_offline_stock_count) in dd_offline["title"]

    sliced_charts = module.build_charts(end_date="2024-12-31")
    assert set(sliced_charts.keys()) == set(committed_charts.keys())
    assert find_non_viz_config_colors(sliced_charts) == []


def test_shard_6_catalog_ordering_and_ground_truth_math() -> None:
    """Verifies Track 4B ordering in `list_guides()` and independent financial math parity."""
    catalog = list_guides()
    shard_entries = [g for g in catalog if g["slug"] in {s["slug"] for s in EXPECTED_SHARD_6_GUIDES}]
    assert [g["order"] for g in shard_entries] == [5, 6, 7, 8]
    assert [g["slug"] for g in shard_entries] == [s["slug"] for s in EXPECTED_SHARD_6_GUIDES]

    # Independent closed-form TIPS survival math check
    zero_vol_r = calculate_zero_vol_breakeven_cagr(1_000_000.0, 40_000.0, 30)
    assert zero_vol_r == pytest.approx(0.0122, abs=1e-4)
    assert calculate_guaranteed_swr(zero_vol_r, 30) * 100.0 == pytest.approx(4.0, abs=0.02)

    tips_guide = get_guide("how-tips-ladders-change-safe-withdrawal-math")
    swr_chart = tips_guide["charts"]["tips_guaranteed_swr_by_horizon"]
    ladder_trace = next(t for t in swr_chart["data"] if "Ladder" in t["name"])
    # Longer amortizing horizons must strictly decrease guaranteed annual withdrawal percentage
    assert ladder_trace["y"] == sorted(ladder_trace["y"], reverse=True)
    assert ladder_trace["y"][-1] > 4.0
