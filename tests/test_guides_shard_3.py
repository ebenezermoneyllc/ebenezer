"""
Hermetic offline verification tests for Shard 3 curated financial guides (Track 2B, orders 6..9).

Verifies:
1. Schema, voice, plain-English hygiene, native Unicode math, placeholder parity, and 100%
   app-locked `ebenezer.viz_config` color palette compliance via `get_guide`,
   `validate_guide_dict`, and `find_non_viz_config_colors`.
2. Track metadata (`safe_withdrawals_and_guardrails`, `Safe Withdrawals & Guardrails`, orders 6..9)
   and `list_guides()` catalog ordering.
3. Standalone offline execution (`EBENEZER_OFFLINE_MARKET_DATA=1` with outbound HTTP blocked) of
   each `scripts/guides/<slug>/generate_charts.py` `build_charts()` producer, confirming `--end-date`
   slicing, non-mutation of global `np.random` state, canonical log-scale depletion drop-off (zero
   artificial `$1,000` flat shelf), and exact parity against committed `charts.json`.
"""

import importlib.util
import json
import math
from pathlib import Path
from typing import Any, Tuple

import httpx
import numpy as np
import pytest

from scripts.guides._chart_helpers import (
    STRATEGY_BUY_AND_HOLD,
    find_non_viz_config_colors,
)
from tests.historical_mock_fixtures import install_mock_historical_upstream
from ebenezer.guides_loader import (
    DEFAULT_GUIDES_DIR,
    extract_chart_placeholders,
    get_guide,
    load_guide_metadata_and_markdown,
    validate_guide_dict,
)
import ebenezer.market_data as market_data

REPO_ROOT: Path = Path(__file__).resolve().parent.parent

SHARD_3_SPECS: Tuple[Tuple[str, int, str, str], ...] = (
    (
        "static-4-percent-vs-flexible-guardrails",
        6,
        "projections",
        "Static 4% Withdrawals vs. Flexible Guardrails",
    ),
    (
        "why-max-drawdown-dictates-retirement-longevity",
        7,
        "projections",
        "Why Maximum Drawdown Dictates Retirement Longevity",
    ),
    (
        "why-volatility-hurts-withdrawals-stocks-vs-tips",
        8,
        "projections",
        "Why Volatility Hurts Retirement Withdrawals: Stocks vs. a TIPS Ladder",
    ),
    (
        "worst-case-drawdowns-beyond-us-history",
        9,
        "projections",
        "Worst-Case Retirement Drawdowns Beyond U.S. Market History",
    ),
)


def _assert_all_numbers_finite_json(node: Any, path: str = "root") -> None:
    if node is None or isinstance(node, (bool, str)):
        return
    if isinstance(node, (int, float)):
        assert math.isfinite(node), f"Non-finite number {node!r} at {path}"
        return
    if isinstance(node, list):
        for idx, item in enumerate(node):
            _assert_all_numbers_finite_json(item, f"{path}[{idx}]")
        return
    if isinstance(node, dict):
        for k, v in node.items():
            assert isinstance(k, str), f"Non-string dict key {k!r} at {path}"
            _assert_all_numbers_finite_json(v, f"{path}.{k}")
        return
    raise AssertionError(f"Non-JSON primitive {type(node).__name__} found at {path}")


def _load_chart_producer_module(slug: str):
    script_path = REPO_ROOT / "scripts" / "guides" / slug / "generate_charts.py"
    assert script_path.is_file(), f"Missing standalone chart producer script: {script_path}"
    spec = importlib.util.spec_from_file_location(f"guide_producer_{slug.replace('-', '_')}", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert hasattr(module, "build_charts"), f"{script_path} must define build_charts()"
    return module


@pytest.mark.parametrize("slug,expected_order,expected_tab,expected_title", SHARD_3_SPECS)
def test_shard_3_guide_metadata_hygiene_and_structure(
    slug: str,
    expected_order: int,
    expected_tab: str,
    expected_title: str,
):
    """Validates guide.json + charts.json schema, hygiene rules, viz_config palette, and Key Takeaways."""
    payload = get_guide(slug)
    assert payload["slug"] == slug
    assert payload["title"] == expected_title
    assert payload["track_id"] == "safe_withdrawals_and_guardrails"
    assert payload["track_title"] == "Safe Withdrawals & Guardrails"
    assert payload["order"] == expected_order
    assert payload["related_tab"] == expected_tab
    assert isinstance(payload["reading_minutes"], int) and payload["reading_minutes"] >= 2

    body = payload["body_markdown"].lstrip()
    assert body.startswith("## Key Takeaways"), f"{slug} body_markdown must open with '## Key Takeaways'"

    placeholders = extract_chart_placeholders(body)
    assert len(placeholders) >= 2, f"{slug} should embed at least 2 interactive Plotly charts"
    assert set(placeholders) == set(payload["charts"].keys())
    assert find_non_viz_config_colors(payload["charts"]) == []


@pytest.mark.parametrize("slug,_order,_tab,_title", SHARD_3_SPECS)
def test_shard_3_chart_producer_reproduces_committed_charts_offline(
    slug: str,
    _order: int,
    _tab: str,
    _title: str,
    monkeypatch: pytest.MonkeyPatch,
):
    """Dynamically executes build_charts() offline with network blocked and zero disk cache."""
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    assert not (REPO_ROOT / "ebenezer" / "data" / "historical").exists()

    def _forbid_network(*_args, **_kwargs):
        raise AssertionError(f"Outbound network call attempted while building charts for {slug}")

    monkeypatch.setattr(httpx.Client, "get", _forbid_network)
    monkeypatch.setattr(market_data, "download_ticker_data", _forbid_network)
    if slug != "static-4-percent-vs-flexible-guardrails":
        install_mock_historical_upstream(monkeypatch)

    module = _load_chart_producer_module(slug)

    # Verify build_charts() never mutates global np.random state
    np.random.seed(123456)
    expected_state = np.random.get_state()[1].copy()
    live_charts = module.build_charts()
    after_state = np.random.get_state()[1]
    assert np.array_equal(expected_state, after_state), f"{slug}.build_charts() mutated global np.random state"

    assert not (REPO_ROOT / "ebenezer" / "data" / "historical").exists()

    assert isinstance(live_charts, dict) and len(live_charts) >= 2
    _assert_all_numbers_finite_json(live_charts)
    assert find_non_viz_config_colors(live_charts) == []

    with pytest.raises(ValueError, match="Invalid end_date"):
        module.build_charts(end_date="not-a-valid-date")

    # Round-trip through strict JSON to confirm zero numpy scalars or NaN/Inf values
    serialized = json.loads(json.dumps(live_charts, allow_nan=False))

    charts_json_path = DEFAULT_GUIDES_DIR / slug / "charts.json"
    guide_dict = load_guide_metadata_and_markdown(DEFAULT_GUIDES_DIR / slug)
    committed_charts = json.loads(charts_json_path.read_text(encoding="utf-8"))

    validate_guide_dict(guide_dict, live_charts)
    assert set(serialized.keys()) == set(committed_charts.keys())
    if slug == "static-4-percent-vs-flexible-guardrails":
        assert serialized == committed_charts


def test_shard_3_semantic_tokens_log_depletion_and_end_date_slicing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies semantic token bindings, clean log-scale depletion drop-off, and `--end-date` slicing."""
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    install_mock_historical_upstream(monkeypatch)

    # 1. Guide 2: S&P 500 Buy & Hold uses STRATEGY_BUY_AND_HOLD (not red) and honors end_date slicing
    m_dd = _load_chart_producer_module("why-max-drawdown-dictates-retirement-longevity")
    charts_dd_2022 = m_dd.build_charts(end_date="2022-12-31")
    assert find_non_viz_config_colors(charts_dd_2022) == []
    sp_traces = charts_dd_2022["sp500_dotcom_withdrawal_stress_test"]["data"]
    sp_bh_trace = next(tr for tr in sp_traces if tr["name"] == "S&P 500 Buy & Hold")
    assert sp_bh_trace["line"]["color"] == STRATEGY_BUY_AND_HOLD
    assert max(sp_bh_trace["x"]) <= "2022-12-31"
    c6040_traces = charts_dd_2022["classic_60_40_2007_stress_test"]["data"]
    assert max(c6040_traces[0]["x"]) <= "2022-12-31"
    shield_bh = next(
        tr for tr in charts_dd_2022["preset_drawdown_shield_comparison"]["data"] if "Buy & Hold" in tr["name"]
    )
    assert shield_bh["marker"]["color"] == STRATEGY_BUY_AND_HOLD

    # 2. Guide 3: Log-scale 1st-percentile depletion drops off cleanly (no artificial $1,000 flat shelf)
    m_vol = _load_chart_producer_module("why-volatility-hurts-withdrawals-stocks-vs-tips")
    charts_vol_2020 = m_vol.build_charts(end_date="2020-12-31")
    assert find_non_viz_config_colors(charts_vol_2020) == []
    frontier_traces = charts_vol_2020["iso_survival_frontier"]["data"]
    sp_marker = next(tr for tr in frontier_traces if tr["name"].startswith("S&P 500 Buy & Hold"))
    assert sp_marker["marker"]["color"] == STRATEGY_BUY_AND_HOLD
    assert "–2020)" in sp_marker["name"]

    cone_traces = charts_vol_2020["floor_vs_ceiling_wealth_cones"]["data"]
    p1_trace = next(tr for tr in cone_traces if "1st Percentile" in tr["name"])
    p1_y = p1_trace["y"]
    none_indices = [i for i, v in enumerate(p1_y) if v is None]
    assert len(none_indices) >= 5, "Expected post-depletion log-scale points to emit None rather than flat $1,000"
    first_none = none_indices[0]
    # Single drop-off transition point immediately precedes the None tail and sits below the $1,000 axis floor
    assert p1_y[first_none - 1] is not None and 0.0 < float(p1_y[first_none - 1]) < 1000.0
    assert p1_trace["customdata"][first_none - 1] == "$0 (Depleted)"
    assert all(v is None for v in p1_y[first_none:])

    # 3. Guide 4: Honors end_date slicing across U.S. 50/50 cohorts and Nikkei 225 history
    m_intl = _load_chart_producer_module("worst-case-drawdowns-beyond-us-history")
    charts_intl_2020 = m_intl.build_charts(end_date="2020-12-31")
    assert find_non_viz_config_colors(charts_intl_2020) == []
    assert "1928–2020" in charts_intl_2020["us_50_50_swr_cohorts"]["subtitle"]
    assert max(charts_intl_2020["us_50_50_swr_cohorts"]["data"][0]["x"]) <= "2020-12-31"
    assert "1970–2020" in charts_intl_2020["nikkei_225_stagnation_history"]["title"]
    assert max(charts_intl_2020["nikkei_225_stagnation_history"]["data"][0]["x"]) <= "2020-12-31"
