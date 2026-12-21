"""
Hermetic schema, copy-hygiene, offline chart-reproduction, and mathematical
invariant tests for Shard 5 financial guides (Track 4A: `order` 1..4).
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import math
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, Tuple

import httpx
import pytest

from scripts.guides._chart_helpers import find_non_viz_config_colors
from tests.historical_mock_fixtures import install_mock_historical_upstream
import ebenezer.market_data as market_data
from ebenezer.finance.historical_data import load_sp500_top10_constituents
from ebenezer.guides_loader import get_guide, list_guides, load_guide_metadata_and_markdown, validate_guide_dict

REPO_ROOT = Path(__file__).resolve().parent.parent

SHARD_5_EXPECTED: Tuple[Tuple[str, int, str], ...] = (
    ("index-fund-concentration-risk", 1, "portfolios"),
    ("why-60-40-struggled-in-inflation-shocks", 2, "portfolios"),
    ("historical-stock-vs-bond-mean-reversion", 3, "portfolios"),
    ("why-bond-choice-can-break-the-4-percent-rule", 4, "projections"),
)

EXPECTED_TRACK_ID = "diversification_bonds_and_trend_rules"
EXPECTED_TRACK_TITLE = "Portfolio Diversification, Bonds, TIPS & Trend Rules"


def _load_generator_module(slug: str) -> ModuleType:
    script_path = REPO_ROOT / "scripts" / "guides" / slug / "generate_charts.py"
    assert script_path.is_file(), f"Missing standalone chart generator: {script_path}"
    mod_name = f"guide_chart_gen_{slug.replace('-', '_')}"
    spec = importlib.util.spec_from_file_location(mod_name, script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _assert_json_finite(node: Any, path: str = "root") -> None:
    if node is None or isinstance(node, bool) or isinstance(node, str):
        return
    if isinstance(node, (int, float)):
        assert math.isfinite(node), f"Non-finite number {node!r} at {path}"
        return
    if isinstance(node, list):
        for idx, item in enumerate(node):
            _assert_json_finite(item, f"{path}[{idx}]")
        return
    if isinstance(node, dict):
        for k, v in node.items():
            assert isinstance(k, str), f"Non-string dict key {k!r} at {path}"
            _assert_json_finite(v, f"{path}.{k}")
        return
    raise AssertionError(f"Unsupported non-JSON type {type(node).__name__} at {path}")


@pytest.mark.parametrize(("slug", "expected_order", "expected_tab"), SHARD_5_EXPECTED)
def test_shard_5_guide_metadata_hygiene_and_catalog_presence(
    slug: str, expected_order: int, expected_tab: str
) -> None:
    """Verifies every Shard 5 guide passes `get_guide` validation and matches Track 4A metadata."""
    guide = get_guide(slug)
    assert guide["slug"] == slug
    assert guide["track_id"] == EXPECTED_TRACK_ID
    assert guide["track_title"] == EXPECTED_TRACK_TITLE
    assert guide["order"] == expected_order
    assert guide["related_tab"] == expected_tab
    assert isinstance(guide["reading_minutes"], int) and guide["reading_minutes"] >= 2
    assert guide["body_markdown"].lstrip().startswith("## Key Takeaways")
    assert len(guide["charts"]) >= 3
    assert find_non_viz_config_colors(guide["charts"]) == []

    if slug == "historical-stock-vs-bond-mean-reversion":
        assert (
            guide["title"]
            == "Historical Total Return Mean Reversion: U.S. Stocks vs. Bonds (1928–2026)"
        )

    catalog = {entry["slug"]: entry for entry in list_guides()}
    assert slug in catalog
    assert catalog[slug]["order"] == expected_order
    assert catalog[slug]["track_id"] == EXPECTED_TRACK_ID
    assert catalog[slug]["chart_count"] == len(guide["charts"])


@pytest.mark.parametrize(("slug", "_order", "_tab"), SHARD_5_EXPECTED)
def test_shard_5_offline_chart_producers_match_committed_specs(
    slug: str,
    _order: int,
    _tab: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verifies `build_charts()` executes 100% offline (`EBENEZER_OFFLINE_MARKET_DATA=1`)
    with zero network calls and reproduces finite Plotly specs matching committed `charts.json`.
    """
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    assert not (REPO_ROOT / "ebenezer" / "data" / "historical").exists()

    def _forbid_network(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Outbound network call attempted during offline guide chart build!")

    monkeypatch.setattr(httpx.Client, "get", _forbid_network)
    monkeypatch.setattr(market_data, "download_ticker_data", _forbid_network)
    if slug != "index-fund-concentration-risk":
        install_mock_historical_upstream(monkeypatch)

    module = _load_generator_module(slug)
    assert hasattr(module, "build_charts") and callable(module.build_charts)
    assert "end_date" in inspect.signature(module.build_charts).parameters
    assert hasattr(module, "main") and callable(module.main)

    built_charts: Dict[str, Dict[str, Any]] = module.build_charts()
    assert isinstance(built_charts, dict) and len(built_charts) > 0
    assert not (REPO_ROOT / "ebenezer" / "data" / "historical").exists()

    # Must round-trip through strict JSON with zero numpy arrays or NaN/Inf tokens
    serialized = json.dumps(built_charts, allow_nan=False)
    reparsed = json.loads(serialized)
    _assert_json_finite(reparsed)

    committed_charts_path = REPO_ROOT / "ebenezer" / "data" / "guides" / slug / "charts.json"
    committed_charts = json.loads(committed_charts_path.read_text(encoding="utf-8"))
    committed_guide = load_guide_metadata_and_markdown(REPO_ROOT / "ebenezer" / "data" / "guides" / slug)

    assert set(reparsed.keys()) == set(committed_charts.keys())
    assert find_non_viz_config_colors(reparsed) == []
    assert find_non_viz_config_colors(committed_charts) == []
    if slug == "index-fund-concentration-risk":
        assert reparsed["sp500_top10_concentration"] == committed_charts["sp500_top10_concentration"]
        for cid in ("cap_weight_vs_equal_weight_growth", "concentration_drawdown_comparison"):
            built_traces = reparsed[cid]["data"]
            comm_traces = committed_charts[cid]["data"]
            assert [t["name"] for t in built_traces] == [t["name"] for t in comm_traces]
            assert [t["line"] for t in built_traces] == [t["line"] for t in comm_traces]
            # Offline fixture ends 2026-11-11 while live committed charts extend through today;
            # every completed historical month up to 2026-10-31 must match identically.
            n_shared = sum(1 for dt in built_traces[0]["x"] if str(dt) <= "2026-10-31")
            assert n_shared >= 250
            for bt, ct in zip(built_traces, comm_traces):
                assert bt["x"][:n_shared] == ct["x"][:n_shared]
                assert bt["y"][:n_shared] == pytest.approx(ct["y"][:n_shared], rel=1e-2, abs=1.0)

    # Verify uniform `--end-date` slicing executes hermetically offline across EOD and macro pipelines
    if slug != "why-bond-choice-can-break-the-4-percent-rule":
        sliced_charts = module.build_charts(end_date="2024-12-31")
        assert set(sliced_charts.keys()) == set(committed_charts.keys())
        assert find_non_viz_config_colors(sliced_charts) == []
    validate_guide_dict(committed_guide, reparsed)


def test_shard_5_domain_mathematical_invariants() -> None:
    """Verifies physical bounds, log-scale wealth axes, and ground-truth math across Shard 5 charts."""
    # 1. Index Concentration guide
    g1 = get_guide("index-fund-concentration-risk")
    top10_src = load_sp500_top10_constituents()["snapshots"]
    c_conc = g1["charts"]["sp500_top10_concentration"]
    total_trace = next(t for t in c_conc["data"] if "Top 10 Total" in t["name"])
    assert total_trace["x"] == sorted(top10_src.keys())
    assert total_trace["y"] == [
        pytest.approx(float(top10_src[yr]["top10_total_pct"]), abs=0.05)
        for yr in sorted(top10_src.keys())
    ]

    c_growth = g1["charts"]["cap_weight_vs_equal_weight_growth"]
    assert c_growth["layout"]["yaxis"]["type"] == "log"
    for trace in c_growth["data"]:
        assert trace["y"][0] == pytest.approx(10_000.0, abs=1.0)
        assert all(v > 0.0 for v in trace["y"])

    c_dd = g1["charts"]["concentration_drawdown_comparison"]
    for trace in c_dd["data"]:
        assert all(-100.0 <= v <= 0.0 for v in trace["y"])

    # 2. 60/40 Inflation Shocks guide
    g2 = get_guide("why-60-40-struggled-in-inflation-shocks")
    for hm_key in ("macro_stock_bond_correlation_heatmap", "modern_etf_correlation_heatmap"):
        z_mat = g2["charts"][hm_key]["data"][0]["z"]
        finite_vals = [v for row in z_mat for v in row if v is not None]
        assert len(finite_vals) > 100
        assert all(-1.0001 <= v <= 1.0001 for v in finite_vals)

    for trace in g2["charts"]["sixty_forty_real_drawdown_shocks"]["data"]:
        assert all(-100.0 <= v <= 0.0 for v in trace["y"])

    # Verify 20Y Treasury 1987-01..1993-09 non-issuance + Oct 1993 resumption boundary has zero phantom correlation spikes
    macro_hm = g2["charts"]["macro_stock_bond_correlation_heatmap"]["data"][0]
    row_20y_idx = macro_hm["y"].index("20Y Treasury (16Y)")
    row_20y_z = macro_hm["z"][row_20y_idx]
    for dt_str, corr_val in zip(macro_hm["x"], row_20y_z):
        if "1987-12-01" <= str(dt_str) <= "1994-03-31":
            assert corr_val is None, f"Expected None during 20Y discontinuation/warm-up at {dt_str}, got {corr_val}"

    # 3. Stock vs. Bond Mean Reversion guide
    g3 = get_guide("historical-stock-vs-bond-mean-reversion")
    disp_traces = g3["charts"]["horizon_dispersion_and_win_rate"]["data"]
    std_vals = disp_traces[0]["y"]
    win_vals = disp_traces[1]["y"]
    assert std_vals[0] > std_vals[-1] * 5.0  # >80% dispersion collapse from 3M to 10Y
    assert win_vals[-1] > win_vals[0]        # 10Y stock win rate exceeds 3M win rate
    assert all(0.0 < w < 100.0 for w in win_vals)
    for trace in g3["charts"]["risk_adjusted_sharpe_sortino_parity"]["data"]:
        assert all(0.0 < v < 100.0 for v in trace["y"])

    # 4. Bond Choice & 4% Rule guide
    g4 = get_guide("why-bond-choice-can-break-the-4-percent-rule")
    for trace in g4["charts"]["ruin_definition_bengen_vs_floor"]["data"]:
        assert all(0.0 <= v <= 100.0 for v in trace["y"])
    for trace in g4["charts"]["duration_and_credit_survival_boxplots"]["data"]:
        assert all(0.0 <= v <= 40.0 for v in trace["y"])

    max_swr_traces = g4["charts"]["max_swr_100_percent_pass_comparison"]["data"]
    s30_vals = max_swr_traces[0]["y"]
    s40_vals = max_swr_traces[1]["y"]
    f40_vals = max_swr_traces[2]["y"]
    for s30, s40, f40 in zip(s30_vals, s40_vals, f40_vals):
        assert s30 >= s40 >= f40 > 0.0

