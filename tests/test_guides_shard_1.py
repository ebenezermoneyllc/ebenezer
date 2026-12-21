"""
Hermetic schema, copy-hygiene, offline producer parity, app-locked visual palette,
`--end-date` cutoff slicing, and financial math tests for Shard 1
(`Track 1: Saving & Compounding`, orders 1..5).
"""

import importlib.util
import json
import math
from pathlib import Path
import re
from types import ModuleType
from typing import Any, Dict, Tuple

import numpy as np
import pytest

from scripts.guides._chart_helpers import find_non_viz_config_colors
from tests.historical_mock_fixtures import install_mock_historical_upstream
from ebenezer.finance.core import annual_to_period_rate, calculate_cagr
from ebenezer.guides_loader import (
    DEFAULT_GUIDES_DIR,
    get_guide,
    load_guide_metadata_and_markdown,
    validate_guide_dict,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

SHARD_1_SPECS: Tuple[Tuple[str, int, str], ...] = (
    ("hope-is-not-a-strategy-retirement-takes-planning", 1, "projections"),
    ("saving-1000-a-month-for-30-years", 2, "projections"),
    ("cost-of-delaying-retirement-savings", 3, "projections"),
    ("can-you-afford-an-investment-advisor", 4, "portfolios"),
    ("average-return-its-not-what-you-think", 5, "portfolios"),
)

EXTRA_VOICE_BAN_RE = re.compile(
    r"\b(?:real-time|let's\s+look\s+at|let's\s+explore)\b",
    re.IGNORECASE,
)


def _load_producer_module(slug: str) -> ModuleType:
    script_path = REPO_ROOT / "scripts" / "guides" / slug / "generate_charts.py"
    assert script_path.is_file(), f"Missing standalone chart producer at {script_path}"
    mod_name = f"guide_producer_shard1_{slug.replace('-', '_')}"
    spec = importlib.util.spec_from_file_location(mod_name, script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _assert_positive_log_traces(chart_id: str, chart_spec: Dict[str, Any]) -> None:
    yaxis = chart_spec.get("layout", {}).get("yaxis", {})
    if yaxis.get("type") == "log":
        for trace in chart_spec["data"]:
            x_vals = trace.get("x", [])
            y_vals = trace.get("y", [])
            assert len(y_vals) > 0, f"Empty trace y-values in log chart '{chart_id}'"
            assert len(x_vals) == len(y_vals), (
                f"Mismatched x/y lengths ({len(x_vals)} vs {len(y_vals)}) in log chart '{chart_id}'"
            )
            numeric_y = [y for y in y_vals if y is not None]
            assert len(numeric_y) > 0, f"Log chart '{chart_id}' trace '{trace.get('name')}' has zero numeric points"
            for y in numeric_y:
                assert (
                    not isinstance(y, bool)
                    and isinstance(y, (int, float))
                    and math.isfinite(y)
                    and y > 0.0
                ), (
                    f"Log-scale chart '{chart_id}' requires strictly positive finite y values, got {y!r}"
                )


@pytest.mark.parametrize("slug,expected_order,expected_tab", SHARD_1_SPECS)
def test_shard_1_guide_schema_metadata_and_copy_hygiene(
    slug: str,
    expected_order: int,
    expected_tab: str,
) -> None:
    """Validates `guide.json` + `charts.json` via `get_guide` and checks Track 1 structure, palette, and voice rules."""
    loaded = get_guide(slug)
    assert loaded["slug"] == slug
    assert loaded["track_id"] == "saving_and_compounding"
    assert loaded["track_title"] == "Saving & Compounding"
    assert loaded["order"] == expected_order
    assert loaded["related_tab"] == expected_tab
    assert isinstance(loaded["reading_minutes"], int) and loaded["reading_minutes"] >= 2

    summary = loaded["summary"]
    assert len(summary.strip()) >= 40
    assert not EXTRA_VOICE_BAN_RE.search(summary)

    body = loaded["body_markdown"]
    assert body.startswith("## Key Takeaways\n\n* "), f"Guide '{slug}' must open with '## Key Takeaways' bullets."
    first_section = body.split("\n## ", 2)[0]
    takeaway_bullets = [ln for ln in first_section.splitlines() if ln.startswith("* ")]
    assert 3 <= len(takeaway_bullets) <= 4, (
        f"Guide '{slug}' Key Takeaways must have 3–4 bullets, found {len(takeaway_bullets)}."
    )
    assert not EXTRA_VOICE_BAN_RE.search(body)

    charts = loaded["charts"]
    assert len(charts) >= 2
    assert find_non_viz_config_colors(charts) == []
    for chart_id, spec in charts.items():
        _assert_positive_log_traces(chart_id, spec)


PURE_STATIC_SHARD_1_SLUGS = frozenset(
    {
        "hope-is-not-a-strategy-retirement-takes-planning",
        "can-you-afford-an-investment-advisor",
    }
)


@pytest.mark.parametrize("slug,_order,_tab", SHARD_1_SPECS)
def test_shard_1_chart_producers_reproduce_committed_json_offline(
    slug: str,
    _order: int,
    _tab: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Dynamically imports each `scripts/guides/<slug>/generate_charts.py` in offline mode
    with in-memory mocked historical fixtures, verifies RNG state preservation, `--end-date`
    support, zero disk caching, and schema/palette parity against committed `charts.json`.
    """
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    assert not (REPO_ROOT / "ebenezer" / "data" / "historical").exists()
    if slug not in PURE_STATIC_SHARD_1_SLUGS:
        install_mock_historical_upstream(monkeypatch)

    producer = _load_producer_module(slug)
    assert hasattr(producer, "build_charts") and callable(producer.build_charts)
    assert hasattr(producer, "main") and callable(producer.main)

    with pytest.raises(ValueError, match="end_date"):
        producer.build_charts(end_date="not-an-iso-date")

    np.random.seed(12345)
    probe_before = float(np.random.random())
    np.random.seed(12345)
    _ = float(np.random.random())
    expected_next = float(np.random.random())

    np.random.seed(12345)
    assert float(np.random.random()) == probe_before
    live_charts = producer.build_charts()
    dated_charts = producer.build_charts(end_date="2026-11-25")
    actual_next = float(np.random.random())
    assert actual_next == expected_next, f"build_charts() for '{slug}' mutated global numpy RNG state!"
    assert not (REPO_ROOT / "ebenezer" / "data" / "historical").exists()

    charts_json_path = DEFAULT_GUIDES_DIR / slug / "charts.json"
    guide_dict = load_guide_metadata_and_markdown(DEFAULT_GUIDES_DIR / slug)
    committed_charts = json.loads(charts_json_path.read_text(encoding="utf-8"))

    validate_guide_dict(guide_dict, live_charts)
    validate_guide_dict(guide_dict, dated_charts)
    assert set(live_charts.keys()) == set(committed_charts.keys())
    assert find_non_viz_config_colors(live_charts) == []
    assert find_non_viz_config_colors(dated_charts) == []

    normalized_live = json.loads(json.dumps(live_charts, allow_nan=False))
    for cid, spec in normalized_live.items():
        _assert_positive_log_traces(cid, spec)
        assert len(spec.get("data", [])) == len(committed_charts[cid].get("data", []))
    if slug in PURE_STATIC_SHARD_1_SLUGS:
        assert normalized_live == committed_charts


def test_shard_1_ground_truth_financial_math_and_boundary_invariants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies independent financial math, `--end-date` cohort slicing, and physical bounds across all 5 Shard 1 producers."""
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    install_mock_historical_upstream(monkeypatch)

    # 1. Forward vs. Backward Planning (`hope-is-not-a-strategy-retirement-takes-planning`)
    mod_hope = _load_producer_module("hope-is-not-a-strategy-retirement-takes-planning")
    hope_sims = mod_hope.compute_planning_scenarios()
    quinn_wd_end = hope_sims["quinn_wd_df"].iloc[-1].values.astype(float)
    jordan_wd_end = hope_sims["jordan_wd_df"].iloc[-1].values.astype(float)
    assert int(np.sum(quinn_wd_end <= 0.0)) == 6
    assert int(np.sum(jordan_wd_end <= 0.0)) == 0
    assert float(np.min(hope_sims["jordan_acc_df"].iloc[-1].values)) > 5_560_000.0

    # 2. Historical 30-Year $1,000/Month Cohorts (`saving-1000-a-month-for-30-years`)
    mod_1k = _load_producer_module("saving-1000-a-month-for-30-years")
    cohort_res = mod_1k.compute_historical_cohorts()
    sp_finals = cohort_res["sp500_finals"]
    mix_finals = cohort_res["mix50_finals"]
    assert len(sp_finals) >= 68
    luck_ratio = max(sp_finals.values()) / min(sp_finals.values())
    assert luck_ratio > 2.0
    assert float(np.median(list(sp_finals.values()))) > float(np.median(list(mix_finals.values())))

    r_monthly_7 = annual_to_period_rate(0.07, 12.0)
    expected_monthly_7pct_30y = 1_000.0 * (((1.0 + r_monthly_7) ** 360 - 1.0) / r_monthly_7) * (1.0 + r_monthly_7)
    assert cohort_res["const_7pct_annual"][-1] == pytest.approx(expected_monthly_7pct_30y, rel=1e-12)

    sliced_1k = mod_1k.compute_historical_cohorts(end_date="1990-12-31")
    assert max(sliced_1k["cohort_years"]) == 1961
    assert len(sliced_1k["cohort_years"]) < len(cohort_res["cohort_years"])

    # 3. Compounding Cost of Delaying Savings (`cost-of-delaying-retirement-savings`)
    mod_delay = _load_producer_module("cost-of-delaying-retirement-savings")
    fv_zero, cb_zero = mod_delay.compute_savings_tier_curve(1_000.0, years=0)
    assert fv_zero.tolist() == [0.0] and cb_zero.tolist() == [0.0]

    fv_1k, cb_1k = mod_delay.compute_savings_tier_curve(1_000.0, years=40, real_return_annual=0.07)
    expected_40y = 12_000.0 * ((1.07 ** 40 - 1.0) / 0.07) * 1.07
    assert fv_1k[40] == pytest.approx(expected_40y, rel=1e-9)
    assert cb_1k[40] == pytest.approx(480_000.0)

    crossing_times = [mod_delay.exact_years_to_target(float(t)) for t in (1_000, 2_000, 3_000, 4_000, 5_000)]
    assert all(crossing_times[i] > crossing_times[i + 1] for i in range(len(crossing_times) - 1))

    # 4. Advisor Fee Drag (`can-you-afford-an-investment-advisor`)
    mod_adv = _load_producer_module("can-you-afford-an-investment-advisor")
    adv_sims = mod_adv.compute_advisor_fee_scenarios()
    no_fee_acc = adv_sims["acc_no_fee_df"].iloc[-1].values.astype(float)
    fee_acc = adv_sims["acc_with_fee_df"].iloc[-1].values.astype(float)
    for pct in (25, 50, 75):
        assert np.percentile(no_fee_acc, pct) > np.percentile(fee_acc, pct)
    assert (np.median(no_fee_acc) - np.median(fee_acc)) == pytest.approx(273_057.32, abs=1.0)

    # 5. Arithmetic vs. Geometric Return Drag (`average-return-its-not-what-you-think`)
    mod_cagr = _load_producer_module("average-return-its-not-what-you-think")
    assert calculate_cagr(280.0, 100.0, 10.0) == pytest.approx((2.8 ** 0.1) - 1.0, rel=1e-12)

    zero_vol_sim = mod_cagr.compute_volatility_drag_simulation(
        num_simulations=50,
        num_years=30,
        mean_return=0.07,
        std_dev=0.0,
        seed=42,
    )
    assert np.allclose(zero_vol_sim["cagrs"], 0.07, atol=1e-12)
    assert np.allclose(zero_vol_sim["wealth_trajectories"][:, -1], 300_000.0 * (1.07 ** 30), rtol=1e-9)

    vol_sim = mod_cagr.compute_volatility_drag_simulation()
    realized_drag_pct = float(np.mean(vol_sim["arithmetic_means"]) - np.mean(vol_sim["cagrs"])) * 100.0
    assert 1.20 <= realized_drag_pct <= 1.60
