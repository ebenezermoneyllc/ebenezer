"""
Hermetic offline validation, producer-parity, and independent financial math tests
for Shard 2 curated guides (`safe_withdrawals_and_guardrails`, orders 1..5).
"""

import importlib.util
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, Tuple

import httpx
import numpy as np
import pytest

from scripts.guides._chart_helpers import (
    CONE_BAND_INNER_RGBA,
    CONE_BAND_OUTER_RGBA,
    CONE_P50_MEDIAN,
    CONE_P90_LINE,
    find_non_viz_config_colors,
)
from tests.historical_mock_fixtures import install_mock_historical_upstream
from ebenezer.finance.core import simulate_balance_trajectory
from ebenezer.finance.decumulation_sweeps import run_mc_decumulation_sweep
from ebenezer.finance.historical_data import get_asset_class_annotations
from ebenezer.guides_loader import get_guide, load_guide_metadata_and_markdown, validate_guide_dict

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
GUIDES_DATA_DIR: Path = REPO_ROOT / "ebenezer" / "data" / "guides"
GUIDES_SCRIPTS_DIR: Path = REPO_ROOT / "scripts" / "guides"

SHARD_2_SPECS: Tuple[Tuple[int, str, str], ...] = (
    (1, "understanding-safe-withdrawal-rate", "projections"),
    (2, "understanding-sequence-of-returns-risk", "projections"),
    (3, "safe-withdrawal-rate-failure", "projections"),
    (4, "does-safe-withdrawal-rate-leave-you-broke", "projections"),
    (5, "safe-withdrawal-rate-for-shorter-retirements", "projections"),
)

LOG_SCALE_CONE_CHARTS: Tuple[Tuple[str, str], ...] = (
    ("understanding-safe-withdrawal-rate", "mixed_6040_wealth_cone"),
    ("understanding-safe-withdrawal-rate", "stock_100_wealth_cone"),
    ("safe-withdrawal-rate-failure", "nominal_vs_real_5050_index"),
    ("safe-withdrawal-rate-failure", "failure_clusters_5pct_overlay"),
    ("safe-withdrawal-rate-failure", "swr_5pct_cohort_cones_and_failing"),
    ("safe-withdrawal-rate-failure", "swr_6pct_vs_top25_upside"),
    ("does-safe-withdrawal-rate-leave-you-broke", "mc_4pct_6040_wealth_cone"),
    ("does-safe-withdrawal-rate-leave-you-broke", "hist_4pct_5050_wealth_cone"),
    ("does-safe-withdrawal-rate-leave-you-broke", "hist_4pct_failure_index_overlay"),
    ("safe-withdrawal-rate-for-shorter-retirements", "hist_20yr_45pct_wealth_cone"),
    ("safe-withdrawal-rate-for-shorter-retirements", "hist_10yr_80pct_wealth_cone"),
)

SINGLE_WEALTH_CONE_CHARTS: Tuple[Tuple[str, str], ...] = (
    ("understanding-safe-withdrawal-rate", "mixed_6040_wealth_cone"),
    ("understanding-safe-withdrawal-rate", "stock_100_wealth_cone"),
    ("safe-withdrawal-rate-failure", "swr_5pct_cohort_cones_and_failing"),
    ("does-safe-withdrawal-rate-leave-you-broke", "mc_4pct_6040_wealth_cone"),
    ("does-safe-withdrawal-rate-leave-you-broke", "hist_4pct_5050_wealth_cone"),
    ("safe-withdrawal-rate-for-shorter-retirements", "hist_20yr_45pct_wealth_cone"),
    ("safe-withdrawal-rate-for-shorter-retirements", "hist_10yr_80pct_wealth_cone"),
)

EXTRA_STYLE_GUARD_RE = re.compile(
    r"\b(?:structural|let's\s+look\s+at)\b",
    re.IGNORECASE,
)


def _load_producer_module(slug: str):
    script_path = GUIDES_SCRIPTS_DIR / slug / "generate_charts.py"
    assert script_path.is_file(), f"Missing standalone chart producer: {script_path}"
    mod_name = f"_guide_producer_shard2_{slug.replace('-', '_')}"
    spec = importlib.util.spec_from_file_location(mod_name, script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _assert_pure_json_finite(node: Any, path_label: str) -> None:
    """Recursively verifies standard JSON types (no raw numpy arrays/scalars) and finite numbers."""
    assert not isinstance(node, np.ndarray), f"Raw numpy ndarray found at {path_label}"
    assert not isinstance(node, np.generic), f"Raw numpy scalar {type(node).__name__} found at {path_label}"
    if node is None or isinstance(node, (bool, str)):
        return
    if isinstance(node, (int, float)):
        assert math.isfinite(node), f"Non-finite number {node!r} at {path_label}"
        return
    if isinstance(node, list):
        for i, item in enumerate(node):
            _assert_pure_json_finite(item, f"{path_label}[{i}]")
        return
    if isinstance(node, dict):
        for k, v in node.items():
            assert isinstance(k, str), f"Non-string dict key {k!r} at {path_label}"
            _assert_pure_json_finite(v, f"{path_label}.{k}")
        return
    raise AssertionError(f"Unsupported type {type(node).__name__} at {path_label}")


@pytest.mark.parametrize("expected_order,slug,expected_tab", SHARD_2_SPECS)
def test_shard_2_guide_schema_voice_and_log_chart_hygiene(
    expected_order: int,
    slug: str,
    expected_tab: str,
):
    """Validates guide.json + charts.json via `get_guide`, Key Takeaways formatting, palette, and style guards."""
    loaded = get_guide(slug, guides_dir=GUIDES_DATA_DIR)
    assert loaded["slug"] == slug
    assert loaded["track_id"] == "safe_withdrawals_and_guardrails"
    assert loaded["track_title"] == "Safe Withdrawals & Guardrails"
    assert loaded["order"] == expected_order
    assert loaded["related_tab"] == expected_tab
    assert isinstance(loaded["reading_minutes"], int) and loaded["reading_minutes"] >= 2

    body = loaded["body_markdown"]
    assert body.startswith("## Key Takeaways\n\n"), f"{slug} must open with '## Key Takeaways'"

    # Verify Key Takeaways contains 3-4 concise bullets
    sections = body.split("\n## ")
    takeaways_block = sections[0]
    bullet_lines = [ln for ln in takeaways_block.splitlines() if ln.startswith("* ")]
    assert 3 <= len(bullet_lines) <= 4, f"{slug} Key Takeaways must have 3-4 bullets, got {len(bullet_lines)}"

    # Verify extra repository style rules (zero 'structural' or 'let's look at')
    for field_name in ("title", "summary", "body_markdown"):
        match = EXTRA_STYLE_GUARD_RE.search(loaded[field_name])
        assert match is None, f"Banned style phrase {match.group(0)!r} in {slug}.{field_name}"

    charts = loaded["charts"]
    assert len(charts) >= 3
    _assert_pure_json_finite(charts, f"{slug}.charts")
    assert find_non_viz_config_colors(loaded["charts"]) == []


def test_shard_2_logarithmic_wealth_cones_have_plain_currency_ticks():
    """Verifies log-scale charts use plain `$` ticks, canonical cone tokens, and zero fake floor clamping."""
    for slug, chart_id in LOG_SCALE_CONE_CHARTS:
        loaded = get_guide(slug, guides_dir=GUIDES_DATA_DIR)
        spec = loaded["charts"][chart_id]
        yaxis = spec["layout"]["yaxis"]
        assert yaxis.get("type") == "log", f"{slug}:{chart_id} must set yaxis.type == 'log'"
        yrange = yaxis.get("range")
        assert isinstance(yrange, list) and len(yrange) == 2 and yrange[0] < yrange[1], (
            f"{slug}:{chart_id} must define explicit log10 yaxis.range"
        )
        tickvals = yaxis.get("tickvals")
        ticktext = yaxis.get("ticktext")
        assert isinstance(tickvals, list) and len(tickvals) >= 2
        assert isinstance(ticktext, list) and len(ticktext) == len(tickvals)
        for label in ticktext:
            assert "$" in label, f"Expected plain '$' tick label in {slug}:{chart_id}, got {label!r}"
            assert "10^" not in label and "e+" not in label.lower()

    for slug, chart_id in SINGLE_WEALTH_CONE_CHARTS:
        spec = get_guide(slug, guides_dir=GUIDES_DATA_DIR)["charts"][chart_id]
        traces = spec["data"]
        assert len(traces) >= 8
        assert traces[0]["name"] == "Depleted Path Envelope Upper"
        assert traces[1]["name"] == "Depleted Path Envelope"
        assert traces[1]["fill"] == "tonexty"
        assert traces[2]["name"].startswith("Depleted Paths (")
        assert traces[2]["hoverinfo"] == "skip"
        assert traces[3]["line"]["color"] == CONE_P90_LINE
        assert traces[4]["fillcolor"] == CONE_BAND_OUTER_RGBA
        assert traces[6]["fillcolor"] == CONE_BAND_INNER_RGBA
        assert traces[7]["line"]["color"] == CONE_P50_MEDIAN

    # Verify depleted standalone trajectories drop below axis range[0] and emit None rather than horizontal $1k clamping
    depleted_line_checks = (
        ("safe-withdrawal-rate-failure", "swr_5pct_cohort_cones_and_failing", "Median Failing Cohort"),
        ("safe-withdrawal-rate-failure", "swr_6pct_vs_top25_upside", "6.0% SWR 10th Percentile"),
        ("safe-withdrawal-rate-for-shorter-retirements", "hist_20yr_45pct_wealth_cone", "Sep 1929 Market Peak"),
        ("safe-withdrawal-rate-for-shorter-retirements", "hist_10yr_80pct_wealth_cone", "Sep 1929 Crash Peak"),
    )
    for slug, chart_id, trace_prefix in depleted_line_checks:
        spec = get_guide(slug, guides_dir=GUIDES_DATA_DIR)["charts"][chart_id]
        lo_dollars = 10.0 ** float(spec["layout"]["yaxis"]["range"][0])
        tr = next(t for t in spec["data"] if t["name"].startswith(trace_prefix))
        y_vals = tr["y"]
        assert sum(1 for v in y_vals if v == 1000.0) == 0, (
            f"{slug}:{chart_id} ({tr['name']}) must not clamp depleted balances at $1,000"
        )
        drop_pts = [v for v in y_vals if v is not None and v < lo_dollars]
        assert len(drop_pts) == 1, (
            f"{slug}:{chart_id} ({tr['name']}) must drop off bottom edge on the single depletion transition year"
        )
        assert any(v is None for v in y_vals), (
            f"{slug}:{chart_id} ({tr['name']}) must emit None after the depletion transition year"
        )


@pytest.mark.parametrize("_order,slug,_tab", SHARD_2_SPECS)
def test_shard_2_standalone_producers_reproduce_committed_charts_offline(
    monkeypatch: pytest.MonkeyPatch,
    _order: int,
    slug: str,
    _tab: str,
):
    """Dynamically imports each `generate_charts.py` offline with zero disk cache and verifies chart specs + `--end-date`."""
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    assert not (REPO_ROOT / "ebenezer" / "data" / "historical").exists()

    def _forbid_network(*_args, **_kwargs):
        raise AssertionError(f"Outbound HTTP call attempted during offline build_charts() for {slug}")

    monkeypatch.setattr(httpx.Client, "get", _forbid_network)
    if slug != "understanding-sequence-of-returns-risk":
        install_mock_historical_upstream(monkeypatch)

    module = _load_producer_module(slug)
    assert hasattr(module, "build_charts") and callable(module.build_charts)
    assert hasattr(module, "main") and callable(module.main)

    rebuilt: Dict[str, Dict[str, Any]] = module.build_charts()
    assert isinstance(rebuilt, dict) and len(rebuilt) > 0
    _assert_pure_json_finite(rebuilt, f"{slug}.build_charts()")
    assert find_non_viz_config_colors(rebuilt) == []
    assert not (REPO_ROOT / "ebenezer" / "data" / "historical").exists()

    committed_guide = load_guide_metadata_and_markdown(GUIDES_DATA_DIR / slug)
    committed_charts = json.loads((GUIDES_DATA_DIR / slug / "charts.json").read_text(encoding="utf-8"))

    validate_guide_dict(committed_guide, rebuilt)
    assert set(rebuilt.keys()) == set(committed_charts.keys())
    if slug == "understanding-sequence-of-returns-risk":
        assert json.loads(json.dumps(rebuilt)) == committed_charts

    rebuilt_sliced: Dict[str, Dict[str, Any]] = module.build_charts(end_date="2020-12-31")
    _assert_pure_json_finite(rebuilt_sliced, f"{slug}.build_charts(end_date='2020-12-31')")
    assert find_non_viz_config_colors(rebuilt_sliced) == []
    validate_guide_dict(committed_guide, rebuilt_sliced)

    with pytest.raises(ValueError):
        module.build_charts(end_date="invalid-date")


def test_shard_2_independent_ground_truth_financial_math(monkeypatch: pytest.MonkeyPatch):
    """Verifies chart metrics directly against independent `ebenezer.finance.*` calculations."""
    # 1. Sequence of Returns Risk: independent `simulate_balance_trajectory` check
    sorr = get_guide("understanding-sequence-of-returns-risk", guides_dir=GUIDES_DATA_DIR)["charts"]
    loss_expected, _, _ = simulate_balance_trajectory(
        np.array([-0.50, 0.0, 0.0, 0.0, 1.00]), 1_000_000.0, 100_000.0
    )
    gain_expected, _, _ = simulate_balance_trajectory(
        np.array([1.00, 0.0, 0.0, 0.0, -0.50]), 1_000_000.0, 100_000.0
    )
    assert sorr["early_loss_sequence"]["data"][0]["y"] == pytest.approx(loss_expected.tolist())
    assert sorr["early_gain_sequence"]["data"][0]["y"] == pytest.approx(gain_expected.tolist())
    assert gain_expected[-1] - loss_expected[-1] == pytest.approx(600_000.0)

    # 2. Safe Withdrawal Rate & Leave You Broke: independent Monte Carlo median & survival parity
    install_mock_historical_upstream(monkeypatch)
    ann = get_asset_class_annotations()
    mix_ret, mix_std = float(ann["Mixed (60/40)"][0]), float(ann["Mixed (60/40)"][1])
    _, finals_mix = run_mc_decumulation_sweep(
        swr_annual_pct=4.0,
        retirement_years=30,
        mean_return_pct=mix_ret,
        stdev_return_pct=mix_std,
        runs=500,
        initial_balance=1_000_000.0,
        seed=42,
    )
    expected_mix_median = round(float(np.median(finals_mix)), 2)

    g1_cone = _load_producer_module("understanding-safe-withdrawal-rate").build_charts()["mixed_6040_wealth_cone"]
    g4_cone = _load_producer_module("does-safe-withdrawal-rate-leave-you-broke").build_charts()["mc_4pct_6040_wealth_cone"]
    g1_med_trace = next(t for t in g1_cone["data"] if "Median" in t["name"])
    g4_med_trace = next(t for t in g4_cone["data"] if "Median" in t["name"])
    assert g1_med_trace["y"][-1] == pytest.approx(expected_mix_median, abs=0.05)
    assert g4_med_trace["y"][-1] == pytest.approx(expected_mix_median, abs=0.05)

    # 3. Historical Failure & Shorter Retirements: strict monotonic survival physics
    g3_bars = get_guide("safe-withdrawal-rate-failure", guides_dir=GUIDES_DATA_DIR)["charts"]["swr_30yr_survival_bars"]["data"][0]["y"]
    assert len(g3_bars) == 4
    assert g3_bars[0] == pytest.approx(100.0)
    assert g3_bars[0] >= g3_bars[1] > g3_bars[2] > g3_bars[3]

    g5_hm = get_guide("safe-withdrawal-rate-for-shorter-retirements", guides_dir=GUIDES_DATA_DIR)["charts"]["duration_vs_swr_survival_heatmap"]["data"][0]["z"]
    # Row 0 is 10 Yrs, Row -1 is 30 Yrs; at every SWR column, 10-Yr survival >= 30-Yr survival
    for col_idx in range(len(g5_hm[0])):
        assert g5_hm[0][col_idx] >= g5_hm[-1][col_idx]

