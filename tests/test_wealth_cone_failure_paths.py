"""
Unit, Differential, Nominal-Scaling, and Guide-Producer Verification Tests
for Conditional Withdrawal Cone Failure Overlays (`docs/wealth_cone_failure_paths_plan.md`).
"""

from __future__ import annotations

import importlib.util
import inspect
from pathlib import Path
import re
from typing import Any, Dict

import numpy as np
import pytest

from ebenezer.config import DecumulationKeys, MAX_FAILURE_PATH_LINES
from ebenezer.finance.core import (
    extract_cone_failure_overlay,
    resolve_failure_path_line_alpha,
)
from ebenezer.finance.decumulation import _scale_cone_to_nominal
from ebenezer.finance.decumulation_cone_engine import simulate_decumulation_cone
from ebenezer.finance.decumulation_models import StochasticDecumulationConeResult
from ebenezer.finance.stochastic_tax_engine import simulate_stochastic_decumulation_cone
from ebenezer.viz_config import CONE_TOKENS, SEMANTIC_TOKENS, render_viz_css_vars
from scripts.guides._chart_helpers import (
    CONE_FAILURE_BAND_ALPHA,
    CONE_FAILURE_BAND_FILL,
    CONE_FAILURE_BAND_RGBA,
    CONE_FAILURE_PATH_LINE,
    CONE_P10_LINE,
    CONE_P90_LINE,
    build_wealth_cone_failure_traces,
    find_non_viz_config_colors,
)
from tests.historical_mock_fixtures import install_mock_historical_upstream

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
RAW_HEX_RE = re.compile(r"#[0-9a-fA-F]{3,8}\b")


def _load_guide_module(slug: str):
    path = REPO_ROOT / "scripts" / "guides" / slug / "generate_charts.py"
    spec = importlib.util.spec_from_file_location(f"_cone_fail_{slug.replace('-', '_')}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_viz_config_failure_cone_tokens_css_vars_and_zero_raw_hex() -> None:
    """Verifies canonical `CONE_TOKENS` reuse `SEMANTIC_TOKENS` and zero raw hex exists in JS/guide scripts."""
    assert CONE_TOKENS["failure_band_fill"] == SEMANTIC_TOKENS["red"] == "#d93025"
    assert CONE_TOKENS["failure_band_alpha"] == pytest.approx(0.14)
    assert CONE_TOKENS["failure_path_line"] == SEMANTIC_TOKENS["red_text"] == "#a50e0e"
    assert CONE_FAILURE_BAND_FILL == "#d93025"
    assert CONE_FAILURE_BAND_ALPHA == pytest.approx(0.14)
    assert CONE_FAILURE_BAND_RGBA == "rgba(217, 48, 37, 0.14)"
    assert CONE_FAILURE_PATH_LINE == "#a50e0e"

    css_vars = render_viz_css_vars()
    assert "--eb-cone-failure-band-rgba: rgba(217, 48, 37, 0.14);" in css_vars

    checked_paths = [
        REPO_ROOT / "ebenezer" / "static" / "js" / "projections" / "proj_charts.js",
        *(
            REPO_ROOT / "scripts" / "guides" / slug / "generate_charts.py"
            for slug in (
                "understanding-safe-withdrawal-rate",
                "does-safe-withdrawal-rate-leave-you-broke",
                "hope-is-not-a-strategy-retirement-takes-planning",
                "safe-withdrawal-rate-failure",
                "why-volatility-hurts-withdrawals-stocks-vs-tips",
                "safe-withdrawal-rate-for-shorter-retirements",
            )
        ),
    ]
    for path in checked_paths:
        src = path.read_text(encoding="utf-8")
        assert RAW_HEX_RE.findall(src) == [], f"Unexpected raw hex color literal in {path}"
    assert RAW_HEX_RE.findall(inspect.getsource(build_wealth_cone_failure_traces)) == []


def test_extract_cone_failure_overlay_and_guide_trace_builder_extremal_corners() -> None:
    """Tests 0-failure, $0-starting-balance, 1-failure, 17-failure (p10 > 0), and 211-failure (> 60 cap) corners."""
    x_years = list(range(0, 11))

    # 1. Zero failures -> empty overlay and 0 red traces
    all_surviving = np.linspace(1_000_000.0, 1_500_000.0, 11)[None, :] * np.linspace(0.8, 1.4, 25)[:, None]
    fc0, tr0, fmin0, fmax0, fp0 = extract_cone_failure_overlay(all_surviving)
    assert (fc0, tr0, fmin0, fmax0, fp0) == (0, 25, None, None, None)
    assert build_wealth_cone_failure_traces(x_years, all_surviving, is_log=True, drop_y=100.0) == []

    # 2. Unfunded $0 starting balance -> 0 failures (never misclassified as a funded retirement failure)
    zero_funded = np.zeros((10, 11), dtype=float)
    assert extract_cone_failure_overlay(zero_funded) == (0, 10, None, None, None)
    assert build_wealth_cone_failure_traces(x_years, zero_funded, is_log=True, drop_y=100.0) == []

    # 3. Single failing path (1 / 20 -> p10 > 0): 1 hairline trace, no redundant 2-line envelope band
    mat_1 = all_surviving[:20].copy()
    mat_1[7] = [1_000_000.0, 750_000.0, 420_000.0, 120_000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert np.all(np.percentile(mat_1, 10, axis=0) > 0.0)
    fc1, tr1, fmin1, fmax1, fp1 = extract_cone_failure_overlay(mat_1)
    assert (fc1, tr1, len(fp1)) == (1, 20, 1)
    assert fmin1 == pytest.approx(mat_1[7].tolist())
    assert fmax1 == pytest.approx(mat_1[7].tolist())
    assert resolve_failure_path_line_alpha(1) == pytest.approx(0.58)

    traces_1_log = build_wealth_cone_failure_traces(x_years, mat_1, is_log=True, drop_y=100.0)
    assert len(traces_1_log) == 1
    assert traces_1_log[0]["name"] == "Depleted Paths (1 of 20)"
    assert traces_1_log[0]["hoverinfo"] == "skip"
    assert traces_1_log[0]["x"] == [0, 1, 2, 3, 4]
    assert traces_1_log[0]["y"] == [1_000_000.0, 750_000.0, 420_000.0, 120_000.0, 100.0]
    assert find_non_viz_config_colors({"c": {"data": traces_1_log, "layout": {}}}) == []

    traces_1_lin = build_wealth_cone_failure_traces(x_years, mat_1, is_log=False)
    assert traces_1_lin[0]["y"] == [1_000_000.0, 750_000.0, 420_000.0, 120_000.0, 0.0]

    # 4. 17 / 500 failing paths (< 10% failure rate, p10 > 0 everywhere)
    rng = np.random.default_rng(20261220)
    mat_500 = np.tile(np.linspace(1_000_000.0, 2_000_000.0, 11), (500, 1))
    mat_500 += rng.uniform(0.0, 250_000.0, size=mat_500.shape)
    mat_500[:, 0] = 1_000_000.0
    for idx in range(17):
        dep_step = 3 + (idx % 7)
        mat_500[idx, 1:dep_step] = np.linspace(800_000.0 - idx * 10_000.0, 40_000.0, dep_step - 1)
        mat_500[idx, dep_step:] = 0.0
    p10_before = np.percentile(mat_500, 10, axis=0).copy()
    assert np.all(p10_before > 0.0)

    traces_17 = build_wealth_cone_failure_traces(x_years, mat_500, is_log=True, drop_y=100.0)
    assert np.array_equal(np.percentile(mat_500, 10, axis=0), p10_before)
    assert len(traces_17) == 3
    assert traces_17[0]["name"] == "Depleted Path Envelope Upper"
    assert traces_17[1]["name"] == "Depleted Path Envelope"
    assert traces_17[1]["fillcolor"] == CONE_FAILURE_BAND_RGBA
    assert traces_17[2]["name"] == "Depleted Paths (17 of 500)"
    assert traces_17[2]["line"]["color"] == "rgba(165, 14, 14, 0.42)"
    assert sum(1 for v in traces_17[2]["x"] if v is None) == 16

    # 5. 211 / 827 failing paths (> 60 quantile cap): envelope covers ALL 211 while hairlines cap at 60
    mat_827 = np.tile(np.linspace(1_000_000.0, 1_800_000.0, 11), (827, 1))
    for idx in range(211):
        dep_step = 2 + (idx % 9)
        peak = 1_050_000.0 + idx * 1_500.0
        mat_827[idx, 0] = 1_000_000.0
        mat_827[idx, 1] = peak if dep_step > 2 else 25_000.0
        if dep_step > 2:
            mat_827[idx, 2:dep_step] = np.linspace(peak * 0.7, 15_000.0, dep_step - 2)
        mat_827[idx, dep_step:] = 0.0
    fc211, tr211, fmin211, fmax211, fp211 = extract_cone_failure_overlay(mat_827)
    assert (fc211, tr211) == (211, 827)
    assert len(fp211) == MAX_FAILURE_PATH_LINES == 60
    assert fmax211 == pytest.approx(np.max(mat_827[:211], axis=0).tolist(), abs=0.02)
    assert fmin211 == pytest.approx(np.min(mat_827[:211], axis=0).tolist(), abs=0.02)
    # Deterministic on repeated call
    assert extract_cone_failure_overlay(mat_827) == (fc211, tr211, fmin211, fmax211, fp211)

    traces_211 = build_wealth_cone_failure_traces(x_years, mat_827, is_log=True, drop_y=100.0)
    assert traces_211[2]["name"] == "Depleted Paths (211 of 827; 60 shown)"
    assert traces_211[2]["line"]["color"] == "rgba(165, 14, 14, 0.16)"
    assert sum(1 for v in traces_211[2]["x"] if v is None) == 59


def test_stochastic_cone_fallback_and_nominal_scaling_parity() -> None:
    """Verifies `simulate_stochastic_decumulation_cone`, `simulate_decumulation_cone`, and `_scale_cone_to_nominal`."""
    cone_fb = simulate_decumulation_cone(
        cagr=0.053,
        volatility=0.093,
        initial_balance=1_000_000.0,
        annual_withdrawal=40_000.0,
        horizon_years=30,
        runs=500,
        seed=42,
    )
    assert cone_fb.failure_count > 0
    assert cone_fb.total_runs == 500
    assert len(cone_fb.failure_min) == 31
    assert len(cone_fb.failure_max) == 31
    assert len(cone_fb.failure_sample_paths) == min(cone_fb.failure_count, MAX_FAILURE_PATH_LINES)

    # Stochastic tax engine cone
    stoch = simulate_stochastic_decumulation_cone(
        trad_bal=500_000.0,
        roth_bal=150_000.0,
        cash_bal=350_000.0,
        taxable_basis_pct=0.6,
        base_spend=62_000.0,
        retirement_age=65,
        final_age=95,
        real_return=0.045,
        volatility=0.14,
        runs=120,
        start_year=2026,
        inflation_rate=0.025,
        seed=42,
    )
    assert isinstance(stoch, StochasticDecumulationConeResult)
    assert stoch.total_runs == 120
    assert stoch.failure_count > 0
    d_real = stoch.to_dict()
    assert d_real[DecumulationKeys.FAILURE_COUNT] == stoch.failure_count
    assert d_real[DecumulationKeys.TOTAL_RUNS] == 120
    assert len(d_real[DecumulationKeys.FAILURE_MIN]) == len(stoch.years)
    assert len(d_real[DecumulationKeys.FAILURE_MAX]) == len(stoch.years)

    # Nominal scaling parity: every failure band & sampled hairline point scales by (1 + inflation)^(yr - base_year)
    inf = 0.025
    d_nom = _scale_cone_to_nominal(d_real, base_year=2026, inflation_rate=inf)
    assert d_nom[DecumulationKeys.FAILURE_COUNT] == stoch.failure_count
    assert d_nom[DecumulationKeys.TOTAL_RUNS] == 120
    for idx, yr in enumerate(stoch.years):
        factor = (1.0 + inf) ** max(0, int(yr) - 2026)
        assert d_nom[DecumulationKeys.FAILURE_MIN][idx] == pytest.approx(
            round(d_real[DecumulationKeys.FAILURE_MIN][idx] * factor, 2), abs=0.05
        )
        assert d_nom[DecumulationKeys.FAILURE_MAX][idx] == pytest.approx(
            round(d_real[DecumulationKeys.FAILURE_MAX][idx] * factor, 2), abs=0.05
        )
        for row_real, row_nom in zip(
            d_real[DecumulationKeys.FAILURE_PATHS],
            d_nom[DecumulationKeys.FAILURE_PATHS],
        ):
            assert row_nom[idx] == pytest.approx(round(row_real[idx] * factor, 2), abs=0.05)


def test_target_guide_producers_vs_untouched_cones_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies all 9 target guide withdrawal cones include red failure traces while 0-failure/dual/accum cones do not."""
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    install_mock_historical_upstream(monkeypatch)

    hope_charts: Dict[str, Any] = _load_guide_module("hope-is-not-a-strategy-retirement-takes-planning").build_charts()
    assert hope_charts["quinn_withdrawal_cone"]["data"][0]["name"] == "Depleted Path Envelope Upper"
    assert hope_charts["quinn_withdrawal_cone"]["data"][2]["name"] == "Depleted Paths (6 of 500)"
    assert "≤$1k (Depleted)" in hope_charts["quinn_withdrawal_cone"]["layout"]["yaxis"]["ticktext"]
    for untouched_id in ("quinn_accumulation_cone", "jordan_accumulation_cone", "jordan_withdrawal_cone"):
        names = [t["name"] for t in hope_charts[untouched_id]["data"]]
        assert not any("Depleted Path" in n for n in names), f"Unexpected failure trace in {untouched_id}"

    uswr_charts = _load_guide_module("understanding-safe-withdrawal-rate").build_charts()
    for cid in ("mixed_6040_wealth_cone", "stock_100_wealth_cone"):
        tr = uswr_charts[cid]["data"]
        assert tr[0]["name"] == "Depleted Path Envelope Upper"
        assert tr[3]["line"]["color"] == CONE_P90_LINE
        p5_tr = next(t for t in tr if t["name"] == "5th Percentile Stress Path")
        assert p5_tr["line"]["color"] == CONE_P10_LINE

    for slug, chart_ids in (
        ("does-safe-withdrawal-rate-leave-you-broke", ("mc_4pct_6040_wealth_cone", "hist_4pct_5050_wealth_cone")),
        ("safe-withdrawal-rate-failure", ("swr_5pct_cohort_cones_and_failing",)),
        ("why-volatility-hurts-withdrawals-stocks-vs-tips", ("floor_vs_ceiling_wealth_cones",)),
        ("safe-withdrawal-rate-for-shorter-retirements", ("hist_20yr_45pct_wealth_cone", "hist_10yr_80pct_wealth_cone")),
    ):
        built = _load_guide_module(slug).build_charts()
        assert find_non_viz_config_colors(built) == []
        for cid in chart_ids:
            names = [t["name"] for t in built[cid]["data"]]
            assert any(n.startswith("Depleted Paths (") for n in names), f"Missing Depleted Paths trace in {slug}:{cid}"

    for untouched_slug in ("can-you-afford-an-investment-advisor", "static-4-percent-vs-flexible-guardrails"):
        built_untouched = _load_guide_module(untouched_slug).build_charts()
        for cid, spec in built_untouched.items():
            names = [t.get("name", "") for t in spec["data"]]
            assert not any("Depleted Path" in n for n in names), f"Unexpected failure trace in {untouched_slug}:{cid}"
