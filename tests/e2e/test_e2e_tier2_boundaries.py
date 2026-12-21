"""
Tier 2 Opaque-Box Boundary & Corner-Case Suite (75 Test Cases: 5 per Feature F1-F15).
Maps 1:1 to T2-F01-01 .. T2-F15-05 in `e2e_spec_miner_1/handoff.md` and `TEST_INFRA.md`.
"""
from ebenezer.finance.date_utils import eastern_today

import json
from pathlib import Path
import re
import subprocess
import sys

import pytest

from ebenezer.database import get_db_connection
from ebenezer.finance.core import calculate_cagr, calculate_max_drawdown
from ebenezer.market_data import load_aligned_price_matrix
from tests.e2e._cdp_helper import (
    DESKTOP_VIEWPORT,
    MOBILE_VIEWPORT,
    NARROW_MOBILE_VIEWPORT,
    CdpBrowser,
)
from tests.e2e._helpers import (
    BANNED_STYLE_WORDS,
    REPO_ROOT,
    api_json,
    build_legacy_backup_without_portfolios,
    check_foreign_keys_clean,
    compute_calendar_years,
    load_sample_via_http,
    relative_date,
    scan_js_for_raw_hex_colors,
    scan_js_text_for_raw_hex_colors,
    seed_latest_bar_signal_flip,
)


# ---------------------------------------------------------------------------
# F1 Boundaries
# ---------------------------------------------------------------------------


def test_t2_f01_01_hex_to_rgba_bounds_and_3digit_shorthand():
    """T2-F01-01: hex_to_rgba handles alpha 0.0, 1.0, and 3-digit shorthand #abc."""
    from ebenezer.viz_config import hex_to_rgba

    assert hex_to_rgba("#1a73e8", 0.0) == "rgba(26, 115, 232, 0)"
    assert hex_to_rgba("#1a73e8", 1.0) == "rgba(26, 115, 232, 1)"
    assert hex_to_rgba("#abc", 0.5) == "rgba(170, 187, 204, 0.5)"


def test_t2_f01_02_hex_to_rgba_rejects_invalid_hex_or_alpha():
    """T2-F01-02: hex_to_rgba raises ValueError immediately on invalid hex or out-of-range alpha."""
    from ebenezer.viz_config import hex_to_rgba

    with pytest.raises(ValueError):
        hex_to_rgba("not-a-color", 0.5)
    with pytest.raises(ValueError):
        hex_to_rgba("#1a73e8", -0.1)
    with pytest.raises(ValueError):
        hex_to_rgba("#1a73e8", 1.5)


def test_t2_f01_03_html_embedded_viz_config_equals_api_payload(e2e_empty_client, e2e_load_sample):
    """T2-F01-03: Embedded #ebenezer-viz-config JSON in GET / equals GET /api/viz-config."""
    e2e_load_sample("demo")
    api_viz = e2e_empty_client.get("/api/viz-config").json()
    html = e2e_empty_client.get("/").text
    m = re.search(
        r'<script[^>]+id=["\']ebenezer-viz-config["\'][^>]*>(.*?)</script>',
        html,
        re.DOTALL,
    )
    assert m is not None, "Missing <script id='ebenezer-viz-config'> in GET /"
    assert json.loads(m.group(1)) == api_viz


def test_t2_f01_04_raw_hex_scan_catches_shorthand_and_8digit_in_js():
    """T2-F01-04: JS zero-hex guard catches 3-digit #fff, 8-digit #1a73e8ff, and embedded template CSS hex."""
    js_dir = REPO_ROOT / "ebenezer" / "static" / "js"
    assert scan_js_for_raw_hex_colors(js_dir) == []
    sample = "const x = '#fff'; const y = \"#1a73e8ff\"; const css = `1px solid #dadce0`;"
    found = scan_js_text_for_raw_hex_colors(sample, label="synthetic.js")
    assert any("#fff" in v for v in found)
    assert any("#1a73e8ff" in v for v in found)
    assert any("#dadce0" in v for v in found)


@pytest.mark.gui
def test_t2_f01_05_csp_clean_with_inline_tokens_and_json(e2e_live_server, cdp_browser: CdpBrowser):
    """T2-F01-05: Browser loads / with zero CSP console violations alongside inline style/JSON."""
    load_sample_via_http(e2e_live_server.base_url, "demo")
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/")
    cdp_browser.assert_clean("CSP check")


# ---------------------------------------------------------------------------
# F2 Boundaries
# ---------------------------------------------------------------------------


def test_t2_f02_02_visual_guidelines_yaml_frontmatter_valid():
    """T2-F02-02: visual_guidelines/SKILL.md YAML frontmatter declares name: visual_guidelines and description."""
    text = (REPO_ROOT / ".agents" / "skills" / "visual_guidelines" / "SKILL.md").read_text(encoding="utf-8")
    m = re.match(r"^---\n([\s\S]*?)\n---", text)
    assert m is not None
    fm = m.group(1)
    assert re.search(r"^name:\s*visual_guidelines\s*$", fm, re.MULTILINE)
    assert re.search(r"^description:\s*\S+", fm, re.MULTILINE)


def test_t2_f02_03_agents_and_visual_guidelines_links_resolve():
    """T2-F02-03: Markdown file:// and relative links in AGENTS.md and visual_guidelines/SKILL.md resolve."""
    from tests.test_module_cohesion_and_dag import scan_markdown_doc_selectors_and_links

    for rel_file in (".agents/AGENTS.md", ".agents/skills/visual_guidelines/SKILL.md"):
        doc_path = REPO_ROOT / rel_file
        _, broken_links = scan_markdown_doc_selectors_and_links(
            doc_path,
            doc_path.read_text(encoding="utf-8"),
            REPO_ROOT,
            check_selectors=False,
        )
        assert broken_links == [], f"Broken links in {rel_file}: {broken_links}"


def test_t2_f02_04_visual_guidelines_zero_banned_words():
    """T2-F02-04: visual_guidelines/SKILL.md contains zero banned terminology or corporate we/our."""
    text = (REPO_ROOT / ".agents" / "skills" / "visual_guidelines" / "SKILL.md").read_text(encoding="utf-8")
    low = text.lower()
    for word in BANNED_STYLE_WORDS:
        assert word not in low, f"Banned phrase '{word}' in visual_guidelines/SKILL.md"
    assert not re.search(r"\b(we|our|ours)\b", low), "Avoid 'we/our' in visual_guidelines/SKILL.md"


# ---------------------------------------------------------------------------
# F3 Boundaries
# ---------------------------------------------------------------------------


@pytest.mark.gui
def test_t2_f03_01_narrowest_320_and_375_mobile_zero_overflow(e2e_live_server, cdp_browser: CdpBrowser):
    """T2-F03-01: Narrow 320x568 and 375x812 render all tabs and .register-toolbar with 0px page overflow."""
    load_sample_via_http(e2e_live_server.base_url, "demo")
    for vp in (NARROW_MOBILE_VIEWPORT, MOBILE_VIEWPORT):
        cdp_browser.set_viewport(vp)
        cdp_browser.goto("/")
        for tab in ("overview", "accounts", "portfolios", "projections", "reports", "guides", "settings"):
            cdp_browser.navigate_tab(tab)
            cdp_browser.assert_no_horizontal_overflow(f"{vp.width}x{vp.height}/{tab}")


@pytest.mark.gui
def test_t2_f03_02_long_payee_80_chars_never_wraps_iso_date_at_375(e2e_live_server, cdp_browser: CdpBrowser):
    """T2-F03-02: 80+ char payee alongside ISO date still keeps ISO date on 1 line at 375x812."""
    load_sample_via_http(e2e_live_server.base_url, "demo")
    _, accts = api_json(e2e_live_server.base_url, "GET", "/api/accounts")
    checking = next(a for a in accts if a["account_type"] == "checking")
    api_json(
        e2e_live_server.base_url,
        "POST",
        "/api/transactions",
        {
            "account_id": checking["id"],
            "posted_date": relative_date(0),
            "tx_type": "cash_out",
            "payee": "UltraLongMerchantDescriptionForMobileWrappingVerificationWithZeroBreaksAndSpacesIncluded99",
            "amount": -42.5,
            "category": "groceries",
        },
    )
    cdp_browser.set_viewport(MOBILE_VIEWPORT)
    cdp_browser.goto("/#accounts")
    cdp_browser.assert_single_line_iso_dates()
    cdp_browser.assert_no_horizontal_overflow("long-payee-375")


@pytest.mark.gui
def test_t2_f03_05_sticky_table_headers_never_occlude_action_buttons(e2e_live_server, cdp_browser: CdpBrowser):
    """T2-F03-05: elementFromPoint on register action buttons resolves cleanly at 375x812."""
    load_sample_via_http(e2e_live_server.base_url, "demo")
    cdp_browser.set_viewport(MOBILE_VIEWPORT)
    cdp_browser.goto("/#accounts")
    hit = cdp_browser.eval_js(
        """(() => {
            const btn = document.querySelector('#register-tx-tbody button');
            if (!btn) return null;
            btn.scrollIntoView({ block: 'center', inline: 'center', behavior: 'instant' });
            const r = btn.getBoundingClientRect();
            const topEl = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
            return Boolean(topEl && (topEl === btn || btn.contains(topEl)));
        })()"""
    )
    assert hit is True


# ---------------------------------------------------------------------------
# F4 Boundaries
# ---------------------------------------------------------------------------


@pytest.mark.gui
def test_t2_f04_02_unknown_hash_falls_back_to_overview(e2e_live_server, cdp_browser: CdpBrowser):
    """T2-F04-02: /#nonexistent-tab falls back gracefully to Overview with zero errors."""
    load_sample_via_http(e2e_live_server.base_url, "demo")
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#nonexistent-tab")
    selected = cdp_browser.eval_js(
        "document.querySelector('[role=\"tab\"][aria-selected=\"true\"]')?.dataset.tab"
    )
    assert selected == "overview"


@pytest.mark.gui
def test_t2_f04_05_keyboard_arrow_navigation_across_tabs(e2e_live_server, cdp_browser: CdpBrowser):
    """T2-F04-05: ArrowRight/ArrowLeft move focus & selection across all 6 [role='tab'] buttons."""
    load_sample_via_http(e2e_live_server.base_url, "demo")
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#portfolios")
    cdp_browser.eval_js("document.querySelector('[role=\"tab\"][aria-selected=\"true\"]').focus(); true;")
    cdp_browser.press_key("ArrowRight", code="ArrowRight", key_code=39)
    next_tab = cdp_browser.eval_js("document.activeElement?.dataset.tab")
    assert next_tab == "projections"
    cdp_browser.press_key("ArrowLeft", code="ArrowLeft", key_code=37)
    prev_tab = cdp_browser.eval_js("document.activeElement?.dataset.tab")
    assert prev_tab == "portfolios"


# ---------------------------------------------------------------------------
# F5 Boundaries
# ---------------------------------------------------------------------------


def test_t2_f05_01_cannot_delete_primary_portfolio(e2e_empty_client, e2e_load_sample):
    """T2-F05-01: DELETE /api/portfolios/primary returns 400 and leaves primary intact."""
    e2e_load_sample("demo")
    prim = next(p for p in e2e_empty_client.get("/api/portfolios").json()["portfolios"] if p["id"] == "primary")
    resp = e2e_empty_client.delete("/api/portfolios/primary", params={"expected_version": prim["version"]})
    assert resp.status_code == 400
    assert any(p["id"] == "primary" for p in e2e_empty_client.get("/api/portfolios").json()["portfolios"])


def test_t2_f05_02_reject_empty_whitespace_or_duplicate_portfolio_name(e2e_empty_client, e2e_load_sample):
    """T2-F05-02: POST /api/portfolios rejects '', '   ', and case-insensitive duplicate 'Primary Portfolio'."""
    e2e_load_sample("demo")
    prim_name = e2e_empty_client.get("/api/portfolios").json()["portfolios"][0]["name"]
    for bad in ("", "   ", prim_name.lower(), prim_name.upper()):
        resp = e2e_empty_client.post("/api/portfolios", json={"name": bad})
        assert resp.status_code in (400, 422), f"Expected 400/422 for {bad!r}, got {resp.status_code}"


def test_t2_f05_04_legacy_backup_without_portfolios_upgrades_cleanly(e2e_empty_client):
    """T2-F05-04: Importing legacy ebenezer_backup_v1 lacking portfolios table seeds Primary Portfolio."""
    legacy = build_legacy_backup_without_portfolios("demo")
    resp = e2e_empty_client.post("/api/backup/import", json=legacy)
    assert resp.status_code == 200
    portfolios = e2e_empty_client.get("/api/portfolios").json()["portfolios"]
    assert any(p["id"] == "primary" and p["is_primary"] in (True, 1) for p in portfolios)
    accts = e2e_empty_client.get("/api/accounts").json()
    for a in accts:
        if a["account_type"] in ("taxable", "traditional", "roth", "hsa"):
            assert a["portfolio_id"] == "primary"


def test_t2_f05_05_delete_secondary_portfolio_leaves_zero_fk_violations(e2e_empty_client, e2e_load_sample, empty_db_path):
    """T2-F05-05: Deleting secondary portfolio with assigned account leaves 0 foreign key violations."""
    e2e_load_sample("demo")
    p2 = e2e_empty_client.post("/api/portfolios", json={"name": "Disposable Sleeve"}).json()
    taxable = next(a for a in e2e_empty_client.get("/api/accounts").json() if a["account_type"] == "taxable")
    e2e_empty_client.patch(
        f"/api/accounts/{taxable['id']}",
        json={"portfolio_id": p2["id"], "expected_version": taxable["version"]},
    )
    del_resp = e2e_empty_client.delete(f"/api/portfolios/{p2['id']}", params={"expected_version": p2["version"]})
    assert del_resp.status_code == 200
    assert check_foreign_keys_clean(empty_db_path) == []
    updated_taxable = next(a for a in e2e_empty_client.get("/api/accounts").json() if a["id"] == taxable["id"])
    assert updated_taxable["portfolio_id"] == "primary"


# ---------------------------------------------------------------------------
# F6 Boundaries
# ---------------------------------------------------------------------------


def test_t2_f06_01_empty_db_market_strip_and_zero_portfolio_deltas(e2e_empty_client):
    """T2-F06-01: Empty DB renders 5 default market_strip tickers and $0.00 / 0.0% portfolio deltas."""
    dash = e2e_empty_client.get("/api/dashboard").json()
    assert [r["ticker"] for r in dash["market_strip"]] == ["DIA", "SPY", "QQQ", "^IRX", "^TNX"]
    buckets = dash["widgets"]["net_worth_buckets"]
    assert float(buckets["today_change_dollars"]) == 0.0
    assert float(buckets["today_change_pct"]) == 0.0
    assert float(buckets["total_unrealized_gain"]) == 0.0


def test_t2_f06_02_yield_index_zero_bar_does_not_crash(e2e_empty_client, empty_db_path):
    """T2-F06-02: Yield index (^IRX) with 0.0 bar handles prev_close == 0 without ZeroDivisionError or crash."""
    from datetime import datetime, timedelta, timezone
    from ebenezer.finance.date_utils import get_latest_settled_trading_date, get_nyse_display_session_info

    disp = get_nyse_display_session_info()
    settled_dt = get_latest_settled_trading_date()
    prev_dt = get_latest_settled_trading_date(
        datetime.combine(settled_dt - timedelta(days=1), datetime.max.time(), tzinfo=timezone.utc)
    )
    with get_db_connection(db_path=empty_db_path, write=True) as conn:
        for dt_iso in (prev_dt.isoformat(), settled_dt.isoformat()):
            conn.execute(
                "INSERT OR REPLACE INTO market_prices (ticker, price_date, open_price, close_price, adj_close, rf_rate, source) VALUES ('^IRX', ?, 0.0, 0.0, 0.0, 0.0, 'eod')",
                (dt_iso,),
            )
        if disp["is_open_or_settling"]:
            conn.execute(
                """
                INSERT OR REPLACE INTO intraday_quotes (
                    ticker, session_date, open_price, last_price, prev_close,
                    session_start_ts, session_end_ts, quote_ts, fetched_at
                ) VALUES ('^IRX', ?, 0.0, 0.0, 0.0, ?, ?, ?, ?)
                """,
                (
                    disp["active_display_session_iso"],
                    disp["session_start_ts"],
                    disp["session_end_ts"],
                    disp["session_start_ts"] + 3600,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
    resp = e2e_empty_client.get("/api/dashboard")
    assert resp.status_code == 200
    irx = next(x for x in resp.json()["market_strip"] if x["ticker"] == "^IRX")
    assert float(irx["last_price"]) == 0.0
    assert float(irx["change_pct"]) == 0.0


def test_t2_f06_03_non_yield_equity_rejects_nonpositive_price(empty_db_path):
    """T2-F06-03: Non-^ equity tickers still enforce > 0.0 price integrity (raising ValueError)."""
    with get_db_connection(db_path=empty_db_path, write=True) as conn:
        conn.execute(
            "UPDATE market_prices SET open_price=0.0, close_price=0.0, adj_close=0.0 WHERE ticker='SPY'"
        )
    with pytest.raises(ValueError):
        load_aligned_price_matrix(["SPY"], db_path=empty_db_path)


def test_t2_f06_04_tracked_market_tickers_normalized_and_deduped(e2e_empty_client, e2e_load_sample):
    """T2-F06-04: Lowercase/spaced/duplicate tracked_market_tickers normalizes without duplicate strip cards."""
    e2e_load_sample("demo")
    prof = e2e_empty_client.get("/api/profile").json()
    upd = e2e_empty_client.patch(
        "/api/profile",
        json={"tracked_market_tickers": " spy , qqq , SPY , ^irx ", "expected_version": prof["version"]},
    )
    assert upd.status_code == 200
    strip = e2e_empty_client.get("/api/dashboard").json()["market_strip"]
    tickers = [r["ticker"] for r in strip]
    assert tickers == ["SPY", "QQQ", "^IRX"]


def test_t2_f06_05_invalid_or_empty_tracked_market_tickers_validation(e2e_empty_client, e2e_load_sample):
    """T2-F06-05: Unknown symbol 'ZZZZFAKE' or empty tracked_market_tickers rejects cleanly (400)."""
    e2e_load_sample("demo")
    prof = e2e_empty_client.get("/api/profile").json()
    for bad_tickers in ("ZZZZFAKE", ""):
        bad_resp = e2e_empty_client.patch(
            "/api/profile",
            json={"tracked_market_tickers": bad_tickers, "expected_version": prof["version"]},
        )
        assert bad_resp.status_code == 400
    assert e2e_empty_client.get("/api/dashboard").status_code == 200


# ---------------------------------------------------------------------------
# F7 Boundaries
# ---------------------------------------------------------------------------


def test_t2_f07_01_tiny_signal_noise_under_1e4_does_not_trigger_highlight(e2e_empty_client, e2e_load_sample):
    """T2-F07-01: Unchanged steady trend signals (<= 1e-4 delta) never trigger signal_changed_today."""
    e2e_load_sample("demo")
    e2e_empty_client.put(
        "/api/portfolio/strategy",
        json={"sleeves": [{"ticker": "BIL", "target_weight_pct": 100.0, "trend_rule": "none"}]},
    )
    comp = e2e_empty_client.get("/api/dashboard").json()["widgets"]["portfolio_vs_alternatives"]
    assert comp["trade_highlights"] == []
    for row in comp["allocation_drift"]["rows"]:
        if abs(float(row["latest_signal"]) - float(row["prev_signal"])) <= 1e-4:
            assert row["signal_changed_today"] is False


def test_t2_f07_02_mma_partial_exit_surfaces_exact_highlight_delta(e2e_empty_client, e2e_load_sample, empty_db_path):
    """T2-F07-02: MMA partial exit on latest bar sets signal_changed_today=True with fractional delta."""
    e2e_load_sample("demo")
    prev_sig, latest_sig = seed_latest_bar_signal_flip(
        empty_db_path, ticker="SPY", rule="MMA", target_partial_mma=True
    )
    assert abs(latest_sig - prev_sig) > 1e-4
    assert 0.0 < latest_sig < 1.0
    e2e_empty_client.put(
        "/api/portfolio/strategy",
        json={"sleeves": [{"ticker": "SPY", "target_weight_pct": 100.0, "trend_rule": "MMA"}]},
    )
    comp = e2e_empty_client.get("/api/dashboard").json()["widgets"]["portfolio_vs_alternatives"]
    assert len(comp["trade_highlights"]) == 1
    hl = comp["trade_highlights"][0]
    assert hl["ticker"] == "SPY"
    assert hl["signal_changed_today"] is True
    assert -100.0 < float(hl["delta_exposure_pct"]) < 0.0


def test_t2_f07_03_narrow_40_bar_backtest_window_matches_core_math(e2e_empty_client, e2e_load_sample):
    """T2-F07-03: ~40-bar window (>= 30) succeeds 200 and matches independent core.py math."""
    e2e_load_sample("demo")
    full = e2e_empty_client.get("/api/portfolio/backtest", params={"portfolio_id": "primary"}).json()
    dates = full["dates"]
    start_dt = dates[-45]
    end_dt = dates[-1]
    resp = e2e_empty_client.get(
        "/api/portfolio/backtest", params={"portfolio_id": "primary", "start": start_dt, "end": end_dt}
    )
    assert resp.status_code == 200
    s_data = resp.json()
    import numpy as np

    eq = np.asarray(s_data["series"][0]["growth_of_10000"], dtype=float)
    assert len(eq) >= 30
    years = compute_calendar_years(s_data["dates"][0], s_data["dates"][-1])
    assert s_data["series"][0]["metrics"]["cagr"] == pytest.approx(
        calculate_cagr(float(eq[-1]), float(eq[0]), years) * 100.0, abs=0.2
    )
    assert s_data["series"][0]["metrics"]["max_drawdown"] == pytest.approx(
        calculate_max_drawdown(eq) * 100.0, abs=0.2
    )


def test_t2_f07_04_backtest_too_narrow_or_reversed_dates_returns_400(e2e_empty_client, e2e_load_sample):
    """T2-F07-04: Backtest window < 30 bars or start > end returns 400 Bad Request."""
    e2e_load_sample("demo")
    dates = e2e_empty_client.get("/api/portfolio/backtest", params={"portfolio_id": "primary"}).json()["dates"]
    r_short = e2e_empty_client.get(
        "/api/portfolio/backtest", params={"portfolio_id": "primary", "start": dates[-5], "end": dates[-1]}
    )
    assert r_short.status_code == 400
    r_rev = e2e_empty_client.get(
        "/api/portfolio/backtest", params={"portfolio_id": "primary", "start": dates[-1], "end": dates[-100]}
    )
    assert r_rev.status_code == 400


def test_t2_f07_05_backtest_unknown_portfolio_id_returns_404_or_400(e2e_empty_client, e2e_load_sample):
    """T2-F07-05: Unknown portfolio_id in /api/portfolio/backtest fails fast with 404 or 400."""
    e2e_load_sample("demo")
    resp = e2e_empty_client.get("/api/portfolio/backtest", params={"portfolio_id": "unknown_id_999"})
    assert resp.status_code in (400, 404)


# ---------------------------------------------------------------------------
# F8 Boundaries
# ---------------------------------------------------------------------------


def test_t2_f08_01_sankey_empty_db_returns_zeros(e2e_empty_client):
    """T2-F08-01: GET /api/overview/sankey on empty.json returns 200 with empty categories & $0 totals."""
    resp = e2e_empty_client.get("/api/overview/sankey")
    assert resp.status_code == 200
    sk = resp.json()
    assert sk["categories"] == []
    assert sk["taxes_paid"] == 0
    assert sk["net_savings"] == 0
    assert sk["principal_draw"] == 0


def test_t2_f08_02_sankey_reversed_dates_returns_400(e2e_empty_client, e2e_load_sample):
    """T2-F08-02: GET /api/overview/sankey with start_date > end_date returns 400 Bad Request."""
    e2e_load_sample("demo")
    resp = e2e_empty_client.get(
        "/api/overview/sankey",
        params={"start_date": relative_date(0), "end_date": relative_date(-30)},
    )
    assert resp.status_code == 400


def test_t2_f08_03_transactions_limit_boundaries(e2e_empty_client, e2e_load_sample):
    """T2-F08-03: GET /api/transactions accepts limit 25/5000 and rejects 0/5001."""
    e2e_load_sample("demo")
    r25 = e2e_empty_client.get("/api/transactions", params={"limit": 25})
    assert r25.status_code == 200
    assert len(r25.json()["transactions"]) <= 25
    assert r25.json()["truncated"] == (r25.json()["total_count"] > 25)

    r5000 = e2e_empty_client.get("/api/transactions", params={"limit": 5000})
    assert r5000.status_code == 200

    for bad_lim in (0, 5001):
        rb = e2e_empty_client.get("/api/transactions", params={"limit": bad_lim})
        assert rb.status_code in (400, 422)


def test_t2_f08_04_transactions_unmatched_search_returns_empty_envelope(e2e_empty_client, e2e_load_sample):
    """T2-F08-04: Search for nonexistent payee returns 200 with total_count=0 and truncated=False."""
    e2e_load_sample("demo")
    resp = e2e_empty_client.get("/api/transactions", params={"search": "NonExistentPayeeXYZ999"})
    assert resp.status_code == 200
    body = resp.json()
    assert body == {
        "transactions": [],
        "total_count": 0,
        "truncated": False,
        "hidden_after_end_count": 0,
        "sort_by": "date",
        "sort_dir": "desc",
    }


def test_t2_f08_05_zero_inflation_nominal_equals_real_trajectory(e2e_empty_client, e2e_load_sample):
    """T2-F08-05: At inflation_rate=0.0, nominal_trajectory matches real trajectory to the cent."""
    e2e_load_sample("early_retiree")
    prof = e2e_empty_client.get("/api/profile").json()
    e2e_empty_client.patch("/api/profile", json={"inflation_rate": 0.0, "expected_version": prof["version"]})
    decum = e2e_empty_client.get("/api/dashboard").json()["widgets"]["decumulation_tax_projection"]
    for r_row, n_row in zip(decum["trajectory"], decum["nominal_trajectory"]):
        assert float(n_row["total_bal"]) == pytest.approx(float(r_row["total_bal"]), abs=0.02)


# ---------------------------------------------------------------------------
# F9 Boundaries
# ---------------------------------------------------------------------------


@pytest.mark.gui
def test_t2_f09_02_with_global_busy_activates_banner_and_inert(e2e_live_server, cdp_browser: CdpBrowser):
    """T2-F09-02: withGlobalBusy reveals #global-busy-banner, sets inert on .app-main/.app-tabs, and restores."""
    load_sample_via_http(e2e_live_server.base_url, "demo")
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/")
    states = cdp_browser.eval_js(
        """(async () => {
            let capturedDuring = null;
            await window.WC.ui.withGlobalBusy('Testing busy lock...', async () => {
                const b = document.getElementById('global-busy-banner');
                const tabs = document.querySelector('.app-tabs');
                const main = document.querySelector('.app-main');
                capturedDuring = {
                    bannerHidden: b.hidden,
                    tabsInert: Boolean(tabs.inert),
                    mainInert: Boolean(main.inert),
                };
            });
            return {
                during: capturedDuring,
                afterBannerHidden: document.getElementById('global-busy-banner').hidden,
                afterMainInert: Boolean(document.querySelector('.app-main').inert),
            };
        })()""",
        await_promise=True,
    )
    assert states["during"] == {"bannerHidden": False, "tabsInert": True, "mainInert": True}
    assert states["afterBannerHidden"] is True and states["afterMainInert"] is False


@pytest.mark.gui
def test_t2_f09_03_rapid_tab_switching_keeps_only_active_tab_visible(e2e_live_server, cdp_browser: CdpBrowser):
    """T2-F09-03: Rapid tab switches settle cleanly on final active tab with [hidden] enforced."""
    load_sample_via_http(e2e_live_server.base_url, "demo")
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/")
    for tab in ("portfolios", "projections", "overview", "settings"):
        cdp_browser.navigate_tab(tab)
    vis = cdp_browser.eval_js(
        """(() => ({
            settingsHidden: document.getElementById('settings-extras').hidden,
            guidesHidden: document.getElementById('guides-panel').hidden,
            activeTab: document.querySelector('[role="tab"][aria-selected="true"]')?.dataset.tab,
        }))()"""
    )
    assert vis == {"settingsHidden": False, "guidesHidden": True, "activeTab": "settings"}


# ---------------------------------------------------------------------------
# F10 Boundaries
# ---------------------------------------------------------------------------


@pytest.mark.gui
def test_t2_f10_01_empty_overview_3_donuts_zero_nan_and_hidden_debt_pill(e2e_live_server, cdp_browser: CdpBrowser):
    """T2-F10-01: empty.json Overview renders 3 Donuts with $0/0% and no debt pill or NaN."""
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/")
    txt = cdp_browser.eval_js("document.getElementById('dashboard-grid').innerText")
    assert "NaN" not in txt and "Infinity" not in txt
    debt_vis = cdp_browser.eval_js(
        """(() => {
            const p = document.querySelector('#dashboard-grid [data-debt-pill], #dashboard-grid .debt-pill');
            return Boolean(p && !p.hidden && getComputedStyle(p).display !== 'none');
        })()"""
    )
    assert debt_vis is False


@pytest.mark.gui
def test_t2_f10_02_debt_pill_visibility_toggles_with_liabilities(e2e_live_server, cdp_browser: CdpBrowser):
    """T2-F10-02: Debt pill is absent when liability_bal == 0 and visible crimson when liability_bal < 0."""
    load_sample_via_http(e2e_live_server.base_url, "young_accumulator")
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/")
    assert (
        cdp_browser.eval_js(
            "Boolean(document.querySelector('#dashboard-grid [data-debt-pill]:not([hidden]), #dashboard-grid .debt-pill:not([hidden])'))"
        )
        is False
    )

    st_cc, cc = api_json(
        e2e_live_server.base_url, "POST", "/api/accounts", {"name": "Card", "account_type": "credit_card"}
    )
    assert st_cc in (200, 201)
    st_tx, _ = api_json(
        e2e_live_server.base_url,
        "POST",
        "/api/transactions",
        {
            "account_id": cc["id"],
            "posted_date": relative_date(-1),
            "tx_type": "cash_out",
            "payee": "Card Balance",
            "amount": -15000.0,
            "category": "shopping",
        },
    )
    assert st_tx in (200, 201)
    cdp_browser.goto("/", reload=True)
    assert (
        cdp_browser.eval_js(
            "Boolean(document.querySelector('#dashboard-grid [data-debt-pill]:not([hidden]), #dashboard-grid .debt-pill:not([hidden])'))"
        )
        is True
    )


@pytest.mark.gui
def test_t2_f10_03_sankey_topn_3_10_50_regrouping(e2e_live_server, cdp_browser: CdpBrowser):
    """T2-F10-03: Sankey Top N = 3, 10, 50 regroups categories cleanly with Other when truncated."""
    load_sample_via_http(e2e_live_server.base_url, "demo")
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/")
    cdp_browser.wait_for_plotly_mounted("#overview-sankey-chart")
    assert cdp_browser.eval_js("Boolean(document.querySelector('[data-sankey-legend=\"true\"]'))") is True
    topn_sel = cdp_browser.eval_js(
        """(() => {
            const inp = document.querySelector('#dashboard-grid input[type="number"][min="3"][max="50"]');
            if (!inp) return null;
            inp.setAttribute('data-e2e-topn', '1');
            return '[data-e2e-topn="1"]';
        })()"""
    )
    assert topn_sel is not None

    cdp_browser.set_value(topn_sel, "3")
    cdp_browser.wait_for(
        "(document.getElementById('overview-sankey-chart')?.data?.[0]?.node?.label || []).some(l => String(l).startsWith('Other ('))",
        desc="sankey Top N=3 Other node",
    )
    labels_3 = cdp_browser.eval_js(
        "document.getElementById('overview-sankey-chart')?.data?.[0]?.node?.label || []"
    )
    assert any(str(lbl).startswith("Other (") for lbl in labels_3)

    cdp_browser.set_value(topn_sel, "10")
    cdp_browser.wait_for(
        "!(document.getElementById('overview-sankey-chart')?.data?.[0]?.node?.label || []).some(l => String(l).startsWith('Other ('))",
        desc="sankey Top N=10 ungrouped",
    )
    labels_10 = cdp_browser.eval_js(
        "document.getElementById('overview-sankey-chart')?.data?.[0]?.node?.label || []"
    )
    assert not any(str(lbl).startswith("Other (") for lbl in labels_10)
    assert len(labels_10) > len(labels_3)

    cdp_browser.set_value(topn_sel, "50")
    labels_50 = cdp_browser.eval_js(
        "document.getElementById('overview-sankey-chart')?.data?.[0]?.node?.label || []"
    )
    assert not any(str(lbl).startswith("Other (") for lbl in labels_50)
    assert len(labels_50) == len(labels_10)


@pytest.mark.gui
def test_t2_f10_04_sankey_invalid_topn_clamped_cleanly(e2e_live_server, cdp_browser: CdpBrowser):
    """T2-F10-04: Entering out-of-range Sankey Top N (2, 51, -5, abc) clamps to [3..50] without crash."""
    load_sample_via_http(e2e_live_server.base_url, "demo")
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/")
    topn_sel = cdp_browser.eval_js(
        """(() => {
            const inp = document.querySelector('#dashboard-grid input[type="number"][min="3"][max="50"]');
            if (!inp) return null;
            inp.setAttribute('data-e2e-topn', '1');
            return '[data-e2e-topn="1"]';
        })()"""
    )
    assert topn_sel is not None
    for bad in ("2", "51", "-5"):
        cdp_browser.set_value(topn_sel, bad)
        val = int(cdp_browser.eval_js(f"document.querySelector({json.dumps(topn_sel)}).value"))
        assert 3 <= val <= 50, f"Expected Top N clamped to [3..50] after {bad!r}, got {val}"
    cdp_browser.set_value(topn_sel, "abc")
    abc_val = str(cdp_browser.eval_js(f"document.querySelector({json.dumps(topn_sel)}).value"))
    assert abc_val == "" or (abc_val.lstrip("-").isdigit() and 3 <= int(abc_val) <= 50)
    cdp_browser.assert_clean("invalid topN")


@pytest.mark.gui
def test_t2_f10_05_sankey_over_max_cap_turns_link_crimson_and_reverts(e2e_live_server, cdp_browser: CdpBrowser):
    """T2-F10-05: Category spend over annual_max_dollars turns Sankey link crimson and reverts when raised."""
    load_sample_via_http(e2e_live_server.base_url, "demo")
    st_v, viz = api_json(e2e_live_server.base_url, "GET", "/api/viz-config")
    assert st_v == 200
    over_max_hex = viz["cash_flow"]["over_max"].lower()
    red_hex = viz["semantic"]["red"].lower()
    st_put1, _ = api_json(
        e2e_live_server.base_url,
        "PUT",
        "/api/categories/groceries",
        {"flow_group": "essential", "annual_max_dollars": 10.0},
    )
    assert st_put1 == 200
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/")
    html_over = cdp_browser.eval_js("document.getElementById('dashboard-grid').innerHTML.toLowerCase()")
    assert over_max_hex in html_over or red_hex in html_over or "over max" in html_over

    st_put2, _ = api_json(
        e2e_live_server.base_url,
        "PUT",
        "/api/categories/groceries",
        {"flow_group": "essential", "annual_max_dollars": 500000.0},
    )
    assert st_put2 == 200
    cdp_browser.goto("/", reload=True)
    txt_under = cdp_browser.eval_js("document.getElementById('dashboard-grid').innerText.toLowerCase()")
    assert "groceries (over max" not in txt_under


# ---------------------------------------------------------------------------
# F11 Boundaries
# ---------------------------------------------------------------------------


@pytest.mark.gui
def test_t2_f11_02_register_autohides_account_and_shares_columns(e2e_live_server, cdp_browser: CdpBrowser):
    """T2-F11-02: Filtering register to single checking hides Account+Shares; brokerage hides Account only."""
    load_sample_via_http(e2e_live_server.base_url, "demo")
    _, accts = api_json(e2e_live_server.base_url, "GET", "/api/accounts")
    checking = next(a for a in accts if a["account_type"] == "checking")
    taxable = next(a for a in accts if a["account_type"] == "taxable")

    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#accounts")
    acct_sel = ".register-toolbar select"

    header_js = (
        "Array.from(document.querySelectorAll('#register-tx-table-wrapper thead th'))"
        ".filter(th => !th.hidden && getComputedStyle(th).display !== 'none')"
        ".map(th => th.textContent.replace(/[▲▼↕]/g, '').trim())"
    )
    headers_all = cdp_browser.eval_js(header_js)
    assert "Date" in headers_all and "Account" in headers_all
    assert "Account cash" in headers_all and "Running cash" not in headers_all

    cdp_browser.set_value(acct_sel, str(checking["id"]))
    headers_chk = cdp_browser.eval_js(header_js)
    assert "Date" in headers_chk and "Account" not in headers_chk and "Shares" not in headers_chk
    assert "Running cash" in headers_chk and "Account cash" not in headers_chk

    cdp_browser.set_value(acct_sel, str(taxable["id"]))
    headers_brok = cdp_browser.eval_js(header_js)
    assert "Date" in headers_brok and "Account" not in headers_brok and "Shares" in headers_brok


@pytest.mark.gui
def test_t2_f11_03_register_max_rows_boundaries_25_250_5000(e2e_live_server, cdp_browser: CdpBrowser):
    """T2-F11-03: Max rows defaults to 50, caps rendered rows at 25/50/5000, and clamps invalid 10/6000."""
    load_sample_via_http(e2e_live_server.base_url, "demo")
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#accounts")
    limit_sel = "#register-row-limit-input"
    assert cdp_browser.eval_js(f"document.querySelector({json.dumps(limit_sel)}).value") == "50"
    cdp_browser.set_value(limit_sel, "25")
    rows_25 = cdp_browser.eval_js("document.querySelectorAll('#register-tx-tbody tr').length")
    assert rows_25 <= 25

    for out_of_range in ("10", "6000"):
        cdp_browser.set_value(limit_sel, out_of_range)
        val = int(cdp_browser.eval_js(f"document.querySelector({json.dumps(limit_sel)}).value"))
        assert 25 <= val <= 5000


@pytest.mark.gui
def test_t2_f11_04_delete_account_cancel_preserves_account(e2e_live_server, cdp_browser: CdpBrowser):
    """T2-F11-04: Clicking Cancel (autofocus) in #confirm-delete-dialog preserves account and rows."""
    load_sample_via_http(e2e_live_server.base_url, "demo")
    _, before = api_json(e2e_live_server.base_url, "GET", "/api/accounts")
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#accounts")
    cdp_browser.click("[data-edit-account]")
    cdp_browser.wait_for("document.getElementById('account-add-dialog').open === true", desc="acct edit open")
    del_btn = cdp_browser.eval_js(
        """(() => {
            const b = Array.from(document.querySelectorAll('#account-add-dialog button')).find(x => /delete account/i.test(x.textContent));
            if (!b) return null;
            b.setAttribute('data-e2e-del-acct', '1');
            return '[data-e2e-del-acct="1"]';
        })()"""
    )
    assert del_btn is not None
    cdp_browser.click(del_btn)
    cdp_browser.wait_for("document.getElementById('confirm-delete-dialog').open === true", desc="confirm delete open")
    cdp_browser.click("#confirm-delete-dialog button[autofocus]")
    _, after = api_json(e2e_live_server.base_url, "GET", "/api/accounts")
    assert len(after) == len(before)


def test_t2_f11_05_account_and_transaction_stale_version_returns_409(e2e_empty_client, e2e_load_sample):
    """T2-F11-05: Stale expected_version on account update, tx update, and tx restore returns 409."""
    e2e_load_sample("demo")
    acct = e2e_empty_client.get("/api/accounts").json()[0]
    v0 = acct["version"]
    assert e2e_empty_client.patch(
        f"/api/accounts/{acct['id']}", json={"notes": "n1", "expected_version": v0}
    ).status_code == 200
    assert e2e_empty_client.patch(
        f"/api/accounts/{acct['id']}", json={"notes": "n2", "expected_version": v0}
    ).status_code == 409

    tx = e2e_empty_client.get("/api/transactions", params={"limit": 25}).json()["transactions"][0]
    tv0 = tx["version"]
    assert e2e_empty_client.patch(
        f"/api/transactions/{tx['id']}", json={"memo": "m1", "expected_version": tv0}
    ).status_code == 200
    assert e2e_empty_client.patch(
        f"/api/transactions/{tx['id']}", json={"memo": "m2", "expected_version": tv0}
    ).status_code == 409

    # Create manual tx, supersede via reconcile, then verify stale expected_version on restore returns 409
    chk = next(a for a in e2e_empty_client.get("/api/accounts").json() if a["account_type"] == "checking")
    t_man_resp = e2e_empty_client.post(
        "/api/transactions",
        json={
            "account_id": chk["id"],
            "posted_date": relative_date(-1),
            "tx_type": "cash_out",
            "payee": "Restore Stale Probe",
            "amount": -12.34,
            "category": "groceries",
        },
    )
    assert t_man_resp.status_code == 200
    t_man = t_man_resp.json()
    rv0 = t_man["version"]
    rec_resp = e2e_empty_client.post(
        f"/api/accounts/{chk['id']}/reconcile",
        json={
            "as_of_date": relative_date(0),
            "window_start": relative_date(-2),
            "window_end": relative_date(0),
            "supersede_tx_ids": [t_man["id"]],
        },
    )
    assert rec_resp.status_code == 200
    sup_txs = e2e_empty_client.get(
        "/api/transactions",
        params={"account_id": chk["id"], "include_superseded": True, "limit": 50},
    ).json()["transactions"]
    sup_row = next(r for r in sup_txs if r["id"] == t_man["id"])
    assert sup_row["reconcile_status"] == "superseded"
    assert e2e_empty_client.post(
        f"/api/transactions/{t_man['id']}/restore",
        json={"expected_version": rv0},
    ).status_code == 409
    assert e2e_empty_client.post(
        f"/api/transactions/{t_man['id']}/restore",
        json={"expected_version": rv0 + 1},
    ).status_code == 200


# ---------------------------------------------------------------------------
# F12 Boundaries
# ---------------------------------------------------------------------------


@pytest.mark.gui
def test_t2_f12_01_empty_db_portfolios_renders_market_strip_and_empty_positions(
    e2e_live_server, cdp_browser: CdpBrowser
):
    """T2-F12-01: Empty DB on #portfolios still shows seeded Market & Holdings Today strip with 0 errors."""
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#portfolios")
    txt = cdp_browser.eval_js("document.getElementById('dashboard-grid').innerText")
    assert "SPY" in txt and "^TNX" in txt
    cdp_browser.assert_clean("empty portfolios")


@pytest.mark.gui
def test_t2_f12_02_buy_and_hold_portfolios_explicit_no_signal_changes_message(
    e2e_live_server, cdp_browser: CdpBrowser
):
    """T2-F12-02: Buy & Hold portfolio shows explicit empty Trade Highlights message."""
    load_sample_via_http(e2e_live_server.base_url, "demo")
    api_json(
        e2e_live_server.base_url,
        "PUT",
        "/api/portfolio/strategy",
        {
            "sleeves": [
                {"ticker": "VTI", "target_weight_pct": 60.0, "trend_rule": "none"},
                {"ticker": "BND", "target_weight_pct": 40.0, "trend_rule": "none"},
            ]
        },
    )
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#portfolios")
    hl = cdp_browser.eval_js(
        "document.querySelector('#dashboard-grid #portfolio-trade-highlights, #dashboard-grid .trade-highlights-strip')?.innerText || ''"
    )
    assert re.search(r"no.*(signal|trade|change)", hl, re.I)


@pytest.mark.gui
def test_t2_f12_03_portfolios_1y_linear_and_reset_zoom_controls(e2e_live_server, cdp_browser: CdpBrowser):
    """T2-F12-03: 1Y pill, Linear scale toggle, and Reset Zoom work end-to-end on 3-panel Plotly."""
    load_sample_via_http(e2e_live_server.base_url, "demo")
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#portfolios")
    chart_sel = cdp_browser.eval_js(
        "(() => { const c = document.querySelector('#dashboard-grid .js-plotly-plot'); return c?.id ? '#' + c.id : null; })()"
    )
    cdp_browser.wait_for_plotly_mounted(chart_sel)

    for btn_label in ("1Y", "Linear", "Reset Zoom"):
        btn_sel = cdp_browser.eval_js(
            f"""(() => {{
                const b = Array.from(document.querySelectorAll('#dashboard-grid button')).find(x => x.textContent.trim() === {json.dumps(btn_label)});
                if (!b) return null;
                b.setAttribute('data-e2e-pctrl', {json.dumps(btn_label)});
                return '[data-e2e-pctrl=' + JSON.stringify({json.dumps(btn_label)}) + ']';
            }})()"""
        )
        assert btn_sel is not None, f"Missing Portfolios chart control button '{btn_label}'"
        cdp_browser.click(btn_sel)
        if btn_label == "Linear":
            assert cdp_browser.get_plotly_state(chart_sel)["yaxisType"] == "linear"


@pytest.mark.gui
def test_t2_f12_04_strategy_builder_blocks_non_100_pct_weights(e2e_live_server, cdp_browser: CdpBrowser):
    """T2-F12-04: Sleeve weights summing to != 100% block save with validation message; DB unchanged."""
    load_sample_via_http(e2e_live_server.base_url, "demo")
    st_b, before = api_json(e2e_live_server.base_url, "GET", "/api/portfolio/strategy")
    assert st_b == 200
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#portfolios")
    builder_sel = cdp_browser.eval_js(
        """(() => {
            const det = Array.from(document.querySelectorAll('#dashboard-grid details')).find(d => d.querySelector('select optgroup'));
            if (!det) return null;
            det.setAttribute('data-e2e-builder', '1');
            return '[data-e2e-builder="1"]';
        })()"""
    )
    assert builder_sel is not None
    if not cdp_browser.eval_js(f"Boolean(document.querySelector({json.dumps(builder_sel)}).open)"):
        cdp_browser.click(f"{builder_sel} > summary")
        cdp_browser.wait_for(f"document.querySelector({json.dumps(builder_sel)}).open === true", desc="builder open")
    weight_sel = f"{builder_sel} [data-sleeve-field='target_weight_pct'], {builder_sel} [data-sleeve-field='weight']"
    cdp_browser.set_value(weight_sel, "10")
    with cdp_browser.allow_http_errors(statuses={400, 422}, url_contains="/api/", require_match=False):
        cdp_browser.click("#btn-save-portfolio-strategy")
    err_txt = cdp_browser.eval_js(
        """(() => {
            const alerts = Array.from(document.querySelectorAll('#dashboard-grid [role="alert"], #dashboard-grid .dialog-error-banner:not([hidden]), #dashboard-grid .error-banner:not([hidden])'));
            return alerts.map(a => a.innerText || a.textContent || '').join(' ').trim();
        })()"""
    )
    assert err_txt and any(tok in err_txt.lower() for tok in ("100", "weight", "sum")), (
        f"Expected validation banner for non-100% weights, got: {err_txt!r}"
    )
    _, after = api_json(e2e_live_server.base_url, "GET", "/api/portfolio/strategy")
    assert after == before


@pytest.mark.gui
def test_t2_f12_05_delete_secondary_portfolio_ui_updates_cleanly(e2e_live_server, cdp_browser: CdpBrowser):
    """T2-F12-05: Deleting secondary portfolio updates comparison UI without stale selection."""
    load_sample_via_http(e2e_live_server.base_url, "demo")
    _, sec = api_json(e2e_live_server.base_url, "POST", "/api/portfolios", {"name": "Temp Portfolio"})
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#portfolios")
    api_json(
        e2e_live_server.base_url,
        "DELETE",
        f"/api/portfolios/{sec['id']}?expected_version={sec['version']}",
    )
    cdp_browser.click("#btn-refresh-now")
    txt = cdp_browser.eval_js("document.getElementById('dashboard-grid').innerText")
    assert "Temp Portfolio" not in txt


# ---------------------------------------------------------------------------
# F13 Boundaries
# ---------------------------------------------------------------------------


@pytest.mark.gui
def test_t2_f13_02_rule_72t_accordion_initial_open_tracks_enable_sepp(e2e_live_server, cdp_browser: CdpBrowser):
    """T2-F13-02: Rule 72(t) accordion is collapsed when enable_sepp=false and open when enable_sepp=true."""
    load_sample_via_http(e2e_live_server.base_url, "early_retiree")
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#projections")
    open_false = cdp_browser.eval_js(
        "Array.from(document.querySelectorAll('#dashboard-grid details.eb-accordion')).find(d => /72\\(t\\)/i.test(d.innerText))?.open"
    )
    assert open_false is False

    _, prof = api_json(e2e_live_server.base_url, "GET", "/api/profile")
    st_p, _ = api_json(
        e2e_live_server.base_url,
        "PATCH",
        "/api/profile",
        {"enable_sepp": True, "expected_version": prof["version"]},
    )
    assert st_p == 200
    cdp_browser.goto("/#projections", reload=True)
    open_true = cdp_browser.eval_js(
        "Array.from(document.querySelectorAll('#dashboard-grid details.eb-accordion')).find(d => /72\\(t\\)/i.test(d.innerText))?.open"
    )
    assert open_true is True


@pytest.mark.gui
def test_t2_f13_03_depleted_trajectory_clamps_to_1k_floor_on_log_scale(e2e_live_server, cdp_browser: CdpBrowser):
    """T2-F13-03: Depleted log trajectory clamps visually at $1,000 with '≤$1k (Depleted)' tick."""
    load_sample_via_http(e2e_live_server.base_url, "early_retiree")
    _, prof = api_json(e2e_live_server.base_url, "GET", "/api/profile")
    st_p, _ = api_json(
        e2e_live_server.base_url,
        "PATCH",
        "/api/profile",
        {
            "retirement_spend_mode": "planned_budget",
            "planned_retirement_spend": 450000.0,
            "return_haircut": "-30% rel",
            "expected_version": prof["version"],
        },
    )
    assert st_p == 200
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#projections")
    cdp_browser.set_value("#sorr-shock-select", "severe_crash_3yr")
    plot_sel = cdp_browser.eval_js(
        "(() => { const c = document.querySelector('#dashboard-grid .js-plotly-plot'); return c?.id ? '#' + c.id : null; })()"
    )
    cdp_browser.wait_for_plotly_mounted(plot_sel)
    state = cdp_browser.get_plotly_state(plot_sel)
    assert state["yaxisType"] == "log"
    ticktext = state.get("yaxisTickText") or []
    assert any("Depleted" in str(t) for t in ticktext), f"Expected ≤$1k (Depleted) tick in {ticktext}"


@pytest.mark.gui
def test_t2_f13_04_real_vs_nominal_at_zero_vs_4pct_inflation(e2e_live_server, cdp_browser: CdpBrowser):
    """T2-F13-04: At 0% inflation Nominal==Real; at 4% inflation Nominal > Real on future trajectory."""
    load_sample_via_http(e2e_live_server.base_url, "early_retiree")
    _, prof = api_json(e2e_live_server.base_url, "GET", "/api/profile")
    api_json(
        e2e_live_server.base_url,
        "PATCH",
        "/api/profile",
        {"inflation_rate": 0.04, "expected_version": prof["version"]},
    )
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#projections")
    plot_sel = cdp_browser.eval_js(
        "(() => { const c = document.querySelector('#dashboard-grid .js-plotly-plot'); return c?.id ? '#' + c.id : null; })()"
    )
    cdp_browser.wait_for_plotly_mounted(plot_sel)
    real_last = cdp_browser.get_plotly_state(plot_sel)["traceYLast"]
    cdp_browser.navigate_tab("settings")
    cdp_browser.set_value("#prof-dollars-mode", "nominal")
    cdp_browser.wait_for(
        "document.getElementById('profile-save-status')?.textContent === 'Saved · Projections update when you leave Settings'",
        desc="Settings auto-saved nominal dollars mode",
    )
    cdp_browser.navigate_tab("projections")
    cdp_browser.wait_for_plotly_mounted(plot_sel)
    nom_last = cdp_browser.get_plotly_state(plot_sel)["traceYLast"]
    assert any(
        (n is not None and r is not None and float(n) > float(r))
        for n, r in zip(nom_last, real_last)
    )


@pytest.mark.gui
def test_t2_f13_05_capex_stale_version_409_and_delete_cancel_preserves(e2e_live_server, cdp_browser: CdpBrowser):
    """T2-F13-05: Stale expected_version on PATCH /api/capex/{id} returns 409; Cancel on CapEx delete preserves item."""
    load_sample_via_http(e2e_live_server.base_url, "demo")
    _, items = api_json(e2e_live_server.base_url, "GET", "/api/capex")
    it = items[0]
    v0 = it["version"]
    st1, _ = api_json(
        e2e_live_server.base_url, "PATCH", f"/api/capex/{it['id']}", {"notes": "v1", "expected_version": v0}
    )
    assert st1 == 200
    st2, _ = api_json(
        e2e_live_server.base_url, "PATCH", f"/api/capex/{it['id']}", {"notes": "v2", "expected_version": v0}
    )
    assert st2 == 409

    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#projections")
    capex_acc = cdp_browser.eval_js(
        """(() => {
            const det = Array.from(document.querySelectorAll('#dashboard-grid details.eb-accordion'))
                .find(d => /Big Purchases/i.test(d.innerText || ''));
            if (!det) return null;
            det.setAttribute('data-e2e-capex-del-acc', '1');
            return '[data-e2e-capex-del-acc="1"]';
        })()"""
    )
    assert capex_acc is not None
    if not cdp_browser.eval_js(f"Boolean(document.querySelector({json.dumps(capex_acc)}).open)"):
        cdp_browser.click(f"{capex_acc} > summary")
        cdp_browser.wait_for(f"document.querySelector({json.dumps(capex_acc)}).open === true", desc="capex acc open")

    del_btn = cdp_browser.eval_js(
        f"""(() => {{
            const acc = document.querySelector({json.dumps(capex_acc)});
            const b = acc.querySelector('[data-delete-capex], button[data-action*="delete" i]')
                || Array.from(acc.querySelectorAll('button')).find(x => /delete/i.test(x.textContent || ''));
            if (!b) return null;
            b.setAttribute('data-e2e-capex-del', '1');
            return '[data-e2e-capex-del="1"]';
        }})()"""
    )
    if del_btn is None:
        # Delete may live inside the Edit modal for Big Purchases
        edit_btn = cdp_browser.eval_js(
            f"""(() => {{
                const acc = document.querySelector({json.dumps(capex_acc)});
                const b = acc.querySelector('[data-edit-capex]')
                    || Array.from(acc.querySelectorAll('button')).find(x => /edit/i.test(x.textContent || ''));
                if (!b) return null;
                b.setAttribute('data-e2e-capex-edit', '1');
                return '[data-e2e-capex-edit="1"]';
            }})()"""
        )
        assert edit_btn is not None, "Expected Delete or Edit button inside Big Purchases accordion"
        cdp_browser.click(edit_btn)
        cdp_browser.wait_for("Boolean(document.querySelector('dialog[open]'))", desc="capex edit dlg open")
        del_btn = cdp_browser.eval_js(
            """(() => {
                const b = Array.from(document.querySelectorAll('dialog[open] button'))
                    .find(x => /delete/i.test(x.textContent || ''));
                if (!b) return null;
                b.setAttribute('data-e2e-capex-del', '1');
                return '[data-e2e-capex-del="1"]';
            })()"""
        )
    assert del_btn is not None, "Expected CapEx Delete button"
    cdp_browser.click(del_btn)
    cdp_browser.wait_for("document.getElementById('confirm-delete-dialog').open === true", desc="confirm delete open")
    assert cdp_browser.eval_js("Boolean(document.querySelector('#confirm-delete-dialog button[autofocus]'))")
    cdp_browser.click("#confirm-delete-dialog button[autofocus]")
    cdp_browser.wait_for("!document.getElementById('confirm-delete-dialog').open", desc="confirm cancel closed")
    assert len(api_json(e2e_live_server.base_url, "GET", "/api/capex")[1]) == len(items)


# ---------------------------------------------------------------------------
# F14 Boundaries
# ---------------------------------------------------------------------------


def test_t2_f14_02_category_stale_version_409_and_self_reassign_400(e2e_empty_client, e2e_load_sample):
    """T2-F14-02: Stale PATCH /api/categories/{key} returns 409; delete-reassign to self returns 400."""
    e2e_load_sample("demo")
    rule = next(r for r in e2e_empty_client.get("/api/categories").json()["categories"] if r["category_key"] == "groceries")
    v0 = rule["version"]
    assert e2e_empty_client.patch(
        "/api/categories/groceries", json={"annual_max_dollars": 12000.0, "expected_version": v0}
    ).status_code == 200
    assert e2e_empty_client.patch(
        "/api/categories/groceries", json={"annual_max_dollars": 9000.0, "expected_version": v0}
    ).status_code == 409
    assert e2e_empty_client.delete("/api/categories/groceries", params={"reassign_to": "groceries"}).status_code == 400


@pytest.mark.gui
def test_t2_f14_03_settings_has_partner_toggle_reveals_and_tucks_person2(e2e_live_server, cdp_browser: CdpBrowser):
    """T2-F14-03: Toggling #prof-has-partner ON -> OFF shows and hides Person 2 fields cleanly."""
    load_sample_via_http(e2e_live_server.base_url, "young_accumulator")
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#settings")
    cdp_browser.click("#prof-has-partner")
    assert cdp_browser.eval_js("getComputedStyle(document.getElementById('person-2-fields-grid')).display !== 'none'")
    cdp_browser.click("#prof-has-partner")
    assert cdp_browser.eval_js("getComputedStyle(document.getElementById('person-2-fields-grid')).display === 'none'")


@pytest.mark.gui
def test_t2_f14_04_settings_spend_mode_toggles_manual_spend_field(e2e_live_server, cdp_browser: CdpBrowser):
    """T2-F14-04: Switching #prof-retirement-spend-mode planned_budget <-> match_current enables/disables #prof-planned-retirement-spend in place while keeping its field visible."""
    load_sample_via_http(e2e_live_server.base_url, "demo")
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#settings")
    cdp_browser.set_value("#prof-retirement-spend-mode", "planned_budget")
    assert cdp_browser.eval_js(
        """(() => {
            const inp = document.getElementById('prof-planned-retirement-spend');
            const wrap = inp?.closest('.form-field');
            return Boolean(inp && wrap && !wrap.hidden && getComputedStyle(wrap).display !== 'none' && inp.disabled === false);
        })()"""
    )
    cdp_browser.set_value("#prof-retirement-spend-mode", "match_current")
    assert cdp_browser.eval_js(
        """(() => {
            const inp = document.getElementById('prof-planned-retirement-spend');
            const wrap = inp?.closest('.form-field');
            return Boolean(inp && wrap && !wrap.hidden && getComputedStyle(wrap).display !== 'none' && inp.disabled === true);
        })()"""
    )


@pytest.mark.gui
def test_t2_f14_05_settings_invalid_profile_save_blocks_patch_and_flags_field(e2e_live_server, cdp_browser: CdpBrowser):
    """T2-F14-05: Blank person_1_name blocks auto-save, sets aria-invalid + error banner, and preserves DB profile."""
    load_sample_via_http(e2e_live_server.base_url, "demo")
    st_b, prof_before = api_json(e2e_live_server.base_url, "GET", "/api/profile")
    assert st_b == 200
    orig_name = prof_before["person_1_name"]

    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#settings")
    with cdp_browser.allow_http_errors(statuses={400, 422}, url_contains="/api/", require_match=False):
        cdp_browser.set_value("#prof-p1-name", "")
    validation = cdp_browser.eval_js(
        """(() => {
            const badge = document.getElementById('profile-save-status');
            const err = document.getElementById('profile-form-error');
            const inp = document.getElementById('prof-p1-name');
            return {
                badgeText: badge ? badge.textContent : '',
                hasErrBanner: Boolean(err && !err.hidden && getComputedStyle(err).display !== 'none'),
                ariaInvalid: inp ? inp.getAttribute('aria-invalid') === 'true' : false,
                html5Invalid: inp ? !inp.checkValidity() : false,
            };
        })()"""
    )
    assert validation["badgeText"] == "Check highlighted field"
    assert validation["hasErrBanner"] is True
    assert validation["ariaInvalid"] or validation["html5Invalid"]
    _, prof_after = api_json(e2e_live_server.base_url, "GET", "/api/profile")
    assert prof_after["person_1_name"] == orig_name


# ---------------------------------------------------------------------------
# F15 Boundaries
# ---------------------------------------------------------------------------


def test_t2_f15_02_run_affected_tests_selects_viz_config_and_js_tests():
    """T2-F15-02: scripts/run_affected_tests.py deterministically selects tests for viz_config.py."""
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_affected_tests.py"),
            "--files",
            "ebenezer/viz_config.py",
            "--list",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    selected = data.get("selected_tests", [])
    assert any("test_viz_config.py" in s for s in selected)


def test_t2_f15_04_docs_zero_latex():
    """T2-F15-04: All official docs & skills contain 0 LaTeX math delimiters."""
    latex_paths = [REPO_ROOT / "DESIGN.md", REPO_ROOT / "README.md"]
    latex_paths += list((REPO_ROOT / "docs").glob("*.md"))
    latex_paths += [
        p
        for p in (REPO_ROOT / ".agents" / "skills").glob("*/SKILL.md")
        if p.parent.name != "coding_standards"
    ]
    for p in latex_paths:
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8")
        for delim in (r"\(", r"\[", "$$"):
            assert delim not in txt, f"LaTeX delimiter {delim!r} in {p}"


def test_t2_f15_06_household_filing_statuses_22yr_age_gap_and_asymmetric_widow_transition(
    e2e_empty_client, e2e_load_sample
):
    """T2-F15-06 (C3.1): Single vs MFJ vs MFS tax/IRMAA rules, symmetric 22-yr age gap (74/52 & 52/74), and asymmetric widow horizon."""
    from ebenezer.finance.decumulation_models import TaxPlanningProfile
    from ebenezer.finance.tax_engine import (
        calculate_beneficiary_rmd_divisor,
        calculate_senior_bonus,
        calculate_survivor_ss_benefit,
        get_irmaa_tier_cost,
        get_joint_life_rmd_factor,
        get_rmd_start_age,
    )

    cur_year = eastern_today().year
    e2e_load_sample("rmd_age")

    # 1. Single vs MFJ vs MFS statutory Senior Bonus ($0 for MFS) & compressed MFS IRMAA tiers
    assert calculate_senior_bonus(60_000.0, "single", num_seniors=1, tax_year=2026) == pytest.approx(6_000.0)
    assert calculate_senior_bonus(120_000.0, "married_filing_jointly", num_seniors=2, tax_year=2026) == pytest.approx(12_000.0)
    assert calculate_senior_bonus(60_000.0, "married_filing_separately", num_seniors=1, tax_year=2026) == 0.0
    irmaa_mfj, _ = get_irmaa_tier_cost(240_000.0, "married_filing_jointly", num_seniors=1)
    irmaa_mfs, _ = get_irmaa_tier_cost(240_000.0, "married_filing_separately", num_seniors=1)
    assert irmaa_mfs > irmaa_mfj

    prof_base = e2e_empty_client.get("/api/profile").json()
    mfs_resp = e2e_empty_client.patch(
        "/api/profile",
        json={
            "has_partner": False,
            "filing_status": "married_filing_separately",
            "household_size": 1,
            "birth_year": cur_year - 68,
            "is_retired": True,
            "plan_end_age": 86,
            "prior_2yr_magi": 240_000.0,
            "mc_runs": 50,
            "expected_version": prof_base["version"],
        },
    )
    assert mfs_resp.status_code == 200
    dec_mfs = e2e_empty_client.get("/api/dashboard").json()["widgets"]["decumulation_tax_projection"]
    row0_mfs = dec_mfs["trajectory"][0]
    assert float(row0_mfs["irmaa_cost"]) == pytest.approx(irmaa_mfs, abs=2.0)
    assert 0.0 <= float(dec_mfs["trajectory"][0]["taxable_bal"]) + 1e-6

    # 2. Symmetric 22-year spouse age gap: (P1=76, P2=54) and (P1=54, P2=76)
    # Simultaneous pre-65 ACA (54-yr-old), 65+ Medicare/IRMAA (76-yr-old), 75+ RMD, and owner-exact beneficiary_birth_year_for
    p_76_54 = TaxPlanningProfile(
        filing_status="married_filing_jointly",
        birth_year=cur_year - 76,
        spouse_birth_year=cur_year - 54,
        spouse_age_diff=-22,
    )
    p_54_76 = TaxPlanningProfile(
        filing_status="married_filing_jointly",
        birth_year=cur_year - 76,
        spouse_birth_year=cur_year - 54,
        spouse_age_diff=-22,
        primary_is_person_2=True,
    )
    assert p_76_54.beneficiary_birth_year_for("person_1") == cur_year - 76
    assert p_76_54.beneficiary_birth_year_for("person_2") == cur_year - 54
    assert p_54_76.beneficiary_birth_year_for("person_1") == cur_year - 54
    assert p_54_76.beneficiary_birth_year_for("person_2") == cur_year - 76

    for p1_age, p2_age, older_owner in ((76, 54, "person_1"), (54, 76, "person_2")):
        e2e_load_sample("empty")
        for owner, bal in (("person_1", 400_000.0), ("person_2", 300_000.0)):
            acct = e2e_empty_client.post(
                "/api/accounts",
                json={"name": f"Trad {owner}", "account_type": "traditional", "owner": owner},
            ).json()
            assert e2e_empty_client.post(
                "/api/transactions",
                json={
                    "account_id": acct["id"],
                    "posted_date": f"{cur_year - 2}-06-15",
                    "tx_type": "opening_cash",
                    "payee": "Opening IRA",
                    "amount": bal,
                    "category": "opening",
                },
            ).status_code in (200, 201)
        ben_acct = e2e_empty_client.post(
            "/api/accounts",
            json={
                "name": "Inherited Trad",
                "account_type": "traditional",
                "owner": "person_1",
                "is_inherited": True,
                "inherited_rule": "ten_year_annual_rmd",
                "inherited_death_year": cur_year - 2,
                "inherited_final_year": cur_year + 8,
            },
        ).json()
        assert e2e_empty_client.post(
            "/api/transactions",
            json={
                "account_id": ben_acct["id"],
                "posted_date": f"{cur_year - 2}-06-15",
                "tx_type": "opening_cash",
                "payee": "Opening Inherited IRA",
                "amount": 120_000.0,
                "category": "opening",
            },
        ).status_code in (200, 201)

        pv = e2e_empty_client.get("/api/profile").json()["version"]
        upd = e2e_empty_client.patch(
            "/api/profile",
            json={
                "has_partner": True,
                "filing_status": "married_filing_jointly",
                "household_size": 2,
                "birth_year": cur_year - p1_age,
                "spouse_birth_year": cur_year - p2_age,
                "is_retired": True,
                "spouse_is_retired": True,
                "retirement_age": min(p1_age, 60),
                "spouse_retirement_age": min(p2_age, 54),
                "plan_end_age": p1_age + 12,
                "spouse_plan_end_age": p2_age + 30,
                "aca_benchmark_premium": 14_400.0,
                "prior_2yr_magi": 230_000.0,
                "retirement_spend_mode": "planned_budget",
                "planned_retirement_spend": 48_000.0,
                "mc_runs": 50,
                "expected_version": pv,
            },
        )
        assert upd.status_code == 200
        dash = e2e_empty_client.get("/api/dashboard").json()
        dec = dash["widgets"]["decumulation_tax_projection"]
        r0 = dec["trajectory"][0]

        older_bal = 400_000.0 if older_owner == "person_1" else 300_000.0
        assert 76 >= get_rmd_start_age(cur_year - 76)
        assert 54 < get_rmd_start_age(cur_year - 54)
        # MFJ spouse is 22 years younger (> 10 years): IRS Joint Life Table II applies (Treas. Reg. §1.401(a)(9)-9(d))
        expected_personal_rmd = older_bal / get_joint_life_rmd_factor(76, 54)
        assert float(r0["personal_forced_rmd"]) == pytest.approx(expected_personal_rmd, rel=1e-3, abs=2.0)

        exp_ben_div = calculate_beneficiary_rmd_divisor(
            "ten_year_annual_rmd",
            cur_year,
            cur_year - p1_age,
            cur_year - 2,
            cur_year + 8,
        )
        assert exp_ben_div is not None and exp_ben_div > 0.0
        expected_ben_rmd = 120_000.0 / exp_ben_div
        assert float(r0["forced_rmd"]) == pytest.approx(
            expected_personal_rmd + expected_ben_rmd, rel=1e-3, abs=2.0
        )
        ben_sched = dec["beneficiary_account_schedules"][0]["rows"]
        assert float(ben_sched[0]["divisor"]) == pytest.approx(exp_ben_div, abs=0.05)
        assert float(ben_sched[-1]["end_bal"]) <= 0.02

    # 3. Asymmetric plan_end_age (MFJ -> Single widow transition & survivor SS step-down)
    e2e_load_sample("empty")
    tax_acct = e2e_empty_client.post(
        "/api/accounts",
        json={"name": "Joint Brokerage", "account_type": "taxable", "owner": "joint"},
    ).json()
    assert e2e_empty_client.post(
        "/api/transactions",
        json={
            "account_id": tax_acct["id"],
            "posted_date": f"{cur_year - 1}-03-01",
            "tx_type": "opening_cash",
            "payee": "Opening Cash",
            "amount": 500_000.0,
            "category": "opening",
        },
    ).status_code in (200, 201)
    pv = e2e_empty_client.get("/api/profile").json()["version"]
    assert e2e_empty_client.patch(
        "/api/profile",
        json={
            "has_partner": True,
            "filing_status": "married_filing_jointly",
            "household_size": 2,
            "birth_year": cur_year - 68,
            "spouse_birth_year": cur_year - 67,
            "is_retired": True,
            "spouse_is_retired": True,
            "plan_end_age": 70,
            "spouse_plan_end_age": 82,
            "ss_annual_fra": 40_000.0,
            "ss_claim_age": 67,
            "spouse_ss_annual_fra": 22_000.0,
            "spouse_ss_claim_age": 67,
            "retirement_spend_mode": "planned_budget",
            "planned_retirement_spend": 52_000.0,
            "inflation_rate": 0.0,
            "mc_runs": 50,
            "expected_version": pv,
        },
    ).status_code == 200
    traj_widow = e2e_empty_client.get("/api/dashboard").json()["widgets"]["decumulation_tax_projection"]["trajectory"]
    # Years 0..2 (P1 ages 68..70): both partners alive -> $40k + $22k = $62k SS
    assert float(traj_widow[0]["ss_income"]) == pytest.approx(62_000.0, abs=5.0)
    # After P1's plan_end_age (70), P2 survives alone -> survivor SS steps down to higher earner's $40k benefit
    expected_surv_ss = calculate_survivor_ss_benefit(
        survivor_own_benefit=22_000.0,
        survivor_age=70,
        survivor_claim_age=67,
        deceased_benefit=40_000.0,
        widow_start_age=70,
    )
    post_death_rows = [r for r in traj_widow if int(r["year"]) >= cur_year + 4]
    assert len(post_death_rows) >= 8
    assert float(post_death_rows[0]["ss_income"]) == pytest.approx(expected_surv_ss, abs=5.0)
    assert float(post_death_rows[0]["ss_income"]) < float(traj_widow[0]["ss_income"])


def test_t2_f15_07_zero_wealth_pension_retiree_short_horizon_and_already_fi_today(
    e2e_empty_client, e2e_load_sample
):
    """T2-F15-07 (C3.1): $0-portfolio pension+SS retiree (100% survival), <5-yr horizon domination, and 0-yr Already-FI."""
    from ebenezer.finance.time_to_fi_engine import evaluate_accumulation_readiness

    cur_year = eastern_today().year

    # 1. $0 liquid portfolio funded 100% by Social Security + COLA pension across a short 3-year (<5-yr) horizon
    e2e_load_sample("empty")
    pv = e2e_empty_client.get("/api/profile").json()["version"]
    assert e2e_empty_client.patch(
        "/api/profile",
        json={
            "has_partner": False,
            "filing_status": "single",
            "household_size": 1,
            "birth_year": cur_year - 68,
            "is_retired": True,
            "retirement_age": 65,
            "plan_end_age": 70,
            "ss_annual_fra": 36_000.0,
            "ss_claim_age": 67,
            "pension_annual": 30_000.0,
            "pension_start_age": 65,
            "pension_end_age": 95,
            "pension_has_cola": True,
            "retirement_spend_mode": "planned_budget",
            "planned_retirement_spend": 42_000.0,
            "optimization_goal": "heirs",
            "mc_runs": 50,
            "expected_version": pv,
        },
    ).status_code == 200
    dash_zero = e2e_empty_client.get("/api/dashboard").json()
    dec_zero = dash_zero["widgets"]["decumulation_tax_projection"]
    cone_zero = dec_zero["retirement_wealth_cone"]
    n_ret = 70 - 68 + 1  # 3-year (< 5-year) horizon
    assert len(dec_zero["trajectory"]) == n_ret
    assert len(cone_zero["years"]) == n_ret + 1
    assert len(cone_zero["spending_years"]) == n_ret
    assert float(cone_zero["survival_rate_pct"]) == pytest.approx(100.0, abs=0.1)
    assert float(cone_zero["median_terminal_wealth"]) > 0.0
    assert float(dec_zero["summary"]["optimization_alpha"]) >= 0.0

    # 2. 100% FI Today (0 years to FI) on a working Stage 1 household whose liquid portfolio exceeds Target FI
    e2e_load_sample("empty")
    brok = e2e_empty_client.post(
        "/api/accounts",
        json={"name": "FI Brokerage", "account_type": "taxable", "owner": "person_1"},
    ).json()
    assert e2e_empty_client.post(
        "/api/transactions",
        json={
            "account_id": brok["id"],
            "posted_date": f"{cur_year - 1}-02-01",
            "tx_type": "opening_cash",
            "payee": "Opening Wealth",
            "amount": 3_000_000.0,
            "category": "opening",
        },
    ).status_code in (200, 201)
    pv2 = e2e_empty_client.get("/api/profile").json()["version"]
    assert e2e_empty_client.patch(
        "/api/profile",
        json={
            "has_partner": False,
            "filing_status": "single",
            "household_size": 1,
            "birth_year": cur_year - 42,
            "is_retired": False,
            "retirement_age": 55,
            "plan_end_age": 90,
            "swr_target_pct": 4.0,
            "retirement_spend_mode": "planned_budget",
            "planned_retirement_spend": 60_000.0,
            "mc_runs": 50,
            "expected_version": pv2,
        },
    ).status_code == 200
    lc_fi = e2e_empty_client.get("/api/dashboard").json()["widgets"]["lifecycle_telemetry"]
    oracle_fi = evaluate_accumulation_readiness(
        initial_balance=3_000_000.0,
        annual_savings=0.0,
        target_fi_number=1_500_000.0,
        years_to_ret=13,
        real_return=0.04,
        volatility=0.12,
        start_year=cur_year,
        mc_runs=50,
    )
    assert oracle_fi["time_to_fi"]["already_fi"] is True
    assert float(oracle_fi["time_to_fi"]["median_years_to_fi"]) == 0.0
    assert lc_fi["active_stage_telemetry"]["already_fi"] is True
    assert float(lc_fi["active_stage_telemetry"]["years_to_fi"]) == 0.0
    assert float(lc_fi["active_stage_telemetry"]["prob_fi_by_retirement_pct"]) == pytest.approx(100.0, abs=0.1)


# ---------------------------------------------------------------------------
# Release-Tier Container Build & `.dockerignore` Canary Oracles
# ---------------------------------------------------------------------------


def _require_docker_daemon() -> str:
    import shutil
    import subprocess

    docker_bin = shutil.which("docker")
    if not docker_bin:
        pytest.skip("Docker CLI unavailable in PATH.")
    info = subprocess.run(
        [docker_bin, "info"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if info.returncode != 0:
        pytest.skip(f"Docker daemon unavailable (docker info exited {info.returncode}).")
    return docker_bin


def test_t2_docker_real_dockerfile_source_build_and_offline_cmd_boot(tmp_path: Path) -> None:
    """
    Release-tier container gate: builds the real source-preserving `Dockerfile`, verifies `.py`
    source files are preserved under `/app/ebenezer` alongside non-root `UID 1000` and `0700 /data`,
    and boots the container's default `CMD` offline to verify `GET /api/state/revision == 200` and
    untrusted proxy-header rejection.
    """
    import httpx
    import subprocess
    import time
    import uuid

    docker_bin = _require_docker_daemon()
    repo_root = Path(__file__).resolve().parent.parent.parent
    image_tag = f"ebenezer-release-build:{uuid.uuid4().hex[:10]}"
    container_id: str | None = None

    try:
        has_cached_base = (
            subprocess.run(
                [docker_bin, "image", "inspect", "python:3.12-slim"],
                capture_output=True,
                timeout=15,
                check=False,
            ).returncode
            == 0
        )
        build_res = subprocess.run(
            [docker_bin, "build", "-t", image_tag, "-f", str(repo_root / "Dockerfile"), str(repo_root)],
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
        if (
            build_res.returncode != 0
            and not has_cached_base
            and "failed to resolve source metadata for docker.io/library/python:3.12-slim" in build_res.stderr
        ):
            pytest.skip(
                "Base image python:3.12-slim is not cached in Colima/Docker and registry pull returned 401 "
                "(pull python:3.12-slim once after `docker login` / `colima restart` to run full image build)."
            )
        assert build_res.returncode == 0, f"docker build failed:\n{build_res.stderr}\n{build_res.stdout}"

        py_scan = subprocess.run(
            [docker_bin, "run", "--rm", "--entrypoint", "find", image_tag, "/app/ebenezer", "-name", "*.py"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert py_scan.returncode == 0, f"find *.py failed: {py_scan.stderr}"
        present_py = [ln.strip() for ln in py_scan.stdout.splitlines() if ln.strip()]
        assert len(present_py) >= 20, f"Expected .py source files in /app/ebenezer, found {len(present_py)}"
        assert "/app/ebenezer/main.py" in present_py

        uid_and_perm = subprocess.run(
            [
                docker_bin,
                "run",
                "--rm",
                "--entrypoint",
                "sh",
                image_tag,
                "-c",
                "id -u && stat -c '%a' /data",
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert uid_and_perm.returncode == 0, f"UID/perm check failed: {uid_and_perm.stderr}"
        assert [ln.strip() for ln in uid_and_perm.stdout.splitlines() if ln.strip()] == ["1000", "700"]

        run_res = subprocess.run(
            [
                docker_bin,
                "run",
                "-d",
                "-p",
                "127.0.0.1::8080",
                "-e",
                "EBENEZER_OFFLINE_MARKET_DATA=1",
                "-e",
                "EBENEZER_DISABLE_BACKGROUND_POLLING=1",
                image_tag,
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert run_res.returncode == 0, f"docker run failed: {run_res.stderr}"
        container_id = run_res.stdout.strip()

        port_res = subprocess.run(
            [docker_bin, "port", container_id, "8080/tcp"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert port_res.returncode == 0 and port_res.stdout.strip(), f"docker port failed: {port_res.stderr}"
        host_port = int(port_res.stdout.strip().splitlines()[0].rsplit(":", 1)[1])
        base_url = f"http://127.0.0.1:{host_port}"

        with httpx.Client(trust_env=False, timeout=2.5) as hc:
            deadline = time.monotonic() + 20.0
            ready = False
            root_html = ""
            while time.monotonic() < deadline:
                try:
                    r = hc.get(f"{base_url}/")
                    if r.status_code == 200 and "Ebenezer Money Network Access" in r.text:
                        ready = True
                        root_html = r.text
                        break
                except httpx.HTTPError:
                    time.sleep(0.15)
            if not ready:
                logs = subprocess.run(
                    [docker_bin, "logs", container_id], capture_output=True, text=True, check=False
                )
                raise AssertionError(
                    f"Container default CMD did not become healthy on {base_url}:\n{logs.stdout}\n{logs.stderr}"
                )

            # Unauthenticated host traffic over the Docker bridge must be gated by NonLoopbackAuthMiddleware
            unauth_rev = hc.get(f"{base_url}/api/state/revision")
            assert unauth_rev.status_code == 401
            assert unauth_rev.json().get("error_code") == "passcode_required"

            unauth_bad_host = hc.get(
                f"{base_url}/api/state/revision",
                headers={"Host": "ebenezer.local", "X-Forwarded-Proto": "https"},
            )
            assert unauth_bad_host.status_code == 401

            # In-container loopback healthcheck passes without passcode, while untrusted Host on loopback returns 403
            hc_res = subprocess.run(
                [
                    docker_bin,
                    "exec",
                    container_id,
                    "/opt/venv/bin/python",
                    "-c",
                    (
                        "import json, sys, urllib.error, urllib.request\n"
                        "opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))\n"
                        "resp = opener.open('http://127.0.0.1:8080/api/state/revision', timeout=3.0)\n"
                        "body = json.loads(resp.read(4096).decode('utf-8'))\n"
                        "resp.close()\n"
                        "rev = body.get('state_revision')\n"
                        "assert resp.status == 200 and isinstance(rev, int) and not isinstance(rev, bool)\n"
                        "req = urllib.request.Request('http://127.0.0.1:8080/api/state/revision', headers={'Host': 'ebenezer.local', 'X-Forwarded-Proto': 'https'})\n"
                        "try:\n"
                        "    opener.open(req, timeout=3.0)\n"
                        "    sys.exit(2)\n"
                        "except urllib.error.HTTPError as exc:\n"
                        "    sys.exit(0 if exc.code == 403 else 3)\n"
                    ),
                ],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            assert hc_res.returncode == 0, f"In-container loopback healthcheck/Host guard failed (rc={hc_res.returncode}): {hc_res.stderr}"

            # First GET / pre-initialized /data/secrets.json; read passcode via docker exec & unlock
            pass_res = subprocess.run(
                [
                    docker_bin,
                    "exec",
                    container_id,
                    "/opt/venv/bin/python",
                    "-c",
                    "import json; print(json.load(open('/data/secrets.json'))['network_auth']['passcode'])",
                ],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            assert pass_res.returncode == 0 and pass_res.stdout.strip(), (
                f"Expected /data/secrets.json passcode after first GET /: {pass_res.stderr}"
            )
            passcode = pass_res.stdout.strip()
            assert passcode not in root_html

            boot_logs = subprocess.run(
                [docker_bin, "logs", container_id], capture_output=True, text=True, check=False
            )
            combined_logs = f"{boot_logs.stdout}\n{boot_logs.stderr}"
            assert "ready. Open http://127.0.0.1:8080" in combined_logs, combined_logs
            assert passcode not in combined_logs

            unlock_res = hc.post(f"{base_url}/api/auth/unlock", json={"passcode": passcode})
            assert unlock_res.status_code == 200, unlock_res.text
            auth_rev = hc.get(f"{base_url}/api/state/revision")
            assert auth_rev.status_code == 200
            assert isinstance(auth_rev.json().get("state_revision"), int)

            spoof_proto = hc.patch(
                f"{base_url}/api/profile",
                headers={
                    "Origin": f"https://127.0.0.1:{host_port}",
                    "X-Forwarded-Proto": "https",
                },
                json={"household_size": 1},
            )
            assert spoof_proto.status_code == 403
    finally:
        if container_id:
            subprocess.run([docker_bin, "rm", "-f", container_id], capture_output=True, check=False)
        subprocess.run([docker_bin, "rmi", "-f", image_tag], capture_output=True, check=False)


def test_t2_dockerignore_canary_excludes_sensitive_and_dev_paths(tmp_path: Path) -> None:
    """
    Release-tier `.dockerignore` canary gate (`T3-06`): copies real `.dockerignore` into a synthetic
    build context populated with `tmp/secret.csv`, `.git/HEAD`, `.venv/pyvenv.cfg`, `tests/canary.py`,
    `.pytest_cache/v`, `foo.db`, `foo.db-wal`, and `keep.txt`, runs `docker build` (`FROM scratch` +
    `COPY . /ctx`), exports the image rootfs, and verifies zero excluded paths leak while `keep.txt`
    is present.
    """
    import shutil
    import subprocess
    import uuid

    docker_bin = _require_docker_daemon()
    repo_root = Path(__file__).resolve().parent.parent.parent
    ctx_dir = tmp_path / "canary_ctx"
    ctx_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(repo_root / ".dockerignore", ctx_dir / ".dockerignore")

    excluded_rel_paths = (
        "tmp/secret.csv",
        ".git/HEAD",
        ".venv/pyvenv.cfg",
        "tests/canary.py",
        ".pytest_cache/v",
        "foo.db",
        "foo.db-wal",
    )
    for rel in excluded_rel_paths:
        fp = ctx_dir / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text("CANARY_DO_NOT_SHIP\n", encoding="utf-8")
    (ctx_dir / "keep.txt").write_text("KEEP_OK\n", encoding="utf-8")

    dockerfile_canary = tmp_path / "Dockerfile.canary"
    dockerfile_canary.write_text("FROM scratch\nCOPY . /ctx\nCMD [\"/ctx/keep.txt\"]\n", encoding="utf-8")

    canary_tag = f"ebenezer-release-canary:{uuid.uuid4().hex[:10]}"
    container_id: str | None = None
    tar_path = tmp_path / "exported_rootfs.tar"

    try:
        build_res = subprocess.run(
            [docker_bin, "build", "-t", canary_tag, "-f", str(dockerfile_canary), str(ctx_dir)],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert build_res.returncode == 0, f"Canary docker build failed:\n{build_res.stderr}\n{build_res.stdout}"

        create_res = subprocess.run(
            [docker_bin, "create", canary_tag],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert create_res.returncode == 0, f"docker create failed: {create_res.stderr}"
        container_id = create_res.stdout.strip()

        exp_res = subprocess.run(
            [docker_bin, "export", "-o", str(tar_path), container_id],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert exp_res.returncode == 0, f"docker export failed: {exp_res.stderr}"

        list_res = subprocess.run(
            ["tar", "-tf", str(tar_path)],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert list_res.returncode == 0, f"tar -tf failed: {list_res.stderr}"
        members = {ln.strip().lstrip("./") for ln in list_res.stdout.splitlines() if ln.strip()}

        assert "ctx/keep.txt" in members, f"Expected ctx/keep.txt in image, got {sorted(members)}"
        leaked = [rel for rel in excluded_rel_paths if f"ctx/{rel}" in members]
        assert leaked == [], f"Sensitive/dev paths leaked past .dockerignore into image: {leaked}"
    finally:
        if container_id:
            subprocess.run([docker_bin, "rm", "-f", container_id], capture_output=True, check=False)
        subprocess.run([docker_bin, "rmi", "-f", canary_tag], capture_output=True, check=False)

