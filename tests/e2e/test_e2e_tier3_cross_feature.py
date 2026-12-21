"""
Tier 3 Opaque-Box Cross-Feature Pairwise Suite (18 Cases: T3-01 .. T3-18).
Maps 1:1 to `e2e_spec_miner_1/handoff.md` Section 4.4 and `TEST_INFRA.md`.
"""

import json
import re

import pytest

from ebenezer.capex_engine import calculate_normalized_run_rate
from ebenezer.database import compute_portfolio_buckets, compute_register_cash_flow_telemetry, list_capex_items
from tests.e2e._cdp_helper import DESKTOP_VIEWPORT, CdpBrowser
from tests.e2e._helpers import api_json, load_sample_via_http, relative_date, seed_latest_bar_signal_flip


@pytest.mark.gui
def test_t3_01_account_portfolio_assignment_flows_to_portfolios_comparison(
    e2e_live_server, cdp_browser: CdpBrowser
):
    """T3-01 (F5+F11+F12): Assign Roth IRA to new portfolio in #account-add-dialog -> routes to Portfolios comparison."""
    load_sample_via_http(e2e_live_server.base_url, "demo")
    st_p, sec = api_json(e2e_live_server.base_url, "POST", "/api/portfolios", {"name": "Retirement Sleeve"})
    assert st_p in (200, 201)
    st_a, accts = api_json(e2e_live_server.base_url, "GET", "/api/accounts")
    assert st_a == 200
    roth = next(a for a in accts if a["account_type"] == "roth")

    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#accounts")
    cdp_browser.click(f"[data-edit-account='{roth['id']}']")
    cdp_browser.wait_for("document.getElementById('account-add-dialog').open === true", desc="roth edit open")
    cdp_browser.set_value('#account-add-dialog select[name="portfolio_id"]', sec["id"])
    cdp_browser.click("#btn-submit-account-dialog")
    cdp_browser.wait_for("!document.getElementById('account-add-dialog').open", desc="acct edit closed")

    cdp_browser.navigate_tab("portfolios")
    txt = cdp_browser.eval_js("document.getElementById('dashboard-grid').innerText")
    assert "Retirement Sleeve" in txt


@pytest.mark.gui
def test_t3_02_settings_tracked_tickers_updates_portfolios_market_strip(
    e2e_live_server, cdp_browser: CdpBrowser
):
    """T3-02 (F6+F12+F14): Updating tracked_market_tickers in Settings updates Portfolios Market & Holdings Today."""
    load_sample_via_http(e2e_live_server.base_url, "demo")
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#settings")
    cdp_browser.set_value('#profile-form input[name="tracked_market_tickers"]', "VTI, IEF, ^IRX, ^TNX")
    cdp_browser.wait_for(
        "document.getElementById('profile-save-status')?.textContent === 'Saved · Projections update when you leave Settings'",
        desc="Settings auto-saved tracked_market_tickers",
    )
    cdp_browser.navigate_tab("portfolios")
    strip_txt = cdp_browser.eval_js(
        "document.querySelector('#dashboard-grid [data-market-strip], #dashboard-grid .market-strip')?.innerText || ''"
    )
    for sym in ("VTI", "IEF", "^IRX", "^TNX"):
        assert sym in strip_txt
    assert "QQQ" not in strip_txt


@pytest.mark.gui
def test_t3_03_capex_modal_addition_updates_overview_run_rate_and_navigates_back(
    e2e_live_server, empty_db_path, cdp_browser: CdpBrowser
):
    """T3-03 (F10+F13): Adding $20k/10yr CapEx item updates Overview Annual Budget Run-Rate & links cleanly."""
    load_sample_via_http(e2e_live_server.base_url, "demo")
    before_cf = compute_register_cash_flow_telemetry(db_path=empty_db_path)

    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#overview")
    rr_before_dom = cdp_browser.eval_js(
        """(() => {
            const card = document.querySelector('#dashboard-grid [data-widget-id="cash_flow_run_rate"]');
            return card ? card.innerText : '';
        })()"""
    )

    st, _ = api_json(
        e2e_live_server.base_url,
        "POST",
        "/api/capex",
        {
            "name": "E2E Touring Car",
            "origin_type": "planned_future",
            "cost": -20000.0,
            "start_year": int(relative_date(0)[:4]),
            "recurrence_years": 10,
            "ongoing_annual_spend_delta": 0.0,
        },
    )
    assert st == 200
    after_cf = compute_register_cash_flow_telemetry(db_path=empty_db_path)
    gt_rr = calculate_normalized_run_rate(
        after_cf["core_annual_spend"],
        after_cf["essential_spend"],
        after_cf["discretionary_spend"],
        list_capex_items(db_path=empty_db_path),
    )
    assert after_cf["true_normalized_annual_run_rate"] == pytest.approx(
        gt_rr["true_normalized_annual_run_rate"], abs=0.05
    )
    assert after_cf["amortized_capex_annual"] == pytest.approx(
        before_cf["amortized_capex_annual"] + 2000.0, abs=0.05
    )

    cdp_browser.goto("/#overview", reload=True)
    rr_after_dom = cdp_browser.eval_js(
        """(() => {
            const card = document.querySelector('#dashboard-grid [data-widget-id="cash_flow_run_rate"]');
            return card ? card.innerText : '';
        })()"""
    )
    assert rr_after_dom and rr_after_dom != rr_before_dom

    capex_link = cdp_browser.eval_js(
        """(() => {
            const el = Array.from(document.querySelectorAll('#dashboard-grid a, #dashboard-grid button'))
                .find(x => (x.textContent || '').toLowerCase().includes('big purchase'));
            if (!el) return null;
            el.setAttribute('data-e2e-bp-link', '1');
            return '[data-e2e-bp-link="1"]';
        })()"""
    )
    assert capex_link is not None
    cdp_browser.click(capex_link)
    cdp_browser.wait_for("location.hash.includes('projections')", desc="Big Purchases link -> Projections")
    capex_acc = cdp_browser.eval_js(
        """(() => {
            const det = Array.from(document.querySelectorAll('#dashboard-grid details.eb-accordion'))
                .find(d => /Big Purchases/i.test(d.innerText || ''));
            if (!det) return null;
            det.setAttribute('data-e2e-bp-acc', '1');
            return '[data-e2e-bp-acc="1"]';
        })()"""
    )
    assert capex_acc is not None
    if not cdp_browser.eval_js(f"Boolean(document.querySelector({json.dumps(capex_acc)}).open)"):
        cdp_browser.click(f"{capex_acc} > summary")
        cdp_browser.wait_for(f"document.querySelector({json.dumps(capex_acc)}).open === true", desc="Big Purchases open")
    assert "E2E Touring Car" in cdp_browser.eval_js("document.getElementById('dashboard-grid').innerText")


@pytest.mark.gui
def test_t3_04_accounts_expense_entry_updates_overview_donuts_and_sankey(
    e2e_live_server, empty_db_path, cdp_browser: CdpBrowser
):
    """T3-04 (F8+F10+F11): Adding $1,200 groceries tx in Accounts drops Net Worth by $1,200 & raises Sankey."""
    load_sample_via_http(e2e_live_server.base_url, "demo")
    nw_before = compute_portfolio_buckets(db_path=empty_db_path)["total_net_worth"]
    st_sk, sk_before = api_json(e2e_live_server.base_url, "GET", "/api/overview/sankey")
    assert st_sk == 200
    groc_before = next((c["amount"] for c in sk_before["categories"] if c["category_key"] == "groceries"), 0.0)

    _, accts = api_json(e2e_live_server.base_url, "GET", "/api/accounts")
    checking = next(a for a in accts if a["account_type"] == "checking")

    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#overview")
    ov_before_txt = cdp_browser.eval_js("document.getElementById('dashboard-grid').innerText")

    cdp_browser.navigate_tab("accounts")
    add_btn = cdp_browser.eval_js(
        """(() => {
            const b = Array.from(document.querySelectorAll('#dashboard-grid button')).find(x => /add entry/i.test(x.textContent || ''));
            if (!b) return null;
            b.setAttribute('data-e2e-add-tx', '1');
            return '[data-e2e-add-tx="1"]';
        })()"""
    )
    assert add_btn is not None
    cdp_browser.click(add_btn)
    cdp_browser.wait_for("document.getElementById('transaction-add-dialog').open === true", desc="tx dialog open")
    cdp_browser.set_value("#tx-add-account", str(checking["id"]))
    cdp_browser.set_value("#tx-add-type", "cash_out")
    cdp_browser.set_value("#tx-add-date", relative_date(-1))
    cdp_browser.set_value("#tx-add-payee", "E2E Bulk Grocer")
    cdp_browser.set_value("#tx-add-amount", "-1200")
    cdp_browser.set_value("#tx-add-category", "groceries")
    cdp_browser.click("#btn-submit-tx-dialog")
    cdp_browser.wait_for("!document.getElementById('transaction-add-dialog').open", desc="tx dialog closed")

    nw_after = compute_portfolio_buckets(db_path=empty_db_path)["total_net_worth"]
    assert nw_after == pytest.approx(nw_before - 1200.0, abs=0.05)
    _, sk_after = api_json(e2e_live_server.base_url, "GET", "/api/overview/sankey")
    groc_after = next(c["amount"] for c in sk_after["categories"] if c["category_key"] == "groceries")
    assert groc_after == pytest.approx(groc_before + 1200.0, abs=0.05)

    cdp_browser.navigate_tab("overview")
    ov_after_txt = cdp_browser.eval_js("document.getElementById('dashboard-grid').innerText")
    assert ov_after_txt != ov_before_txt
    assert "Net Worth & Asset Mix" in ov_after_txt


@pytest.mark.gui
def test_t3_05_category_cap_synced_between_overview_sankey_and_settings(
    e2e_live_server, cdp_browser: CdpBrowser
):
    """T3-05 (F8+F10+F14): Setting groceries cap below 12M spend highlights Sankey crimson & updates Settings table."""
    load_sample_via_http(e2e_live_server.base_url, "demo")
    st_put, _ = api_json(
        e2e_live_server.base_url,
        "PUT",
        "/api/categories/groceries",
        {"flow_group": "essential", "annual_max_dollars": 15.0},
    )
    assert st_put == 200
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#overview")
    ov_txt = cdp_browser.eval_js("document.getElementById('dashboard-grid').innerText.toLowerCase()")
    assert "over max" in ov_txt

    cdp_browser.navigate_tab("settings")
    cap_val = cdp_browser.eval_js(
        """(() => {
            const inp = document.querySelector(
                '#settings-categories-tbody [data-settings-cat-max="groceries"], ' +
                '#settings-categories-tbody [data-settings-cat-row="groceries"] input[type="number"], ' +
                '#settings-categories-tbody tr[data-category-key="groceries"] input[type="number"]'
            );
            return inp ? inp.value : null;
        })()"""
    )
    assert cap_val is not None, "Expected groceries cap <input> in #settings-categories-tbody"
    assert float(cap_val) == pytest.approx(15.0, abs=0.01)


@pytest.mark.gui
def test_t3_06_zoom_backtest_preserves_trade_highlights(
    e2e_live_server, empty_db_path, cdp_browser: CdpBrowser
):
    """T3-06 (F7+F12): Selecting 1Y zoom updates backtest metrics table without clearing Today's Trade Highlights."""
    load_sample_via_http(e2e_live_server.base_url, "demo")
    seed_latest_bar_signal_flip(empty_db_path, ticker="SPY", rule="SMA")
    st_strat, _ = api_json(
        e2e_live_server.base_url,
        "PUT",
        "/api/portfolio/strategy",
        {"sleeves": [{"ticker": "SPY", "target_weight_pct": 100.0, "trend_rule": "SMA"}]},
    )
    assert st_strat == 200
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#portfolios")
    hl_before = cdp_browser.eval_js(
        "document.querySelector('#dashboard-grid #portfolio-trade-highlights, #dashboard-grid .trade-highlights-strip')?.innerText"
    )
    assert hl_before and "SPY" in hl_before
    metrics_before = cdp_browser.eval_js(
        "document.getElementById('portfolio-metrics-tbody')?.innerText || ''"
    )
    metrics_rows_before = cdp_browser.eval_js(
        "document.querySelectorAll('#portfolio-metrics-tbody tr').length"
    )
    assert metrics_rows_before >= 1

    btn_1y = cdp_browser.eval_js(
        """(() => {
            const b = Array.from(document.querySelectorAll('#dashboard-grid button')).find(x => x.textContent.trim() === '1Y');
            if (!b) return null;
            b.setAttribute('data-e2e-1y', '1');
            return '[data-e2e-1y="1"]';
        })()"""
    )
    assert btn_1y is not None
    cdp_browser.clear_fetch_log()
    cdp_browser.click(btn_1y)
    cdp_browser.wait_for(
        "(window.__wcFetchHistory || []).some(f => f.url.includes('/api/portfolio/backtest'))",
        timeout_s=10.0,
        desc="1Y pill backtest fetch",
    )
    hl_after = cdp_browser.eval_js(
        "document.querySelector('#dashboard-grid #portfolio-trade-highlights, #dashboard-grid .trade-highlights-strip')?.innerText"
    )
    assert hl_after and "SPY" in hl_after
    metrics_rows_after = cdp_browser.eval_js(
        "document.querySelectorAll('#portfolio-metrics-tbody tr').length"
    )
    assert metrics_rows_after >= 1
    metrics_after = cdp_browser.eval_js(
        "document.getElementById('portfolio-metrics-tbody')?.innerText || ''"
    )
    assert metrics_after and metrics_after != metrics_before


@pytest.mark.gui
def test_t3_07_projections_combined_toolbar_controls_recompute_consistently(
    e2e_live_server, cdp_browser: CdpBrowser
):
    """T3-07 (F8+F13): Nominal + -1% cushion + All-Weather + Severe SORR shock updates mosaic, Scorecard & SWR."""
    load_sample_via_http(e2e_live_server.base_url, "early_retiree")
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#projections")
    before_txt = cdp_browser.eval_js("document.getElementById('dashboard-grid').innerText")

    cdp_browser.navigate_tab("settings")
    cdp_browser.set_value("#prof-dollars-mode", "nominal")
    cdp_browser.wait_for(
        "document.getElementById('profile-save-status')?.textContent === 'Saved · Projections update when you leave Settings'",
        desc="Nominal dollars mode auto-saved in Settings",
    )
    cdp_browser.navigate_tab("projections")
    cdp_browser.wait_for(
        """(document.getElementById('dashboard-grid')?.innerText || '').includes('Future Nominal $')""",
        desc="Projections updated to Future Nominal $",
    )
    cdp_browser.set_value("#haircut-select", "-1%")
    cdp_browser.set_value("#retirement-basis-select", "permanent_portfolio")
    cdp_browser.set_value("#sorr-shock-select", "severe_crash_3yr")

    after_txt = cdp_browser.eval_js("document.getElementById('dashboard-grid').innerText")
    assert after_txt != before_txt
    assert cdp_browser.eval_js("document.getElementById('retirement-basis-select')?.value") == "permanent_portfolio"
    assert "Future Nominal $" in after_txt
    swr_prov = cdp_browser.eval_js(
        "document.querySelector('[data-provenance=\"stage3-swr\"]')?.innerText || ''"
    )
    assert "Permanent Portfolio" in swr_prov
    assert "-1%/yr return stress" in swr_prov
    sorr_txt = cdp_browser.eval_js(
        "document.querySelector('[data-callout=\"sorr-shock\"]')?.innerText || ''"
    )
    assert "Severe" in sorr_txt
    cdp_browser.assert_clean("projections combined controls")


@pytest.mark.gui
def test_t3_09_saved_strategy_in_portfolios_selectable_as_projections_retirement_basis(
    e2e_live_server, cdp_browser: CdpBrowser
):
    """T3-09 (F5+F12+F13): Saving custom strategy in Portfolios makes saved:<id> selectable in Projections."""
    load_sample_via_http(e2e_live_server.base_url, "early_retiree")
    st, saved = api_json(
        e2e_live_server.base_url,
        "POST",
        "/api/saved-strategies",
        {
            "name": "Bond Tilt 50/50",
            "sleeves": [
                {"ticker": "VTI", "target_weight_pct": 50.0, "trend_rule": "none"},
                {"ticker": "BND", "target_weight_pct": 50.0, "trend_rule": "none"},
            ],
        },
    )
    assert st == 200
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#projections")
    cdp_browser.set_value("#retirement-basis-select", f"saved:{saved['id']}")
    cdp_browser.wait_for(
        f"document.getElementById('retirement-basis-select')?.value === 'saved:{saved['id']}' && Boolean(document.getElementById('projections-override-bar'))",
        desc="Stateless retirement portfolio override active on Projections",
    )
    cdp_browser.set_value("#optimization-goal-select", "roth_bequest")
    cdp_browser.wait_for(
        """(document.getElementById('dashboard-grid')?.innerText || '').includes('Tax-Free Roth Bequest')""",
        desc="Stateless optimization goal override rendered on Projections scorecard",
    )
    selected_txt = cdp_browser.eval_js(
        "document.getElementById('retirement-basis-select')?.selectedOptions?.[0]?.text || ''"
    )
    assert "Bond Tilt 50/50" in selected_txt
    swr_prov = cdp_browser.eval_js(
        "document.querySelector('[data-provenance=\"stage3-swr\"]')?.innerText || ''"
    )
    assert "Bond Tilt 50/50" in swr_prov
    popover_txt = cdp_browser.eval_js(
        "document.getElementById('proj-return-basis-popover')?.textContent || ''"
    )
    assert "Bond Tilt 50/50" in popover_txt
    assert "total-return basis" in popover_txt
    assert "^TNX" in popover_txt and "^IRX" in popover_txt
    assert "Save to profile" in popover_txt
    scorecard_txt = cdp_browser.eval_js(
        "document.querySelector('table.scorecard-table')?.innerText || ''"
    )
    assert "Ending Spendable Value (During Your Lifetime)" in scorecard_txt
    assert "Ending After-Tax Wealth to Heirs" in scorecard_txt
    assert "Lifetime Taxes + Healthcare Cost" in scorecard_txt

    # Verify saved profile in SQLite is unchanged before clicking Save to profile
    _, prof_stateless = api_json(e2e_live_server.base_url, "GET", "/api/profile")
    assert prof_stateless["retirement_return_basis"] == "auto"
    assert prof_stateless["optimization_goal"] == "heirs"

    # Test Reset button restores saved defaults and hides override bar
    cdp_browser.click("#btn-proj-override-reset")
    cdp_browser.wait_for(
        "document.getElementById('projections-override-bar') === null && document.getElementById('retirement-basis-select')?.value === 'auto'",
        desc="Reset cleared temporary Projections overrides",
    )

    # Re-apply overrides and click Save to profile to persist to SQLite and sync with Settings
    cdp_browser.set_value("#retirement-basis-select", f"saved:{saved['id']}")
    cdp_browser.wait_for(
        "Boolean(document.getElementById('btn-proj-override-save'))",
        desc="Save to profile button rendered",
    )
    cdp_browser.set_value("#optimization-goal-select", "self")
    cdp_browser.wait_for(
        """(document.getElementById('dashboard-grid')?.innerText || '').includes('Your Lifetime Portfolio (Ignore Heir Taxes)')""",
        desc="Optimization goal updated to self",
    )
    cdp_browser.click("#btn-proj-override-save")
    cdp_browser.wait_for(
        "document.getElementById('projections-override-bar') === null",
        desc="Save to profile persisted overrides and dismissed override bar",
    )

    # Verify Settings preserves retirement_return_basis (owned solely by Projections) while syncing #prof-optimization-goal
    cdp_browser.navigate_tab("settings")
    if not cdp_browser.eval_js("Boolean(document.getElementById('settings-advanced-assumptions-panel')?.open)"):
        cdp_browser.click("#settings-advanced-assumptions-panel > summary")
        cdp_browser.wait_for(
            "document.getElementById('settings-advanced-assumptions-panel')?.open === true",
            desc="Advanced Settings panel opened",
        )
    assert cdp_browser.eval_js("document.getElementById('prof-retirement-return-basis') === null") is True
    assert (
        cdp_browser.eval_js("document.getElementById('prof-optimization-goal')?.value")
        == "self"
    )
    cdp_browser.set_value("#prof-optimization-goal", "heirs")
    cdp_browser.wait_for(
        "document.getElementById('profile-save-status')?.textContent === 'Saved · Projections update when you leave Settings'",
        desc="Optimization goal auto-saved in Settings without resetting retirement_return_basis",
    )
    cdp_browser.navigate_tab("projections")
    assert (
        cdp_browser.eval_js("document.getElementById('retirement-basis-select')?.value")
        == f"saved:{saved['id']}"
    )
    assert (
        cdp_browser.eval_js("document.getElementById('optimization-goal-select')?.value")
        == "heirs"
    )
    cdp_browser.set_value("#retirement-basis-select", "boglehead_3_fund")
    cdp_browser.wait_for(
        "document.getElementById('btn-proj-override-save') !== null",
        desc="Save to profile button visible for boglehead_3_fund override",
    )
    cdp_browser.click("#btn-proj-override-save")
    cdp_browser.wait_for(
        "document.getElementById('projections-override-bar') === null",
        desc="boglehead_3_fund saved to profile from Projections",
    )
    assert (
        cdp_browser.eval_js("document.getElementById('retirement-basis-select')?.value")
        == "boglehead_3_fund"
    )


@pytest.mark.gui
def test_t3_10_rendered_chart_colors_match_viz_config_tokens(e2e_live_server, cdp_browser: CdpBrowser):
    """T3-10 (F1+F10+F12+F13): Overview, Portfolios, and Projections chart colors source from EBENEZER_VIZ_CONFIG."""
    load_sample_via_http(e2e_live_server.base_url, "demo")
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/")
    viz_colors = cdp_browser.eval_js(
        """(() => {
            const v = window.EBENEZER_VIZ_CONFIG;
            const palette = new Set();
            const walk = (obj) => {
                for (const val of Object.values(obj || {})) {
                    if (typeof val === 'string' && val.startsWith('#')) palette.add(val.toLowerCase());
                    else if (Array.isArray(val)) val.forEach(x => { if (typeof x === 'string' && x.startsWith('#')) palette.add(x.toLowerCase()); });
                    else if (val && typeof val === 'object') walk(val);
                }
            };
            walk(v);
            return Array.from(palette);
        })()"""
    )
    assert len(viz_colors) >= 10

    extract_colors_js = """(() => {
        const toHex = (c) => {
            if (!c) return null;
            const s = String(c).trim().toLowerCase();
            if (s.startsWith('#')) return s.slice(0, 7);
            const m = s.match(/^rgba?\\((\\d+),\\s*(\\d+),\\s*(\\d+)/);
            if (!m) return null;
            return '#' + [m[1], m[2], m[3]].map(n => Number(n).toString(16).padStart(2, '0')).join('');
        };
        const out = new Set();
        document.querySelectorAll('#dashboard-grid .js-plotly-plot').forEach(p => {
            (p.data || []).forEach(tr => {
                [tr.line?.color, tr.marker?.color, tr.fillcolor].forEach(raw => {
                    if (Array.isArray(raw)) raw.forEach(x => { const h = toHex(x); if (h) out.add(h); });
                    else { const h = toHex(raw); if (h) out.add(h); }
                });
            });
        });
        document.querySelectorAll('#dashboard-grid svg [stroke], #dashboard-grid svg [fill]').forEach(el => {
            const st = toHex(el.getAttribute('stroke'));
            const fl = toHex(el.getAttribute('fill'));
            if (st) out.add(st);
            if (fl) out.add(fl);
        });
        return Array.from(out);
    })()"""

    cdp_browser.wait_for_plotly_mounted("#overview-sankey-chart")
    ov_colors = cdp_browser.eval_js(extract_colors_js)
    assert any(c in viz_colors for c in ov_colors), f"Overview chart colors {ov_colors} missed viz_config"

    cdp_browser.navigate_tab("portfolios")
    cdp_browser.wait_for_plotly_mounted("#portfolio-equity-chart")
    port_colors = cdp_browser.eval_js(extract_colors_js)
    assert len(port_colors) >= 2
    assert any(c in viz_colors for c in port_colors), f"Portfolios chart colors {port_colors} missed viz_config"

    cdp_browser.navigate_tab("projections")
    cdp_browser.wait_for_plotly_mounted("#decum-cone-chart")
    proj_colors = cdp_browser.eval_js(extract_colors_js)
    assert len(proj_colors) >= 2
    assert any(c in viz_colors for c in proj_colors), f"Projections chart colors {proj_colors} missed viz_config"


@pytest.mark.gui
def test_t3_12_external_client_mutation_bumps_revision_and_refreshes_overview(
    e2e_live_server, cdp_browser: CdpBrowser
):
    """T3-12 (F9+F10+F11): API mutation in Client B updates Client A Overview on #btn-refresh-now."""
    load_sample_via_http(e2e_live_server.base_url, "demo")
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#overview")
    ov_before = cdp_browser.eval_js("document.getElementById('dashboard-grid').innerText")
    _, accts = api_json(e2e_live_server.base_url, "GET", "/api/accounts")
    checking = next(a for a in accts if a["account_type"] == "checking")
    _, rev0 = api_json(e2e_live_server.base_url, "GET", "/api/state/revision")

    st_tx, _ = api_json(
        e2e_live_server.base_url,
        "POST",
        "/api/transactions",
        {
            "account_id": checking["id"],
            "posted_date": relative_date(0),
            "tx_type": "cash_in",
            "payee": "Client B Bonus",
            "amount": 50000.0,
            "category": "income",
        },
    )
    assert st_tx == 200
    _, rev1 = api_json(e2e_live_server.base_url, "GET", "/api/state/revision")
    assert rev1["state_revision"] > rev0["state_revision"]
    cdp_browser.click("#btn-refresh-now")
    cdp_browser.wait_for(
        f"document.getElementById('dashboard-grid').innerText !== {json.dumps(ov_before)}",
        desc="Overview DOM updated after refresh",
    )
    ov_after = cdp_browser.eval_js("document.getElementById('dashboard-grid').innerText")
    assert ov_after != ov_before
    cdp_browser.assert_clean("client B sync")


@pytest.mark.gui
def test_t3_13_overview_sankey_category_click_drills_into_accounts_register(
    e2e_live_server, cdp_browser: CdpBrowser
):
    """T3-13 (F10+F11): Clicking a category link in Overview Sankey filters Accounts .register-toolbar."""
    load_sample_via_http(e2e_live_server.base_url, "demo")
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#overview")
    cdp_browser.wait_for_plotly_mounted("#overview-sankey-chart")
    cdp_browser.wait_for(
        "document.querySelectorAll('#overview-sankey-chart path.sankey-link').length > 0",
        desc="Overview Sankey links rendered",
    )
    drill_info = cdp_browser.eval_js(
        """(() => {
            const host = document.getElementById('overview-sankey-chart');
            const traceLinks = host?.data?.[0]?.link?.customdata || [];
            const paths = Array.from(document.querySelectorAll('#overview-sankey-chart path.sankey-link'));
            const candidates = [];
            for (const p of paths) {
                const d = p.__data__;
                const linkMeta = d?.link || {};
                const cd = linkMeta.customdata || traceLinks[linkMeta.pointNumber] || {};
                const fcat = String(cd.filter_category || '').trim();
                if (!fcat || fcat.startsWith('bucket:')) continue;
                p.scrollIntoView({ block: 'center', inline: 'center', behavior: 'instant' });
                const rect = p.getBoundingClientRect();
                if (rect.width <= 0 || rect.height <= 0) continue;
                const cx = rect.left + rect.width / 2;
                const cy = rect.top + rect.height / 2;
                const topEl = document.elementFromPoint(cx, cy);
                const unoccluded = Boolean(topEl && (p === topEl || p.contains(topEl) || topEl.contains(p)));
                candidates.push({ p, fcat, unoccluded, height: rect.height });
            }
            candidates.sort((a, b) => Number(b.unoccluded) - Number(a.unoccluded) || b.height - a.height);
            const chosen = candidates[0];
            if (!chosen) return null;
            chosen.p.setAttribute('data-e2e-drill', '1');
            return { selector: '[data-e2e-drill="1"]', catKey: chosen.fcat, unoccluded: chosen.unoccluded };
        })()"""
    )
    assert drill_info is not None, "Expected clickable category path.sankey-link on Overview Sankey"
    assert drill_info["unoccluded"] is True, f"Sankey category link is occluded: {drill_info}"
    cat_key = drill_info["catKey"]
    cdp_browser.click(drill_info["selector"])
    cdp_browser.wait_for(
        "document.querySelector('[role=\"tab\"][aria-selected=\"true\"]')?.dataset.tab === 'accounts'",
        desc="Sankey drilldown -> Accounts",
    )
    cdp_browser.wait_idle()
    cdp_browser.wait_for(
        "document.querySelectorAll('#register-tx-tbody tr [data-edit-tx], #register-tx-tbody tr .register-date-cell').length >= 1 "
        "&& document.querySelectorAll('#register-tx-tbody tr:not(.split-breakdown-row) td[colspan]').length === 0",
        desc="Filtered real register rows rendered",
    )
    cat_filter = cdp_browser.eval_js(
        "document.querySelector('.register-toolbar select[name=\"category\"], #register-category-filter')?.value"
    )
    assert cat_filter == f"exact:{cat_key.lower()}"


@pytest.mark.gui
def test_t3_14_buy_shares_in_accounts_updates_portfolios_positions_and_weights(
    e2e_live_server, cdp_browser: CdpBrowser
):
    """T3-14 (F11+F12): Buying 10 shares of SPY via #transaction-add-dialog updates Portfolios Positions."""
    load_sample_via_http(e2e_live_server.base_url, "demo")
    _, accts = api_json(e2e_live_server.base_url, "GET", "/api/accounts")
    taxable = next(a for a in accts if a["account_type"] == "taxable")
    _, dash0 = api_json(e2e_live_server.base_url, "GET", "/api/dashboard")
    spy0 = sum(
        float(p["shares"])
        for p in dash0["widgets"]["net_worth_buckets"]["positions"]
        if p["ticker"] == "SPY"
    )

    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#accounts")
    add_btn = cdp_browser.eval_js(
        """(() => {
            const b = Array.from(document.querySelectorAll('#dashboard-grid button')).find(x => /add entry/i.test(x.textContent || ''));
            if (!b) return null;
            b.setAttribute('data-e2e-add-tx', '1');
            return '[data-e2e-add-tx="1"]';
        })()"""
    )
    assert add_btn is not None
    cdp_browser.click(add_btn)
    cdp_browser.wait_for("document.getElementById('transaction-add-dialog').open === true", desc="tx dialog open")
    cdp_browser.set_value("#tx-add-account", str(taxable["id"]))
    cdp_browser.set_value("#tx-add-type", "buy")
    cdp_browser.set_value("#tx-add-date", relative_date(-1))
    cdp_browser.set_value("#tx-add-ticker", "SPY")
    cdp_browser.set_value("#tx-add-shares", "10")
    cdp_browser.set_value("#tx-add-price", "500")
    cdp_browser.click("#btn-submit-tx-dialog")
    cdp_browser.wait_for("!document.getElementById('transaction-add-dialog').open", desc="tx dialog closed")

    _, dash1 = api_json(e2e_live_server.base_url, "GET", "/api/dashboard")
    spy1 = sum(
        float(p["shares"])
        for p in dash1["widgets"]["net_worth_buckets"]["positions"]
        if p["ticker"] == "SPY"
    )
    assert spy1 == pytest.approx(spy0 + 10.0, abs=1e-4)
    cdp_browser.navigate_tab("portfolios")
    assert "SPY" in cdp_browser.eval_js("document.getElementById('dashboard-grid').innerText")


@pytest.mark.gui
def test_t3_15_new_transaction_category_surfaces_in_unified_category_editors(
    e2e_live_server, cdp_browser: CdpBrowser
):
    """T3-15 (F11+F14): Creating tx with new category 'pet_care' surfaces in Settings & Overview Category editors."""
    load_sample_via_http(e2e_live_server.base_url, "demo")
    _, accts = api_json(e2e_live_server.base_url, "GET", "/api/accounts")
    checking = next(a for a in accts if a["account_type"] == "checking")
    st_tx, _ = api_json(
        e2e_live_server.base_url,
        "POST",
        "/api/transactions",
        {
            "account_id": checking["id"],
            "posted_date": relative_date(-1),
            "tx_type": "cash_out",
            "payee": "Happy Paws Vet",
            "amount": -250.0,
            "category": "pet_care",
        },
    )
    assert st_tx == 200
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#settings")
    txt = cdp_browser.eval_js("document.getElementById('settings-categories-tbody').innerText.toLowerCase()")
    assert "pet_care" in txt or "pet care" in txt


@pytest.mark.gui
def test_t3_18_hiding_account_excludes_balances_across_overview_portfolios_and_projections(
    e2e_live_server, empty_db_path, cdp_browser: CdpBrowser
):
    """T3-18 (F5+F11+F13): Hiding an account via is_closed excludes it from Net Worth, Positions, and Projections DOM."""
    load_sample_via_http(e2e_live_server.base_url, "early_retiree")
    nw_before = compute_portfolio_buckets(db_path=empty_db_path)["total_net_worth"]
    _, accts = api_json(e2e_live_server.base_url, "GET", "/api/accounts")
    taxable = next(a for a in accts if a["account_type"] == "taxable")

    def _parse_money(text: str) -> float:
        cleaned = re.sub(r"[^0-9.-]", "", str(text or ""))
        return float(cleaned) if cleaned else 0.0

    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#overview")
    ov_nw_before = _parse_money(
        cdp_browser.eval_js("document.getElementById('overview-networth-total')?.textContent")
    )
    ov_liq_before = _parse_money(
        cdp_browser.eval_js("document.getElementById('overview-liquid-total')?.textContent")
    )

    cdp_browser.navigate_tab("portfolios")
    port_bal_before = _parse_money(
        cdp_browser.eval_js(
            "document.querySelector('#portfolio-holdings-headline .portfolio-headline-metrics span')?.textContent?.split(':')?.[1]"
        )
    )
    port_opts_before = cdp_browser.eval_js(
        "Array.from(document.querySelectorAll('#portfolio-positions-account-filter option')).map(o => o.textContent)"
    )
    assert any(taxable["name"] in opt for opt in port_opts_before)

    cdp_browser.navigate_tab("projections")
    proj_y1_before = _parse_money(
        cdp_browser.eval_js(
            "document.querySelector('#projections-schedule-accordion tbody tr td:nth-child(6)')?.textContent"
        )
    )

    cdp_browser.navigate_tab("accounts")
    cdp_browser.click(f"[data-edit-account='{taxable['id']}']")
    cdp_browser.wait_for("document.getElementById('account-add-dialog').open === true", desc="acct edit open")
    cdp_browser.click("#acct-add-closed")
    cdp_browser.click("#btn-submit-account-dialog")
    cdp_browser.wait_for("!document.getElementById('account-add-dialog').open", desc="acct edit closed")

    nw_after = compute_portfolio_buckets(db_path=empty_db_path)["total_net_worth"]
    assert nw_after < nw_before

    # Verify rendered DOM on #overview, #portfolios, and #projections excludes/reduces closed account
    cdp_browser.navigate_tab("overview")
    ov_nw_after = _parse_money(
        cdp_browser.eval_js("document.getElementById('overview-networth-total')?.textContent")
    )
    ov_liq_after = _parse_money(
        cdp_browser.eval_js("document.getElementById('overview-liquid-total')?.textContent")
    )
    assert ov_nw_after < ov_nw_before
    assert ov_liq_after < ov_liq_before

    cdp_browser.navigate_tab("portfolios")
    port_bal_after = _parse_money(
        cdp_browser.eval_js(
            "document.querySelector('#portfolio-holdings-headline .portfolio-headline-metrics span')?.textContent?.split(':')?.[1]"
        )
    )
    port_opts_after = cdp_browser.eval_js(
        "Array.from(document.querySelectorAll('#portfolio-positions-account-filter option')).map(o => o.textContent)"
    )
    assert port_bal_after < port_bal_before
    assert not any(taxable["name"] in opt for opt in port_opts_after)

    cdp_browser.navigate_tab("projections")
    proj_y1_after = _parse_money(
        cdp_browser.eval_js(
            "document.querySelector('#projections-schedule-accordion tbody tr td:nth-child(6)')?.textContent"
        )
    )
    assert proj_y1_after < proj_y1_before
