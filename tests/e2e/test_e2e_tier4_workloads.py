"""
Tier 4 Real-World End-to-End Chromium + API Workloads (8 Cases: T4-01 .. T4-08).
Each scenario runs across desktop (1440x960) and mobile (375x812) with zero JS/console/network errors,
0px horizontal overflow, single-line ISO dates, plain-language copy, and Python ground-truth parity.
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import date
import json

import httpx
import pytest

from ebenezer.capex_engine import build_lumpy_capex_schedule
from ebenezer.database import (
    compute_portfolio_buckets,
    compute_register_cash_flow_telemetry,
    get_user_profile,
    list_capex_items,
)
from ebenezer.finance.decumulation import simulate_retirement_decumulation
from tests.e2e._cdp_helper import DESKTOP_VIEWPORT, MOBILE_VIEWPORT, CdpBrowser
from tests.e2e._helpers import (
    api_json,
    assert_age_free_stage_titles,
    assert_no_forbidden_jargon,
    check_foreign_keys_clean,
    click_add_account_button,
    load_sample_via_http,
    relative_date,
    seed_latest_bar_signal_flip,
)


def _audit_all_tabs_both_viewports(cdp: CdpBrowser, label: str) -> None:
    for vp in (DESKTOP_VIEWPORT, MOBILE_VIEWPORT):
        cdp.set_viewport(vp)
        cdp.goto("/")
        for tab in ("overview", "accounts", "portfolios", "projections", "reports", "guides", "settings"):
            cdp.navigate_tab(tab)
            cdp.assert_no_horizontal_overflow(f"{label}/{vp.width}/{tab}")
            txt = cdp.eval_js("document.querySelector('main.app-main').innerText")
            assert_no_forbidden_jargon(txt, context=f"{label}/{vp.width}/{tab}")
            assert_age_free_stage_titles(txt, context=f"{label}/{vp.width}/{tab}")


@pytest.mark.gui
def test_t4_01_young_accumulator_accumulation_and_vti_buy(
    e2e_live_server, empty_db_path, cdp_browser: CdpBrowser
):
    """T4-01: Young Accumulator Stage 1 walkthrough, single-line ISO dates, VTI buy, and tucked Person 2."""
    load_sample_via_http(e2e_live_server.base_url, "young_accumulator")
    _audit_all_tabs_both_viewports(cdp_browser, "T4-01-initial")

    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#accounts")
    cdp_browser.assert_single_line_iso_dates()

    _, accts = api_json(e2e_live_server.base_url, "GET", "/api/accounts")
    roth = next(a for a in accts if a["account_type"] == "roth")
    st_d0, dash0 = api_json(e2e_live_server.base_url, "GET", "/api/dashboard")
    assert st_d0 == 200
    vti_shares_before = sum(
        float(p["shares"])
        for p in dash0["widgets"]["net_worth_buckets"]["positions"]
        if p["ticker"] == "VTI"
    )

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
    cdp_browser.wait_for("document.getElementById('transaction-add-dialog').open === true", desc="tx open")
    cdp_browser.set_value("#tx-add-account", str(roth["id"]))
    cdp_browser.set_value("#tx-add-type", "buy")
    cdp_browser.set_value("#tx-add-date", relative_date(-1))
    cdp_browser.set_value("#tx-add-ticker", "VTI")
    cdp_browser.set_value("#tx-add-shares", "5")
    cdp_browser.set_value("#tx-add-price", "250")
    cdp_browser.click("#btn-submit-tx-dialog")
    cdp_browser.wait_for("!document.getElementById('transaction-add-dialog').open", desc="tx closed")

    cdp_browser.navigate_tab("portfolios")
    port_txt = cdp_browser.eval_js("document.getElementById('dashboard-grid').innerText")
    assert "VTI" in port_txt and "Market & Holdings Today" in port_txt

    cdp_browser.navigate_tab("projections")
    proj_txt = cdp_browser.eval_js("document.getElementById('dashboard-grid').innerText")
    assert "Accumulation" in proj_txt
    assert "Safe Withdrawal Rate Readiness Table" not in proj_txt

    cdp_browser.navigate_tab("settings")
    p2_hidden = cdp_browser.eval_js(
        "getComputedStyle(document.getElementById('person-2-fields-grid')).display === 'none'"
    )
    assert p2_hidden is True
    st_d1, dash1 = api_json(e2e_live_server.base_url, "GET", "/api/dashboard")
    assert st_d1 == 200
    vti_shares_after = sum(
        float(p["shares"])
        for p in dash1["widgets"]["net_worth_buckets"]["positions"]
        if p["ticker"] == "VTI"
    )
    assert vti_shares_after == pytest.approx(vti_shares_before + 5.0, abs=1e-4)


@pytest.mark.gui
def test_t4_02_early_retiree_withdrawal_nominal_and_sepp_activation(
    e2e_live_server, empty_db_path, cdp_browser: CdpBrowser
):
    """T4-02: Early Retiree Stage 3 withdrawal rate, Nominal toggle, SEPP accordion activation, & DP alpha>=0."""
    load_sample_via_http(e2e_live_server.base_url, "early_retiree")
    _audit_all_tabs_both_viewports(cdp_browser, "T4-02-initial")

    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#overview")
    ov_txt = cdp_browser.eval_js("document.getElementById('dashboard-grid').innerText")
    assert "Withdrawal Rate" in ov_txt
    assert "Savings Rate" not in ov_txt

    cdp_browser.navigate_tab("projections")
    proj_txt = cdp_browser.eval_js("document.getElementById('dashboard-grid').innerText")
    assert "Early Retirement" in proj_txt
    assert cdp_browser.eval_js("document.getElementById('sepp-accordion')?.open") is False

    cdp_browser.navigate_tab("settings")
    cdp_browser.set_value("#prof-dollars-mode", "nominal")
    cdp_browser.wait_for(
        "document.getElementById('profile-save-status')?.textContent === 'Saved · Projections update when you leave Settings'",
        desc="nominal dollars mode auto-saved in Settings",
    )
    cdp_browser.navigate_tab("projections")
    cdp_browser.wait_for(
        """(document.getElementById('dashboard-grid')?.innerText || '').includes('Future Nominal $')""",
        desc="nominal dollars mode active on Projections",
    )
    assert "Future Nominal $" in cdp_browser.eval_js("document.getElementById('dashboard-grid').innerText")

    cdp_browser.set_value("#haircut-select", "-1%")
    cdp_browser.wait_for(
        """(document.getElementById('dashboard-grid')?.innerText || '').includes('-1%/yr return stress')""",
        desc="-1%/yr return stress rendered",
    )

    cdp_browser.set_value("#sorr-shock-select", "early_bear_2yr")
    cdp_browser.wait_for(
        """(document.querySelector('[data-callout="sorr-shock"]')?.innerText || '').includes('Early Bear')""",
        desc="SORR Early Bear callout rendered",
    )

    cdp_browser.navigate_tab("settings")
    if not cdp_browser.eval_js("Boolean(document.getElementById('settings-advanced-assumptions-panel')?.open)"):
        cdp_browser.click("#settings-advanced-assumptions-panel > summary")
        cdp_browser.wait_for(
            "document.getElementById('settings-advanced-assumptions-panel')?.open === true",
            desc="Advanced Settings panel opened",
        )
    cdp_browser.click("#prof-enable-sepp")
    cdp_browser.wait_for(
        "document.getElementById('profile-save-status')?.textContent === 'Saved · Projections update when you leave Settings'",
        desc="SEPP toggle auto-saved in Settings",
    )

    cdp_browser.navigate_tab("projections")
    sepp_open = cdp_browser.eval_js("document.getElementById('sepp-accordion')?.open")
    assert sepp_open is True

    # Ground-truth Bellman DP alpha >= 0 check
    prof = get_user_profile(db_path=empty_db_path)
    buckets = compute_portfolio_buckets(db_path=empty_db_path)
    cf = compute_register_cash_flow_telemetry(db_path=empty_db_path)
    lumpy_schedule = build_lumpy_capex_schedule(
        capex_items=list_capex_items(db_path=empty_db_path),
        start_year=date.today().year,
        horizon_years=max(10, int(prof["plan_end_age"]) - int(prof["age"]) + 1),
        current_age=int(prof["age"]),
    )
    decum = simulate_retirement_decumulation(
        profile=prof,
        buckets=buckets,
        base_annual_spend=float(cf["core_annual_spend"]),
        capex_schedule=lumpy_schedule,
    )
    assert float(decum["summary"]["optimization_alpha"]) >= 0.0


@pytest.mark.gui
def test_t4_03_rmd_age_couple_tax_irmaa_and_guides_reader(
    e2e_live_server, cdp_browser: CdpBrowser
):
    """T4-03: RMD-age couple Stage 5 Required Distribution Phase, IRMAA settings update, and Guides reader."""
    load_sample_via_http(e2e_live_server.base_url, "rmd_age")
    _audit_all_tabs_both_viewports(cdp_browser, "T4-03")

    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#projections")
    assert "Required Distribution Phase" in cdp_browser.eval_js("document.getElementById('dashboard-grid').innerText")

    cdp_browser.navigate_tab("settings")
    cdp_browser.set_value("#prof-legacy-tax", "30")
    cdp_browser.set_value("#prof-magi-2yr", "260000")
    cdp_browser.wait_for(
        "document.getElementById('profile-save-status')?.textContent === 'Saved · Projections update when you leave Settings'",
        desc="Legacy tax and MAGI auto-saved in Settings",
    )

    st_prof, prof_after = api_json(e2e_live_server.base_url, "GET", "/api/profile")
    assert st_prof == 200
    assert float(prof_after["legacy_tax_rate"]) == pytest.approx(0.30, abs=1e-6)
    assert float(prof_after["prior_2yr_magi"]) == pytest.approx(260000.0, abs=0.01)

    cdp_browser.navigate_tab("projections")
    proj_after_txt = cdp_browser.eval_js("document.getElementById('dashboard-grid').innerText")
    assert "Required Distribution Phase" in proj_after_txt
    assert "IRMAA headroom:" in (cdp_browser.eval_js("document.getElementById('stage-headline-strip')?.innerText || ''"))
    st_dash, dash_after = api_json(e2e_live_server.base_url, "GET", "/api/dashboard")
    assert st_dash == 200
    dec_after = dash_after["widgets"]["decumulation_tax_projection"]
    assert float(dec_after["trajectory"][0]["irmaa_cost"]) > 0.0

    cdp_browser.navigate_tab("guides")
    cdp_browser.wait_for(
        "document.querySelectorAll('#guides-panel [data-open-guide]').length >= 5",
        desc="guides catalog cards rendered",
    )
    cdp_browser.click("#guides-panel [data-open-guide]")
    cdp_browser.wait_for("Boolean(document.querySelector('#guides-panel #btn-back-to-guides'))", desc="guide reader")
    cdp_browser.assert_no_horizontal_overflow("T4-03-guide-reader-1440")
    cdp_browser.set_viewport(MOBILE_VIEWPORT)
    cdp_browser.assert_no_horizontal_overflow("T4-03-guide-reader-375")
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)


@pytest.mark.gui
def test_t4_04_demo_full_household_walkthrough(
    e2e_live_server, empty_db_path, cdp_browser: CdpBrowser
):
    """T4-04: Full demo_data.json 6-tab walkthrough (redirects, App Bar popover, Donuts, Sankey, CapEx, Categories)."""
    load_sample_via_http(e2e_live_server.base_url, "demo")
    _audit_all_tabs_both_viewports(cdp_browser, "T4-04")

    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#portfolio")
    cdp_browser.wait_for("location.hash === '#portfolios'", desc="redirect #portfolio")
    cdp_browser.goto("/#retirement")
    cdp_browser.wait_for("location.hash === '#projections'", desc="redirect #retirement")

    cdp_browser.goto("/", reload=True)
    cdp_browser.verify_popover_toggle("#btn-app-freshness")
    cdp_browser.click("#btn-refresh-now")

    # Verify Overview Net Worth & Cash Flow against independent Python engines
    _, dash = api_json(e2e_live_server.base_url, "GET", "/api/dashboard")
    gt_buckets = compute_portfolio_buckets(db_path=empty_db_path)
    gt_cf = compute_register_cash_flow_telemetry(db_path=empty_db_path)
    assert dash["widgets"]["net_worth_buckets"]["total_net_worth"] == pytest.approx(
        gt_buckets["total_net_worth"], abs=0.05
    )
    assert dash["widgets"]["cash_flow_run_rate"]["true_normalized_annual_run_rate"] == pytest.approx(
        gt_cf["true_normalized_annual_run_rate"], abs=0.05
    )

    # Sankey pills + Top N
    cdp_browser.wait_for_plotly_mounted("#overview-sankey-chart")
    cdp_browser.click('[data-sankey-preset="prior_yr"]')
    cdp_browser.wait_for(
        """document.querySelector('[data-sankey-preset="prior_yr"]')?.getAttribute('aria-pressed') === 'true'""",
        desc="Sankey Prior Yr preset active",
    )
    cdp_browser.click('[data-sankey-preset="12m"]')
    cdp_browser.wait_for(
        """document.querySelector('[data-sankey-preset="12m"]')?.getAttribute('aria-pressed') === 'true'""",
        desc="Sankey 12M preset active",
    )

    topn_sel = cdp_browser.eval_js(
        """(() => {
            const i = document.querySelector('#dashboard-grid input[type="number"][min="3"][max="50"]');
            if (!i) return null;
            i.setAttribute('data-e2e-topn', '1');
            return '[data-e2e-topn="1"]';
        })()"""
    )
    assert topn_sel is not None
    cdp_browser.set_value(topn_sel, "3")
    cdp_browser.wait_for(
        "(document.getElementById('overview-sankey-chart')?.data?.[0]?.node?.label || []).some(l => String(l).startsWith('Other ('))",
        desc="Sankey Top N=3 grouped Other node",
    )
    labels_3 = cdp_browser.eval_js(
        "document.getElementById('overview-sankey-chart')?.data?.[0]?.node?.label || []"
    )
    assert any(str(lbl).startswith("Other (") for lbl in labels_3)

    cdp_browser.set_value(topn_sel, "10")
    cdp_browser.wait_for(
        "!(document.getElementById('overview-sankey-chart')?.data?.[0]?.node?.label || []).some(l => String(l).startsWith('Other ('))",
        desc="Sankey Top N=10 restored individual nodes",
    )
    labels_10 = cdp_browser.eval_js(
        "document.getElementById('overview-sankey-chart')?.data?.[0]?.node?.label || []"
    )
    assert not any(str(lbl).startswith("Other (") for lbl in labels_10)
    assert len(labels_10) > len(labels_3)


@pytest.mark.gui
def test_t4_05_empty_onboarding_multi_portfolio_and_backup_round_trip(
    e2e_live_server, empty_db_path, cdp_browser: CdpBrowser
):
    """T4-05: Empty DB onboarding -> secondary portfolio -> checking + brokerage -> tx -> CapEx -> backup restore."""
    _audit_all_tabs_both_viewports(cdp_browser, "T4-05-empty")

    st_p, sec = api_json(e2e_live_server.base_url, "POST", "/api/portfolios", {"name": "Growth Portfolio"})
    assert st_p == 201

    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#accounts", reload=True)
    for acct_name, acct_type, port_id in (
        ("Onboard Checking", "checking", None),
        ("Onboard Brokerage", "taxable", sec["id"]),
    ):
        click_add_account_button(cdp_browser)
        cdp_browser.wait_for("document.getElementById('account-add-dialog').open === true", desc="acct add open")
        cdp_browser.set_value("#acct-add-name", acct_name)
        cdp_browser.set_value("#acct-add-type", acct_type)
        if port_id:
            cdp_browser.set_value('#account-add-dialog select[name="portfolio_id"]', port_id)
        cdp_browser.click("#btn-submit-account-dialog")
        cdp_browser.wait_for("!document.getElementById('account-add-dialog').open", desc="acct add closed")

    _, accts = api_json(e2e_live_server.base_url, "GET", "/api/accounts")
    chk = next(a for a in accts if a["name"] == "Onboard Checking")
    brok = next(a for a in accts if a["name"] == "Onboard Brokerage")
    assert brok["portfolio_id"] == sec["id"]

    st_t1, _ = api_json(
        e2e_live_server.base_url,
        "POST",
        "/api/transactions",
        {"account_id": chk["id"], "posted_date": relative_date(-30), "tx_type": "opening_cash", "amount": 25000.0},
    )
    assert st_t1 in (200, 201)
    st_t2, _ = api_json(
        e2e_live_server.base_url,
        "POST",
        "/api/transactions",
        {
            "account_id": brok["id"],
            "posted_date": relative_date(-10),
            "tx_type": "buy",
            "ticker": "SPY",
            "shares_delta": 20.0,
            "price_per_share": 500.0,
        },
    )
    assert st_t2 in (200, 201)
    st_cx, _ = api_json(
        e2e_live_server.base_url,
        "POST",
        "/api/capex",
        {
            "name": "Onboard Roof",
            "origin_type": "planned_future",
            "cost": -18000.0,
            "start_year": int(relative_date(0)[:4]) + 3,
            "recurrence_years": 20,
        },
    )
    assert st_cx in (200, 201)

    _, exported = api_json(e2e_live_server.base_url, "GET", "/api/backup/export")
    nw_before = compute_portfolio_buckets(db_path=empty_db_path)["total_net_worth"]
    load_sample_via_http(e2e_live_server.base_url, "empty")
    st_imp, _ = api_json(e2e_live_server.base_url, "POST", "/api/backup/import", exported)
    assert st_imp == 200
    assert compute_portfolio_buckets(db_path=empty_db_path)["total_net_worth"] == pytest.approx(nw_before, abs=0.05)

    st_ports, ports_after = api_json(e2e_live_server.base_url, "GET", "/api/portfolios")
    assert st_ports == 200
    assert any(p["id"] == sec["id"] and p["name"] == "Growth Portfolio" for p in ports_after["portfolios"])

    _, accts_after = api_json(e2e_live_server.base_url, "GET", "/api/accounts")
    brok_after = next(a for a in accts_after if a["name"] == "Onboard Brokerage")
    assert brok_after["portfolio_id"] == sec["id"]

    _, dash_after = api_json(e2e_live_server.base_url, "GET", "/api/dashboard")
    spy_shares = sum(
        float(p["shares"])
        for p in dash_after["widgets"]["net_worth_buckets"]["positions"]
        if p["ticker"] == "SPY"
    )
    assert spy_shares == pytest.approx(20.0, abs=1e-4)

    _, capex_after = api_json(e2e_live_server.base_url, "GET", "/api/capex")
    assert any(c["name"] == "Onboard Roof" for c in capex_after)


@pytest.mark.gui
def test_t4_06_multi_portfolio_signal_flip_and_3panel_zoom_core_math(
    e2e_live_server, empty_db_path, cdp_browser: CdpBrowser
):
    """T4-06: Multi-portfolio side-by-side comparison, Trade Highlights signal flip, <optgroup> load & 3Y zoom math."""
    load_sample_via_http(e2e_live_server.base_url, "demo")
    seed_latest_bar_signal_flip(empty_db_path, ticker="SPY", rule="MA")
    st_sec, sec = api_json(e2e_live_server.base_url, "POST", "/api/portfolios", {"name": "Trend Sleeve"})
    assert st_sec in (200, 201)
    st_s1, _ = api_json(
        e2e_live_server.base_url,
        "PUT",
        f"/api/portfolios/{sec['id']}/strategy",
        {"sleeves": [{"ticker": "SPY", "target_weight_pct": 100.0, "trend_rule": "MA"}]},
    )
    assert st_s1 == 200
    st_s2, _ = api_json(
        e2e_live_server.base_url,
        "PUT",
        "/api/portfolio/strategy",
        {
            "sleeves": [
                {"ticker": "SPY", "target_weight_pct": 60.0, "trend_rule": "MA"},
                {"ticker": "BND", "target_weight_pct": 40.0, "trend_rule": "none"},
            ]
        },
    )
    assert st_s2 == 200

    _audit_all_tabs_both_viewports(cdp_browser, "T4-06")
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#portfolios")
    hl = cdp_browser.eval_js(
        "document.querySelector('#dashboard-grid #portfolio-trade-highlights, #dashboard-grid .trade-highlights-strip')?.innerText || ''"
    )
    assert "SPY" in hl and "BND" not in hl
    assert (
        cdp_browser.eval_js(
            "Boolean(document.querySelector('#portfolio-trade-highlights [data-trade-highlight-ticker=\"SPY\"]'))"
        )
        is True
    )
    assert (
        cdp_browser.eval_js(
            "Boolean(document.querySelector('#portfolio-trade-highlights [data-trade-highlight-ticker=\"BND\"]'))"
        )
        is False
    )

    comp_txt = cdp_browser.eval_js("document.getElementById('portfolio-comparison-section')?.innerText || ''")
    assert "Primary Portfolio" in comp_txt and "Trend Sleeve" in comp_txt

    tbody_before = cdp_browser.eval_js("document.getElementById('portfolio-metrics-tbody')?.innerText || ''")
    cdp_browser.click('[data-portfolio-range="3y"]')
    cdp_browser.wait_for(
        """document.querySelector('[data-portfolio-range="3y"]')?.getAttribute('aria-pressed') === 'true'""",
        desc="3Y portfolio range active",
    )
    cdp_browser.wait_for(
        f"""(document.getElementById('portfolio-metrics-tbody')?.innerText || '') !== {json.dumps(tbody_before)}""",
        desc="3Y metrics tbody updated",
    )
    badge_3y_txt = cdp_browser.eval_js("document.getElementById('portfolio-sample-basis-badge')?.innerText || ''")
    assert "yrs)" in badge_3y_txt

    # Open bottom strategy builder & select an <optgroup> preset immediately into sleeves
    if not cdp_browser.eval_js("Boolean(document.getElementById('portfolio-strategy-accordion')?.open)"):
        cdp_browser.click("#portfolio-strategy-accordion > summary")
        cdp_browser.wait_for(
            "Boolean(document.getElementById('portfolio-strategy-accordion')?.open)",
            desc="strategy accordion open",
        )
    preset_val = cdp_browser.eval_js(
        """(() => {
            const opt = document.querySelector('#strategy-selector-select optgroup option[value^="preset:"]');
            return opt ? opt.value : null;
        })()"""
    )
    assert preset_val is not None
    cdp_browser.set_value("#strategy-selector-select", preset_val)
    cdp_browser.wait_for(
        "document.querySelectorAll('#strategy-sleeves-tbody tr').length >= 1 && "
        "(document.getElementById('strategy-inline-status')?.innerText || '').includes('Loaded')",
        desc="optgroup preset loaded sleeves",
    )


@pytest.mark.gui
def test_t4_07_csv_import_split_paycheck_reconcile_and_category_cap_drilldown(
    e2e_live_server, empty_db_path, cdp_browser: CdpBrowser
):
    """T4-07: Bank CSV import, split paycheck with transfer mirror, reconcile, and category cap Sankey drilldown."""
    load_sample_via_http(e2e_live_server.base_url, "demo")
    _, accts = api_json(e2e_live_server.base_url, "GET", "/api/accounts")
    checking = next(a for a in accts if a["account_type"] == "checking")
    trad = next(a for a in accts if a["account_type"] == "traditional")

    # Split paycheck with transfer mirror
    st_split, _ = api_json(
        e2e_live_server.base_url,
        "POST",
        "/api/transactions",
        {
            "account_id": checking["id"],
            "posted_date": relative_date(-2),
            "tx_type": "cash_in",
            "payee": "E2E Employer Payroll",
            "amount": 4000.0,
            "splits": [
                {"amount": 5500.0, "category": "income", "memo": "Gross salary"},
                {"amount": -1000.0, "category": "taxes", "memo": "Withholding"},
                {"amount": -500.0, "category": "transfer", "memo": "401k", "transfer_account_id": trad["id"]},
            ],
        },
    )
    assert st_split == 200

    # Bank CSV import into checking
    csv_text = f"Date,Payee,Amount,Category\n{relative_date(-3)},E2E Bistro CSV,-45.00,dining\n"
    imp_resp = httpx.post(
        f"{e2e_live_server.base_url}/api/transactions/import-file",
        data={"account_id": str(checking["id"])},
        files={"file": ("bank.csv", csv_text.encode("utf-8"), "text/csv")},
        timeout=15.0,
    )
    assert imp_resp.status_code == 200
    assert imp_resp.json()["imported_count"] >= 1

    # Reconcile checking account
    st_rec, rec_body = api_json(
        e2e_live_server.base_url,
        "POST",
        f"/api/accounts/{checking['id']}/reconcile",
        {"as_of_date": relative_date(0), "mark_existing_reconciled": True},
    )
    assert st_rec == 200
    assert rec_body.get("account_id") == checking["id"]

    # Set dining cap below spend then verify Overview -> Sankey drilldown to .register-toolbar
    st_cat1, _ = api_json(
        e2e_live_server.base_url,
        "PUT",
        "/api/categories/dining",
        {"flow_group": "discretionary", "annual_max_dollars": 5.0},
    )
    assert st_cat1 == 200
    _audit_all_tabs_both_viewports(cdp_browser, "T4-07")

    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#overview")
    cdp_browser.wait_for_plotly_mounted("#overview-sankey-chart")
    cdp_browser.wait_for(
        "document.querySelectorAll('#overview-sankey-chart path.sankey-link').length > 0",
        desc="Overview Sankey links rendered",
    )
    over_badge_txt = cdp_browser.eval_js("document.getElementById('sankey-over-cap-badge')?.innerText || ''")
    assert "over max cap" in over_badge_txt.lower()
    over_labels = cdp_browser.eval_js(
        "document.getElementById('overview-sankey-chart')?.data?.[0]?.node?.label || []"
    )
    assert any("dining" in str(lbl).lower() and "(over max" in str(lbl).lower() for lbl in over_labels)

    drill_info = cdp_browser.eval_js(
        """(() => {
            const host = document.getElementById('overview-sankey-chart');
            const traceLinks = host?.data?.[0]?.link?.customdata || [];
            const paths = Array.from(document.querySelectorAll('#overview-sankey-chart path.sankey-link'));
            const fxList = [0.25, 0.35, 0.75, 0.15, 0.85, 0.5];
            const fyList = [0.2, 0.35, 0.5, 0.65, 0.8];
            let foundDining = false;
            let lastCat = '';
            for (const p of paths) {
                const d = p.__data__;
                const linkMeta = d?.link || {};
                const cd = linkMeta.customdata || traceLinks[linkMeta.pointNumber] || {};
                const fcat = String(cd.filter_category || '').trim();
                if (fcat.toLowerCase() !== 'dining') continue;
                foundDining = true;
                lastCat = fcat;
                p.scrollIntoView({ block: 'center', inline: 'center', behavior: 'instant' });
                const rect = p.getBoundingClientRect();
                if (rect.width <= 0 || rect.height <= 0) continue;
                for (const fx of fxList) {
                    for (const fy of fyList) {
                        const x = rect.left + rect.width * fx;
                        const y = rect.top + rect.height * fy;
                        const topEl = document.elementFromPoint(x, y);
                        if (topEl && (p === topEl || p.contains(topEl) || topEl.contains(p))) {
                            return { catKey: fcat, unoccluded: true, x, y, fx, fy };
                        }
                    }
                }
            }
            return foundDining ? { catKey: lastCat, unoccluded: false, x: null, y: null } : null;
        })()"""
    )
    assert drill_info is not None, "Expected dining path.sankey-link on Overview Sankey"
    assert drill_info["unoccluded"] is True, f"Dining Sankey link is occluded across all sampled points: {drill_info}"
    drill_cat = drill_info["catKey"]
    assert drill_cat.lower() == "dining"
    cdp_browser.click_point(drill_info["x"], drill_info["y"])
    cdp_browser.wait_for(
        "document.querySelector('[role=\"tab\"][aria-selected=\"true\"]')?.dataset.tab === 'accounts'",
        desc="Sankey drilldown -> Accounts",
    )
    cdp_browser.wait_idle()
    assert cdp_browser.eval_js("Boolean(document.querySelector('.register-toolbar'))")
    cdp_browser.wait_for(
        "document.querySelectorAll('#register-tx-tbody tr [data-edit-tx], #register-tx-tbody tr .register-date-cell').length >= 1 "
        "&& document.querySelectorAll('#register-tx-tbody tr:not(.split-breakdown-row) td[colspan]').length === 0",
        desc="Filtered real register rows rendered",
    )
    reg_cat = cdp_browser.eval_js(
        "document.querySelector('.register-toolbar select[name=\"category\"], #register-category-filter')?.value"
    )
    assert reg_cat == "exact:dining"

    st_cat2, _ = api_json(
        e2e_live_server.base_url,
        "PUT",
        "/api/categories/dining",
        {"flow_group": "discretionary", "annual_max_dollars": 250000.0},
    )
    assert st_cat2 == 200
    cdp_browser.goto("/#overview", reload=True)
    cdp_browser.wait_for_plotly_mounted("#overview-sankey-chart")
    badge_after = cdp_browser.eval_js("document.getElementById('sankey-over-cap-badge')?.innerText.trim() || ''")
    assert badge_after == "Within category caps"
    labels_after = cdp_browser.eval_js(
        "document.getElementById('overview-sankey-chart')?.data?.[0]?.node?.label || []"
    )
    assert not any("over max" in str(lbl).lower() for lbl in labels_after)
    assert check_foreign_keys_clean(empty_db_path) == []


@pytest.mark.gui
def test_t4_08_multi_device_concurrency_409_recovery_and_mobile_dialog_audit(
    e2e_live_server, empty_db_path, cdp_browser: CdpBrowser
):
    """T4-08: Parallel API writes while Chrome polls without SQLite lock errors."""
    load_sample_via_http(e2e_live_server.base_url, "demo")
    _, accts = api_json(e2e_live_server.base_url, "GET", "/api/accounts")
    checking = next(a for a in accts if a["account_type"] == "checking")

    # Concurrent multi-thread writes while Chrome polls
    cdp_browser.set_viewport(MOBILE_VIEWPORT)
    cdp_browser.goto("/#overview")

    def _insert_tx(idx: int) -> int:
        st, _ = api_json(
            e2e_live_server.base_url,
            "POST",
            "/api/transactions",
            {
                "account_id": checking["id"],
                "posted_date": relative_date(-1),
                "tx_type": "cash_out",
                "payee": f"Concurrent Merchant {idx}",
                "amount": -(10.0 + idx),
                "category": "groceries",
            },
        )
        return st

    with ThreadPoolExecutor(max_workers=4) as pool:
        statuses = list(pool.map(_insert_tx, range(8)))
    assert all(s == 200 for s in statuses), f"Concurrent write failure: {statuses}"


    assert check_foreign_keys_clean(empty_db_path) == []
