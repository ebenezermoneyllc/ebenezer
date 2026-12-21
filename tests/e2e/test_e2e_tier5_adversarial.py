"""
Tier 5 Adversarial E2E Suite (13 Cases: T5-01 .. T5-13).
Covers Challenger 1 frontend/CDP edge cases (`T5-01..T5-06`) and
Challenger 2 backend/concurrency/math adversarial cases (`T5-07..T5-13`).
"""

from concurrent.futures import ThreadPoolExecutor
import json

import pytest

from sample_fixtures import fixture_path, shift_sample_dates
from ebenezer.config import PRIMARY_PORTFOLIO_ID
from ebenezer.database import (
    compute_portfolio_buckets,
    create_account,
    create_capex_item,
    create_portfolio,
    create_transaction,
    get_db_connection,
    get_market_strip_quotes,
    list_category_rules,
    replace_portfolio_sleeves,
)
from ebenezer.finance.core import calculate_cagr
from ebenezer.finance.decumulation import evaluate_early_retirement_sorr_scenarios
from ebenezer.finance.portfolio_engine import evaluate_portfolio_vs_alternatives
from ebenezer.market_data import ensure_market_data_seeded
from ebenezer.snapshot_sync import build_complete_dashboard_payload
from tests.e2e._cdp_helper import (
    DESKTOP_VIEWPORT,
    MOBILE_VIEWPORT,
    NARROW_MOBILE_VIEWPORT,
    CdpBrowser,
)
from tests.e2e._helpers import (
    api_json,
    compute_calendar_years,
    load_sample_via_http,
    relative_date,
    seed_latest_bar_signal_flip,
)


# ---------------------------------------------------------------------------
# T5-01 .. T5-06: Frontend & Headless Chromium CDP Adversarial Tests
# ---------------------------------------------------------------------------


@pytest.mark.gui
def test_t5_01_trailing_slash_legacy_hashes(
    e2e_live_server, cdp_browser: CdpBrowser
):
    """T5-01: Cold-load and hashchange trailing-slash legacy hashes normalize cleanly."""
    load_sample_via_http(e2e_live_server.base_url, "demo")
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)

    cdp_browser.goto("/#portfolio/?foo=bar")
    cdp_browser.wait_for("location.hash === '#portfolios'", desc="cold trailing slash #portfolio/ rewrite")
    port_state = cdp_browser.eval_js(
        """({
            tab: document.querySelector('[role="tab"][aria-selected="true"]')?.dataset.tab,
            hash: location.hash,
            hasPortChart: Boolean(document.getElementById('portfolio-equity-chart')),
        })"""
    )
    assert port_state["tab"] == "portfolios"
    assert port_state["hash"] == "#portfolios"
    assert port_state["hasPortChart"] is True

    cdp_browser.eval_js("window.location.hash = '#/retirement/?foo=bar'; true;")
    cdp_browser.wait_for("location.hash === '#projections'", desc="hashchange #/retirement/?foo=bar rewrite")
    cdp_browser.wait_idle()
    proj_state = cdp_browser.eval_js(
        """({
            tab: document.querySelector('[role="tab"][aria-selected="true"]')?.dataset.tab,
            hash: location.hash,
            hasStageStrip: Boolean(document.getElementById('stage-headline-strip')),
        })"""
    )
    assert proj_state["tab"] == "projections"
    assert proj_state["hash"] == "#projections"
    assert proj_state["hasStageStrip"] is True

    cdp_browser.eval_js("window.location.hash = '#/accounts/'; true;")
    cdp_browser.wait_for(
        "document.querySelector('[role=\"tab\"][aria-selected=\"true\"]')?.dataset.tab === 'accounts'",
        desc="hashchange #/accounts/ -> accounts",
    )
    cdp_browser.wait_idle()
    acct_state = cdp_browser.eval_js(
        """({
            tab: document.querySelector('[role="tab"][aria-selected="true"]')?.dataset.tab,
            hasRegister: Boolean(document.getElementById('register-tx-tbody')),
        })"""
    )
    assert acct_state["tab"] == "accounts"
    assert acct_state["hasRegister"] is True


@pytest.mark.gui
def test_t5_02_portfolio_timeframe_pill_and_short_zoom_recovery(
    e2e_live_server, cdp_browser: CdpBrowser
):
    """T5-02: Timeframe pill stays synced across create/delete and <30-bar zoom 400 snaps Plotly x-axis back."""
    load_sample_via_http(e2e_live_server.base_url, "demo")
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#portfolios")

    # Select 3Y timeframe
    cdp_browser.click('[data-portfolio-range="3y"]')
    cdp_browser.wait_for(
        "document.querySelector('[data-portfolio-range=\"3y\"]')?.getAttribute('aria-pressed') === 'true'",
        desc="3Y pill active",
    )
    cdp_browser.wait_idle()
    snap_3y = cdp_browser.eval_js(
        """({
            badge: document.getElementById('portfolio-sample-basis-badge')?.textContent || '',
            range: document.getElementById('portfolio-equity-chart')?.layout?.xaxis?.range || null,
        })"""
    )
    assert "3.0 yrs" in snap_3y["badge"] or "2.9 yrs" in snap_3y["badge"] or "3.1 yrs" in snap_3y["badge"]

    # Create a new tracked portfolio while 3Y was selected -> resets to Max consistently
    cdp_browser.click("#btn-portfolio-new")
    cdp_browser.wait_for("document.getElementById('portfolio-manage-dialog').open === true", desc="create dialog open")
    cdp_browser.set_value("#portfolio-manage-name-input", "Probe Sleeves")
    cdp_browser.click("#btn-submit-portfolio-manage")
    cdp_browser.wait_for("!document.getElementById('portfolio-manage-dialog').open", desc="create dialog closed")
    cdp_browser.wait_idle()

    after_create = cdp_browser.eval_js(
        """({
            pressed: document.querySelector('[data-portfolio-range][aria-pressed="true"]')?.getAttribute('data-portfolio-range'),
            badge: document.getElementById('portfolio-sample-basis-badge')?.textContent || '',
            xRange: document.getElementById('portfolio-equity-chart')?.layout?.xaxis?.range || [],
            selText: document.getElementById('portfolio-active-select')?.selectedOptions?.[0]?.textContent || '',
        })"""
    )
    assert after_create["pressed"] == "max"
    assert "Probe Sleeves" in after_create["selText"]
    assert len(after_create["xRange"]) == 2
    assert str(after_create["xRange"][0])[:10] in after_create["badge"]

    # Select 3Y again, then delete the secondary portfolio -> resets to primary & Max pill
    cdp_browser.click('[data-portfolio-range="3y"]')
    cdp_browser.wait_for(
        "document.querySelector('[data-portfolio-range=\"3y\"]')?.getAttribute('aria-pressed') === 'true'",
        desc="3Y pill active on secondary",
    )
    cdp_browser.wait_idle()

    cdp_browser.click("#btn-portfolio-delete")
    cdp_browser.wait_for("document.getElementById('confirm-delete-dialog').open === true", desc="delete confirm open")
    cdp_browser.click("#btn-confirm-delete-entity")
    cdp_browser.wait_for("!document.getElementById('confirm-delete-dialog').open", desc="delete confirm closed")
    cdp_browser.wait_for(
        "document.getElementById('portfolio-active-select')?.value === 'primary'",
        desc="switched back to primary after delete",
    )
    cdp_browser.wait_idle()

    after_delete = cdp_browser.eval_js(
        """({
            pressed: document.querySelector('[data-portfolio-range][aria-pressed="true"]')?.getAttribute('data-portfolio-range'),
            badge: document.getElementById('portfolio-sample-basis-badge')?.textContent || '',
            xRange: document.getElementById('portfolio-equity-chart')?.layout?.xaxis?.range || [],
            activeId: document.getElementById('portfolio-active-select')?.value,
        })"""
    )
    assert after_delete["activeId"] == "primary"
    assert after_delete["pressed"] == "max"
    assert str(after_delete["xRange"][0])[:10] in after_delete["badge"]

    # Trigger < 30-bar zoom -> HTTP 400 -> chart x-axis snaps back to match badge & table
    valid_start = str(after_delete["xRange"][0])[:10]
    with cdp_browser.allow_http_errors(statuses=[400]):
        cdp_browser.eval_js(
            "window.Plotly.relayout(document.getElementById('portfolio-equity-chart'), {'xaxis.range': ['2024-01-02', '2024-01-10']}); true;"
        )
        cdp_browser.wait_for(
            f"String(document.getElementById('portfolio-equity-chart')?.layout?.xaxis?.range?.[0] || '').slice(0, 10) === {json.dumps(valid_start)}",
            timeout_s=8.0,
            desc="Plotly x-axis snapped back after <30-bar 400",
        )
    cdp_browser.wait_idle()
    after_short = cdp_browser.eval_js(
        """({
            badge: document.getElementById('portfolio-sample-basis-badge')?.textContent || '',
            xRange: document.getElementById('portfolio-equity-chart')?.layout?.xaxis?.range || [],
            pressed: document.querySelector('[data-portfolio-range][aria-pressed="true"]')?.getAttribute('data-portfolio-range'),
        })"""
    )
    assert str(after_short["xRange"][0])[:10] == valid_start
    assert valid_start in after_short["badge"]
    assert after_short["pressed"] == "max"


@pytest.mark.gui
def test_t5_03_portfolio_409_busy_lock_and_accounts_409_recovery(
    e2e_live_server, cdp_browser: CdpBrowser
):
    """T5-03: 409 conflicts on portfolio rename/delete and account edit refresh version cleanly under busy lock."""
    load_sample_via_http(e2e_live_server.base_url, "demo")
    st_p, sec = api_json(e2e_live_server.base_url, "POST", "/api/portfolios", {"name": "Race Port"})
    assert st_p in (200, 201)
    sec_id = sec["id"]

    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#portfolios")
    cdp_browser.set_value("#portfolio-active-select", sec_id)

    # Open Edit dialog (captures version 1), check an investment account checkbox, then mutate out-of-band to version 2
    cdp_browser.click("#btn-portfolio-rename")
    cdp_browser.wait_for("document.getElementById('portfolio-manage-dialog').open === true", desc="rename open")
    toggled_acct_id = cdp_browser.eval_js(
        """(() => {
          const cb = document.querySelector('#portfolio-manage-accounts-list input[data-portfolio-account-id]:not(:checked):not(:disabled)');
          if (!cb) return null;
          cb.checked = true;
          return Number(cb.getAttribute('data-portfolio-account-id'));
        })()"""
    )
    assert isinstance(toggled_acct_id, int) and toggled_acct_id > 0
    st_oob, sec_v2 = api_json(
        e2e_live_server.base_url,
        "PATCH",
        f"/api/portfolios/{sec_id}",
        {"name": "Race Port OOB", "expected_version": sec["version"]},
    )
    assert st_oob == 200

    with cdp_browser.allow_http_errors(statuses=[409]):
        cdp_browser.set_value("#portfolio-manage-name-input", "Renamed Race")
        cdp_browser.click("#btn-submit-portfolio-manage")
        cdp_browser.wait_for(
            f"document.getElementById('portfolio-manage-version')?.value === {json.dumps(str(sec_v2['version']))}",
            desc="portfolio rename 409 refreshed expected_version",
        )
    cdp_browser.wait_idle()
    assert cdp_browser.eval_js("document.getElementById('global-busy-banner').hidden") is True
    assert cdp_browser.eval_js(
        f"Boolean(document.querySelector('#portfolio-manage-accounts-list input[data-portfolio-account-id=\"{toggled_acct_id}\"]')?.checked)"
    ) is True

    # Retry submit in same dialog -> succeeds with refreshed version AND preserves checked account assignment
    cdp_browser.click("#btn-submit-portfolio-manage")
    cdp_browser.wait_for("!document.getElementById('portfolio-manage-dialog').open", desc="rename retry succeeded")
    cdp_browser.wait_idle()
    assert "Renamed Race" in cdp_browser.eval_js("document.getElementById('dashboard-grid').innerText")
    st_accts, accts_after = api_json(e2e_live_server.base_url, "GET", "/api/accounts")
    assert st_accts == 200
    moved_acct = next(a for a in accts_after if a["id"] == toggled_acct_id)
    assert moved_acct["portfolio_id"] == sec_id

    # Open delete confirmation first (captures version 3), then mutate out-of-band to version 4
    cdp_browser.click("#btn-portfolio-delete")
    cdp_browser.wait_for("document.getElementById('confirm-delete-dialog').open === true", desc="delete confirm 1")
    st_oob2, sec_v4 = api_json(
        e2e_live_server.base_url,
        "PATCH",
        f"/api/portfolios/{sec_id}",
        {"name": "Renamed Race v3", "expected_version": sec_v2["version"] + 1},
    )
    assert st_oob2 == 200
    with cdp_browser.allow_http_errors(statuses=[409]):
        cdp_browser.click("#btn-confirm-delete-entity")
        cdp_browser.wait_for(
            f"(window.WC.state.payload?.portfolios_comparison || []).find(p => p.id === {json.dumps(sec_id)})?.version === {sec_v4['version']}",
            desc="delete 409 refreshed portfolio version under busy lock",
        )
        cdp_browser.wait_idle()

    # Retry delete now that 409 refreshed version in state
    cdp_browser.click("#btn-portfolio-delete")
    cdp_browser.wait_for("document.getElementById('confirm-delete-dialog').open === true", desc="delete confirm 2")
    cdp_browser.click("#btn-confirm-delete-entity")
    cdp_browser.wait_for("!document.getElementById('confirm-delete-dialog').open", desc="delete retry closed")
    cdp_browser.wait_for(
        "document.getElementById('portfolio-active-select')?.value === 'primary'",
        desc="deleted secondary portfolio after 409 recovery",
    )

    # Accounts tab 409 recovery
    _, accts = api_json(e2e_live_server.base_url, "GET", "/api/accounts")
    chk = next(a for a in accts if a["account_type"] == "checking")
    cdp_browser.navigate_tab("accounts")
    cdp_browser.click(f"[data-edit-account='{chk['id']}']")
    cdp_browser.wait_for("document.getElementById('account-add-dialog').open === true", desc="acct edit open")
    st_a_oob, chk_v2 = api_json(
        e2e_live_server.base_url,
        "PATCH",
        f"/api/accounts/{chk['id']}",
        {"notes": "OOB note", "expected_version": chk["version"]},
    )
    assert st_a_oob == 200

    with cdp_browser.allow_http_errors(statuses=[409]):
        cdp_browser.set_value("#acct-add-name", "Recovered Checking")
        cdp_browser.click("#btn-submit-account-dialog")
        cdp_browser.wait_for(
            f"document.getElementById('acct-expected-version')?.value === {json.dumps(str(chk_v2['version']))}",
            desc="account 409 refreshed expected_version",
        )
    cdp_browser.wait_idle()

    cdp_browser.click("#btn-submit-account-dialog")
    cdp_browser.wait_for("!document.getElementById('account-add-dialog').open", desc="account retry closed")
    cdp_browser.wait_idle()
    _, accts_after = api_json(e2e_live_server.base_url, "GET", "/api/accounts")
    assert any(a["id"] == chk["id"] and a["name"] == "Recovered Checking" for a in accts_after)


@pytest.mark.gui
def test_t5_04_archive_preview_dialog_mobile_and_selective_import(
    e2e_live_server, cdp_browser: CdpBrowser
):
    """T5-04: #archive-preview-dialog has 0px overflow at 375x812 & 320x568 and imports selected accounts only."""
    md_payload = {
        "metadata": {"version": "2024.4 (5253)"},
        "all_items": [
            {"obj_type": "curr", "id": "USD", "currid": "USD", "type": "c", "dec": "2", "isbase": "y", "rrate": "1.0"},
            {"obj_type": "acct", "id": "root", "type": "r", "name": "Root", "currid": "USD"},
            {"obj_type": "acct", "id": "b_chk", "type": "b", "parentid": "root", "name": "MD Checking", "currid": "USD", "sbal": "250000"},
            {"obj_type": "acct", "id": "v_brok", "type": "v", "parentid": "root", "name": "MD Brokerage", "currid": "USD", "sbal": "1000000"},
            {"obj_type": "acct", "id": "c_hid", "type": "c", "parentid": "root", "name": "Old Hidden Card", "currid": "USD", "sbal": "-80000", "hide_on_hp": "y"},
        ],
    }

    cdp_browser.set_viewport(MOBILE_VIEWPORT)
    cdp_browser.goto("/#accounts")
    opened = cdp_browser.eval_js(
        f"""(async () => {{
            const raw = {json.dumps(md_payload)};
            const resp = await fetch('/api/backup/preview-import', {{
                method: 'POST',
                headers: {{'Content-Type': 'application/json'}},
                body: JSON.stringify(raw),
            }});
            const preview = await resp.json();
            window.WC.modals.openArchivePreviewDialog(raw, preview);
            return {{ ok: resp.ok, count: (preview.accounts || []).length }};
        }})()""",
        await_promise=True,
    )
    assert opened["ok"] is True and opened["count"] == 3
    cdp_browser.wait_for("document.getElementById('archive-preview-dialog').open === true", desc="archive preview open")
    cdp_browser.assert_no_horizontal_overflow("375/archive-preview-dialog")

    cdp_browser.set_viewport(NARROW_MOBILE_VIEWPORT)
    cdp_browser.assert_no_horizontal_overflow("320/archive-preview-dialog")
    cdp_browser.set_viewport(MOBILE_VIEWPORT)

    # Filter with #md-preview-search, then clear and customize selection/overrides
    cdp_browser.set_value("#md-preview-search", "Brokerage")
    assert cdp_browser.eval_js("document.querySelectorAll('#md-preview-tbody tr').length") == 1
    assert "MD Brokerage" in cdp_browser.eval_js("document.getElementById('md-preview-tbody').innerText")

    cdp_browser.set_value("#md-preview-search", "")
    assert cdp_browser.eval_js("document.querySelectorAll('#md-preview-tbody tr').length") == 3

    # Deselect MD Brokerage, override MD Checking -> savings / person_2
    cdp_browser.set_value('input[data-md-select="v_brok"]', "false")
    cdp_browser.set_value('select[data-md-type="b_chk"]', "savings")
    cdp_browser.set_value('select[data-md-owner="b_chk"]', "person_2")
    cdp_browser.click("#btn-confirm-md-import")
    cdp_browser.wait_for("!document.getElementById('archive-preview-dialog').open", desc="archive import finished")
    cdp_browser.wait_idle()

    st_a, accts = api_json(e2e_live_server.base_url, "GET", "/api/accounts")
    assert st_a == 200
    names = {a["name"]: a for a in accts}
    assert "MD Checking" in names
    assert names["MD Checking"]["account_type"] == "savings"
    assert names["MD Checking"]["owner"] == "person_2"
    assert "MD Brokerage" not in names
    assert "Old Hidden Card" not in names


@pytest.mark.gui
def test_t5_05_projections_mosaic_relink_and_capex_pause_resume(
    e2e_live_server, cdp_browser: CdpBrowser
):
    """T5-05: Projections 1+2 mosaic links x-axes on zoom/reset, and CapEx pause/resume updates schedule & cone."""
    load_sample_via_http(e2e_live_server.base_url, "early_retiree")
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#projections")

    # Wait for all 3 mosaic charts & linkMosaicAxes relayout listeners to mount
    cdp_browser.wait_for(
        "document.getElementById('decum-cone-chart')?.dataset?.mosaicLinked === '1' "
        "&& document.getElementById('decum-buckets-chart')?.dataset?.mosaicLinked === '1' "
        "&& document.getElementById('decum-cashflows-chart')?.dataset?.mosaicLinked === '1'",
        desc="mosaic charts and relink listeners ready",
    )

    # Zoom #decum-cone-chart -> buckets & cashflows charts sync x-axis range
    cone_span = cdp_browser.eval_js(
        """(() => {
            const x = document.getElementById('decum-cone-chart')?.data?.[0]?.x || [];
            return x.length >= 12 ? [x[2], x[10]] : null;
        })()"""
    )
    assert cone_span is not None
    cdp_browser.eval_js(
        f"window.Plotly.relayout(document.getElementById('decum-cone-chart'), {{'xaxis.range': {json.dumps(cone_span)}}}); true;"
    )
    cdp_browser.wait_for(
        f"document.getElementById('decum-buckets-chart')?.layout?.xaxis?.range?.[0] === {cone_span[0]} "
        f"&& document.getElementById('decum-buckets-chart')?.layout?.xaxis?.range?.[1] === {cone_span[1]} "
        f"&& document.getElementById('decum-cashflows-chart')?.layout?.xaxis?.range?.[0] === {cone_span[0]} "
        f"&& document.getElementById('decum-cashflows-chart')?.layout?.xaxis?.range?.[1] === {cone_span[1]}",
        desc="mosaic peer charts synced",
    )

    cdp_browser.eval_js(
        "window.Plotly.relayout(document.getElementById('decum-cone-chart'), {'xaxis.autorange': true}); true;"
    )
    cdp_browser.wait_for(
        "document.getElementById('decum-buckets-chart')?.layout?.xaxis?.autorange === true "
        "&& document.getElementById('decum-cashflows-chart')?.layout?.xaxis?.autorange === true",
        desc="mosaic peer charts reset autorange",
    )

    # Open CapEx accordion, ensure an item exists, then toggle Pause/Resume
    cdp_browser.eval_js("document.getElementById('capex-accordion').open = true; true;")
    has_item = cdp_browser.eval_js("Boolean(document.querySelector('[data-toggle-capex-retired]'))")
    if not has_item:
        cdp_browser.click("#btn-open-add-capex")
        cdp_browser.wait_for("document.getElementById('capex-edit-dialog').open === true", desc="capex add open")
        cdp_browser.set_value("#capex-edit-name", "Roof Replacement")
        cdp_browser.set_value("#capex-edit-cost", "-24000")
        cdp_browser.set_value("#capex-edit-recurrence", "20")
        cdp_browser.click("#btn-submit-capex-dialog")
        cdp_browser.wait_for("!document.getElementById('capex-edit-dialog').open", desc="capex add closed")
        cdp_browser.wait_idle()

    before_summary = cdp_browser.eval_js("document.querySelector('#capex-accordion .capex-summary-meta')?.textContent || ''")
    before_p50 = cdp_browser.eval_js(
        "document.getElementById('decum-cone-chart')?.data?.find(t => t.name === 'Modeled Conversion Plan' || /median/i.test(t.name || ''))?.y?.slice(-1)?.[0]"
    )
    cdp_browser.click("[data-toggle-capex-retired]")
    cdp_browser.wait_idle()
    after_pause_summary = cdp_browser.eval_js("document.querySelector('#capex-accordion .capex-summary-meta')?.textContent || ''")
    after_pause_p50 = cdp_browser.eval_js(
        "document.getElementById('decum-cone-chart')?.data?.find(t => t.name === 'Modeled Conversion Plan' || /median/i.test(t.name || ''))?.y?.slice(-1)?.[0]"
    )
    assert after_pause_summary != before_summary
    assert after_pause_p50 != before_p50

    cdp_browser.click("[data-toggle-capex-retired]")
    cdp_browser.wait_idle()
    after_resume_p50 = cdp_browser.eval_js(
        "document.getElementById('decum-cone-chart')?.data?.find(t => t.name === 'Modeled Conversion Plan' || /median/i.test(t.name || ''))?.y?.slice(-1)?.[0]"
    )
    assert after_resume_p50 == pytest.approx(before_p50, rel=1e-4)


@pytest.mark.gui
def test_t5_06_mobile_popovers_including_debt_and_register_split_drilldown(
    e2e_live_server, empty_db_path, cdp_browser: CdpBrowser
):
    """T5-06: Mobile 375x812 #overview-debt-popover & Sankey split-row drilldown render cleanly."""
    load_sample_via_http(e2e_live_server.base_url, "demo")
    _, accts = api_json(e2e_live_server.base_url, "GET", "/api/accounts")
    checking = next(a for a in accts if a["account_type"] == "checking")

    # Seed a liability account and a split transaction with large utilities slice
    cc = create_account("Visa Card", "credit_card", owner="person_1", db_path=empty_db_path)
    create_transaction(cc["id"], relative_date(-10), tx_type="opening_cash", amount=-4200.0, db_path=empty_db_path)
    create_transaction(
        checking["id"],
        relative_date(-5),
        tx_type="cash_out",
        payee="Split Utility Bundle",
        amount=-6500.0,
        category="split",
        splits=[
            {"amount": -5000.0, "category": "utilities", "memo": "Solar + Electric"},
            {"amount": -1500.0, "category": "groceries", "memo": "Co-op credit"},
        ],
        db_path=empty_db_path,
    )

    cdp_browser.set_viewport(MOBILE_VIEWPORT)
    cdp_browser.goto("/#overview")
    cdp_browser.verify_popover_toggle(".app-bar [popovertarget]")
    cdp_browser.verify_popover_toggle(".debt-pill[data-debt-pill]")
    cdp_browser.assert_no_horizontal_overflow("375/overview-debt")

    # Drill into utilities slice from Sankey -> Accounts register with split row
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#overview")
    cdp_browser.eval_js(
        "window.WC.ui.drillToRegisterFilter('utilities'); true;"
    )
    cdp_browser.wait_for(
        "document.querySelector('[role=\"tab\"][aria-selected=\"true\"]')?.dataset.tab === 'accounts'",
        desc="drilled to accounts",
    )
    cdp_browser.wait_for(
        "document.querySelectorAll('#register-tx-tbody tr [data-edit-tx], #register-tx-tbody tr .register-date-cell').length >= 1 "
        "&& document.querySelectorAll('#register-tx-tbody tr:not(.split-breakdown-row) td[colspan]').length === 0",
        desc="filtered split transaction rendered without empty-state colspan",
    )
    toggle_sel = cdp_browser.eval_js(
        "document.querySelector('[data-toggle-split-tx]') ? '[data-toggle-split-tx]' : null"
    )
    assert toggle_sel is not None
    cdp_browser.click(toggle_sel)
    cdp_browser.wait_for(
        "document.querySelectorAll('#register-tx-tbody tr.split-breakdown-row').length >= 1",
        desc="split-breakdown-row expanded cleanly",
    )


# ---------------------------------------------------------------------------
# T5-07 .. T5-13: Backend, Concurrency & Financial Math Adversarial Tests
# ---------------------------------------------------------------------------


def test_t5_07_concurrent_optimistic_locking_races_across_all_entities(
    e2e_live_server, empty_db_path
):
    """T5-07: Concurrent PATCHes with identical expected_version yield exact [200, 409, 409, 409, 409] across all 6 entities."""
    load_sample_via_http(e2e_live_server.base_url, "demo")
    base = e2e_live_server.base_url

    _, port = api_json(base, "POST", "/api/portfolios", {"name": "Concurrent Port"})
    _, prof = api_json(base, "GET", "/api/profile")
    _, accts = api_json(base, "GET", "/api/accounts")
    acct = accts[0]
    _, txs = api_json(base, "GET", "/api/transactions?limit=25")
    tx = txs["transactions"][0]
    capex = create_capex_item("Test Roof", "planned_future", -15000.0, 2028, db_path=empty_db_path)
    _, cat = api_json(base, "POST", "/api/categories", {"category_key": "race_cat", "flow_group": "discretionary"})

    def _race(method: str, path: str, body_fn):
        def _one(idx: int):
            code, _ = api_json(base, method, path, body_fn(idx))
            return code

        with ThreadPoolExecutor(max_workers=5) as pool:
            codes = list(pool.map(_one, range(5)))
        assert sorted(codes) == [200, 409, 409, 409, 409], f"{path} race codes={codes}"

    _, rev_0_payload = api_json(base, "GET", "/api/state/revision")
    rev_0 = int(rev_0_payload["state_revision"])
    _race("PATCH", f"/api/portfolios/{port['id']}", lambda i: {"name": f"Port {i}", "expected_version": port["version"]})
    _race("PATCH", "/api/profile", lambda i: {"planned_retirement_spend": 100000.0 + i, "expected_version": prof["version"]})
    _race("PATCH", f"/api/accounts/{acct['id']}", lambda i: {"notes": f"n{i}", "expected_version": acct["version"]})
    _race("PATCH", f"/api/transactions/{tx['id']}", lambda i: {"memo": f"m{i}", "expected_version": tx["version"]})
    _race("PATCH", f"/api/capex/{capex['id']}", lambda i: {"notes": f"c{i}", "expected_version": capex["version"]})
    _race("PATCH", "/api/categories/race_cat", lambda i: {"flow_group": "essential", "annual_max_dollars": 100.0 + i, "expected_version": cat["version"]})

    _, rev_1_payload = api_json(base, "GET", "/api/state/revision")
    rev_1 = int(rev_1_payload["state_revision"])
    assert rev_1 >= rev_0 + 6

    # Stale DELETE after PATCH returns 409
    st_del, _ = api_json(base, "DELETE", f"/api/portfolios/{port['id']}?expected_version={port['version']}")
    assert st_del == 409


def test_t5_08_closed_investment_account_excluded_from_portfolio_metrics_and_account_ids(
    e2e_empty_client, empty_db_path
):
    """T5-08: Closed investment account is excluded from compute_portfolio_buckets and dashboard portfolios_comparison/data account_ids."""
    ensure_market_data_seeded(db_path=empty_db_path)
    sec = create_portfolio("Hidden Check Port", db_path=empty_db_path)
    pid = sec["id"]
    roth = create_account(
        "Closed Roth Account",
        "roth",
        portfolio_id=pid,
        is_closed=True,
        db_path=empty_db_path,
    )
    create_transaction(
        roth["id"],
        relative_date(-20),
        tx_type="shares_in",
        ticker="SPY",
        shares_delta=25.0,
        price_per_share=500.0,
        db_path=empty_db_path,
    )

    buckets = compute_portfolio_buckets(db_path=empty_db_path)
    bp = buckets["by_portfolio"][pid]
    assert bp["liquid_balance"] == 0.0
    assert bp["invested_value"] == 0.0
    assert bp["today_change_dollars"] == 0.0
    assert bp["positions"] == []
    assert bp["account_ids"] == []

    dash_resp = e2e_empty_client.get("/api/dashboard")
    assert dash_resp.status_code == 200
    dash = dash_resp.json()
    comp_entry = next(c for c in dash["portfolios_comparison"] if c["id"] == pid)
    assert comp_entry["liquid_balance"] == 0.0
    assert comp_entry["account_ids"] == []
    assert dash["portfolios_data"][pid]["account_ids"] == []
    assert dash["portfolios_data"][pid]["positions"] == []


def test_t5_09_category_put_rejects_reserved_non_spend_keys(e2e_empty_client, empty_db_path):
    """T5-09: PUT/POST/PATCH/DELETE uniformly reject protected system and legacy-alias categories with 400."""
    for reserved in ("income", "transfer", "capex"):
        assert e2e_empty_client.put(f"/api/categories/{reserved}", json={"flow_group": "essential"}).status_code == 400
        assert e2e_empty_client.post("/api/categories", json={"category_key": reserved, "flow_group": "essential"}).status_code == 400
        assert e2e_empty_client.patch(f"/api/categories/{reserved}", json={"flow_group": "essential"}).status_code == 400
        assert e2e_empty_client.delete(f"/api/categories/{reserved}").status_code == 400

    by_key = {r["category_key"]: r for r in list_category_rules(db_path=empty_db_path)}
    assert "income" not in by_key
    assert by_key["transfer"]["is_system"] == 1 and by_key["transfer"]["flow_group"] == "ledger_system"
    assert by_key["capex"]["is_system"] == 1 and by_key["capex"]["flow_group"] == "ledger_system"


def test_t5_10_backup_import_atomicity_and_edge_cases(e2e_empty_client, empty_db_path):
    """T5-10: Invalid backup imports reject with 400 leaving DB untouched; account_overrides handle type & owner rules."""
    load_sample_via_http(e2e_empty_client, "demo")
    rev_before = int(e2e_empty_client.get("/api/state/revision").json()["state_revision"])
    accts_before = e2e_empty_client.get("/api/accounts").json()
    ports_before = e2e_empty_client.get("/api/portfolios").json()["portfolios"]

    exported = e2e_empty_client.get("/api/backup/export").json()

    # (a) Orphan transactions.account_id
    bad_orphan_tx = json.loads(json.dumps(exported))
    bad_orphan_tx["tables"]["transactions"].append(
        {
            "id": 99999,
            "account_id": 88888,
            "posted_date": relative_date(-1),
            "tx_type": "cash_out",
            "payee": "Orphan",
            "amount": -10.0,
            "category": "groceries",
        }
    )
    assert e2e_empty_client.post("/api/backup/import", json=bad_orphan_tx).status_code == 400

    # (b) Orphan accounts.portfolio_id
    bad_orphan_pid = json.loads(json.dumps(exported))
    bad_orphan_pid["tables"]["accounts"].append(
        {"id": 999, "name": "Bad Port Acct", "account_type": "taxable", "portfolio_id": "nonexistent_p"}
    )
    assert e2e_empty_client.post("/api/backup/import", json=bad_orphan_pid).status_code == 400

    # (c) Duplicate case-insensitive portfolio names
    bad_dup_port = json.loads(json.dumps(exported))
    bad_dup_port["tables"]["portfolios"].append(
        {"id": "dup_p", "name": "primary portfolio", "is_primary": 0, "sort_order": 1}
    )
    assert e2e_empty_client.post("/api/backup/import", json=bad_dup_port).status_code == 400

    assert int(e2e_empty_client.get("/api/state/revision").json()["state_revision"]) == rev_before
    assert [a["id"] for a in e2e_empty_client.get("/api/accounts").json()] == [a["id"] for a in accts_before]
    assert [p["id"] for p in e2e_empty_client.get("/api/portfolios").json()["portfolios"]] == [p["id"] for p in ports_before]

    # (d) & (e) Moneydance account_overrides: valid type swaps + invalid roth+joint -> 400
    md_payload = {
        "metadata": {"version": "2024.4 (5253)"},
        "all_items": [
            {"obj_type": "curr", "id": "USD", "currid": "USD", "type": "c", "dec": "2", "isbase": "y", "rrate": "1.0"},
            {"obj_type": "acct", "id": "root", "type": "r", "name": "Root", "currid": "USD"},
            {"obj_type": "acct", "id": "a_chk", "type": "b", "parentid": "root", "name": "Swap To Taxable", "currid": "USD", "sbal": "100000"},
            {"obj_type": "acct", "id": "a_inv", "type": "v", "parentid": "root", "name": "Swap To Checking", "currid": "USD", "sbal": "200000"},
        ],
    }
    bad_override_resp = e2e_empty_client.post(
        "/api/backup/import",
        json={
            "payload": md_payload,
            "selected_account_ids": ["a_chk"],
            "account_overrides": {"a_chk": {"account_type": "roth", "owner": "joint"}},
        },
    )
    assert bad_override_resp.status_code == 400

    ok_override_resp = e2e_empty_client.post(
        "/api/backup/import",
        json={
            "payload": md_payload,
            "selected_account_ids": ["a_chk", "a_inv"],
            "account_overrides": {
                "a_chk": {"account_type": "taxable", "owner": "joint"},
                "a_inv": {"account_type": "checking", "owner": "person_1"},
            },
        },
    )
    assert ok_override_resp.status_code == 200
    imported_accts = {a["name"]: a for a in e2e_empty_client.get("/api/accounts").json()}
    assert imported_accts["Swap To Taxable"]["portfolio_id"] == PRIMARY_PORTFOLIO_ID
    assert imported_accts["Swap To Checking"]["portfolio_id"] is None


def test_t5_11_backtest_window_boundaries_and_cash_only_portfolio(
    e2e_empty_client, empty_db_path
):
    """T5-11: /api/portfolio/backtest validates 100% CASH, 30 vs 29 sessions, bad date ranges, and early SPY overlap."""
    ensure_market_data_seeded(db_path=empty_db_path)
    cash_port = create_portfolio("Pure Cash Port", db_path=empty_db_path)
    replace_portfolio_sleeves(
        [{"ticker": "CASH", "target_weight_pct": 100.0, "trend_rule": "none"}],
        portfolio_id=cash_port["id"],
        db_path=empty_db_path,
    )
    r_cash = e2e_empty_client.get(f"/api/portfolio/backtest?portfolio_id={cash_port['id']}")
    assert r_cash.status_code == 200
    assert len(r_cash.json()["series"]) >= 1

    # Query exact SPY session dates for 30 vs 29 bar boundary
    with get_db_connection(db_path=empty_db_path, write=False) as conn:
        spy_dates = [
            str(r["price_date"])
            for r in conn.execute(
                "SELECT price_date FROM market_prices WHERE ticker = 'SPY' ORDER BY price_date ASC"
            ).fetchall()
        ]
    assert len(spy_dates) > 100
    d30_start, d30_end = spy_dates[-30], spy_dates[-1]
    d29_start = spy_dates[-29]

    # Unconfigured primary portfolio (0 sleeves, 0 holdings) returns 400 rather than fabricating a dummy 60/30/10 mix
    assert e2e_empty_client.get(f"/api/portfolio/backtest?start={d30_start}&end={d30_end}").status_code == 400

    replace_portfolio_sleeves(
        [{"ticker": "SPY", "target_weight_pct": 100.0, "trend_rule": "none"}],
        portfolio_id="primary",
        db_path=empty_db_path,
    )

    r_30 = e2e_empty_client.get(f"/api/portfolio/backtest?start={d30_start}&end={d30_end}")
    assert r_30.status_code == 200
    target_30 = r_30.json()["series"][0]
    years_30 = compute_calendar_years(target_30["dates"][0], target_30["dates"][-1])
    assert target_30["metrics"]["cagr"] == pytest.approx(
        calculate_cagr(
            target_30["growth_of_10000"][-1],
            target_30["growth_of_10000"][0],
            years_30,
        ) * 100.0,
        abs=0.05,
    )

    assert e2e_empty_client.get(f"/api/portfolio/backtest?start={d29_start}&end={d30_end}").status_code == 400
    assert e2e_empty_client.get("/api/portfolio/backtest?start=2024-05-01&end=2024-01-01").status_code == 400
    assert e2e_empty_client.get("/api/portfolio/backtest?start=2099-01-01&end=2099-12-31").status_code == 400
    assert e2e_empty_client.get("/api/portfolio/backtest?start=1990-01-01&end=1995-01-01").status_code == 400

    # Early SPY window before VXUS/BND inception succeeds cleanly on SPY-only portfolio
    spy_port = create_portfolio("Early SPY Port", db_path=empty_db_path)
    replace_portfolio_sleeves(
        [{"ticker": "SPY", "target_weight_pct": 100.0, "trend_rule": "none"}],
        portfolio_id=spy_port["id"],
        db_path=empty_db_path,
    )
    r_early = e2e_empty_client.get(
        f"/api/portfolio/backtest?portfolio_id={spy_port['id']}&start=2000-01-03&end=2002-12-31"
    )
    assert r_early.status_code == 200
    early_names = [s["name"] for s in r_early.json()["series"]]
    assert "Your Target Strategy" in early_names
    assert "S&P 500" in early_names


def test_t5_12_yield_index_negative_irx_and_zero_nw_trade_highlights(empty_db_path):
    """T5-12: Negative ^IRX transition has finite JSON (no NaN/inf), and $0 NW Trade Highlights emit 0.0 delta_target_dollars."""
    from datetime import datetime, time, timedelta, timezone
    from ebenezer.finance.date_utils import NYSE_TZ, get_latest_settled_trading_date

    ensure_market_data_seeded(db_path=empty_db_path, extra_tickers=["SPY", "SHY", "^IRX"])
    settled_dt = get_latest_settled_trading_date()
    prev_dt = get_latest_settled_trading_date(
        datetime.combine(settled_dt - timedelta(days=1), datetime.max.time(), tzinfo=timezone.utc)
    )
    with get_db_connection(db_path=empty_db_path, write=True) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO market_prices (ticker, price_date, open_price, close_price, adj_close, rf_rate, source) VALUES ('^IRX', ?, -0.05, -0.05, -0.05, 0.0, 'eod')",
            (prev_dt.isoformat(),),
        )
        conn.execute(
            "INSERT OR REPLACE INTO market_prices (ticker, price_date, open_price, close_price, adj_close, rf_rate, source) VALUES ('^IRX', ?, 0.02, 0.02, 0.02, 0.0, 'eod')",
            (settled_dt.isoformat(),),
        )

    settled_post_close_utc = datetime.combine(settled_dt, time(20, 0), tzinfo=NYSE_TZ).astimezone(timezone.utc)
    quotes = get_market_strip_quotes("^IRX", db_path=empty_db_path, now_utc=settled_post_close_utc)
    q_irx = quotes[0]
    assert q_irx["last_price"] == pytest.approx(0.02)
    assert q_irx["change_dollars"] == pytest.approx(0.07)
    assert q_irx["change_pct"] == 0.0
    json.dumps(quotes, allow_nan=False)

    # Zero-NW Trade Highlights for MA, SMA, partial MMA, and negative-control none
    for rule, partial in (("MA", False), ("SMA", False), ("MMA", True)):
        prev_sig, lat_sig = seed_latest_bar_signal_flip(
            empty_db_path, ticker="SPY", rule=rule, target_partial_mma=partial
        )
        assert abs(lat_sig - prev_sig) > 1e-4
        res = evaluate_portfolio_vs_alternatives(
            actual_weights={},
            trend_rule=rule,
            target_sleeves=[
                {"ticker": "SPY", "target_weight_pct": 100.0, "trend_rule": rule, "defensive_ticker": "SHY"}
            ],
            liquid_net_worth=0.0,
            db_path=empty_db_path,
        )
        assert len(res["trade_highlights"]) == 1
        hl = res["trade_highlights"][0]
        assert hl["delta_target_dollars"] == 0.0
        assert hl["defensive_ticker"] == "SHY"
        json.dumps(hl, allow_nan=False)

    # Negative control: Buy & Hold ("none") emits 0 highlights
    res_none = evaluate_portfolio_vs_alternatives(
        actual_weights={},
        trend_rule="none",
        target_sleeves=[{"ticker": "SPY", "target_weight_pct": 100.0, "trend_rule": "none"}],
        liquid_net_worth=0.0,
        db_path=empty_db_path,
    )
    assert res_none["trade_highlights"] == []


def test_t5_13_concurrent_sorr_and_decumulation_real_nominal_determinism(
    e2e_empty_client, empty_db_path
):
    """T5-13: Thread-safe SORR produces identical concurrent percentiles, and Real/Nominal trajectories match across all 5 samples."""
    def _run_sorr(_idx: int):
        return evaluate_early_retirement_sorr_scenarios(
            initial_wealth=1_200_000.0,
            annual_spend=48_000.0,
            real_return=0.045,
            volatility=0.12,
            retirement_age=55,
            start_year=2026,
            horizon_years=30,
            mc_runs=60,
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_run_sorr, range(4)))
    ref = results[0]["scenarios"]
    for other in results[1:]:
        for s_ref, s_oth in zip(ref, other["scenarios"]):
            assert s_oth["p10"] == s_ref["p10"]
            assert s_oth["p50"] == s_ref["p50"]
            assert s_oth["p90"] == s_ref["p90"]

    for sample_name in ("young_accumulator", "early_retiree", "rmd_age", "demo", "empty"):
        raw = json.loads(fixture_path(sample_name).read_text(encoding="utf-8"))
        if sample_name != "empty":
            raw = shift_sample_dates(raw)
        resp = e2e_empty_client.post("/api/backup/import", json=raw)
        assert resp.status_code == 200
        ensure_market_data_seeded(db_path=empty_db_path)

        payload = build_complete_dashboard_payload(db_path=empty_db_path)
        dec = payload["widgets"]["decumulation_tax_projection"]
        inf = float(dec["inflation_rate"])
        real_traj = dec.get("trajectory") or []
        nom_traj = dec.get("nominal_trajectory") or []
        assert len(nom_traj) == len(real_traj)
        if real_traj:
            base_yr = int(real_traj[0]["year"])
            for r_row, n_row in zip(real_traj, nom_traj):
                factor = (1.0 + inf) ** (int(r_row["year"]) - base_yr)
                assert n_row["total_bal"] == pytest.approx(r_row["total_bal"] * factor, rel=1e-3, abs=2.0)

        nom_sum = dec.get("nominal_summary") or {}
        if nom_sum:
            expected_alpha = max(
                0.0,
                float(nom_sum["terminal_wealth_optimal"]) - float(nom_sum["terminal_wealth_naive"]),
            )
            assert float(nom_sum["optimization_alpha"]) == pytest.approx(expected_alpha, abs=1.5)
