"""
Fast Single-Session Real Chromium 9-Scenario Raw-JSON GUI Oracle (`0.3.0`).

Reuses ONE `LiveAppServer` + ONE headless `CdpBrowser` session across all 9 foundational
scenarios (`empty`, `quick_start_no_import`, `partial_import_4mo`, and all 6 bundled 12-month
sample households), independently reading each raw `.json` backup archive and asserting that
rendered Chromium DOM text, input values, provenance badges, and `getComputedStyle(...).display`
visibility across `Overview`, `Accounts`, `Projections`, and `Settings` match the raw data with
zero hidden defaults or silent overrides.
"""

from __future__ import annotations
from ebenezer.finance.date_utils import eastern_today

from datetime import date
import json
from pathlib import Path
import re
from typing import Any, Dict, List

import pytest

from sample_fixtures import (
    compute_raw_json_register_cash_flow_oracle,
    fixture_path,
    shift_sample_dates,
)
from tests.e2e._cdp_helper import DESKTOP_VIEWPORT, CdpBrowser, LiveAppServer, ViewportSpec
from tests.e2e._helpers import api_json
from ebenezer.capex_engine import (
    calculate_normalized_run_rate,
    compute_capex_sinking_fund_telemetry,
)
from ebenezer.config import (
    CASH_ACCOUNT_TYPES,
    INVESTMENT_ACCOUNT_TYPES,
    RETIREMENT_SPEND_MODE_PLANNED_BUDGET,
)
from ebenezer.database import get_db_connection
from ebenezer.finance.lifecycle import detect_life_stage
from ebenezer.market_data import ensure_market_data_seeded

pytestmark = pytest.mark.gui

NINE_ORACLE_SCENARIOS = (
    "empty",
    "quick_start_no_import",
    "partial_import_4mo",
    "starter_debt_paydown",
    "demo_data",
    "pre_retirement_catchup",
    "early_retiree_aca_bridge",
    "medicare_conversion_window",
    "rmd_and_inherited_ira",
)

NINE_ORACLE_SCENARIO_GROUPS = (
    NINE_ORACLE_SCENARIOS[0:3],
    NINE_ORACLE_SCENARIOS[3:6],
    NINE_ORACLE_SCENARIOS[6:9],
)

EXT_RET_CONTRIB_CATS = {
    "contribution",
    "nondeductible_ira_contribution",
    "employer_match",
}


def _parse_currency_dollars(text: str) -> float:
    cleaned = str(text or "").strip()
    is_neg = cleaned.startswith("-") or ("(" in cleaned and ")" in cleaned)
    digits = re.sub(r"[^0-9.]", "", cleaned)
    if not digits:
        raise AssertionError(f"Unable to parse currency from {text!r}")
    val = float(digits)
    return -val if is_neg else val


def _parse_pct(text: str) -> float:
    m = re.search(r"(-?\d+(?:\.\d+)?)\s*%", str(text or ""))
    if not m:
        raise AssertionError(f"Unable to parse percentage from {text!r}")
    return float(m.group(1))


def _latest_prices_from_sqlite(db_path: Path, today_iso: str) -> Dict[str, tuple[str, float]]:
    with get_db_connection(db_path=db_path, write=False) as conn:
        rows = conn.execute(
            """
            SELECT mp.ticker, mp.price_date, mp.close_price
            FROM market_prices mp
            JOIN (
                SELECT ticker, MAX(price_date) AS max_dt
                FROM market_prices
                WHERE price_date <= ?
                GROUP BY ticker
            ) latest
              ON latest.ticker = mp.ticker AND latest.max_dt = mp.price_date
            """,
            (today_iso,),
        ).fetchall()
    return {
        str(r["ticker"]).upper(): (str(r["price_date"])[:10], float(r["close_price"]))
        for r in rows
    }


def _compute_independent_raw_json_oracle(
    shifted_doc: Dict[str, Any],
    *,
    latest_prices: Dict[str, tuple[str, float]],
    today: date,
) -> Dict[str, Any]:
    today_iso = today.isoformat()
    tables = shifted_doc["tables"]
    prof = tables["user_profile"][0]
    accounts = tables.get("accounts", [])
    txs = tables.get("transactions", [])
    capex_items = tables.get("capex_items", [])

    open_accounts = [a for a in accounts if not bool(a.get("is_closed"))]

    active_today_txs = [
        t
        for t in txs
        if str(t.get("reconcile_status") or "active") != "superseded"
        and str(t["posted_date"])[:10] <= today_iso
    ]

    cash_by_acct: Dict[int, float] = {int(a["id"]): 0.0 for a in open_accounts}
    shares_by_acct: Dict[int, Dict[str, float]] = {int(a["id"]): {} for a in open_accounts}
    last_tx_price: Dict[str, tuple[str, float]] = {}

    for t in sorted(active_today_txs, key=lambda r: (str(r["posted_date"]), int(r["id"]))):
        aid = int(t["account_id"])
        if aid not in cash_by_acct:
            continue
        cash_by_acct[aid] += float(t.get("amount") or 0.0)
        sym = str(t.get("ticker") or "").strip().upper()
        sh_delta = float(t.get("shares_delta") or 0.0)
        px = float(t.get("price_per_share") or 0.0)
        if sym and px > 0.0:
            last_tx_price[sym] = (str(t["posted_date"])[:10], px)
        if sym and abs(sh_delta) > 1e-9:
            cur_sh = shares_by_acct[aid].get(sym, 0.0) + sh_delta
            if abs(cur_sh) <= 1e-9:
                shares_by_acct[aid].pop(sym, None)
            else:
                shares_by_acct[aid][sym] = cur_sh

    total_nw = 0.0
    liquid_nw = 0.0
    per_open_acct_totals: Dict[str, float] = {}
    accounts_for_sinking: List[Dict[str, Any]] = []
    for a in open_accounts:
        aid = int(a["id"])
        atype = str(a["account_type"]).strip().lower()
        c_bal = cash_by_acct[aid]
        inv_val = 0.0
        for sym, sh in shares_by_acct[aid].items():
            if sh > 1e-9:
                eod_info = latest_prices.get(sym)
                tx_info = last_tx_price.get(sym)
                if eod_info is not None and (tx_info is None or tx_info[0] <= eod_info[0]):
                    px = eod_info[1]
                elif tx_info is not None:
                    px = tx_info[1]
                else:
                    px = 0.0
                inv_val += sh * px
        tot_bal = c_bal + inv_val
        per_open_acct_totals[str(a["name"])] = tot_bal
        accounts_for_sinking.append({**a, "total_balance": tot_bal, "ending_total_balance": tot_bal})
        total_nw += tot_bal
        if atype in (INVESTMENT_ACCOUNT_TYPES | CASH_ACCOUNT_TYPES):
            liquid_nw += tot_bal

    sinking_telem = compute_capex_sinking_fund_telemetry(
        capex_items=capex_items,
        accounts=accounts_for_sinking,
        as_of_date=today,
    )
    sinking_by_acct_name: Dict[str, Dict[str, Any]] = {}
    for a in open_accounts:
        aid = int(a["id"])
        acct_sink = sinking_telem["by_account_id"][aid]
        if int(acct_sink["capex_item_count"]) > 0:
            sinking_by_acct_name[str(a["name"])] = {
                "capex_item_count": int(acct_sink["capex_item_count"]),
                "accrued_reserve": float(acct_sink["capex_reserved_dollars"]),
                "balance_after_capex": float(acct_sink["balance_after_capex"]),
            }

    p1_age = today.year - int(prof["birth_year"])
    has_partner = bool(prof.get("has_partner"))
    p2_age = (
        today.year - int(prof["spouse_birth_year"])
        if has_partner and prof.get("spouse_birth_year") is not None
        else None
    )
    p1_retired = bool(prof.get("is_retired"))
    p2_retired = bool(prof.get("spouse_is_retired")) if has_partner else True
    is_retired_plan = p1_retired and (not has_partner or p2_retired)

    det = detect_life_stage(
        age=p1_age,
        retirement_age=int(prof["retirement_age"]),
        is_retired=p1_retired,
        stage_override=int(prof.get("stage_override") or 0),
        has_partner=has_partner,
        spouse_age=p2_age,
        spouse_retirement_age=(
            int(prof.get("spouse_retirement_age") or prof["retirement_age"])
            if has_partner
            else None
        ),
        spouse_is_retired=p2_retired,
    )

    open_loan_ids = {
        int(a["id"])
        for a in open_accounts
        if str(a["account_type"]).strip().lower() == "loan"
        and cash_by_acct[int(a["id"])] < -0.005
    }
    cf_oracle = compute_raw_json_register_cash_flow_oracle(
        tables,
        today=today,
        open_loan_ids=open_loan_ids,
    )
    span_days = int(cf_oracle["span_days"])
    reg_months = float(cf_oracle["register_months"])
    thresh_mos = int(prof.get("bootstrap_threshold_months", 12))
    thresh_days = {0: 0, 3: 90, 6: 180, 12: 350}[thresh_mos]
    bootstrap_eligible = thresh_mos > 0 and span_days < thresh_days

    start_pay = float(prof.get("starting_net_pay_annual") or 0.0)
    start_trad = float(prof.get("starting_trad_contrib_annual") or 0.0)
    start_roth = float(prof.get("starting_roth_hsa_contrib_annual") or 0.0)
    start_spend = float(prof.get("starting_spending_annual") or 0.0)
    eff_start_pay = 0.0 if is_retired_plan else start_pay
    eff_start_contrib = 0.0 if is_retired_plan else (start_trad + start_roth)
    has_any_starting = (eff_start_pay + eff_start_contrib + start_spend) > 0.0

    capex_telem = calculate_normalized_run_rate(
        core_annual_spend=0.0,
        essential_spend=0.0,
        discretionary_spend=0.0,
        capex_items=capex_items,
        current_year=today.year,
    )
    amortized_capex = float(capex_telem["amortized_capex_annual"])
    ongoing_delta = float(capex_telem["active_ongoing_spend_delta"])

    if bootstrap_eligible and has_any_starting:
        cf_source = "starting_estimates"
        earned = eff_start_pay
        ext_contrib = eff_start_contrib
        ss_pen = 0.0
        tax_yield = 0.0
        core_spend = start_spend
        loan_xfers = 0.0
    elif span_days == 0:
        cf_source = "empty"
        earned = 0.0
        ext_contrib = 0.0
        ss_pen = 0.0
        tax_yield = 0.0
        core_spend = 0.0
        loan_xfers = 0.0
    else:
        if thresh_mos in (3, 6) and thresh_days <= span_days < 350:
            cf_source = "register_annualized"
            scale = 365.25 / max(30, span_days)
        else:
            cf_source = "register_12m"
            scale = 1.0

        earned = float(cf_oracle["earned_unscaled"]) * scale
        ss_pen = float(cf_oracle["ss_pen_unscaled"]) * scale
        tax_yield = float(cf_oracle["yield_unscaled"]) * scale
        ext_contrib = 0.0 if is_retired_plan else (float(cf_oracle["ext_contrib_unscaled"]) * scale)
        core_spend = float(cf_oracle["core_spend_unscaled"]) * scale
        loan_xfers = sum(
            round(v * scale, 2) for v in cf_oracle["loan_xfers_by_aid_unscaled"].values()
        )

    norm_run_rate = core_spend + amortized_capex + ongoing_delta
    total_committed_outlay = norm_run_rate + loan_xfers
    eff_income = earned + ext_contrib + ss_pen + tax_yield
    show_savings_rate = bool(not is_retired_plan and (earned > 0.0 or ext_contrib > 0.0))
    if show_savings_rate:
        rate_pct = ((eff_income - total_committed_outlay) / eff_income * 100.0) if eff_income > 0.0 else 0.0
    else:
        port_funding = max(0.0, total_committed_outlay - earned - ss_pen)
        rate_pct = (port_funding / liquid_nw * 100.0) if liquid_nw > 0.0 else 0.0

    return {
        "total_nw": total_nw,
        "liquid_nw": liquid_nw,
        "open_account_totals": per_open_acct_totals,
        "cf_source": cf_source,
        "reg_months": reg_months,
        "thresh_mos": thresh_mos,
        "bootstrap_eligible": bootstrap_eligible,
        "earned": earned,
        "ss_pen": ss_pen,
        "tax_yield": tax_yield,
        "norm_run_rate": norm_run_rate,
        "total_committed_outlay": total_committed_outlay,
        "show_savings_rate": show_savings_rate,
        "rate_pct": rate_pct,
        "stage_title": str(det["name"]),
        "p1_name": str(prof["person_1_name"]),
        "birth_year": int(prof["birth_year"]),
        "p1_retired": p1_retired,
        "p2_retired": p2_retired,
        "has_partner": has_partner,
        "ret_spend_mode": str(prof.get("retirement_spend_mode") or "match_current"),
        "planned_ret_spend": float(prof.get("planned_retirement_spend") or 0.0),
        "ss_fra": float(prof.get("ss_annual_fra") or 0.0),
        "sinking_by_acct_name": sinking_by_acct_name,
        "total_capex_reserved": float(sinking_telem["total_reserved_dollars"]),
        "sinking_items": [
            {
                "name": str(it["name"]),
                "accrued_reserve": float(it["accrued_reserve"]),
            }
            for it in sinking_telem["items"]
        ],
    }


@pytest.mark.parametrize(
    "scenario_group",
    NINE_ORACLE_SCENARIO_GROUPS,
    ids=("empty_and_partial", "accum_samples", "retiree_samples"),
)
def test_nine_scenario_raw_json_gui_oracle_across_tabs(
    e2e_live_server: LiveAppServer,
    cdp_browser: CdpBrowser,
    empty_db_path: Path,
    scenario_group: tuple[str, ...],
) -> None:
    """
    Real Chromium GUI oracle across all 9 foundational scenarios (3 balanced groups of 3):
    verifies rendered DOM numbers, provenance banners, unfunded/unconfigured honesty,
    and conditional Settings field visibility against independent raw-JSON math.
    """
    today = eastern_today()
    today_iso = today.isoformat()
    ensure_market_data_seeded(db_path=empty_db_path)

    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/?skip_onboarding=1", dismiss_onboarding=False)

    for scenario in scenario_group:
        raw_doc = json.loads(fixture_path(scenario).read_text(encoding="utf-8"))
        shifted_doc = shift_sample_dates(json.loads(json.dumps(raw_doc)), today=today)
        shifted_doc["tables"]["user_profile"][0]["mc_runs"] = 60
        st_imp, imp_res = api_json(
            e2e_live_server.base_url, "POST", "/api/backup/import", shifted_doc
        )
        assert st_imp == 200, f"{scenario}: import failed ({st_imp}): {imp_res}"

        scenario_tickers = sorted(
            {
                str(t.get("ticker") or "").strip().upper()
                for t in shifted_doc["tables"].get("transactions", [])
                if str(t.get("ticker") or "").strip()
            }
        )
        if scenario_tickers:
            ensure_market_data_seeded(db_path=empty_db_path, extra_tickers=scenario_tickers)
        latest_prices = _latest_prices_from_sqlite(empty_db_path, today_iso)
        oracle = _compute_independent_raw_json_oracle(
            shifted_doc, latest_prices=latest_prices, today=today
        )

        # Refresh client state in-place inside the single Chromium session (0 full reloads)
        cdp_browser.eval_js(
            "(async () => { await window.WC.api.refreshDashboard({ resetDirtyForms: true }); return true; })()",
            await_promise=True,
        )
        cdp_browser.wait_idle()

        # 1. OVERVIEW TAB
        cdp_browser.navigate_tab("overview")
        ov_dom = cdp_browser.eval_js(
            """(() => {
                const prov = document.querySelector('[data-cashflow-provenance]');
                const normRow = Array.from(document.querySelectorAll('[data-widget-id="cash_flow_run_rate"] .app-freshness-row'))
                    .find((r) => (r.textContent || '').includes('Normalized annual outflows'));
                return {
                    nwText: document.getElementById('overview-networth-total')?.textContent?.trim() || '',
                    liqText: document.getElementById('overview-liquid-total')?.textContent?.trim() || '',
                    rateLabel: document.getElementById('overview-runrate-label')?.textContent?.trim() || '',
                    rateText: document.getElementById('overview-runrate-rate')?.textContent?.trim() || '',
                    normOutflowText: normRow ? normRow.querySelector('strong')?.textContent?.trim() || '' : '',
                    cfText: document.querySelector('[data-widget-id="cash_flow_run_rate"]')?.innerText || '',
                    provAttr: prov ? prov.getAttribute('data-cashflow-provenance') : null,
                    provDisplay: prov ? getComputedStyle(prov).display : 'none',
                    provText: prov ? prov.innerText : '',
                };
            })()"""
        )

        assert _parse_currency_dollars(ov_dom["nwText"]) == pytest.approx(
            oracle["total_nw"], rel=1e-4, abs=2.0
        ), f"{scenario}: Overview Net Worth DOM {ov_dom['nwText']!r} != oracle {oracle['total_nw']:.2f}"
        assert _parse_currency_dollars(ov_dom["liqText"]) == pytest.approx(
            oracle["liquid_nw"], rel=1e-4, abs=2.0
        ), f"{scenario}: Overview Liquid DOM {ov_dom['liqText']!r} != oracle {oracle['liquid_nw']:.2f}"
        expected_rate_lbl = "Savings Rate" if oracle["show_savings_rate"] else "Withdrawal Rate"
        assert ov_dom["rateLabel"] == expected_rate_lbl, (
            f"{scenario}: Overview rate label {ov_dom['rateLabel']!r} != {expected_rate_lbl!r}"
        )
        assert _parse_pct(ov_dom["rateText"]) == pytest.approx(
            oracle["rate_pct"], abs=0.2
        ), f"{scenario}: Overview rate {ov_dom['rateText']!r} != oracle {oracle['rate_pct']:.2f}%"
        assert _parse_currency_dollars(ov_dom["normOutflowText"]) == pytest.approx(
            oracle["total_committed_outlay"], rel=1e-4, abs=2.0
        ), f"{scenario}: Overview normalized outflows {ov_dom['normOutflowText']!r} != oracle {oracle['total_committed_outlay']:.2f}"
        assert "Manual override" not in ov_dom["cfText"], f"{scenario}: legacy badge leaked"

        if scenario == "quick_start_no_import":
            assert ov_dom["provAttr"] == "starting_estimates"
            assert ov_dom["provDisplay"] != "none"
            assert "Starting estimates" in ov_dom["provText"]
        elif scenario == "partial_import_4mo":
            assert ov_dom["provAttr"] == "register_annualized"
            assert ov_dom["provDisplay"] != "none"
            assert "Annualized from" in ov_dom["provText"]
        else:
            assert ov_dom["provAttr"] is None, (
                f"{scenario}: unexpected Overview provenance badge {ov_dom['provAttr']!r}"
            )

        # 2. ACCOUNTS TAB
        cdp_browser.navigate_tab("accounts")
        acct_dom = cdp_browser.eval_js(
            """(() => {
                const rows = Array.from(document.querySelectorAll('#register-accounts-tbody tr[data-acct-row-id]'));
                const byName = {};
                rows.forEach((tr) => {
                    const aid = tr.getAttribute('data-acct-row-id');
                    const nameBtn = tr.querySelector('[data-select-register-account]');
                    const name = nameBtn ? nameBtn.textContent.trim() : '';
                    const afterEl = tr.querySelector(`[data-acct-after-capex-for="${aid}"]`);
                    byName[name] = {
                        id: aid,
                        afterCapexText: afterEl ? afterEl.textContent.trim() : null,
                    };
                });
                return {
                    rowCount: rows.length,
                    tbodyText: document.getElementById('register-accounts-tbody')?.innerText || '',
                    byName,
                };
            })()"""
        )
        assert acct_dom["rowCount"] == len(oracle["open_account_totals"]), (
            f"{scenario}: Accounts open row count {acct_dom['rowCount']} != {len(oracle['open_account_totals'])}"
        )
        for acct_name in oracle["open_account_totals"]:
            assert acct_name in acct_dom["tbodyText"], (
                f"{scenario}: open account {acct_name!r} missing from Accounts table"
            )
            row_info = acct_dom["byName"].get(acct_name)
            assert row_info is not None, f"{scenario}: row metadata missing for {acct_name!r}"
            if acct_name in oracle["sinking_by_acct_name"]:
                expected_sink = oracle["sinking_by_acct_name"][acct_name]
                sub_text = row_info["afterCapexText"] or ""
                assert "After big purchases:" in sub_text, (
                    f"{scenario}: {acct_name!r} missing 'After big purchases:' subline: {sub_text!r}"
                )
                m_after = re.search(r"After big purchases:\s*(-?\$[0-9,]+(?:\.[0-9]+)?)", sub_text)
                m_res = re.search(r"\((-?\$[0-9,]+(?:\.[0-9]+)?)\s+reserved", sub_text)
                assert m_after is not None and m_res is not None, (
                    f"{scenario}: unable to parse sinking-fund amounts from {sub_text!r}"
                )
                assert _parse_currency_dollars(m_after.group(1)) == pytest.approx(
                    expected_sink["balance_after_capex"], abs=1.5
                ), (
                    f"{scenario}: {acct_name!r} balance_after_capex DOM {m_after.group(1)} "
                    f"!= oracle {expected_sink['balance_after_capex']:.2f}"
                )
                assert _parse_currency_dollars(m_res.group(1)) == pytest.approx(
                    expected_sink["accrued_reserve"], abs=1.5
                ), (
                    f"{scenario}: {acct_name!r} accrued_reserve DOM {m_res.group(1)} "
                    f"!= oracle {expected_sink['accrued_reserve']:.2f}"
                )
                # Select the sinking-fund account and verify detail header + #account-sinking-fund-popover
                pop_check = cdp_browser.eval_js(
                    f"""(async () => {{
                        const selBtn = document.querySelector('[data-select-register-account="{row_info["id"]}"]');
                        selBtn.click();
                        await new Promise((r) => setTimeout(r, 150));
                        const titleText = document.getElementById('register-detail-title')?.textContent?.trim() || '';
                        const infoBtn = document.getElementById('btn-account-sinking-fund-info');
                        const popEl = document.getElementById('account-sinking-fund-popover');
                        const btnVisible = Boolean(infoBtn && !infoBtn.hidden && getComputedStyle(infoBtn).display !== 'none');
                        let opened = false;
                        let popText = '';
                        if (btnVisible && popEl) {{
                            infoBtn.click();
                            await new Promise((r) => setTimeout(r, 50));
                            opened = popEl.matches(':popover-open');
                            popText = popEl.textContent || '';
                            if (opened && typeof popEl.hidePopover === 'function') popEl.hidePopover();
                        }}
                        const acctSel = document.getElementById('register-account-filter');
                        if (acctSel) {{
                            acctSel.value = 'all';
                            acctSel.dispatchEvent(new Event('change', {{ bubbles: true }}));
                            await new Promise((r) => setTimeout(r, 100));
                        }}
                        return {{ titleText, btnVisible, opened, popText }};
                    }})()""",
                    await_promise=True,
                )
                assert pop_check["btnVisible"] is True and pop_check["opened"] is True, (
                    f"{scenario}: #account-sinking-fund-popover failed to open on {acct_name!r}: {pop_check}"
                )
                assert "After Big Purchases (Sinking-Fund Reserve)" in pop_check["popText"]
                assert "Reserved today" in pop_check["popText"]
                m_hdr = re.search(
                    r"After big purchases\s+(-?\$[0-9,]+(?:\.[0-9]+)?)",
                    pop_check["titleText"],
                )
                assert m_hdr is not None and _parse_currency_dollars(m_hdr.group(1)) == pytest.approx(
                    expected_sink["balance_after_capex"], abs=1.5
                )
            else:
                assert row_info["afterCapexText"] is None, (
                    f"{scenario}: unexpected sinking-fund subline on unfunded account {acct_name!r}: "
                    f"{row_info['afterCapexText']!r}"
                )

        # 3. PROJECTIONS TAB
        cdp_browser.navigate_tab("projections")
        proj_dom = cdp_browser.eval_js(
            """(() => {
                const strip = document.getElementById('stage-headline-strip');
                const prov = strip ? strip.querySelector('[data-cashflow-provenance]') : null;
                const gridText = document.getElementById('dashboard-grid')?.innerText || '';
                const capexSummaryText = document.querySelector('#capex-accordion > summary')?.textContent || '';
                return {
                    stageTitle: strip?.querySelector('strong')?.textContent?.trim() || '',
                    provAttr: prov ? prov.getAttribute('data-cashflow-provenance') : null,
                    provDisplay: prov ? getComputedStyle(prov).display : 'none',
                    gridText,
                    capexSummaryText,
                };
            })()"""
        )
        if oracle["total_capex_reserved"] >= 1.0:
            m_tot_res = re.search(
                r"(\$[0-9,]+(?:\.[0-9]+)?)\s+reserved", proj_dom["capexSummaryText"]
            )
            assert m_tot_res is not None, (
                f"{scenario}: expected reserved badge in #capex-accordion summary: {proj_dom['capexSummaryText']!r}"
            )
            assert _parse_currency_dollars(m_tot_res.group(1)) == pytest.approx(
                oracle["total_capex_reserved"], abs=1.5
            )
        assert proj_dom["stageTitle"] == oracle["stage_title"], (
            f"{scenario}: Projections stage title {proj_dom['stageTitle']!r} != {oracle['stage_title']!r}"
        )
        if scenario == "quick_start_no_import":
            assert proj_dom["provAttr"] == "starting_estimates" and proj_dom["provDisplay"] != "none"
        elif scenario == "partial_import_4mo":
            assert proj_dom["provAttr"] == "register_annualized" and proj_dom["provDisplay"] != "none"
        else:
            assert proj_dom["provAttr"] is None

        for bad_tok in ("NaN", "Infinity", "undefined"):
            assert bad_tok not in proj_dom["gridText"], (
                f"{scenario}: corrupted token {bad_tok!r} rendered on Projections"
            )

        if scenario == "empty":
            for phantom in ("$1,000,000", "$96,000", "$74,000", "$42,000", "$36,000"):
                assert phantom not in proj_dom["gridText"], (
                    f"empty scenario leaked phantom dollar default {phantom!r} onto Projections!"
                )
            # Also verify Stage 4 preview on `empty` renders unconfigured SS message (zero $36k fake table)
            api_json(e2e_live_server.base_url, "PATCH", "/api/profile", {"stage_override": 4})
            cdp_browser.eval_js(
                "(async () => { await window.WC.api.refreshDashboard({ resetDirtyForms: true }); return true; })()",
                await_promise=True,
            )
            cdp_browser.wait_idle()
            s4_text = cdp_browser.eval_js(
                "document.querySelector('[data-stage-calculator=\"stage4-ss-claiming\"]')?.innerText || ''"
            )
            assert "Enter your estimated Social Security at age 67 in Settings" in s4_text
            assert "$36,000" not in s4_text
            api_json(e2e_live_server.base_url, "PATCH", "/api/profile", {"stage_override": 0})
            cdp_browser.eval_js(
                "(async () => { await window.WC.api.refreshDashboard({ resetDirtyForms: true }); return true; })()",
                await_promise=True,
            )
            cdp_browser.wait_idle()

        # 4. SETTINGS TAB
        cdp_browser.navigate_tab("settings")
        set_dom = cdp_browser.eval_js(
            """(() => {
                const startAcc = document.getElementById('starting-estimates-accordion');
                const startFs = document.getElementById('starting-estimates-fieldset');
                const retWrap = document.getElementById('prof-ret-age-wrap');
                const spRetWrap = document.getElementById('prof-spouse-ret-age-wrap');
                const p2Grid = document.getElementById('person-2-fields-grid');
                const plannedWrap = document.getElementById('prof-planned-retirement-spend-wrap');
                return {
                    startEstAccDisplay: startAcc ? getComputedStyle(startAcc).display : 'missing',
                    startEstOpen: Boolean(startAcc && startAcc.open),
                    startEstFsHidden: Boolean(startFs && startFs.hidden),
                    retAgeDisplay: retWrap ? getComputedStyle(retWrap).display : 'missing',
                    retAgeDisabled: Boolean(document.getElementById('prof-ret-age')?.disabled),
                    spRetAgeDisplay: spRetWrap ? getComputedStyle(spRetWrap).display : 'missing',
                    spRetAgeDisabled: Boolean(document.getElementById('prof-spouse-ret-age')?.disabled),
                    p2GridDisplay: p2Grid ? getComputedStyle(p2Grid).display : 'missing',
                    plannedSpendDisplay: plannedWrap ? getComputedStyle(plannedWrap).display : 'missing',
                    plannedSpendDisabled: Boolean(document.getElementById('prof-planned-retirement-spend')?.disabled),
                    p1Name: document.getElementById('prof-p1-name')?.value || '',
                    birthYear: Number(document.getElementById('prof-birth-year')?.value || 0),
                    isRetired: document.getElementById('prof-is-retired')?.value || '',
                    retSpendMode: document.getElementById('prof-retirement-spend-mode')?.value || '',
                    bootThresh: Number(document.getElementById('prof-bootstrap-threshold')?.value ?? -1),
                    ssFra: Number(document.getElementById('prof-ss-fra')?.value ?? -1),
                };
            })()"""
        )

        assert set_dom["startEstAccDisplay"] != "none"
        assert set_dom["startEstFsHidden"] is False
        assert set_dom["startEstOpen"] is bool(oracle["bootstrap_eligible"]), (
            f"{scenario}: expected #starting-estimates-accordion.open == {oracle['bootstrap_eligible']}"
        )

        assert set_dom["retAgeDisplay"] != "none"
        assert set_dom["retAgeDisabled"] is bool(oracle["p1_retired"]), (
            f"{scenario}: #prof-ret-age.disabled mismatch for p1_retired={oracle['p1_retired']}"
        )

        if oracle["has_partner"]:
            assert set_dom["p2GridDisplay"] != "none"
            assert set_dom["spRetAgeDisplay"] != "none"
            assert set_dom["spRetAgeDisabled"] is bool(oracle["p2_retired"])
        else:
            assert set_dom["p2GridDisplay"] == "none"

        assert set_dom["plannedSpendDisplay"] != "none"
        assert set_dom["plannedSpendDisabled"] is (
            oracle["ret_spend_mode"] != RETIREMENT_SPEND_MODE_PLANNED_BUDGET
        )

        assert set_dom["p1Name"] == oracle["p1_name"]
        assert set_dom["birthYear"] == oracle["birth_year"]
        assert set_dom["isRetired"] == ("true" if oracle["p1_retired"] else "false")
        assert set_dom["retSpendMode"] == oracle["ret_spend_mode"]
        assert set_dom["bootThresh"] == oracle["thresh_mos"]
        assert set_dom["ssFra"] == pytest.approx(oracle["ss_fra"], abs=0.01)

        cdp_browser.assert_clean(f"oracle:{scenario}")


# ---------------------------------------------------------------------------
# 6 Core User Journeys in Real Headless Chrome (3 Viewports)
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
INSTITUTIONS_DIR = REPO_ROOT / "tests" / "fixtures" / "institutions"
BURNDOWN_DIR = REPO_ROOT / "tests" / "fixtures" / "burndown"

JOURNEY_VIEWPORTS = (
    ViewportSpec(375, 812, 2.0, True),
    ViewportSpec(768, 1024, 2.0, True),
    ViewportSpec(1440, 960, 1.0, False),
)

_BROWSER_HELPERS_JS = r"""
const waitUntil = async (pred, label = "condition", timeoutMs = 45000) => {
  const deadline = performance.now() + timeoutMs;
  while (performance.now() < deadline) {
    const val = await pred();
    if (val) return val;
    await new Promise((r) => setTimeout(r, 25));
  }
  throw new Error("Timed out waiting for " + label);
};
const waitAppIdle = async (label = "idle") => {
  await new Promise((r) => setTimeout(r, 20));
  await waitUntil(() => {
    const busy = document.getElementById("global-busy-banner");
    const tabs = document.querySelector(".app-tabs");
    const main = document.querySelector(".app-main");
    return (
      (!busy || busy.hidden === true) &&
      (!tabs || !tabs.inert) &&
      (!main || !main.inert) &&
      (window.__wcInFlightFetches || 0) === 0 &&
      (window.WC?.state?.busyDepth || 0) === 0
    );
  }, label);
};
const setVal = (el, val) => {
  if (!el) throw new Error("Missing element in setVal");
  if (el.type === "checkbox") {
    el.checked = Boolean(val);
  } else {
    el.value = String(val);
  }
  el.dispatchEvent(new Event("input", { bubbles: true }));
  el.dispatchEvent(new Event("change", { bubbles: true }));
};
const attachFile = (inputEl, content, filename, mimeType) => {
  const dt = new DataTransfer();
  dt.items.add(new File([content], filename, { type: mimeType }));
  inputEl.files = dt.files;
  inputEl.dispatchEvent(new Event("change", { bubbles: true }));
};
"""


@pytest.mark.parametrize("viewport", JOURNEY_VIEWPORTS, ids=("375x812", "768x1024", "1440x960"))
def test_journey_1_welcome_wizard_quickstart_reopen_and_edit_in_place(
    e2e_live_server: LiveAppServer,
    cdp_browser: CdpBrowser,
    empty_db_path: Path,
    viewport: ViewportSpec,
) -> None:
    """
    Journey 1: Welcome Wizard (quick start -> accounts -> finish -> reopen -> edit in place;
    folds `T2-01` non-duplicating account hydration on reopen and `T2-02` prose-safe error formatting).
    """
    today = eastern_today()
    cur_yr = today.year
    ensure_market_data_seeded(db_path=empty_db_path)

    cdp_browser.set_viewport(viewport)
    cdp_browser.goto("/?skip_onboarding=1#overview", dismiss_onboarding=False)
    cdp_browser.assert_no_horizontal_overflow(f"j1:boot:{viewport.width}")

    res = cdp_browser.eval_js(
        f"""(async () => {{
            {_BROWSER_HELPERS_JS}
            const curYr = {cur_yr};

            // T2-02: formatApiErrorDetail preserves English prose while humanizing snake_case & loc paths
            const msgCost = window.WC.api.formatApiErrorDetail(
              {{ detail: "Enter a positive cost basis for 'SPY' on 'Taxable Brokerage'." }},
              "HTTP 400"
            );
            const msgAge = window.WC.api.formatApiErrorDetail(
              {{ detail: "Plan end age must exceed retirement age and current state." }},
              "HTTP 400"
            );
            const msgSnake = window.WC.api.formatApiErrorDetail(
              {{ detail: "Invalid state_tax_rate value." }},
              "HTTP 400"
            );
            const msgLoc = window.WC.api.formatApiErrorDetail(
              {{ detail: [{{ loc: ["body", "age"], msg: "Input should be greater than or equal to 18" }}] }},
              "HTTP 422"
            );
            const t202Ok = (
              msgCost.includes("positive cost basis") &&
              !msgCost.includes("Cost or proceeds") &&
              msgAge === "Plan end age must exceed retirement age and current state." &&
              !msgSnake.includes("state_tax_rate") &&
              msgLoc.startsWith("Current age:")
            );

            // Empty Overview renders reopen wizard trigger -> opens Step 1 -> Skip sets onboarding_completed only
            const emptyOpenBtn = document.querySelector('[data-reopen-welcome-wizard="true"]');
            if (!emptyOpenBtn) throw new Error("Missing [data-reopen-welcome-wizard]");
            emptyOpenBtn.click();
            const wizDlg = document.getElementById("welcome-wizard-dialog");
            await waitUntil(() => wizDlg && wizDlg.open, "wizard open step 1");
            const step1Badge = document.getElementById("welcome-wizard-step-badge")?.textContent?.trim();
            const step1PillCurrent = document.querySelector('[data-wizard-step-pill="1"]')?.getAttribute("aria-current");

            document.getElementById("btn-skip-welcome-wizard").click();
            await waitUntil(() => !wizDlg.open, "wizard skip close");
            await waitAppIdle("after skip");
            const profSkip = await window.WC.api.request("/api/profile");
            const skipOk = profSkip.onboarding_completed === true && profSkip.profile_configured === false;

            // Reopen from Settings -> Quick Start -> Step 2 (partner + retired toggles) -> Step 3 -> Step 4 -> Finish
            await window.WC.selectAppTab("settings");
            await waitAppIdle("settings tab");
            document.getElementById("btn-reopen-welcome-wizard").click();
            await waitUntil(() => wizDlg.open, "wizard reopen");
            document.querySelector('[data-wizard-path="quick_start"]').click();
            await waitUntil(() => !document.getElementById("wizard-step-2").hidden, "step 2 visible");
            const step2PillCurrent = document.querySelector('[data-wizard-step-pill="2"]')?.getAttribute("aria-current");
            const step1PillAfter = document.querySelector('[data-wizard-step-pill="1"]')?.getAttribute("aria-current");

            document.getElementById("btn-wizard-back-2").click();
            await waitUntil(() => !document.getElementById("wizard-step-1").hidden, "back to step 1");
            document.querySelector('[data-wizard-path="quick_start"]').click();
            await waitUntil(() => !document.getElementById("wizard-step-2").hidden, "step 2 again");

            setVal(document.getElementById("wiz-has-partner"), true);
            const partnerRevealed = !document.getElementById("wiz-partner-fields").hidden;
            setVal(document.getElementById("wiz-is-retired"), "true");
            const retHiddenWhenRetired = document.getElementById("wiz-ret-age-wrap").hidden === true;
            setVal(document.getElementById("wiz-is-retired"), "false");
            const retShownWhenWorking = document.getElementById("wiz-ret-age-wrap").hidden === false;

            setVal(document.getElementById("wiz-p1-name"), "Alex Rivera");
            setVal(document.getElementById("wiz-birth-year"), curYr - 40);
            setVal(document.getElementById("wiz-ret-age"), 60);
            setVal(document.getElementById("wiz-p2-name"), "Jordan Rivera");
            setVal(document.getElementById("wiz-spouse-birth-year"), curYr - 38);
            setVal(document.getElementById("wiz-spouse-is-retired"), "false");
            setVal(document.getElementById("wiz-spouse-ret-age"), 60);
            setVal(document.getElementById("wiz-filing-status"), "married_filing_jointly");
            setVal(document.getElementById("wiz-state"), "CO");
            setVal(document.getElementById("wiz-ss-fra"), 32000);
            setVal(document.getElementById("wiz-spouse-ss-fra"), 28000);
            setVal(document.getElementById("wiz-starting-net-pay"), 130000);
            setVal(document.getElementById("wiz-starting-trad-contrib"), 18000);
            setVal(document.getElementById("wiz-starting-roth-contrib"), 10000);
            setVal(document.getElementById("wiz-starting-spend"), 72000);

            document.getElementById("wizard-step2-form").requestSubmit(document.getElementById("btn-wizard-next-2"));
            await waitUntil(() => !document.getElementById("wizard-step-3").hidden, "step 3 visible");
            await waitAppIdle("after step 2 save");

            document.getElementById("btn-wizard-add-account-row").click();
            const rowsAdded = document.querySelectorAll("#wizard-accounts-tbody tr[data-wiz-acct-row]").length;
            document.querySelector('[data-wiz-remove-row="3"]')?.click();
            const rowsAfterRm = document.querySelectorAll("#wizard-accounts-tbody tr[data-wiz-acct-row]").length;

            const setWizAcct = (idx, field, val) =>
              setVal(document.querySelector(`[data-wiz-acct-field="${{field}}"][data-wiz-row="${{idx}}"]`), val);

            setWizAcct(0, "name", "Primary Checking");
            setWizAcct(0, "account_type", "checking");
            setWizAcct(0, "owner", "joint");
            setWizAcct(0, "cash_balance", "6500");

            setWizAcct(1, "name", "Workplace Savings Plan");
            setWizAcct(1, "account_type", "traditional");
            setWizAcct(1, "is_employer_plan", true);
            setWizAcct(1, "owner", "person_1");
            setWizAcct(1, "cash_balance", "10000");

            setWizAcct(2, "name", "Old 401(k) Rollover IRA");
            setWizAcct(2, "account_type", "traditional");
            setWizAcct(2, "is_employer_plan", false);
            setWizAcct(2, "owner", "person_2");
            setWizAcct(2, "cash_balance", "15000");

            document.querySelector('[data-wiz-add-holding="1"]').click();
            document.querySelector('[data-wiz-add-holding="1"]').click();
            document.querySelector('[data-wiz-remove-pos="1:1"]').click();
            setVal(document.querySelector('[data-wiz-pos-field="ticker"][data-wiz-row="1"][data-wiz-pos="0"]'), "SPY");
            setVal(document.querySelector('[data-wiz-pos-field="shares"][data-wiz-row="1"][data-wiz-pos="0"]'), "40");
            setVal(document.querySelector('[data-wiz-pos-field="cost_basis"][data-wiz-row="1"][data-wiz-pos="0"]'), "18000");

            document.getElementById("wizard-step3-form").requestSubmit(document.getElementById("btn-wizard-next-3"));
            await waitUntil(() => !document.getElementById("wizard-step-4").hidden, "step 4 visible");
            await waitAppIdle("after step 3 save");

            document.getElementById("btn-wizard-back-4").click();
            await waitUntil(() => !document.getElementById("wizard-step-3").hidden, "back from 4 to 3");
            document.getElementById("wizard-step3-form").requestSubmit(document.getElementById("btn-wizard-next-3"));
            await waitUntil(() => !document.getElementById("wizard-step-4").hidden, "step 4 again");
            await waitAppIdle("after step 3 re-save");

            const disclosure = document.getElementById("wizard-quote-fetch-disclosure")?.textContent || "";
            let dlCount = 0;
            const origAnchorClick = HTMLAnchorElement.prototype.click;
            HTMLAnchorElement.prototype.click = function () {{
              if (this.hasAttribute("download")) {{ dlCount++; return; }}
              return origAnchorClick.apply(this, arguments);
            }};
            try {{
              document.getElementById("btn-wizard-export-backup").click();
              await waitUntil(() => dlCount === 1, "wizard backup download");
            }} finally {{
              HTMLAnchorElement.prototype.click = origAnchorClick;
            }}

            document.getElementById("btn-finish-welcome-wizard").click();
            await waitUntil(() => !wizDlg.open, "wizard finish close");
            await waitAppIdle("after wizard finish");

            // T2-01: Reopen Wizard -> hydrates Primary Checking = 6500 -> edit to 7000 in place (zero duplicate accounts!)
            await window.WC.selectAppTab("settings");
            await waitAppIdle("settings before reopen");
            document.getElementById("btn-reopen-welcome-wizard").click();
            await waitUntil(() => wizDlg.open, "wizard reopen 2");
            document.querySelector('[data-wizard-path="quick_start"]').click();
            await waitUntil(() => !document.getElementById("wizard-step-2").hidden, "reopen step 2");
            document.getElementById("wizard-step2-form").requestSubmit(document.getElementById("btn-wizard-next-2"));
            await waitUntil(() => !document.getElementById("wizard-step-3").hidden, "reopen step 3");
            await waitAppIdle("reopen step 3 idle");

            const hydratedCash = String(
              document.querySelector('[data-wiz-acct-field="cash_balance"][data-wiz-row="0"]')?.value || ""
            );
            setWizAcct(0, "cash_balance", "7000");
            document.getElementById("wizard-step3-form").requestSubmit(document.getElementById("btn-wizard-next-3"));
            await waitUntil(() => !document.getElementById("wizard-step-4").hidden, "reopen step 4");
            await waitAppIdle("reopen step 4 idle");
            document.getElementById("btn-finish-welcome-wizard").click();
            await waitUntil(() => !wizDlg.open, "reopen finish close");
            await waitAppIdle("reopen finish idle");

            const accts = await window.WC.api.request("/api/accounts");
            const primChk = accts.find((a) => a.name === "Primary Checking");
            const wpAcct = accts.find((a) => a.name === "Workplace Savings Plan");
            const rollAcct = accts.find((a) => a.name === "Old 401(k) Rollover IRA");

            // Verify immediate Settings edit after Wizard saves with HTTP 200 (zero 409)
            await window.WC.selectAppTab("settings");
            await waitAppIdle("settings post-wizard");
            setVal(document.getElementById("prof-p1-name"), "Alex R. Updated");
            await window.WC.getTab("settings").flushPendingSaveOnly();
            await waitAppIdle("profile flush post-wizard");
            const profFinal = await window.WC.api.request("/api/profile");

            return {{
              t202Ok,
              step1Badge,
              pillCurrentOk: step1PillCurrent === "step" && step2PillCurrent === "step" && !step1PillAfter,
              skipOk,
              partnerRevealed,
              retHiddenWhenRetired,
              retShownWhenWorking,
              rowsAdded,
              rowsAfterRm,
              disclosureOk: disclosure.includes("zero account balances") && !document.getElementById("wiz-enable-yahoo"),
              dlCount,
              hydratedCash,
              acctCount: accts.length,
              primCash: primChk ? Number(primChk.cash_balance) : -1,
              wpEmployer: Boolean(wpAcct && wpAcct.is_employer_plan === true),
              rollNotEmployer: Boolean(rollAcct && rollAcct.is_employer_plan === false),
              profConfigured: Boolean(profFinal.profile_configured),
              finalName: profFinal.person_1_name,
              cfSource: window.WC.state.payload?.widgets?.cash_flow_run_rate?.cash_flow_source,
            }};
        }})()""",
        await_promise=True,
    )
    assert res["t202Ok"] is True
    assert res["step1Badge"] == "Step 1 of 4"
    assert res["pillCurrentOk"] is True
    assert res["skipOk"] is True
    assert res["partnerRevealed"] is True
    assert res["retHiddenWhenRetired"] is True and res["retShownWhenWorking"] is True
    assert res["rowsAdded"] == 4 and res["rowsAfterRm"] == 3
    assert res["disclosureOk"] is True and res["dlCount"] == 1
    assert res["hydratedCash"] == "6500"
    assert res["acctCount"] == 3
    assert res["primCash"] == pytest.approx(7000.0, abs=0.01)
    assert res["wpEmployer"] is True and res["rollNotEmployer"] is True
    assert res["profConfigured"] is True and res["finalName"] == "Alex R. Updated"
    assert res["cfSource"] == "starting_estimates"
    cdp_browser.assert_no_horizontal_overflow(f"j1:end:{viewport.width}")
    cdp_browser.assert_clean(f"j1:{viewport.width}")


@pytest.mark.parametrize("viewport", JOURNEY_VIEWPORTS, ids=("375x812", "768x1024", "1440x960"))
def test_journey_2_add_edit_entry_splits_transfers_hidden_and_stalled_retry(
    e2e_live_server: LiveAppServer,
    cdp_browser: CdpBrowser,
    empty_db_path: Path,
    viewport: ViewportSpec,
) -> None:
    """
    Journey 2: Add/edit entry (cash, split, paired transfer, hidden-account exclusion `T2-05`,
    stalled-socket timeout retry `T2-06`, and client NFD search/filter `T1-07`).
    """
    today_iso = eastern_today().isoformat()
    ensure_market_data_seeded(db_path=empty_db_path)
    st_mc, _ = api_json(e2e_live_server.base_url, "PATCH", "/api/profile", {"mc_runs": 60})
    assert st_mc == 200

    cdp_browser.set_viewport(viewport)
    cdp_browser.goto("/?skip_onboarding=1#accounts", dismiss_onboarding=True)
    cdp_browser.assert_no_horizontal_overflow(f"j2:boot:{viewport.width}")

    res = cdp_browser.eval_js(
        f"""(async () => {{
            {_BROWSER_HELPERS_JS}
            const todayIso = {json.dumps(today_iso)};

            const chk = await window.WC.api.request("/api/accounts", {{
              method: "POST",
              body: JSON.stringify({{ name: "Paycheck Checking", account_type: "checking", owner: "person_1" }}),
            }});
            const sav = await window.WC.api.request("/api/accounts", {{
              method: "POST",
              body: JSON.stringify({{ name: "Active Savings", account_type: "savings", owner: "person_1" }}),
            }});
            const k401 = await window.WC.api.request("/api/accounts", {{
              method: "POST",
              body: JSON.stringify({{ name: "Employer 401(k)", account_type: "traditional", owner: "person_1" }}),
            }});
            const closedAcct = await window.WC.api.request("/api/accounts", {{
              method: "POST",
              body: JSON.stringify({{ name: "Closed Old 401k", account_type: "traditional", owner: "person_1", is_closed: true }}),
            }});
            const closedTx = await window.WC.api.request("/api/transactions", {{
              method: "POST",
              body: JSON.stringify({{
                account_id: closedAcct.id,
                posted_date: "2025-12-15",
                tx_type: "cash_in",
                payee: "Historical Rollover Interest",
                amount: 12.34,
                category: "interest",
              }}),
            }});

            await window.WC.api.refreshDashboard({{ resetDirtyForms: true }});
            await window.WC.selectAppTab("accounts");
            await waitAppIdle("accounts seeded");

            // 1. T2-05: Show hidden ON -> select hidden account -> + Add entry still excludes hidden account everywhere
            const showClosed1 = document.getElementById("show-closed-accounts-toggle");
            setVal(showClosed1, true);
            await waitAppIdle("show closed on");
            document.querySelector(`[data-select-register-account="${{closedAcct.id}}"]`)?.click();
            await waitAppIdle("selected closed account");

            const openSetupHiddenOn = Array.from(document.getElementById("opening-setup-account").options).map((o) => o.value);
            const recHiddenOn = Array.from(document.getElementById("reconcile-account").options).map((o) => o.value);

            document.getElementById("btn-add-register-entry").click();
            const txDlg = document.getElementById("transaction-add-dialog");
            await waitUntil(() => txDlg.open, "tx dialog open");
            const addAcctVals = Array.from(document.getElementById("tx-add-account").options).map((o) => o.value);
            const addXferVals = Array.from(document.getElementById("tx-add-transfer-account").options).map((o) => o.value);
            setVal(document.getElementById("tx-is-split-toggle"), true);
            const addSplitXferVals = Array.from(
              document.querySelector('#tx-splits-rows select[data-split-field="target"]').options
            ).map((o) => o.value).filter((v) => v.startsWith("xfer:"));
            setVal(document.getElementById("tx-is-split-toggle"), false);
            txDlg.close();

            const showClosed2 = document.getElementById("show-closed-accounts-toggle");
            setVal(showClosed2, false);
            await waitAppIdle("show closed off");
            const openSetupHiddenOff = Array.from(document.getElementById("opening-setup-account").options).map((o) => o.value);
            const recHiddenOff = Array.from(document.getElementById("reconcile-account").options).map((o) => o.value);
            const filterAfterUncheck = String(document.getElementById("register-account-filter").value);

            await window.WC.ui.openAppDialog("transaction-add-dialog", {{
              edit_tx_id: String(closedTx.id),
              account_id: String(closedAcct.id),
              tx_type: "cash_in",
              posted_date: "2025-12-15",
              payee: "Historical Rollover Interest",
              amount: "12.34",
              category: "interest",
            }});
            const editClosedAcctOpts = Array.from(
              document.getElementById("tx-add-account").options
            ).map((o) => o.value);
            const editClosedRegularOk = (
              String(document.getElementById("tx-add-account").value) === String(closedAcct.id) &&
              editClosedAcctOpts.includes(String(closedAcct.id)) &&
              editClosedAcctOpts.includes(String(chk.id)) &&
              document.getElementById("tx-add-account").disabled === false
            );
            txDlg.close();

            await window.WC.ui.openAppDialog("transaction-add-dialog", {{
              edit_tx_id: String(closedTx.id),
              edit_is_split_mirror: "true",
              account_id: String(closedAcct.id),
              tx_type: "transfer",
              posted_date: "2025-12-15",
              payee: "Split Transfer Mirror",
              amount: "12.34",
              category: "transfer",
            }});
            const editSplitMirrorLockedOk = (
              String(document.getElementById("tx-add-account").value) === String(closedAcct.id) &&
              document.getElementById("tx-add-account").disabled === true
            );
            const editClosedPreserved = editClosedRegularOk && editSplitMirrorLockedOk;
            txDlg.close();

            const t205Ok = (
              !addAcctVals.includes(String(closedAcct.id)) &&
              !addXferVals.includes(String(closedAcct.id)) &&
              !addSplitXferVals.includes("xfer:" + closedAcct.id) &&
              openSetupHiddenOn.includes(String(closedAcct.id)) &&
              recHiddenOn.includes(String(closedAcct.id)) &&
              !openSetupHiddenOff.includes(String(closedAcct.id)) &&
              !recHiddenOff.includes(String(closedAcct.id)) &&
              filterAfterUncheck === "all" &&
              editClosedPreserved
            );

            // 2. T2-06: Stalled socket aborts cleanly, unlocks UI, preserves fields, and saves NFC payee on retry
            const origFetch = window.fetch.bind(window);
            let stallOnce = true;
            let sawAbortSignal = false;
            window.__WC_INTERACTIVE_TIMEOUT_MS = 35;
            window.fetch = (input, init = {{}}) => {{
              const u = typeof input === "string" ? input : String(input?.url || "");
              const m = String(init?.method || "GET").toUpperCase();
              if (stallOnce && u.endsWith("/api/transactions") && m === "POST") {{
                sawAbortSignal = Boolean(init?.signal);
                return new Promise((_res, rej) => {{
                  const onAbort = () => {{
                    const err = new Error("Aborted");
                    err.name = "AbortError";
                    rej(err);
                  }};
                  if (init?.signal?.aborted) return onAbort();
                  init?.signal?.addEventListener("abort", onAbort, {{ once: true }});
                }});
              }}
              return origFetch(input, init);
            }};
            let t206TimedOutOk = false;
            try {{
              document.getElementById("btn-add-register-entry").click();
              await waitUntil(() => txDlg.open, "tx dlg for stall");
              setVal(document.getElementById("tx-add-account"), chk.id);
              setVal(document.getElementById("tx-add-date"), todayIso);
              setVal(document.getElementById("tx-add-type"), "cash_out");
              setVal(document.getElementById("tx-add-category"), "dining");
              setVal(document.getElementById("tx-add-payee"), "CAF\u00c9 DU MONDE");
              setVal(document.getElementById("tx-add-amount"), "-14.25");
              document.querySelector("form.inline-add-tx-form").requestSubmit(document.getElementById("btn-submit-tx-dialog"));
              await waitUntil(
                () => window.WC.state.busyDepth === 0 && (txDlg.querySelector("[data-dialog-error]")?.textContent || "").length > 0,
                "stalled socket timeout"
              );
              const errTxt = (txDlg.querySelector("[data-dialog-error]")?.textContent || "").toLowerCase();
              t206TimedOutOk = (
                sawAbortSignal &&
                document.getElementById("global-busy-banner").hidden === true &&
                Boolean(txDlg.inert) === false &&
                txDlg.open === true &&
                document.getElementById("tx-add-payee").value === "CAF\u00c9 DU MONDE" &&
                errTxt.includes("timed out")
              );

              stallOnce = false;
              delete window.__WC_INTERACTIVE_TIMEOUT_MS;
              document.querySelector("form.inline-add-tx-form").requestSubmit(document.getElementById("btn-submit-tx-dialog"));
              await waitUntil(() => !txDlg.open, "retry saved and closed");
              await waitAppIdle("after retry save");
            }} finally {{
              delete window.__WC_INTERACTIVE_TIMEOUT_MS;
              window.fetch = origFetch;
            }}

            // 3. T1-07: Client NFD search matches NFC payee in register
            setVal(document.getElementById("register-search-input"), "cafe\u0301");
            await waitAppIdle("nfd search");
            const nfdMatchedInDom = (document.getElementById("register-tx-tbody")?.textContent || "").includes("CAF\u00c9 DU MONDE");
            document.getElementById("btn-reset-register-filter").click();
            await waitAppIdle("reset filter");

            // 4. Create, expand/collapse, filter, and edit a 3-leg split paycheck (+$3,400 -> edit to +$3,300)
            setVal(document.getElementById("register-account-filter"), chk.id);
            await waitAppIdle("filter checking");
            document.getElementById("btn-add-register-entry").click();
            await waitUntil(() => txDlg.open, "open split add");
            setVal(document.getElementById("tx-add-type"), "cash_in");
            setVal(document.getElementById("tx-add-date"), todayIso);
            setVal(document.getElementById("tx-add-payee"), "Acme Biweekly Paycheck");
            setVal(document.getElementById("tx-add-amount"), "3400");
            setVal(document.getElementById("tx-is-split-toggle"), true);

            document.getElementById("btn-add-tx-split-row").click();
            document.getElementById("btn-add-tx-split-row").click();
            const rowsBeforeRm = document.querySelectorAll("[data-tx-split-row]").length;
            document.querySelector('[data-remove-tx-split="3"]').click();
            const rowsAfterSplitRm = document.querySelectorAll("[data-tx-split-row]").length;
            const submitBtn = document.getElementById("btn-submit-tx-dialog");
            const disabledUnbalanced = Boolean(submitBtn.disabled);

            const targets = document.querySelectorAll('select[data-split-field="target"]');
            const memos = document.querySelectorAll('input[data-split-field="memo"]');
            const amts = document.querySelectorAll('input[data-split-field="amount"]');
            setVal(targets[0], "cat:salary");
            setVal(memos[0], "Gross wages");
            setVal(amts[0], "5000");
            setVal(targets[1], "cat:taxes");
            setVal(memos[1], "Withholding");
            setVal(amts[1], "-1100");
            setVal(targets[2], "xfer:" + k401.id);
            setVal(memos[2], "401k deferral");
            setVal(amts[2], "-500");

            const badgeBalanced = document.getElementById("tx-splits-remaining-badge")?.textContent?.trim() || "";
            const enabledBalanced = !submitBtn.disabled;
            document.querySelector("form.inline-add-tx-form").requestSubmit(submitBtn);
            await waitUntil(() => !txDlg.open, "split saved");
            await waitAppIdle("after split save");

            const splitToggleBtn = document.querySelector("[data-toggle-split-tx]");
            const splitLabel = splitToggleBtn?.textContent?.trim() || "";
            splitToggleBtn.click();
            await waitUntil(() => document.querySelectorAll("tr.split-breakdown-row").length === 1, "split expanded");
            const breakdownText = document.querySelector("tr.split-breakdown-row")?.textContent || "";
            document.querySelector("[data-toggle-split-tx]").click();
            await waitUntil(() => document.querySelectorAll("tr.split-breakdown-row").length === 0, "split collapsed");

            // Drill from Overview Cash-Flow Sankey `taxes` path -> Accounts register filtered with `Matched split: Taxes (-$1,100)`
            await window.WC.selectAppTab("overview");
            await waitAppIdle("overview before sankey taxes drill");
            const sankeyEl = document.getElementById("overview-sankey-chart");
            await waitUntil(
              () => Array.isArray(sankeyEl?.data?.[0]?.node?.customdata) && typeof sankeyEl?.emit === "function",
              "sankey chart mounted"
            );
            const taxNodeCustom = sankeyEl.data[0].node.customdata.find(
              (cd) => cd && cd.filter_category === "taxes"
            );
            if (!taxNodeCustom) throw new Error("Missing taxes node in Overview Sankey customdata");
            sankeyEl.emit("plotly_click", {{ points: [{{ customdata: taxNodeCustom }}] }});
            await waitUntil(() => window.WC.state.activeTab === "accounts", "sankey taxes drill to accounts");
            await waitAppIdle("after sankey taxes drill");
            const matchedSplitNote = Array.from(document.querySelectorAll(".split-match-note"))
              .map((el) => el.textContent)
              .join(" | ");
            document.getElementById("btn-reset-register-filter").click();
            await waitAppIdle("reset after exact taxes");
            setVal(document.getElementById("register-account-filter"), chk.id);
            await waitAppIdle("re-filter chk");

            // Edit split (+$3,400 -> +$3,300 with -$600 401k leg)
            await waitUntil(() => {{
              const row = Array.from(document.querySelectorAll("#register-tx-tbody tr"))
                .find((tr) => tr.textContent.includes("Acme Biweekly Paycheck"));
              if (row && !txDlg.open) {{
                row.querySelector("[data-edit-tx]")?.click();
              }}
              return txDlg.open && document.querySelectorAll("[data-tx-split-row]").length === 3;
            }}, "edit split open and hydrated");
            const hydratedSplitCount = document.querySelectorAll("[data-tx-split-row]").length;
            setVal(document.getElementById("tx-add-amount"), "3300");
            setVal(document.querySelectorAll('input[data-split-field="amount"]')[2], "-600");
            document.querySelector("form.inline-add-tx-form").requestSubmit(submitBtn);
            await waitUntil(() => !txDlg.open, "edit split saved");
            await waitAppIdle("after edit split");

            // Case A: Paired-transfer split with `rmd` category preserves `rmd` on edit unless target changes
            const rmdCreated = await window.WC.api.request("/api/transactions", {{
              method: "POST",
              body: JSON.stringify({{
                account_id: k401.id,
                posted_date: todayIso,
                tx_type: "cash_out",
                payee: "Annual RMD Distribution",
                amount: -10000,
                splits: [
                  {{ amount: -8000, category: "rmd", transfer_account_id: chk.id, memo: "RMD net to checking" }},
                  {{ amount: -2000, category: "taxes", memo: "Federal withholding" }},
                ],
              }}),
            }});
            await window.WC.api.refreshDashboard({{ resetDirtyForms: true }});
            setVal(document.getElementById("register-account-filter"), k401.id);
            await waitAppIdle("filter k401 for rmd");
            document.querySelector(`[data-toggle-split-tx="${{rmdCreated.id}}"]`).click();
            await waitUntil(() => document.querySelectorAll("tr.split-breakdown-row").length >= 1, "rmd expanded");
            const rmdBreakdownText = Array.from(document.querySelectorAll("tr.split-breakdown-row"))
              .map((el) => el.textContent)
              .join(" | ");
            document.querySelector(`[data-edit-tx="${{rmdCreated.id}}"]`).click();
            await waitUntil(
              () => txDlg.open && document.querySelectorAll('select[data-split-field="target"]').length === 2,
              "edit rmd open and hydrated"
            );
            const rmdTargetHydrated = document.querySelectorAll('select[data-split-field="target"]')[0].value;
            setVal(document.getElementById("tx-add-payee"), "Annual RMD Distribution Edited");
            document.querySelector("form.inline-add-tx-form").requestSubmit(submitBtn);
            await waitUntil(() => !txDlg.open, "edit rmd saved");
            await waitAppIdle("after rmd edit");

            const k401After1 = ((await window.WC.api.request(`/api/transactions?account_id=${{k401.id}}`)).transactions || [])
              .find((x) => x.id === rmdCreated.id);
            const rmdPreservedCat = k401After1?.splits?.[0]?.category || "";
            const dashRmd = await window.WC.api.request("/api/dashboard");
            const rmdYtd = Number(dashRmd?.widgets?.cash_flow_run_rate?.rmd_withdrawn_ytd || 0);

            document.querySelector(`[data-edit-tx="${{rmdCreated.id}}"]`).click();
            await waitUntil(
              () => txDlg.open && document.querySelectorAll('select[data-split-field="target"]').length === 2,
              "re-edit rmd open and hydrated"
            );
            const rmdSel0 = document.querySelectorAll('select[data-split-field="target"]')[0];
            setVal(rmdSel0, "cat:essential");
            setVal(rmdSel0, "xfer:" + chk.id);
            document.querySelector("form.inline-add-tx-form").requestSubmit(submitBtn);
            await waitUntil(() => !txDlg.open, "re-edit rmd saved");
            await waitAppIdle("after rmd target reset");
            const k401After2 = ((await window.WC.api.request(`/api/transactions?account_id=${{k401.id}}`)).transactions || [])
              .find((x) => x.id === rmdCreated.id);
            const rmdCatAfterTargetChange = k401After2?.splits?.[0]?.category || "";

            // Case B: Non-standard split categories (`transfer`, `investment`) with null transfer_account_id hydrate & save
            const nonstd = await window.WC.api.request("/api/transactions", {{
              method: "POST",
              body: JSON.stringify({{
                account_id: chk.id,
                posted_date: todayIso,
                tx_type: "cash_out",
                payee: "Nonstandard Split Categories",
                amount: -100,
                splits: [
                  {{ amount: -75, category: "transfer", memo: "Detached transfer leg" }},
                  {{ amount: -25, category: "investment", memo: "Custodial sweep" }},
                ],
              }}),
            }});
            await window.WC.api.refreshDashboard({{ resetDirtyForms: true }});
            setVal(document.getElementById("register-account-filter"), chk.id);
            await waitAppIdle("filter chk for nonstd");
            document.querySelector(`[data-edit-tx="${{nonstd.id}}"]`).click();
            await waitUntil(
              () => txDlg.open && document.querySelectorAll('select[data-split-field="target"]').length === 2,
              "edit nonstd open and hydrated"
            );
            const nonstdHydrated = Array.from(document.querySelectorAll('select[data-split-field="target"]')).map((s) => s.value);
            setVal(document.getElementById("tx-add-payee"), "Nonstandard Split Categories Edited");
            document.querySelector("form.inline-add-tx-form").requestSubmit(submitBtn);
            await waitUntil(() => !txDlg.open, "edit nonstd saved");
            await waitAppIdle("after nonstd save");
            const chkAfterNonstd = ((await window.WC.api.request(`/api/transactions?account_id=${{chk.id}}`)).transactions || [])
              .find((x) => x.id === nonstd.id);
            const nonstdSaved = (chkAfterNonstd?.splits || []).map((s) => s.category);

            // 5. Add & edit a paired account-to-account transfer (-$250 -> -$300 to Active Savings)
            document.getElementById("btn-add-register-entry").click();
            await waitUntil(() => txDlg.open, "open transfer add");
            setVal(document.getElementById("tx-add-account"), chk.id);
            setVal(document.getElementById("tx-add-type"), "transfer");
            setVal(document.getElementById("tx-add-date"), todayIso);
            setVal(document.getElementById("tx-add-payee"), "Savings Sweep Transfer");
            setVal(document.getElementById("tx-add-amount"), "-250");
            setVal(document.getElementById("tx-add-transfer-account"), sav.id);
            document.querySelector("form.inline-add-tx-form").requestSubmit(submitBtn);
            await waitUntil(() => !txDlg.open, "transfer saved");
            await waitAppIdle("after transfer save");

            const xferRow = Array.from(document.querySelectorAll("#register-tx-tbody tr"))
              .find((tr) => tr.textContent.includes("Savings Sweep Transfer"));
            xferRow.querySelector("[data-edit-tx]").click();
            await waitUntil(() => txDlg.open, "edit transfer open");
            setVal(document.getElementById("tx-add-amount"), "-300");
            document.querySelector("form.inline-add-tx-form").requestSubmit(submitBtn);
            await waitUntil(() => !txDlg.open, "edit transfer saved");
            await waitAppIdle("after edit transfer");

            const finalAccts = await window.WC.api.request("/api/accounts");
            const chkBal = Number(finalAccts.find((a) => a.id === chk.id).cash_balance);
            const savBal = Number(finalAccts.find((a) => a.id === sav.id).cash_balance);
            const k401Bal = Number(finalAccts.find((a) => a.id === k401.id).cash_balance);

            return {{
              t205Ok,
              t206TimedOutOk,
              nfdMatchedInDom,
              rowsBeforeRm,
              rowsAfterSplitRm,
              disabledUnbalanced,
              badgeBalanced,
              enabledBalanced,
              splitLabel,
              breakdownOk: breakdownText.includes("Salary") && breakdownText.includes("Taxes") && breakdownText.includes("Employer 401(k)"),
              matchedSplitOk: matchedSplitNote.includes("Matched split: Taxes (-$1,100)") && hydratedSplitCount === 3,
              rmdCaseOk: (
                rmdBreakdownText.includes("Required Withdrawal (RMD)") &&
                rmdTargetHydrated === "xfer:" + chk.id &&
                rmdPreservedCat === "rmd" &&
                Math.abs(rmdYtd - 10000) < 0.01 &&
                rmdCatAfterTargetChange === "transfer"
              ),
              nonstdCaseOk: (
                JSON.stringify(nonstdHydrated) === JSON.stringify(["cat:transfer", "cat:investment"]) &&
                JSON.stringify(nonstdSaved) === JSON.stringify(["transfer", "investment"])
              ),
              chkBal,
              savBal,
              k401Bal,
            }};
        }})()""",
        await_promise=True,
    )
    assert res["t205Ok"] is True
    assert res["t206TimedOutOk"] is True
    assert res["nfdMatchedInDom"] is True
    assert res["rowsBeforeRm"] == 4 and res["rowsAfterSplitRm"] == 3
    assert res["disabledUnbalanced"] is True and res["enabledBalanced"] is True
    assert res["badgeBalanced"] == "Remaining unallocated: $0.00"
    assert "Split (3)" in res["splitLabel"] and res["breakdownOk"] is True
    assert res["matchedSplitOk"] is True
    assert res["rmdCaseOk"] is True and res["nonstdCaseOk"] is True
    # Paycheck Checking = -14.25 (Café) + 3300.00 (edited split) + 8000.00 (RMD net) - 100.00 (nonstd) - 300.00 (edited transfer) = 10885.75
    assert res["chkBal"] == pytest.approx(10885.75, abs=0.01)
    assert res["savBal"] == pytest.approx(300.0, abs=0.01)
    # Employer 401(k) = +600.00 (edited deferral) - 10000.00 (RMD gross) = -9400.00
    assert res["k401Bal"] == pytest.approx(-9400.0, abs=0.01)
    cdp_browser.assert_no_horizontal_overflow(f"j2:end:{viewport.width}")
    cdp_browser.assert_clean(f"j2:{viewport.width}")


@pytest.mark.parametrize("viewport", JOURNEY_VIEWPORTS, ids=("375x812", "768x1024", "1440x960"))
def test_journey_3_statement_import_csv_mapper_paste_and_qfx(
    e2e_live_server: LiveAppServer,
    cdp_browser: CdpBrowser,
    empty_db_path: Path,
    viewport: ViewportSpec,
) -> None:
    """
    Journey 3: Statement import (CSV preview/mapper reusing `T1-01` synthetic `chase_card.csv` +
    clipboard TSV paste + QFX via `#import-dialog` reusing synthetic `fidelity_brokerage.qfx`).
    """
    ensure_market_data_seeded(db_path=empty_db_path)
    chase_csv = (INSTITUTIONS_DIR / "chase_card.csv").read_text(encoding="utf-8")
    fidelity_qfx = (INSTITUTIONS_DIR / "fidelity_brokerage.qfx").read_text(encoding="utf-8")

    cdp_browser.set_viewport(viewport)
    cdp_browser.goto("/?skip_onboarding=1#accounts", dismiss_onboarding=True)

    res = cdp_browser.eval_js(
        f"""(async () => {{
            {_BROWSER_HELPERS_JS}
            const chaseCsv = {json.dumps(chase_csv)};
            const fidelityQfx = {json.dumps(fidelity_qfx)};

            const card = await window.WC.api.request("/api/accounts", {{
              method: "POST",
              body: JSON.stringify({{ name: "Chase Sapphire", account_type: "credit_card", owner: "person_1" }}),
            }});
            const brok = await window.WC.api.request("/api/accounts", {{
              method: "POST",
              body: JSON.stringify({{ name: "Fidelity Brokerage", account_type: "taxable", owner: "person_1" }}),
            }});
            await window.WC.api.refreshDashboard({{ resetDirtyForms: true }});
            await window.WC.selectAppTab("accounts");
            await waitAppIdle("j3 seeded");

            // 1. #import-dialog -> attach T1-01 chase_card.csv -> preview callout -> #csv-mapper-dialog -> confirm
            document.querySelector('[data-open-dialog="import-dialog"]').click();
            const impDlg = document.getElementById("import-dialog");
            await waitUntil(() => impDlg.open, "import dialog open");
            setVal(document.getElementById("import-account"), card.id);
            const calloutInitiallyHidden = document.getElementById("import-csv-preview-callout").hidden === true;
            attachFile(document.getElementById("import-file"), chaseCsv, "chase_card.csv", "text/csv");
            const calloutShownOnCsv = document.getElementById("import-csv-preview-callout").hidden === false;

            document.querySelector("[data-open-csv-mapper]").click();
            const csvDlg = document.getElementById("csv-mapper-dialog");
            await waitUntil(() => csvDlg.open && !document.getElementById("csv-mapper-columns-section").hidden, "csv mapper preview ready");
            await waitAppIdle("csv mapper idle");
            const previewText = document.getElementById("csv-mapper-preview-tbody")?.textContent || "";
            const promptHasCols = (document.getElementById("zero-pii-prompt-textarea")?.value || "").includes("Date,Action,Payee");
            document.getElementById("btn-confirm-csv-import").click();
            await waitUntil(() => !csvDlg.open, "csv mapper closed after confirm");
            await waitAppIdle("after chase csv import");

            // 2. Clipboard TSV paste via #import-dialog -> [data-open-csv-mapper="paste"]
            document.querySelector('[data-open-dialog="import-dialog"]').click();
            await waitUntil(() => impDlg.open, "import dialog open for paste");
            document.querySelector('#import-dialog [data-open-csv-mapper="paste"]').click();
            await waitUntil(() => csvDlg.open && !document.getElementById("csv-source-paste-wrap").hidden, "paste mode open");
            setVal(document.getElementById("csv-mapper-account"), card.id);
            setVal(
              document.getElementById("csv-paste-textarea"),
              "Date\\tPayee\\tAmount\\tCategory\\n2025-03-28\\tNEIGHBORHOOD BAKERY\\t-18.50\\tdining"
            );
            document.getElementById("btn-csv-parse-paste").click();
            await waitUntil(() => !document.getElementById("btn-confirm-csv-import").disabled, "paste parsed");
            await waitAppIdle("paste preview idle");
            document.getElementById("btn-confirm-csv-import").click();
            await waitUntil(() => !csvDlg.open, "paste confirm closed");
            await waitAppIdle("after paste import");

            // 3. QFX import via #import-dialog (.inline-file-import-form) -> non-intrusive + Reconcile (N) badge
            document.querySelector('[data-open-dialog="import-dialog"]').click();
            await waitUntil(() => impDlg.open, "import dialog open for qfx");
            setVal(document.getElementById("import-account"), brok.id);
            attachFile(document.getElementById("import-file"), fidelityQfx, "fidelity_brokerage.qfx", "application/x-ofx");
            const calloutHiddenOnQfx = document.getElementById("import-csv-preview-callout").hidden === true;
            document.querySelector("form.inline-file-import-form").requestSubmit();
            await waitUntil(() => !impDlg.open, "qfx import closed dialog");
            await waitAppIdle("after qfx import");

            const recNotAutoOpened = document.getElementById("reconcile-dialog").open === false;
            const brokRecBtnText = document.querySelector(`[data-reconcile-account="${{brok.id}}"]`)?.textContent?.trim() || "";

            // Switch register to All dates so 2025 imported entries render in DOM
            document.querySelector('[data-register-range="all"]').click();
            await waitAppIdle("range all");

            const cardTxs = (await window.WC.api.request(`/api/transactions?account_id=${{card.id}}&limit=50`)).transactions || [];
            const brokTxs = (await window.WC.api.request(`/api/transactions?account_id=${{brok.id}}&limit=50`)).transactions || [];

            return {{
              calloutInitiallyHidden,
              calloutShownOnCsv,
              calloutHiddenOnQfx,
              previewHasWholeFoods: previewText.includes("WHOLE FOODS MARKET"),
              promptHasCols,
              recNotAutoOpened,
              brokRecBtnText,
              cardTxCount: cardTxs.length,
              hasBakery: cardTxs.some((t) => t.payee === "NEIGHBORHOOD BAKERY" && Number(t.amount) === -18.5),
              brokHasVti: brokTxs.some((t) => t.ticker === "VTI"),
            }};
        }})()""",
        await_promise=True,
    )
    assert res["calloutInitiallyHidden"] is True and res["calloutShownOnCsv"] is True and res["calloutHiddenOnQfx"] is True
    assert res["previewHasWholeFoods"] is True and res["promptHasCols"] is True
    assert res["recNotAutoOpened"] is True
    assert res["brokRecBtnText"].startswith("Reconcile (")
    assert res["cardTxCount"] == 6 and res["hasBakery"] is True
    assert res["brokHasVti"] is True
    cdp_browser.assert_single_line_iso_dates("#register-tx-tbody .register-date-cell")
    cdp_browser.assert_no_horizontal_overflow(f"j3:end:{viewport.width}")
    cdp_browser.assert_clean(f"j3:{viewport.width}")


@pytest.mark.parametrize("viewport", JOURNEY_VIEWPORTS, ids=("375x812", "768x1024", "1440x960"))
def test_journey_4_reconcile_supersede_restore_and_rereconcile(
    e2e_live_server: LiveAppServer,
    cdp_browser: CdpBrowser,
    empty_db_path: Path,
    viewport: ViewportSpec,
) -> None:
    """
    Journey 4: Reconcile + restore (preview -> unpair/re-pair -> supersede -> toggle superseded ->
    restore -> re-reconcile; folds `T1-05` tip reconcile & restore lifecycle).
    """
    ensure_market_data_seeded(db_path=empty_db_path)
    t105_buy_qfx = (BURNDOWN_DIR / "t1_05_buy.qfx").read_text(encoding="utf-8")
    bank_tip_qfx = (
        "OFXHEADER:100\nDATA:OFXSGML\nVERSION:102\n\n<OFX>\n"
        "<BANKMSGSRSV1><STMTTRNRS><TRNUID>1<STATUS><CODE>0<SEVERITY>INFO</STATUS><STMTRS>\n"
        "<CURDEF>USD<BANKACCTFROM><BANKID>021000021<ACCTID>4410<ACCTTYPE>CHECKING</BANKACCTFROM>\n"
        "<BANKTRANLIST><DTSTART>20250701000000<DTEND>20250731235959\n"
        "<STMTTRN><TRNTYPE>POS<DTPOSTED>20250711120000<TRNAMT>-115.00<FITID>ROMA-1<NAME>TRATTORIA ROMA POS</STMTTRN>\n"
        "<STMTTRN><TRNTYPE>DEBIT<DTPOSTED>20250730120000<TRNAMT>-60.00<FITID>UTIL-2<NAME>CITY WATER UTILITY</STMTTRN>\n"
        "</BANKTRANLIST><LEDGERBAL><BALAMT>825.00<DTASOF>20250731235959</LEDGERBAL>\n"
        "</STMTRS></STMTTRNRS></BANKMSGSRSV1></OFX>\n"
    )

    cdp_browser.set_viewport(viewport)
    cdp_browser.goto("/?skip_onboarding=1#accounts", dismiss_onboarding=True)

    res = cdp_browser.eval_js(
        f"""(async () => {{
            {_BROWSER_HELPERS_JS}
            const qfxText = {json.dumps(bank_tip_qfx)};
            const t105BuyQfx = {json.dumps(t105_buy_qfx)};

            const acct = await window.WC.api.request("/api/accounts", {{
              method: "POST",
              body: JSON.stringify({{ name: "Reconcile Checking", account_type: "checking", owner: "person_1" }}),
            }});
            const manualSplit = await window.WC.api.request("/api/transactions", {{
              method: "POST",
              body: JSON.stringify({{
                account_id: acct.id,
                posted_date: "2025-07-10",
                payee: "Trattoria Roma",
                amount: -100.0,
                memo: "Dinner pre-tip",
                splits: [
                  {{ amount: -70.0, category: "dining", memo: "Mains" }},
                  {{ amount: -30.0, category: "groceries", memo: "Pastry box" }},
                ],
              }}),
            }});
            const pendingChk = await window.WC.api.request("/api/transactions", {{
              method: "POST",
              body: JSON.stringify({{
                account_id: acct.id,
                posted_date: "2025-07-29",
                payee: "Check #405 Lawn Care",
                amount: -220.0,
                category: "essential",
              }}),
            }});

            await window.WC.api.refreshDashboard({{ resetDirtyForms: true }});
            await window.WC.selectAppTab("accounts");
            await waitAppIdle("j4 seeded");

            // Import t1_05_bank_tip_reconcile.qfx via #import-dialog
            document.querySelector('[data-open-dialog="import-dialog"]').click();
            const impDlg = document.getElementById("import-dialog");
            await waitUntil(() => impDlg.open, "imp open");
            setVal(document.getElementById("import-account"), acct.id);
            attachFile(document.getElementById("import-file"), qfxText, "t1_05.qfx", "application/x-ofx");
            document.querySelector("form.inline-file-import-form").requestSubmit();
            await waitUntil(() => !impDlg.open, "imp closed");
            await waitAppIdle("after t105 qfx import");

            setVal(document.getElementById("register-account-filter"), acct.id);
            document.querySelector('[data-register-range="all"]').click();
            await waitAppIdle("filter acct all");

            // Open #reconcile-dialog -> Near amount match -> unpair & re-pair -> reconcile to $825.00 cleared
            document.querySelector(`[data-reconcile-account="${{acct.id}}"]`).click();
            const recDlg = document.getElementById("reconcile-dialog");
            await waitUntil(() => recDlg.open && document.querySelector(`[data-reconcile-pair-for="${{manualSplit.id}}"]`), "rec preview ready");
            await waitAppIdle("rec preview idle");

            const previewInitial = document.getElementById("reconcile-preview-container")?.textContent || "";
            const submitLbl = document.getElementById("btn-submit-reconcile")?.textContent?.trim() || "";
            const pairSel = document.querySelector(`[data-reconcile-pair-for="${{manualSplit.id}}"]`);
            const origDlVal = pairSel.value;
            setVal(pairSel, "unpair");
            await waitUntil(() => document.querySelector(`[data-reconcile-ue-action="${{manualSplit.id}}"]`), "unpaired");
            setVal(document.querySelector(`[data-reconcile-ue-action="${{manualSplit.id}}"]`), "pair:" + origDlVal.slice(3));
            await waitUntil(() => document.querySelector(`[data-reconcile-pair-for="${{manualSplit.id}}"]`), "repaired");

            const chkDefaultAction = document.querySelector(`[data-reconcile-ue-action="${{pendingChk.id}}"]`)?.value || "";
            setVal(document.getElementById("reconcile-opening-balance"), "1000.00");
            setVal(document.getElementById("reconcile-cash"), "825.00");
            await waitUntil(() => !document.getElementById("reconcile-gap-warning-banner").hidden, "rec gap warning visible");
            await waitAppIdle("rec gap check");
            const gapVisible = !document.getElementById("reconcile-gap-warning-banner").hidden;
            setVal(document.getElementById("reconcile-insert-adjustment"), true);
            await waitAppIdle("rec insert adj toggle");
            setVal(document.getElementById("reconcile-opening-balance"), "");
            await waitAppIdle("rec clear opening");

            document.querySelector("form.inline-reconcile-form").requestSubmit(document.getElementById("btn-submit-reconcile"));
            await waitUntil(() => !recDlg.open, "rec closed");
            await waitAppIdle("after reconcile 1");

            const hiddenByDefault = !(document.getElementById("register-tx-tbody")?.textContent || "").includes("Superseded");

            // Toggle #register-show-superseded ON -> click Restore on superseded manual split
            setVal(document.getElementById("register-show-superseded"), true);
            await waitUntil(() => document.querySelector(`[data-restore-tx="${{manualSplit.id}}"]`), "restore btn visible");
            await waitAppIdle("superseded shown");
            document.querySelector(`[data-restore-tx="${{manualSplit.id}}"]`).click();
            await waitAppIdle("after restore");

            const afterRestoreTxs = (await window.WC.api.request(`/api/transactions?account_id=${{acct.id}}&include_superseded=true&limit=50`)).transactions || [];
            const restoredSplitRow = afterRestoreTxs.find((t) => t.id === manualSplit.id);
            const dlRomaRow = afterRestoreTxs.find((t) => t.payee === "TRATTORIA ROMA POS");

            // Re-reconcile back to $825.00 cleared (re-pairing restored manual split with downloaded Roma row)
            document.querySelector(`[data-reconcile-account="${{acct.id}}"]`).click();
            await waitUntil(() => recDlg.open, "re-reconcile open");
            await waitAppIdle("re-reconcile preview");
            const ueRestoreSel = document.querySelector(`[data-reconcile-ue-action="${{manualSplit.id}}"]`);
            if (ueRestoreSel && dlRomaRow) {{
              setVal(ueRestoreSel, "pair:" + dlRomaRow.id);
              await waitAppIdle("re-reconcile re-paired");
            }}
            setVal(document.getElementById("reconcile-cash"), "825.00");
            await waitAppIdle("re-reconcile cash set");
            document.querySelector("form.inline-reconcile-form").requestSubmit(document.getElementById("btn-submit-reconcile"));
            await waitUntil(() => !recDlg.open, "re-reconcile closed");
            await waitAppIdle("after re-reconcile");

            const acctsFinal = await window.WC.api.request("/api/accounts");
            const finalCash = Number(acctsFinal.find((a) => a.id === acct.id).cash_balance);
            const finalBtnLbl = document.querySelector(`[data-reconcile-account="${{acct.id}}"]`)?.textContent?.trim() || "";

            // T1-05 brokerage QFX: manual buy -> import t1_05_buy.qfx -> reconcile -> restore -> re-reconcile
            const brok = await window.WC.api.request("/api/accounts", {{
              method: "POST",
              body: JSON.stringify({{ name: "Restore Brokerage", account_type: "taxable", owner: "person_1" }}),
            }});
            await window.WC.api.request(`/api/accounts/${{brok.id}}/opening-setup`, {{
              method: "POST",
              body: JSON.stringify({{
                as_of_date: "2025-09-01",
                opening_cash_balance: 15000.0,
                opening_positions: [{{ ticker: "VTI", shares: 50.0, cost_basis_total: 10000.0, price_per_share: 200.0 }}],
              }}),
            }});
            const manualBuy = await window.WC.api.request("/api/transactions", {{
              method: "POST",
              body: JSON.stringify({{
                account_id: brok.id,
                posted_date: "2025-10-11",
                payee: "Buy VTI",
                amount: -3750.0,
                tx_type: "buy",
                ticker: "VTI",
                shares_delta: 15.0,
                price_per_share: 250.0,
              }}),
            }});
            await window.WC.api.refreshDashboard({{ resetDirtyForms: true }});
            await waitAppIdle("t105 brok seeded");

            document.querySelector('[data-open-dialog="import-dialog"]').click();
            await waitUntil(() => impDlg.open, "imp brok open");
            setVal(document.getElementById("import-account"), brok.id);
            attachFile(document.getElementById("import-file"), t105BuyQfx, "t1_05_buy.qfx", "application/x-ofx");
            document.querySelector("form.inline-file-import-form").requestSubmit();
            await waitUntil(() => !impDlg.open, "imp brok closed");
            await waitAppIdle("after t105 buy qfx");

            document.querySelector(`[data-reconcile-account="${{brok.id}}"]`).click();
            await waitUntil(() => recDlg.open, "brok rec 1 open");
            await waitAppIdle("brok rec 1 idle");
            setVal(document.getElementById("reconcile-date"), "2025-10-31");
            setVal(document.getElementById("reconcile-cash"), "11248.50");
            await waitAppIdle("brok rec 1 cash");
            document.querySelector("form.inline-reconcile-form").requestSubmit(document.getElementById("btn-submit-reconcile"));
            await waitUntil(() => !recDlg.open, "brok rec 1 closed");
            await waitAppIdle("after brok rec 1");

            setVal(document.getElementById("register-account-filter"), brok.id);
            await waitUntil(() => document.querySelector(`[data-restore-tx="${{manualBuy.id}}"]`), "brok restore visible");
            document.querySelector(`[data-restore-tx="${{manualBuy.id}}"]`).click();
            await waitAppIdle("after brok restore");

            document.querySelector(`[data-reconcile-account="${{brok.id}}"]`).click();
            await waitUntil(() => recDlg.open, "brok rec 2 open");
            await waitAppIdle("brok rec 2 idle");
            const brokDl = ((await window.WC.api.request(`/api/transactions?account_id=${{brok.id}}&limit=20`)).transactions || [])
              .find((t) => t.external_id === "BUY1");
            const brokUeSel = document.querySelector(`[data-reconcile-ue-action="${{manualBuy.id}}"]`);
            if (brokUeSel && brokDl) {{
              setVal(brokUeSel, "pair:" + brokDl.id);
              await waitAppIdle("brok re-paired");
            }}
            setVal(document.getElementById("reconcile-date"), "2025-10-31");
            setVal(document.getElementById("reconcile-cash"), "11248.50");
            await waitAppIdle("brok rec 2 cash");
            document.querySelector("form.inline-reconcile-form").requestSubmit(document.getElementById("btn-submit-reconcile"));
            await waitUntil(() => !recDlg.open, "brok rec 2 closed");
            await waitAppIdle("after brok rec 2");
            const brokFinal = (await window.WC.api.request("/api/accounts")).find((a) => a.id === brok.id);
            const brokVtiSh = Number((brokFinal.positions || []).find((p) => p.ticker === "VTI")?.shares || 0);

            return {{
              nearAmountShown: previewInitial.includes("Near amount"),
              hasRecAdjCopy: previewInitial.includes("reconcile adjustment"),
              submitLbl,
              chkDefaultAction,
              gapVisible,
              hiddenByDefault,
              restoredStatus: restoredSplitRow?.reconcile_status,
              restoredSplits: (restoredSplitRow?.splits || []).length,
              dlSplitsAfterRestore: (dlRomaRow?.splits || []).length,
              dlRawAmt: Number(dlRomaRow?.raw_statement_amount),
              finalCash,
              finalBtnLbl,
              brokCash: Number(brokFinal.cash_balance),
              brokVtiSh,
            }};
        }})()""",
        await_promise=True,
    )
    assert res["nearAmountShown"] is True and res["hasRecAdjCopy"] is True
    assert res["submitLbl"] == "Accept Downloaded & Reconcile"
    assert res["chkDefaultAction"] == "keep_pending"
    assert res["gapVisible"] is True
    assert res["hiddenByDefault"] is True
    assert res["restoredStatus"] == "active" and res["restoredSplits"] == 2
    assert res["dlSplitsAfterRestore"] == 0 and res["dlRawAmt"] == pytest.approx(-115.0)
    assert res["finalCash"] == pytest.approx(605.0, abs=0.01)
    assert res["finalBtnLbl"] == "Reconcile"
    assert res["brokCash"] == pytest.approx(11248.5, abs=0.01) and res["brokVtiSh"] == pytest.approx(65.0)
    cdp_browser.assert_no_horizontal_overflow(f"j4:end:{viewport.width}")
    cdp_browser.assert_clean(f"j4:{viewport.width}")


@pytest.mark.parametrize("viewport", JOURNEY_VIEWPORTS, ids=("375x812", "768x1024", "1440x960"))
def test_journey_5_what_if_evaluate_save_apply_and_revision_sync(
    e2e_live_server: LiveAppServer,
    cdp_browser: CdpBrowser,
    empty_db_path: Path,
    viewport: ViewportSpec,
) -> None:
    """
    Journey 5: What-If (open drawer/controls -> evaluate stateless working & retired traces ->
    Save as New Data File -> Apply to Plan -> external `state_revision` invalidation).
    """
    today = eastern_today()
    cur_yr = today.year
    raw_demo = json.loads(fixture_path("demo_data").read_text(encoding="utf-8"))
    shifted_demo = shift_sample_dates(raw_demo, today=today)
    shifted_demo["tables"]["user_profile"][0]["mc_runs"] = 60
    st, _ = api_json(e2e_live_server.base_url, "POST", "/api/backup/import", shifted_demo)
    assert st == 200
    ensure_market_data_seeded(db_path=empty_db_path)

    cdp_browser.set_viewport(viewport)
    cdp_browser.goto("/?skip_onboarding=1#projections", dismiss_onboarding=True)
    cdp_browser.assert_no_horizontal_overflow(f"j5:boot:{viewport.width}")

    res1a = cdp_browser.eval_js(
        f"""(async () => {{
            {_BROWSER_HELPERS_JS}
            // 1a. Set haircut "-2%" and verify payload propagation
            setVal(document.getElementById("haircut-select"), "-2%");
            await waitAppIdle("haircut set");
            const reqPayload = window.WC.projections.buildWhatIfRequestPayload();
            return {{ haircutPropagated: reqPayload.return_haircut === "-2%" }};
        }})()""",
        await_promise=True,
    )

    res1b = cdp_browser.eval_js(
        f"""(async () => {{
            {_BROWSER_HELPERS_JS}
            // 1b. Open working What-If drawer & run stateless What-If
            const revBefore = Number((await window.WC.api.request("/api/state/revision")).state_revision);
            document.getElementById("btn-toggle-what-if-drawer").click();
            const wiDrawer = document.getElementById("what-if-drawer");
            await waitUntil(() => wiDrawer && !wiDrawer.hidden, "working drawer open");
            const workingFieldCount = wiDrawer.querySelectorAll(".form-field").length;

            setVal(document.getElementById("whatif-annual-spend"), "58000");
            setVal(document.getElementById("whatif-net-income"), "165000");
            setVal(document.getElementById("whatif-ret-age"), "58");
            setVal(document.getElementById("whatif-swr"), "3.8");
            document.getElementById("btn-run-what-if").click();
            await waitUntil(
              () => document.querySelectorAll("#what-if-delta-strip .what-if-delta-card").length === 4,
              "working what-if delta cards"
            );
            await waitAppIdle("working what-if idle");

            const revAfterRun = Number((await window.WC.api.request("/api/state/revision")).state_revision);
            const accumHost = document.getElementById("accum-wealth-cone-chart");
            const hasWorkTrace = Array.isArray(accumHost?.data) && accumHost.data.some((t) => t.name === "What-If Median");

            return {{
              workingFieldCount,
              statelessRevOk: revAfterRun === revBefore,
              hasWorkTrace,
            }};
        }})()""",
        await_promise=True,
    )

    res1c = cdp_browser.eval_js(
        f"""(async () => {{
            {_BROWSER_HELPERS_JS}
            // 1c. Reset What-If trace and restore haircut "0%"
            document.getElementById("btn-what-if-reset").click();
            await waitUntil(() => !document.getElementById("what-if-delta-strip"), "what-if reset");
            await waitUntil(() => {{
              const hostNow = document.getElementById("accum-wealth-cone-chart");
              return Array.isArray(hostNow?.data) && !hostNow.data.some((t) => t.name === "What-If Median");
            }}, "what-if trace cleared");
            const accumHostAfter = document.getElementById("accum-wealth-cone-chart");
            const clearedWorkTrace = Array.isArray(accumHostAfter?.data) && !accumHostAfter.data.some((t) => t.name === "What-If Median");

            setVal(document.getElementById("haircut-select"), "0%");
            await waitAppIdle("reset haircut before retired stage");

            return {{ clearedWorkTrace }};
        }})()""",
        await_promise=True,
    )
    res1 = {**res1a, **res1b, **res1c}

    cdp_browser.eval_js(
        f"""(async () => {{
            {_BROWSER_HELPERS_JS}
            const curYr = {cur_yr};

            // 2a. Switch profile to retired household & refresh dashboard
            await window.WC.api.request("/api/profile", {{
              method: "PATCH",
              body: JSON.stringify({{
                birth_year: curYr - 63,
                spouse_birth_year: curYr - 62,
                is_retired: true,
                spouse_is_retired: true,
                retirement_age: 60,
                spouse_retirement_age: 60,
              }}),
            }});
            await window.WC.api.refreshDashboard({{ resetDirtyForms: true }});
            await waitAppIdle("retired profile refreshed");
            return true;
        }})()""",
        await_promise=True,
    )

    res2a = cdp_browser.eval_js(
        f"""(async () => {{
            {_BROWSER_HELPERS_JS}
            const curYr = {cur_yr};

            // 2b. Retired household What-If evaluation
            if (document.getElementById("what-if-drawer").hidden) {{
              document.getElementById("btn-toggle-what-if-drawer").click();
              await waitUntil(() => !document.getElementById("what-if-drawer").hidden, "retired drawer open");
            }}
            const retiredFieldCount = document.getElementById("what-if-drawer").querySelectorAll(".form-field").length;

            setVal(document.getElementById("whatif-annual-spend"), "68000");
            setVal(document.getElementById("whatif-ss-age"), "70");
            setVal(document.getElementById("whatif-event-amount"), "-45000");
            setVal(document.getElementById("whatif-event-year"), String(curYr + 2));
            setVal(document.getElementById("whatif-event-name"), "Kitchen Remodel");
            document.getElementById("btn-run-what-if").click();
            await waitUntil(
              () => document.querySelectorAll("#what-if-delta-strip .what-if-delta-card").length === 4,
              "retired what-if delta cards"
            );
            await waitAppIdle("retired what-if idle");
            const decumHost = document.getElementById("decum-cone-chart");
            const hasRetTrace = Array.isArray(decumHost?.data) && decumHost.data.some((t) => t.name === "What-If Plan");
            return {{ retiredFieldCount, hasRetTrace }};
        }})()""",
        await_promise=True,
    )

    res2b = cdp_browser.eval_js(
        f"""(async () => {{
            {_BROWSER_HELPERS_JS}
            // 2c. Save retired What-If scenario as New Data File
            const origSlug = window.WC.state.payload.datafiles.active_slug;
            document.getElementById("btn-what-if-save-datafile").click();
            const dfDlg = document.getElementById("datafile-manage-dialog");
            await waitUntil(() => dfDlg.open, "save datafile dialog");
            setVal(document.getElementById("datafile-manage-name-input"), "What-If Remodel Copy");
            document.getElementById("datafile-manage-form").requestSubmit(document.getElementById("btn-submit-datafile-manage"));
            await waitUntil(() => !dfDlg.open, "save datafile closed");
            await waitAppIdle("after save datafile");

            const copySlug = window.WC.state.payload.datafiles.active_slug;
            const copyCapex = await window.WC.api.request("/api/capex");
            const copySavedOk = (
              copySlug !== origSlug &&
              window.WC.state.payload.user_profile.ss_claim_age === 70 &&
              copyCapex.some((c) => c.name === "Kitchen Remodel")
            );
            return {{ origSlug, copySavedOk }};
        }})()""",
        await_promise=True,
    )
    res2 = {**res2a, **res2b}

    res3a = cdp_browser.eval_js(
        f"""(async () => {{
            {_BROWSER_HELPERS_JS}
            const curYr = {cur_yr};
            const origSlug = {json.dumps(res2["origSlug"])};

            // 3a. Switch back to orig -> re-run What-If under haircut "-2%"
            await window.WC.api.request("/api/datafiles/switch", {{
              method: "POST",
              body: JSON.stringify({{ slug: origSlug }}),
            }});
            await window.WC.api.refreshDashboard({{ resetDirtyForms: true }});
            await waitAppIdle("switched back to orig");
            const origStayedUntouched = window.WC.state.payload.user_profile.ss_claim_age !== 70;

            setVal(document.getElementById("haircut-select"), "-2%");
            await waitAppIdle("re-set haircut");
            if (document.getElementById("what-if-drawer").hidden) {{
              document.getElementById("btn-toggle-what-if-drawer").click();
              await waitUntil(() => !document.getElementById("what-if-drawer").hidden, "reopen drawer on orig");
            }}
            setVal(document.getElementById("whatif-ss-age"), "70");
            setVal(document.getElementById("whatif-event-amount"), "-45000");
            setVal(document.getElementById("whatif-event-year"), String(curYr + 2));
            setVal(document.getElementById("whatif-event-name"), "Kitchen Remodel");
            document.getElementById("btn-run-what-if").click();
            await waitUntil(() => window.WC.state.whatIfResult !== null, "re-ran what-if");
            await waitAppIdle("re-ran idle");
            return {{ origStayedUntouched }};
        }})()""",
        await_promise=True,
    )

    res3b = cdp_browser.eval_js(
        f"""(async () => {{
            {_BROWSER_HELPERS_JS}
            // 3b. Apply to Plan
            document.getElementById("btn-what-if-apply").click();
            await waitAppIdle("after apply to plan");
            const capexAccOpen = document.getElementById("capex-accordion")?.open === true;

            const profApplied = await window.WC.api.request("/api/profile");
            const capexApplied = await window.WC.api.request("/api/capex");

            window.WC.state.whatIfResult = {{ synthetic: true }};
            window.WC.state.whatIfSourceRevision = Number(window.WC.state.revision || 1);

            return {{
              capexAccOpen,
              appliedSsAge: profApplied.ss_claim_age,
              appliedHaircut: profApplied.return_haircut,
              appliedHasRemodel: capexApplied.some((c) => c.name === "Kitchen Remodel"),
            }};
        }})()""",
        await_promise=True,
    )
    # Out-of-band external client PATCH bumps server state_revision; 4s watcher clears stale whatIfResult
    st_ext, _ = api_json(e2e_live_server.base_url, "PATCH", "/api/profile", {"state_tax_rate": 4.5})
    assert st_ext == 200
    cdp_browser.wait_for(
        "window.WC.state.whatIfResult === null",
        timeout_s=45.0,
        desc="revision watcher cleared stale whatIfResult",
    )
    cdp_browser.wait_idle()
    res = {**res1, **res2, **res3a, **res3b, "clearedOnRevBump": True}
    assert res["haircutPropagated"] is True
    assert res["workingFieldCount"] <= 4 and res["retiredFieldCount"] <= 4
    assert res["statelessRevOk"] is True
    assert res["hasWorkTrace"] is True and res["clearedWorkTrace"] is True
    assert res["hasRetTrace"] is True
    assert res["copySavedOk"] is True and res["origStayedUntouched"] is True
    assert res["appliedSsAge"] == 70 and res["appliedHaircut"] == "-2%"
    assert res["appliedHasRemodel"] is True and res["capexAccOpen"] is True
    assert res["clearedOnRevBump"] is True
    cdp_browser.assert_no_horizontal_overflow(f"j5:end:{viewport.width}")
    cdp_browser.assert_clean(f"j5:{viewport.width}")


@pytest.mark.parametrize("viewport", JOURNEY_VIEWPORTS, ids=("375x812", "768x1024", "1440x960"))
def test_journey_6_backup_export_import_new_file_replace_and_banners(
    e2e_live_server: LiveAppServer,
    cdp_browser: CdpBrowser,
    empty_db_path: Path,
    viewport: ViewportSpec,
) -> None:
    """
    Journey 6: Backup export/import (export `ebenezer_backup_v1` JSON -> import archive into
    `new_file` -> restore `ebenezer_backup_v1` via `replace` -> data matches; folds `T2-03`
    `replaceState` hash redirects and `T3-03` failed-refresh warning banner).
    """
    today = eastern_today()
    cur_yr = today.year
    raw_starter = json.loads(fixture_path("starter_debt_paydown").read_text(encoding="utf-8"))
    shifted_starter = shift_sample_dates(raw_starter, today=today)
    shifted_starter["tables"]["user_profile"][0]["mc_runs"] = 60
    st, _ = api_json(e2e_live_server.base_url, "POST", "/api/backup/import", shifted_starter)
    assert st == 200
    ensure_market_data_seeded(db_path=empty_db_path)
    md_export_text = (INSTITUTIONS_DIR / "moneydance_export.json").read_text(encoding="utf-8")

    cdp_browser.set_viewport(viewport)
    cdp_browser.goto("/?skip_onboarding=1#overview", dismiss_onboarding=True)

    res = cdp_browser.eval_js(
        f"""(async () => {{
            {_BROWSER_HELPERS_JS}
            const curYr = {cur_yr};
            const mdJsonText = {json.dumps(md_export_text)};

            // 1. T2-03: Legacy #portfolio and #retirement hashes redirect in place via history.replaceState
            const replacedUrls = [];
            const origReplace = window.history.replaceState.bind(window.history);
            window.history.replaceState = function (st, title, url) {{
              replacedUrls.push(String(url));
              return origReplace(st, title, url);
            }};
            try {{
              window.location.hash = "#portfolio";
              await waitUntil(() => window.WC.state.activeTab === "portfolios", "#portfolio redirect");
              window.location.hash = "#retirement";
              await waitUntil(() => window.WC.state.activeTab === "projections", "#retirement redirect");
            }} finally {{
              window.history.replaceState = origReplace;
            }}
            const t203Ok = (
              replacedUrls.some((u) => u.endsWith("#portfolios")) &&
              replacedUrls.some((u) => u.endsWith("#projections"))
            );

            // 2. Export backup JSON from Settings and capture exact Blob contents
            await window.WC.selectAppTab("settings");
            await waitAppIdle("settings for export");

            let capturedBlob = null;
            const origCreateObjUrl = URL.createObjectURL.bind(URL);
            const origAnchorClick = HTMLAnchorElement.prototype.click;
            URL.createObjectURL = (blob) => {{
              capturedBlob = blob;
              return origCreateObjUrl(blob);
            }};
            HTMLAnchorElement.prototype.click = function () {{
              if (this.hasAttribute("download")) return;
              return origAnchorClick.apply(this, arguments);
            }};
            try {{
              document.getElementById("btn-export-backup-json").click();
              await waitUntil(() => capturedBlob !== null, "backup blob exported");
              await waitAppIdle("after export");
            }} finally {{
              URL.createObjectURL = origCreateObjUrl;
              HTMLAnchorElement.prototype.click = origAnchorClick;
            }}

            const exportedObj = JSON.parse(await capturedBlob.text());
            const expectedStarterAcctCount = (exportedObj.tables?.accounts || []).length;
            const expectedStarterTxCount = (exportedObj.tables?.transactions || []).length;
            exportedObj.tables.user_profile[0].birth_year = curYr - 57;
            exportedObj.tables.user_profile[0].person_1_name = "Restored Household Owner";

            // 3. Import Moneydance archive via #backup-json-import-input into `new_file` mode
            const jsonInp = document.getElementById("backup-json-import-input");
            attachFile(jsonInp, mdJsonText, "moneydance_export.json", "application/json");
            const archDlg = document.getElementById("archive-preview-dialog");
            await waitUntil(() => archDlg.open, "archive preview dialog open");
            await waitAppIdle("archive preview idle");

            setVal(document.getElementById("archive-preview-import-mode"), "new_file");
            setVal(document.getElementById("archive-preview-new-name"), "Restored MD Archive");
            document.getElementById("btn-confirm-md-import").click();
            await waitUntil(() => !archDlg.open, "archive confirm closed");
            await waitAppIdle("after md new_file import");

            const newFileSlug = window.WC.state.payload.datafiles.active_slug;
            const mdAccts = await window.WC.api.request("/api/accounts");
            const mdNewFileOk = (
              newFileSlug !== "my_household" &&
              mdAccts.some((a) => a.name === "Everyday Checking") &&
              mdAccts.some((a) => a.name === "Taxable Brokerage")
            );

            // 4. Restore exported ebenezer_backup_v1 JSON (`replace` mode via destructive confirmation modal)
            attachFile(jsonInp, JSON.stringify(exportedObj), "starter_backup.json", "application/json");
            const confirmDlg = document.getElementById("confirm-delete-dialog");
            await waitUntil(() => confirmDlg.open, "confirm restore dialog open");
            document.getElementById("btn-confirm-delete-entity").click();
            await waitUntil(() => !confirmDlg.open, "confirm restore closed");
            await waitAppIdle("after backup replace restore");

            const restoredProf = await window.WC.api.request("/api/profile");
            const restoredAccts = await window.WC.api.request("/api/accounts?include_closed=true");
            const restoredTxs = (await window.WC.api.request("/api/transactions?include_closed=true&include_superseded=true&limit=2000")).transactions || [];

            // 5. T3-03: Failed/offline market refresh surfaces warning (.is-error) notice banner
            const origReq = window.WC.api.request;
            window.WC.api.request = async (path, opts) => {{
              if (String(path) === "/api/market-data/refresh") {{
                return {{
                  refreshed: false,
                  rate_limited: false,
                  market_data: {{ refreshed_tickers: [], failed_tickers: ["SPY", "BND"] }},
                }};
              }}
              return origReq(path, opts);
            }};
            let t303Ok = false;
            try {{
              document.getElementById("btn-download-and-update-all").click();
              await waitUntil(() => {{
                const b = document.getElementById("ui-notice-banner");
                return Boolean(b && !b.hidden && b.classList.contains("is-error"));
              }}, "failed refresh warning banner");
              await waitAppIdle("after failed refresh");
              const banner = document.getElementById("ui-notice-banner");
              t303Ok = Boolean(banner && !banner.hidden && banner.classList.contains("is-error"));
            }} finally {{
              window.WC.api.request = origReq;
            }}

            return {{
              t203Ok,
              schemaOk: exportedObj.schema === "ebenezer_backup_v1",
              mdNewFileOk,
              restoredAge: restoredProf.age,
              restoredName: restoredProf.person_1_name,
              acctCountMatch: restoredAccts.length === expectedStarterAcctCount,
              txCountMatch: restoredTxs.length === expectedStarterTxCount,
              t303Ok,
            }};
        }})()""",
        await_promise=True,
    )
    assert res["t203Ok"] is True
    assert res["schemaOk"] is True
    assert res["mdNewFileOk"] is True
    assert res["restoredAge"] == 57 and res["restoredName"] == "Restored Household Owner"
    assert res["acctCountMatch"] is True and res["txCountMatch"] is True
    assert res["t303Ok"] is True
    cdp_browser.assert_no_horizontal_overflow(f"j6:end:{viewport.width}")
    cdp_browser.assert_clean(f"j6:{viewport.width}")

