"""
GUI Control Inventory, Modal Submit-Order, Accessibility, and Plain-Language Copy Tests.
"""

from pathlib import Path
import re
from typing import Dict, List, Set

import pytest

from tests._gui_dom_harness import (
    FORBIDDEN_UI_JARGON_RE,
    REGISTERED_APP_CONTROLS,
    REPO_ROOT,
    _InteractiveControlHTMLParser,
    _canonical_control_key,
    _run_node_gui_scenario,
    live_gui_server,
)

__all__ = ["live_gui_server"]

pytestmark = [pytest.mark.gui, pytest.mark.fast_non_projection_mc]


def test_zero_untested_gui_controls_modal_submit_order_and_accessibility(
    live_gui_server: str, tmp_path: Path
):
    """
    1. Discovers every static and dynamically rendered interactive control in `index.html` and
       modular JS (`eb_core.js` + `tab_*.js` — every widget on every tab + CSV mapper + Reconcile
       dialog + Archive preview + Category rules dialog + Stage preview reset).
    2. Fails if ANY control exists in the UI that is missing from `REGISTERED_APP_CONTROLS`,
       or if a registered control no longer exists.
    3. Enforces that NO `<dialog>` `<form>` or `#profile-form` has a `type="submit"` Cancel/Reset button.
    4. Enforces that every non-hidden `<input>`, `<select>`, and `<textarea>` has an accessible label.
    5. Verifies vendored `plotly.min.js` serves locally (CSS computed-style checks run in real Chrome).
    """
    plotly_vendor_path = REPO_ROOT / "ebenezer" / "static" / "vendor" / "plotly.min.js"
    assert plotly_vendor_path.is_file() and plotly_vendor_path.stat().st_size > 1_000_000

    snap = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win } = await bootAppPage();
        const todayIso = win.WC.fmt.todayIsoLocal();
        const etOffsetIso = (days) =>
          new Intl.DateTimeFormat("en-CA", {
            timeZone: "America/New_York",
            year: "numeric",
            month: "2-digit",
            day: "2-digit",
          }).format(new Date(Date.now() + days * 86400000));
        const plotlyStaticResp = await appFetch("/static/vendor/plotly.min.js");

        // Open CSV mapper with sample headers so `select[data-map-key]` options populate
        await win.WC.modals.openEbenezerCsvMapper({
          accountId: 1,
          csvText: `Date,Payee,Amount,Category\n${todayIso},Sample,-25.00,essential\n`,
          filename: "sample.csv"
        });
        await doc.flush();
        doc.getElementById("btn-close-csv-mapper").click();
        await doc.flush();

        // Open Category Rules dialog via Sankey header so `data-cat-rule-tier` and `data-cat-rule-max` populate
        doc.getElementById("btn-sankey-manage-categories").click();
        await doc.flush();
        doc.querySelector('#category-rules-dialog [data-close-dialog]').click();
        await doc.flush();

        // Open Archive preview dialog with a synthetic preview payload so `data-md-*` row controls populate
        win.WC.modals.openArchivePreviewDialog(
          { metadata: {}, all_items: [] },
          {
            requires_account_selection: true,
            total_account_count: 2,
            active_account_count: 1,
            inactive_or_hidden_count: 1,
            accounts: [
              {
                md_id: "md_1",
                name: "Primary Checking",
                institution: "Bank",
                inferred_type: "checking",
                inferred_owner: "joint",
                default_selected: true,
                visibility_badges: [],
                cash_balance: 5000,
                security_count: 0,
                tx_count: 12
              },
              {
                md_id: "md_2",
                name: "Old Closed Savings",
                institution: "Bank",
                inferred_type: "savings",
                inferred_owner: "person_1",
                default_selected: false,
                is_inactive: true,
                visibility_badges: ["Inactive"],
                cash_balance: 0,
                security_count: 0,
                tx_count: 2
              }
            ]
          }
        );
        await doc.flush();

        // Seed a split entry + an unmatched manual entry + a downloaded CSV statement on account 3 so
        // `button[data-toggle-split-tx]`, `select[data-reconcile-pair-for]`, `select[data-reconcile-ue-action]`,
        // and `button[data-restore-tx]` are all live-discovered and checked for accessibility labels!
        await appFetch("/api/transactions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            account_id: 3,
            posted_date: todayIso,
            payee: "Discovery Split Sample",
            amount: -100,
            splits: [
              { amount: -60, category: "groceries", memo: "Produce" },
              { amount: -40, category: "dining", memo: "Cafe" }
            ]
          })
        });
        await appFetch("/api/transactions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            account_id: 3,
            posted_date: todayIso,
            payee: "Discovery Unmatched Check",
            amount: -45,
            category: "essential"
          })
        });
        await appFetch("/api/transactions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            account_id: 1,
            posted_date: todayIso,
            payee: "Discovery Fuel Receipt",
            amount: -58,
            category: "Auto: Fuel"
          })
        });
        await appFetch("/api/profile", {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ enable_simplefin: true })
        });
        await appFetch("/api/transactions/import-simplefin", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            account_id: 3,
            mock_payload: {
              accounts: [
                {
                  transactions: [
                    {
                      id: "disc-sf-1",
                      posted: Math.floor(Date.parse(`${todayIso}T12:00:00Z`) / 1000),
                      amount: "-100.00",
                      description: "DISCOVERY SPLIT SAMPLE POS"
                    },
                    {
                      id: "disc-sf-2",
                      posted: Math.floor(Date.parse(`${todayIso}T12:00:00Z`) / 1000),
                      amount: "-312.40",
                      description: "METRO POWER UTILITY"
                    }
                  ]
                }
              ]
            }
          })
        });

        // Seed a credit card liability so `button[popovertarget=overview-debt-popover]` renders on Overview
        const ccResp = await appFetch("/api/accounts", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: "Discovery Liability Card", account_type: "credit_card", owner: "joint" })
        });
        const ccAcct = await ccResp.json();
        await appFetch("/api/transactions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            account_id: ccAcct.id,
            tx_type: "cash_out",
            posted_date: todayIso,
            payee: "Discovery Card Balance",
            amount: -1200,
            category: "essential"
          })
        });
        const futureDiscIso = etOffsetIso(7);
        await appFetch("/api/transactions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            account_id: 1,
            tx_type: "transfer",
            posted_date: futureDiscIso,
            payee: "Scheduled Discovery Card Payment",
            amount: -500,
            transfer_account_id: ccAcct.id
          })
        });

        // Seed a closed 1997-1998 brokerage trade on bundled DIA (starts 2000-01-03) so `#btn-backfill-historical-prices` renders on Overview (`Max`)
        const histBrokResp = await appFetch("/api/accounts", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: "Discovery Historical Brokerage", account_type: "taxable", owner: "joint" })
        });
        const histBrokAcct = await histBrokResp.json();
        await appFetch("/api/transactions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            account_id: histBrokAcct.id,
            tx_type: "buy",
            posted_date: "1997-06-16",
            payee: "Historical DIA Purchase",
            ticker: "DIA",
            shares_delta: 10,
            price_per_share: 77.5,
            amount: -775
          })
        });
        await appFetch("/api/transactions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            account_id: histBrokAcct.id,
            tx_type: "sell",
            posted_date: "1998-06-16",
            payee: "Historical DIA Sale",
            ticker: "DIA",
            shares_delta: -10,
            price_per_share: 89.0,
            amount: 890
          })
        });
        // Seed an open taxable loss + recent DRIP so `button[data-wash-sale-popover]` renders on Portfolios
        await appFetch("/api/transactions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            account_id: histBrokAcct.id,
            tx_type: "opening_cash",
            posted_date: "2024-01-02",
            payee: "Discovery Brokerage Funding",
            amount: 15000,
            category: "opening"
          })
        });
        await appFetch("/api/transactions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            account_id: histBrokAcct.id,
            tx_type: "buy",
            posted_date: "2024-06-14",
            payee: "Discovery VTI High Lot",
            ticker: "VTI",
            shares_delta: 1,
            price_per_share: 9999,
            amount: -9999
          })
        });
        await appFetch("/api/transactions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            account_id: histBrokAcct.id,
            tx_type: "reinvest_div",
            posted_date: todayIso,
            payee: "Discovery VTI DRIP",
            ticker: "VTI",
            shares_delta: 0.1,
            price_per_share: 250,
            amount: 0
          })
        });
        // Seed a recent realized loss sale so `#btn-wash-sale-cooling-info` renders in active cooling-off table on Portfolios
        await appFetch("/api/transactions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            account_id: histBrokAcct.id,
            tx_type: "buy",
            posted_date: "2024-06-14",
            payee: "Discovery SPY High Lot",
            ticker: "SPY",
            shares_delta: 2,
            price_per_share: 1500,
            amount: -3000
          })
        });
        await appFetch("/api/transactions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            account_id: histBrokAcct.id,
            tx_type: "sell",
            posted_date: etOffsetIso(-5),
            payee: "Discovery SPY Loss Sale",
            ticker: "SPY",
            shares_delta: -1,
            price_per_share: 500,
            amount: 500
          })
        });
        // Seed a current-year Planned QCD so `#ytd-tax-action-tracker` (`button[data-drill-tax-action]`) is live-discovered on Projections
        await appFetch("/api/capex", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            name: "Discovery Planned QCD",
            origin_type: "planned_future",
            funding_source: "qcd",
            owner: "person_1",
            cost: -2000,
            start_year: Number(todayIso.slice(0, 4)),
            recurrence_years: 0
          })
        });
        // Seed a due standard Planned Big Purchase on account 1 so `select[data-due-capex-tx-select]`,
        // `button[data-link-due-capex]`, and `button[data-complete-capex]` are live-discovered on Accounts & Projections
        await appFetch("/api/capex", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            name: "Discovery Due Appliance",
            origin_type: "planned_future",
            funding_source: "standard",
            funding_account_id: 1,
            cost: -58,
            target_date: todayIso,
            created_date: "2025-01-01",
            recurrence_years: 0
          })
        });

        const origProfSnap = await (await appFetch("/api/profile")).json();

        // Set stage_override=4 (with fast mc_runs=50 for control-inventory renders) so Projections renders `#btn-reset-stage-override`
        await appFetch("/api/profile", {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ stage_override: 4, mc_runs: 50 })
        });
        doc.getElementById("btn-refresh-now").click();
        await doc.flush();

        await goTab(doc, "accounts");
        doc.querySelector('[data-open-dialog="transaction-add-dialog"]').click();
        await doc.flush();
        const splitToggle = doc.getElementById("tx-is-split-toggle");
        splitToggle.checked = true;
        splitToggle.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        doc.querySelector('#transaction-add-dialog [data-close-dialog]').click();
        await doc.flush();

        // Populate `#category-consolidate-dialog` dynamic rows so `data-consolidate-select` & `data-consolidate-target` are live-discovered
        await goTab(doc, "settings");
        doc.getElementById("btn-settings-consolidate-categories").click();
        await doc.flush();
        doc.getElementById("btn-cancel-consolidate-categories").click();
        await doc.flush();

        // Populate `#sample-picker-dialog` so `button[data-select-sample]` is live-discovered
        doc.getElementById("btn-load-demo-data").click();
        await doc.flush();
        doc.getElementById("btn-cancel-sample-picker").click();
        await doc.flush();

        // Populate `#welcome-wizard-dialog` Step 3 dynamic account + holding rows so all wizard controls & forms are live-discovered
        win.WC.ui.openWelcomeWizard(3);
        await doc.flush();
        (doc.querySelector('[data-wiz-add-holding="1"]') || doc.querySelector('[data-wiz-add-holding]'))?.click();
        await doc.flush();
        doc.getElementById("welcome-wizard-dialog")?.close();
        await doc.flush();

        // Populate `#simplefin-dialog` preview table so `select[data-sfin-map-id]` is live-discovered
        doc.getElementById("btn-settings-simplefin").click();
        await doc.flush();
        doc.getElementById("simplefin-token").value = "https://disc:pass@beta-bridge.simplefin.org/simplefin";
        fetchHook = async (urlStr, opts) => {
          if (String(urlStr).includes("/api/transactions/preview-simplefin") && opts && opts.body) {
            const parsedBody = JSON.parse(opts.body);
            parsedBody.mock_payload = {
              accounts: [
                {
                  id: "disc-sfin-acct-1",
                  name: "Discovery Bank Checking",
                  org: { name: "Discovery Bank" },
                  balance: "2500.00",
                  "balance-date": Math.floor(Date.now() / 1000),
                  transactions: [],
                },
              ],
            };
            delete parsedBody.setup_token;
            opts.body = JSON.stringify(parsedBody);
          }
        };
        doc.getElementById("btn-simplefin-preview").click();
        await doc.flush();
        fetchHook = null;
        const sfDiscSerialized = doc.documentElement.serialize();
        doc.getElementById("btn-cancel-simplefin").click();
        await doc.flush();

        const tabHtml = [sfDiscSerialized];
        for (const tab of ["overview", "accounts", "portfolios", "projections", "reports", "guides", "settings"]) {
          await goTab(doc, tab);
          if (tab === "accounts") {
            const regSel = doc.getElementById("register-account-filter");
            regSel.value = "3";
            regSel.dispatchEvent(new MiniEvent("change"));
            await doc.flush();

            // Exercise `#opening-setup-dialog` & `#reconcile-dialog` on taxable `histBrokAcct` so
            // `data-opening-pos-field=*`, `data-remove-opening-pos`, and `data-reconcile-field=*` are live-discovered
            doc.querySelector('[data-open-dialog="opening-setup-dialog"]').click();
            await doc.flush();
            const openSetupSel = doc.getElementById("opening-setup-account");
            openSetupSel.value = String(histBrokAcct.id);
            openSetupSel.dispatchEvent(new MiniEvent("change"));
            await doc.flush();
            tabHtml.push(doc.documentElement.serialize());
            doc.querySelector('#opening-setup-dialog [data-close-dialog]').click();
            await doc.flush();

            doc.querySelector('[data-open-dialog="reconcile-dialog"]').click();
            await doc.flush();
            const recAcctSel = doc.getElementById("reconcile-account");
            recAcctSel.value = String(histBrokAcct.id);
            recAcctSel.dispatchEvent(new MiniEvent("change"));
            await doc.flush();
            tabHtml.push(doc.documentElement.serialize());

            recAcctSel.value = "3";
            recAcctSel.dispatchEvent(new MiniEvent("change"));
            await doc.flush();
            // Capture DOM while reconcile preview diff controls (`data-reconcile-pair-for`, `data-reconcile-ue-action`) are rendered
            tabHtml.push(doc.documentElement.serialize());

            // Submit reconcile so `Discovery Split Sample` becomes `superseded`, then toggle `#register-show-superseded`
            await submitFormElement(
              doc.querySelector("form.inline-reconcile-form"),
              doc.getElementById("btn-submit-reconcile")
            );
            await doc.flush();
            const showSupChk = doc.getElementById("register-show-superseded");
            showSupChk.checked = true;
            showSupChk.dispatchEvent(new MiniEvent("change"));
            await doc.flush();

            // Set end_date = todayIso on All accounts briefly so `#btn-clear-register-end-date` is live-discovered
            regSel.value = "all";
            regSel.dispatchEvent(new MiniEvent("change"));
            await doc.flush();
            const discEndInp = doc.getElementById("register-end-date");
            discEndInp.value = todayIso;
            discEndInp.dispatchEvent(new MiniEvent("change"));
            await doc.flush();
            tabHtml.push(doc.documentElement.serialize());
            doc.getElementById("btn-clear-register-end-date")?.click();
            await doc.flush();
          }
          tabHtml.push(doc.documentElement.serialize());
          if (tab === "portfolios") {
            doc.getElementById("btn-portfolio-rename")?.click();
            await doc.flush();
            tabHtml.push(doc.documentElement.serialize());
            doc.getElementById("btn-cancel-portfolio-manage")?.click();
            await doc.flush();
            doc.querySelector('[data-portfolio-perf-view="actual"]')?.click();
            await doc.flush();
            tabHtml.push(doc.documentElement.serialize());
            doc.querySelector('[data-portfolio-perf-view="backtest"]')?.click();
            await doc.flush();
            const prevPortPayload = win.WC.state.payload;
            const prevPva = prevPortPayload?.widgets?.portfolio_vs_alternatives || {};
            const discActivePid = win.WC.portfolios.resolveActivePortfolioId(prevPortPayload);
            const discCaWarning = {
              ticker: "PDBC",
              asset_class: "Commodity",
              kind: "distribution",
              session_date: "2026-12-03",
              prior_session_date: "2026-12-02",
              gap_pct: -25.5,
              open_to_close_pct: 0.06,
              sessions_elapsed: 0,
              sessions_remaining: 5,
              seasonality_month: "December",
              max_prior_month_step_pct: 26.6,
              seasonality_note: "Earlier December distributions reached 26.6% of price.",
              next_recheck_et: "2026-12-04 08:45 ET",
              badge_label: "Distribution Lag Check",
              title: "Unadjusted Distribution Check (PDBC)",
              description:
                "PDBC opened 25.5% below the prior close on 2026-12-03 and moved +0.06% after the open. Earlier December distributions reached 26.6% of price. Yahoo's adjusted closes may not include this distribution yet; Ebenezer Money re-checks before the next NYSE open (2026-12-04 08:45 ET).",
            };
            const withCaDrift = (driftObj) => {
              const rows = Array.isArray(driftObj?.rows) ? driftObj.rows : [];
              const patchedRows =
                rows.length > 0
                  ? rows.map((row, idx) =>
                      idx === 0 ? { ...row, corporate_action_warning: discCaWarning } : row
                    )
                  : [];
              return { ...(driftObj || {}), rows: patchedRows };
            };
            const prevTopPortData = prevPortPayload?.portfolios_data || {};
            const prevTopPortEntry = prevTopPortData[discActivePid] || {};
            const prevPortDataEntry = (prevPva.portfolios_data || {})[discActivePid] || {};
            win.WC.state.payload = {
              ...prevPortPayload,
              portfolios_data: {
                ...prevTopPortData,
                [discActivePid]: {
                  ...prevTopPortEntry,
                  allocation_drift: withCaDrift(
                    prevTopPortEntry.allocation_drift || prevPortDataEntry.allocation_drift
                  ),
                },
              },
              widgets: {
                ...(prevPortPayload.widgets || {}),
                portfolio_vs_alternatives: {
                  ...prevPva,
                  allocation_drift: withCaDrift(prevPva.allocation_drift),
                  portfolios_data: {
                    ...(prevPva.portfolios_data || {}),
                    [discActivePid]: {
                      ...prevPortDataEntry,
                      allocation_drift: withCaDrift(prevPortDataEntry.allocation_drift),
                    },
                  },
                },
              },
            };
            win.WC.renderDashboardGrid();
            await doc.flush();
            tabHtml.push(doc.documentElement.serialize());

            win.WC.state.payload = {
              ...prevPortPayload,
              market_price_freshness: {
                ...(prevPortPayload.market_price_freshness || {}),
                requires_initial_eod_sync: true,
              },
            };
            win.WC.renderDashboardGrid();
            await doc.flush();
            tabHtml.push(doc.documentElement.serialize());
            win.WC.state.payload = prevPortPayload;
            win.WC.renderDashboardGrid();
            await doc.flush();
          }
          if (tab === "guides") {
            const firstGuideBtn = doc.querySelector("[data-open-guide]");
            if (firstGuideBtn) {
              firstGuideBtn.click();
              await doc.flush();
              tabHtml.push(doc.documentElement.serialize());
              doc.getElementById("btn-back-to-guides")?.click();
              await doc.flush();
            }
            await win.WC.nav.openLegalPage("about");
            await doc.flush();
            tabHtml.push(doc.documentElement.serialize());
            doc.getElementById("btn-close-legal-page")?.click();
            await doc.flush();
          }
          if (tab === "projections") {
            for (const extraStage of [2, 3, 5]) {
              await appFetch("/api/profile", {
                method: "PATCH",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ stage_override: extraStage }),
              });
              await win.WC.api.refreshDashboard({ resetDirtyForms: true });
              await doc.flush();
              tabHtml.push(doc.documentElement.serialize());
            }
            const discCurYr = Number(todayIso.slice(0, 4));
            await appFetch("/api/profile", {
              method: "PATCH",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                birth_year: discCurYr - 68,
                spouse_birth_year: discCurYr - 67,
                is_retired: true,
                spouse_is_retired: true,
              }),
            });
            await win.WC.api.refreshDashboard({ resetDirtyForms: true });
            await doc.flush();
            tabHtml.push(doc.documentElement.serialize());

            await appFetch("/api/profile", {
              method: "PATCH",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                stage_override: 0,
                birth_year: origProfSnap.birth_year,
                spouse_birth_year: origProfSnap.spouse_birth_year,
                is_retired: false,
                spouse_is_retired: false,
                mc_runs: origProfSnap.mc_runs,
              }),
            });
            await win.WC.api.refreshDashboard({ resetDirtyForms: true });
            await doc.flush();

            // Exercise temporary override bar so #btn-proj-override-reset and #btn-proj-override-save are inventoried
            const goalDiscSel = doc.getElementById("optimization-goal-select");
            if (goalDiscSel) {
              goalDiscSel.value = "self";
              goalDiscSel.dispatchEvent(new MiniEvent("change"));
              await doc.flush();
              tabHtml.push(doc.documentElement.serialize());
              doc.getElementById("btn-proj-override-reset")?.click();
              await doc.flush();
            }
            doc.getElementById("btn-projections-tax-vintage-info")?.click();
            await doc.flush();
          }
          if (tab === "reports") {
            const reportIds = Array.from(doc.querySelectorAll("[data-select-report]")).map((b) =>
              b.getAttribute("data-select-report")
            );
            for (const rid of reportIds) {
              doc.querySelector(`[data-select-report="${rid}"]`)?.click();
              await doc.flush();
              tabHtml.push(doc.documentElement.serialize());
            }
            doc.getElementById("btn-report-hide")?.click();
            await doc.flush();
            tabHtml.push(doc.documentElement.serialize());
            doc.querySelector("[data-unhide-report]")?.click();
            await doc.flush();
          }
        }

        process.stdout.write(JSON.stringify({
          tabHtml,
          plotlyStatus: plotlyStaticResp.status
        }));
        """,
    )

    assert snap["plotlyStatus"] == 200

    discovered_app_keys: Set[str] = set()
    unlabeled_inputs: List[str] = []
    dialog_forms_buttons: Dict[str, List[Dict[str, str]]] = {}
    profile_form_buttons: List[Dict[str, str]] = []

    for tab_index, tab_html in enumerate(snap["tabHtml"]):
        app_parser = _InteractiveControlHTMLParser()
        app_parser.feed(tab_html)
        for ctrl in app_parser.controls:
            key = _canonical_control_key(ctrl, prefix="app")
            discovered_app_keys.add(key)

            tag = ctrl["tag"]
            attrs = ctrl["attrs"]
            if tag in ("input", "select", "textarea") and attrs.get("type") != "hidden":
                has_label = (
                    ctrl["inside_label"]
                    or bool(attrs.get("aria-label", "").strip())
                    or (attrs.get("id") and attrs["id"] in app_parser.label_for_ids)
                )
                if not has_label:
                    unlabeled_inputs.append(key)

            form_key = ctrl["form_id"] or (ctrl["form_class"].split()[0] if ctrl["form_class"] else "")
            if tab_index == 0 and tag == "button" and ctrl["dialog_id"] and form_key:
                btn_type = attrs.get("type", "submit").lower()
                dialog_forms_buttons.setdefault(form_key, []).append(
                    {
                        "id": attrs.get("id", ""),
                        "type": btn_type,
                        "value": attrs.get("value", ""),
                    }
                )
            if tab_index == len(snap["tabHtml"]) - 1 and tag == "button" and form_key == "profile-form":
                profile_form_buttons.append(
                    {
                        "id": attrs.get("id", ""),
                        "type": attrs.get("type", "submit").lower(),
                    }
                )

    assert unlabeled_inputs == [], f"Controls missing accessible `<label>` or `aria-label`: {unlabeled_inputs}"

    expected_modal_forms = (
        "save-strategy-form",
        "portfolio-manage-form",
        "confirm-delete-form",
        "category-delete-form",
        "inline-add-account-form",
        "dialog-category-add-form",
        "category-rules-form",
        "inline-add-tx-form",
        "opening-setup-form",
        "inline-reconcile-form",
        "inline-file-import-form",
        "inline-simplefin-form",
        "datafile-manage-form",
        "program-migration-form",
        "category-consolidate-form",
        "capex-edit-form",
        "wizard-step2-form",
        "wizard-step3-form",
    )
    for form_id in expected_modal_forms:
        assert form_id in dialog_forms_buttons, f"Expected modal form {form_id} to contain action buttons"
        submit_btns = [b for b in dialog_forms_buttons[form_id] if b["type"] == "submit"]
        assert len(submit_btns) == 1, (
            f"Modal form {form_id} must have exactly 1 submit button so Enter acts deterministically; found {submit_btns}"
        )
        assert submit_btns[0]["value"] != "cancel" and "cancel" not in submit_btns[0]["id"], (
            f"Modal form {form_id} submit button must never be Cancel: {submit_btns[0]}"
        )

    prof_submits = [b for b in profile_form_buttons if b["type"] == "submit"]
    assert prof_submits == [], f"#profile-form auto-saves on change/blur and must have 0 submit buttons: {prof_submits}"

    untested_app = sorted(discovered_app_keys - REGISTERED_APP_CONTROLS)
    # Quick-start onboarding controls (`data-load-demo`) and life stage transition notices
    # are conditionally rendered only in empty-state or stage-transition conditions.
    expected_empty_state_only = {
        "app:button[data-load-demo=true]",
        "app:button[data-reopen-welcome-wizard=true]",
        "app:button[data-open-dialog=program-migration-dialog]",
        "app:button[data-dismiss-transition-notice]",
        "app:#beneficiary-schedule-account-select",
        "app:input[data-payee-rule-norm]",
        "app:input[data-payee-rule-cat-filter]",
        "app:select[data-payee-rule-cat]",
        "app:button[data-save-payee-rule]",
        "app:button[data-delete-payee-rule]",
        "app:button[data-goto-unlinked-loan]",
        "app:#btn-register-load-more",
        "app:input[data-inline-cat-filter]",
        "app:button[data-inline-cat-option]",
        "app:button[data-inline-cat-create]",
        "app:input[data-inline-editor]",
        "app:select[data-inline-editor]",
        "app:#btn-prompt-add-loan-account",
        "app:#btn-dismiss-missing-loan-prompt",
        "app:button[data-review-loan-payments]",
        "app:button[data-open-loan-transfer-entry]",
        "app:button[data-goto-starting-estimates=true]",
        "app:button[data-open-workplace-contrib]",
        "app:#whatif-spouse-plan-end-age",
        "app:button[data-reset-sample]",
        "app:#btn-retry-legal-page",
        "app:button[data-edit-portfolio-id]",
        "app:button[data-action=whatif-test-retirement-age]",
        "app:#btn-fi-gap-spending-info",
    }
    stale_app = sorted((REGISTERED_APP_CONTROLS - discovered_app_keys) - expected_empty_state_only)
    assert untested_app == [], f"Untested GUI controls found in index.html / modular JS: {untested_app}"
    assert stale_app == [], f"Stale control keys in REGISTERED_APP_CONTROLS: {stale_app}"


def test_plain_language_zero_jargon_and_age_free_stages_across_all_five_tabs(
    live_gui_server: str, tmp_path: Path
):
    """
    Verifies:
    1. `<title>`, static HTML text/labels/placeholders/`aria-label`s, and rendered DOM across all
       7 tabs (`Overview`, `Accounts`, `Portfolios`, `Projections` across all 5 life stages, `Reports`, `Guides`, `Settings`)
       contain ZERO occurrences of `telemetry`, `lumpy`, `statutory`, `decumulation`, `waterfall`, `capex`,
       or `Simple Moving Average`.
    2. Stage selector options on `Settings` (`#prof-stage-override`) and stage headers on `Projections`
       contain ZERO numeric age digits.
    3. Legacy `#retirement` hash redirects cleanly to `projections`.
    """
    snap = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win } = await bootAppPage();
        const grid = doc.getElementById("dashboard-grid");
        const renderedChunks = [
          "[doc:title] " + (doc.title || ""),
          "[doc:a11y] " +
            Array.from(doc.querySelectorAll("[aria-label], [placeholder]"))
              .map((el) => (el.getAttribute("aria-label") || "") + " " + (el.getAttribute("placeholder") || ""))
              .join(" "),
        ];
        const stageOptionLabels = doc
          .getElementById("prof-stage-override")
          .querySelectorAll("option")
          .map((o) => o.textContent.trim());
        const stageBannerTitles = [];

        // Verify legacy `#retirement` -> `#app-tab-projections` and `#portfolio` -> `#app-tab-portfolios` redirects
        win.dispatchHashChange("#retirement");
        await doc.flush();
        const legacyHashSelectedProjections =
          doc.getElementById("app-tab-projections").getAttribute("aria-selected") === "true";

        win.dispatchHashChange("#portfolio");
        await doc.flush();
        const legacyHashSelectedPortfolios =
          doc.getElementById("app-tab-portfolios").getAttribute("aria-selected") === "true";

        for (const tab of ["overview", "accounts", "portfolios", "projections", "reports", "guides", "settings"]) {
          await goTab(doc, tab);
          if (tab === "reports") {
            const reportsPanel = doc.getElementById("reports-panel");
            renderedChunks.push("[tab:reports] " + (reportsPanel ? reportsPanel.textContent : ""));
            const reportIds = Array.from(doc.querySelectorAll("[data-select-report]")).map((b) =>
              b.getAttribute("data-select-report")
            );
            for (const rid of reportIds) {
              doc.querySelector(`[data-select-report="${rid}"]`)?.click();
              await doc.flush();
              renderedChunks.push(`[tab:reports:${rid}] ` + (reportsPanel ? reportsPanel.textContent : ""));
            }
          } else if (tab === "guides") {
            const guidesPanel = doc.getElementById("guides-panel");
            renderedChunks.push("[tab:guides:catalog] " + (guidesPanel ? guidesPanel.textContent : ""));
            const openGuideBtn = doc.querySelector("[data-open-guide]");
            if (openGuideBtn) {
              openGuideBtn.click();
              await doc.flush();
              renderedChunks.push("[tab:guides:reader] " + (guidesPanel ? guidesPanel.textContent : ""));
              doc.getElementById("btn-back-to-guides")?.click();
              await doc.flush();
            }
          } else if (tab === "settings") {
            renderedChunks.push("[tab:settings] " + (doc.getElementById("settings-extras")?.textContent || ""));
            doc.getElementById("btn-load-demo-data")?.click();
            await doc.flush();
            renderedChunks.push("[dialog:sample-picker] " + (doc.getElementById("sample-picker-dialog")?.textContent || ""));
            doc.getElementById("btn-cancel-sample-picker")?.click();
            await doc.flush();
            win.WC.ui.openWelcomeWizard(1);
            await doc.flush();
            renderedChunks.push("[dialog:welcome-wizard] " + (doc.getElementById("welcome-wizard-dialog")?.textContent || ""));
            doc.getElementById("welcome-wizard-dialog")?.close();
            await doc.flush();
          } else if (tab === "portfolios") {
            renderedChunks.push(`[tab:${tab}] ` + grid.textContent);
            doc.getElementById("btn-portfolio-new")?.click();
            await doc.flush();
            renderedChunks.push("[dialog:portfolio-manage-create] " + (doc.getElementById("portfolio-manage-dialog")?.textContent || ""));
            doc.getElementById("btn-cancel-portfolio-manage")?.click();
            await doc.flush();
            doc.getElementById("btn-portfolio-rename")?.click();
            await doc.flush();
            renderedChunks.push("[dialog:portfolio-manage-edit] " + (doc.getElementById("portfolio-manage-dialog")?.textContent || ""));
            doc.getElementById("btn-cancel-portfolio-manage")?.click();
            await doc.flush();
          } else {
            renderedChunks.push(`[tab:${tab}] ` + grid.textContent);
          }
        }

        // Verify all 4 footer/legal hash routes (#about, #privacy, #terms, #disclaimer) render cleanly with zero jargon and return to last tab
        await goTab(doc, "accounts");
        let legalRoutingOk = true;
        for (const slug of ["about", "privacy", "terms", "disclaimer"]) {
          win.dispatchHashChange(`#${slug}`);
          await doc.flush();
          const legalPanel = doc.getElementById("legal-panel");
          if (!legalPanel || legalPanel.hidden || !grid.hidden) {
            legalRoutingOk = false;
          }
          renderedChunks.push(`[legal:${slug}] ` + (legalPanel ? legalPanel.textContent : ""));
        }
        doc.getElementById("btn-close-legal-page")?.click();
        await doc.flush();
        const legalBackRestoredAccounts =
          doc.getElementById("legal-panel")?.hidden === true &&
          doc.getElementById("app-tab-accounts")?.getAttribute("aria-selected") === "true";

        await goTab(doc, "settings");
        for (const s of [1, 2, 3, 4, 5]) {
          doc.getElementById("prof-stage-override").value = String(s);
          submitFormElement(doc.getElementById("profile-form"));
          await doc.flush();
          await goTab(doc, "projections");
          const lcCard = doc.querySelector('[data-widget-id="lifecycle_telemetry"]');
          renderedChunks.push(`[stage:${s}] ` + grid.textContent);
          stageBannerTitles.push(lcCard.querySelector("#stage-headline-strip strong")?.textContent.trim() || "");
          await goTab(doc, "settings");
        }

        process.stdout.write(JSON.stringify({
          renderedChunks,
          stageOptionLabels,
          stageBannerTitles,
          legacyHashSelectedProjections,
          legacyHashSelectedPortfolios,
          legalRoutingOk,
          legalBackRestoredAccounts
        }));
        """,
    )

    assert snap["legacyHashSelectedProjections"] is True
    assert snap["legacyHashSelectedPortfolios"] is True
    assert snap["legalRoutingOk"] is True
    assert snap["legalBackRestoredAccounts"] is True

    violations: List[str] = []
    for chunk in snap["renderedChunks"]:
        found = FORBIDDEN_UI_JARGON_RE.findall(chunk)
        if found:
            violations.append(f"{found} in {chunk[:180]}")
        assert "simple moving average" not in chunk.lower()
    assert violations == [], f"Forbidden jargon rendered in UI tabs: {violations}"

    for opt_lbl in snap["stageOptionLabels"]:
        assert not re.search(r"\d", opt_lbl), f"Stage option label must not contain numeric ages: {opt_lbl!r}"
    for title_lbl in snap["stageBannerTitles"]:
        assert not re.search(r"\d", title_lbl), f"Stage banner title must not contain numeric ages: {title_lbl!r}"


def test_add_entry_combobox_enter_guard_orthogonal_big_purchase_and_idle_prewarm(
    live_gui_server: str, tmp_path: Path
):
    """
    Exercises the overhauled `#transaction-add-dialog` and idle prewarm lifecycle end-to-end:
      1. Compact `Description | Amount ($)` row, single-box `Category` combobox (`#tx-add-category-filter` +
         `.sr-only` `#tx-add-category`), `#tx-split-toggle-wrap` below `#tx-category-field-wrap`, and
         IME-safe `Enter` key guard (`isComposing` / `keyCode === 229` ignored; plain `Enter` in Description
         and combobox never submits form; plain `Enter` or `Ctrl+Enter` on valid Amount submits).
      2. Orthogonal `#tx-is-capex-toggle` + `#tx-capex-fields-panel` on `Category = "housing"` across
         Add, Edit (pre-populating all 6 fields), and Unlink (`capex_items` deleted while preserving `housing`).
      3. `WC.api.runIdleDashboardPrewarmNow()` silently warms `STATE` via `/api/dashboard?prewarm=1`
         so switching from `Accounts` to `Projections` fires `0` blocking foreground `/api/dashboard` calls.
    """
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, httpErrors } = await bootAppPage("#accounts");
        const checks = {};

        const acctResp = await appFetch("/api/accounts", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: "Household Checking", account_type: "checking", owner: "person_1" }),
        });
        const chk = await acctResp.json();
        await win.WC.api.refreshDashboard({ resetDirtyForms: true });
        await doc.flush();
        const baselineCapexCount = (win.WC.state.payload?.widgets?.capex_register?.items || []).length;

        const regHead = doc.querySelector("#account-detail-section .account-detail-head");
        const regSearch = doc.querySelector("#account-detail-section search.register-toolbar");
        const inhHtml = doc.getElementById("acct-inherited-fields-wrap").innerHTML;
        checks.registerActionsOutsideSearchFilterAndInheritedOrderClean =
          Boolean(regHead && regHead.querySelector("#btn-add-register-entry")) &&
          Boolean(regHead && regHead.querySelector("#btn-register-export-csv")) &&
          Boolean(regSearch && regSearch.querySelector(".register-filter-label")) &&
          regSearch.querySelector("#btn-add-register-entry") === null &&
          regSearch.querySelector("#btn-register-export-csv") === null &&
          inhHtml.indexOf('id="acct-add-inherited-death-year-wrap"') <
            inhHtml.indexOf('id="acct-add-inherited-rule-wrap"') &&
          inhHtml.indexOf('id="acct-add-inherited-rule-wrap"') <
            inhHtml.indexOf('id="acct-add-inherited-final-year-wrap"');

        doc.getElementById("btn-add-register-entry").click();
        await doc.flush();
        const acctSel = doc.getElementById("tx-add-account");
        acctSel.value = String(chk.id);
        acctSel.dispatchEvent(new MiniEvent("change", { bubbles: true }));
        await doc.flush();
        const dlg = doc.getElementById("transaction-add-dialog");
        const txForm = dlg.querySelector("form.inline-add-tx-form");
        const catWrap = doc.getElementById("tx-category-field-wrap");
        const splitWrap = doc.getElementById("tx-split-toggle-wrap");
        const capexWrap = doc.getElementById("tx-capex-toggle-wrap");
        const capexPanel = doc.getElementById("tx-capex-fields-panel");
        const catFilter = doc.getElementById("tx-add-category-filter");
        const catSel = doc.getElementById("tx-add-category");
        const descAmtRow = doc.getElementById("tx-desc-amount-row");

        const serializedForm = txForm.innerHTML;
        checks.layoutSplitAndCapexBelowCategoryAndSingleCombobox =
          Boolean(descAmtRow && descAmtRow.classList.contains("tx-desc-amount-grid")) &&
          catSel.classList.contains("sr-only") &&
          serializedForm.indexOf('id="tx-category-field-wrap"') < serializedForm.indexOf('id="tx-split-toggle-wrap"') &&
          serializedForm.indexOf('id="tx-split-toggle-wrap"') < serializedForm.indexOf('id="tx-capex-toggle-wrap"') &&
          capexPanel.hidden === true;

        // Plain Enter in Description must NOT submit the dialog form
        let formSubmittedCount = 0;
        txForm.addEventListener("submit", () => { formSubmittedCount += 1; });
        const payeeInp = doc.getElementById("tx-add-payee");
        payeeInp.value = "Main Roof Replacement";
        const plainEnterPayee = new MiniEvent("keydown", { bubbles: true, cancelable: true });
        plainEnterPayee.key = "Enter";
        payeeInp.dispatchEvent(plainEnterPayee);
        await doc.flush();
        checks.plainEnterOnPayeePreventedAndDidNotSubmit =
          plainEnterPayee.defaultPrevented === true && formSubmittedCount === 0 && dlg.open === true;

        // IME composing Enter (`keyCode === 229`) on combobox must not close/commit prematurely
        catFilter.focus();
        catFilter.value = "hous";
        catFilter.dispatchEvent(new MiniEvent("input", { bubbles: true }));
        await doc.flush();
        const imeEnter = new MiniEvent("keydown", { bubbles: true, cancelable: true });
        imeEnter.key = "Enter";
        imeEnter.keyCode = 229;
        catFilter.dispatchEvent(imeEnter);
        await doc.flush();
        const stillExpandedDuringIme = catFilter.getAttribute("aria-expanded") === "true";

        // Normal Enter on combobox commits "Housing & Home" and closes listbox WITHOUT submitting form
        const commitEnter = new MiniEvent("keydown", { bubbles: true, cancelable: true });
        commitEnter.key = "Enter";
        catFilter.dispatchEvent(commitEnter);
        await doc.flush();
        checks.comboboxImeSafeAndEnterCommitsWithoutFormSubmit =
          stillExpandedDuringIme &&
          catSel.value === "housing" &&
          catFilter.value === "Housing & Home" &&
          catFilter.getAttribute("aria-expanded") === "false" &&
          formSubmittedCount === 0 &&
          dlg.open === true;

        // Check `Big Purchases & Replacements` on `Housing` category and populate all 6 revealed fields
        const nowYr = Number(win.WC.fmt.todayIsoLocal().slice(0, 4));
        doc.getElementById("tx-add-date").value = `${nowYr}-03-10`;
        doc.getElementById("tx-add-amount").value = "-19500";
        const capexChk = doc.getElementById("tx-is-capex-toggle");
        capexChk.checked = true;
        capexChk.dispatchEvent(new MiniEvent("change", { bubbles: true }));
        await doc.flush();
        const panelRevealed = capexPanel.hidden === false && capexChk.getAttribute("aria-expanded") === "true";

        doc.getElementById("tx-capex-name").value = "Architectural Shingle Roof";
        doc.getElementById("tx-add-recurrence").value = "20";
        doc.getElementById("tx-add-recurrence").dispatchEvent(new MiniEvent("input", { bubbles: true }));
        await doc.flush();
        const fundWrapShownOnRepeat = doc.getElementById("tx-capex-funding-account-wrap")?.hidden === false;
        doc.getElementById("tx-capex-funding-account").value = String(chk.id);
        doc.getElementById("tx-capex-ongoing-delta").value = "-150";
        doc.getElementById("tx-capex-end-year").value = String(nowYr + 40);
        doc.getElementById("tx-capex-notes").value = "25-yr warranty";

        // Ctrl+Enter explicitly submits the form
        const ctrlEnter = new MiniEvent("keydown", { bubbles: true, cancelable: true });
        ctrlEnter.key = "Enter";
        ctrlEnter.ctrlKey = true;
        doc.getElementById("tx-add-amount").dispatchEvent(ctrlEnter);
        await doc.flush();

        const capexAfterCreate = win.WC.state.payload?.widgets?.capex_register?.items || [];
        const roofItem = capexAfterCreate.find((it) => it.name === "Architectural Shingle Roof") || null;
        checks.orthogonalCapexCreatedViaCtrlEnter =
          panelRevealed &&
          fundWrapShownOnRepeat &&
          doc.getElementById("tx-capex-max-cycles") === null &&
          doc.getElementById("capex-edit-max-cycles") === null &&
          dlg.open === false &&
          capexAfterCreate.length === baselineCapexCount + 1 &&
          Boolean(roofItem) &&
          Number(roofItem.funding_account_id) === Number(chk.id) &&
          Number(roofItem.recurrence_years) === 20 &&
          Number(roofItem.ongoing_annual_spend_delta) === -150 &&
          Number(roofItem.end_year) === nowYr + 40 &&
          roofItem.max_cycles === null;

        // Run idle background prewarm now -> clears pending recalculation so switching to Projections does 0 foreground dashboard fetches
        let prewarmFetches = 0;
        let foregroundDashFetches = 0;
        const origFetch = globalThis.fetch;
        globalThis.fetch = async (input, init) => {
          const u = typeof input === "string" ? input : String(input?.url || "");
          if (u.includes("/api/dashboard?prewarm=1")) prewarmFetches += 1;
          else if (u.includes("/api/dashboard")) foregroundDashFetches += 1;
          return origFetch(input, init);
        };
        try {
          const prewarmRes = await win.WC.api.runIdleDashboardPrewarmNow();
          await doc.flush();
          const flushCleared = win.WC.getTab("accounts").needsExitFlush() === false;
          await goTab(doc, "projections");
          checks.idlePrewarmEliminatesTabSwitchDashboardFetch =
            Boolean(prewarmRes && prewarmRes.widgets) &&
            prewarmFetches === 1 &&
            flushCleared &&
            foregroundDashFetches === 0;
          await goTab(doc, "accounts");
        } finally {
          globalThis.fetch = origFetch;
        }

        // Open Edit modal on the Housing entry -> verify CapEx fields pre-populated, then uncheck to unlink
        const createdTxId = Number(roofItem.linked_transaction_id);
        win.WC.accounts.openEditTransactionModalById(createdTxId);
        await doc.flush();
        const prefilledOnEdit =
          doc.getElementById("tx-is-capex-toggle").checked === true &&
          doc.getElementById("tx-capex-fields-panel").hidden === false &&
          doc.getElementById("tx-add-category").value === "housing" &&
          doc.getElementById("tx-add-category-filter").value === "Housing & Home" &&
          doc.getElementById("tx-capex-name").value === "Architectural Shingle Roof" &&
          doc.getElementById("tx-add-recurrence").value === "20" &&
          doc.getElementById("tx-capex-funding-account").value === String(chk.id) &&
          doc.getElementById("tx-capex-notes").value === "25-yr warranty";

        doc.getElementById("tx-is-capex-toggle").checked = false;
        doc.getElementById("tx-is-capex-toggle").dispatchEvent(new MiniEvent("change", { bubbles: true }));
        await doc.flush();
        submitFormElement(txForm);
        await doc.flush();
        const capexAfterUnlink = win.WC.state.payload?.widgets?.capex_register?.items || [];
        const updatedTx = win.WC.accounts.findTransactionById(createdTxId);
        checks.editModalPrepopulatesAndUncheckDeletesLinkedCapex =
          prefilledOnEdit &&
          capexAfterUnlink.length === baselineCapexCount &&
          !capexAfterUnlink.some((it) => it.name === "Architectural Shingle Roof") &&
          updatedTx?.category === "housing";

        process.stdout.write(JSON.stringify({ checks }));
        """,
    )
    for k, passed in res["checks"].items():
        assert passed is True, f"Check {k!r} failed: got {passed!r}"


def test_v0_8_0_gui_big_purchase_sinking_fund_dates_and_due_handoff(
    live_gui_server: str, tmp_path: Path
):
    """
    Verifies the `v0.8.0` Big Purchases sinking-fund UI end-to-end across `Accounts` and `Projections`:
      1. `#btn-accounts-add-capex` opens `#capex-edit-dialog` directly from `Accounts` with full
         `#capex-edit-target-date` (`type="date"`), `#capex-edit-created-date`, and `#capex-edit-funding-account`
         populated ONLY with eligible open non-inherited cash/taxable accounts (excluding IRA/Roth/HSA).
      2. Conditional field visibility toggles cleanly across `planned_future` vs `pre_existing_asset`
         and `standard` vs `qcd` without stranding hidden inputs.
      3. `After big purchases:` subline and `.accounting-prompt-banner[data-accounting-prompt="due-big-purchase"]`
         render on `Accounts`, and linking a paid register entry via `select[data-due-capex-tx-select]` +
         `button[data-link-due-capex]` clears the due reserve with zero double-counting.
      4. `[data-complete-capex]` (`Mark completed`) resolves a due item directly from the `Projections`
         Big Purchases table with zero HTTP errors and zero forbidden UI jargon.
    """
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, httpErrors } = await bootAppPage("#accounts");
        const checks = {};
        const todayIso = win.WC.fmt.todayIsoLocal();
        const tenDaysAgoIso = new Intl.DateTimeFormat("en-CA", {
          timeZone: "America/New_York",
          year: "numeric",
          month: "2-digit",
          day: "2-digit",
        }).format(new Date(Date.now() - 10 * 86400000));

        // Create eligible Checking + ineligible Traditional IRA, Roth IRA, and HSA
        const chk = await (
          await appFetch("/api/accounts", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ name: "Sinking Fund Checking", account_type: "checking", owner: "person_1" }),
          })
        ).json();
        for (const [nm, tp] of [
          ["Personal Traditional IRA", "traditional"],
          ["Personal Roth IRA", "roth"],
          ["Health Savings HSA", "hsa"],
        ]) {
          await appFetch("/api/accounts", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ name: nm, account_type: tp, owner: "person_1" }),
          });
        }
        await appFetch("/api/transactions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            account_id: chk.id,
            posted_date: tenDaysAgoIso,
            tx_type: "opening_cash",
            payee: "Initial Checking Balance",
            amount: 10000,
            category: "opening",
          }),
        });
        await win.WC.api.refreshDashboard({ resetDirtyForms: true });
        await doc.flush();

        // Open Add Big Purchase directly from Accounts toolbar (`#btn-accounts-add-capex`)
        doc.getElementById("btn-accounts-add-capex").click();
        await doc.flush();
        const capexDlg = doc.getElementById("capex-edit-dialog");
        const fundAcctSel = doc.getElementById("capex-edit-funding-account");
        const fundOptText = fundAcctSel.textContent || "";
        checks.accountsAddBtnOpensDialogAndFiltersEligibleAccounts =
          capexDlg.open === true &&
          doc.getElementById("capex-edit-target-date")?.getAttribute("type") === "date" &&
          doc.getElementById("capex-edit-created-date-wrap")?.hidden === false &&
          doc.getElementById("capex-edit-funding-account-wrap")?.hidden === false &&
          fundOptText.includes("Sinking Fund Checking") &&
          !fundOptText.includes("Personal Traditional IRA") &&
          !fundOptText.includes("Personal Roth IRA") &&
          !fundOptText.includes("Health Savings HSA");

        // Toggle origin & funding_source visibility states
        const originSel = doc.getElementById("capex-edit-origin");
        originSel.value = "pre_existing_asset";
        originSel.dispatchEvent(new MiniEvent("change", { bubbles: true }));
        await doc.flush();
        const createdHiddenOnPreExisting = doc.getElementById("capex-edit-created-date-wrap")?.hidden === true;
        originSel.value = "planned_future";
        originSel.dispatchEvent(new MiniEvent("change", { bubbles: true }));
        await doc.flush();

        const fsSel = doc.getElementById("capex-edit-funding-source");
        fsSel.value = "qcd";
        fsSel.dispatchEvent(new MiniEvent("change", { bubbles: true }));
        await doc.flush();
        const qcdSwapsAccountForOwner =
          doc.getElementById("capex-edit-funding-account-wrap")?.hidden === true &&
          doc.getElementById("capex-edit-created-date-wrap")?.hidden === true &&
          doc.getElementById("capex-edit-owner-wrap")?.hidden === false;
        fsSel.value = "standard";
        fsSel.dispatchEvent(new MiniEvent("change", { bubbles: true }));
        await doc.flush();
        checks.dialogFieldVisibilityTogglesCleanly =
          createdHiddenOnPreExisting &&
          qcdSwapsAccountForOwner &&
          doc.getElementById("capex-edit-funding-account-wrap")?.hidden === false &&
          doc.getElementById("capex-edit-created-date-wrap")?.hidden === false;

        // Submit a due $1,000 Big Purchase funded from Sinking Fund Checking
        doc.getElementById("capex-edit-name").value = "Furnace Heat Exchanger";
        doc.getElementById("capex-edit-cost").value = "-1000";
        doc.getElementById("capex-edit-target-date").value = todayIso;
        doc.getElementById("capex-edit-created-date").value = tenDaysAgoIso;
        fundAcctSel.value = String(chk.id);
        submitFormElement(doc.getElementById("capex-edit-form"));
        await doc.flush();

        const acctsTbodyBeforePay = doc.getElementById("register-accounts-tbody")?.textContent || "";
        const promptBeforePay = doc.getElementById("register-accounting-prompts-host")?.textContent || "";
        checks.accountsShowsAfterBigPurchasesAndDueBanner =
          capexDlg.open === false &&
          acctsTbodyBeforePay.includes("After big purchases: $9,000") &&
          acctsTbodyBeforePay.includes("$1,000 reserved") &&
          promptBeforePay.includes("Furnace Heat Exchanger");

        // Record the $1,000 outflow in Checking, then link via `select[data-due-capex-tx-select]` + `button[data-link-due-capex]`
        const paidTxResp = await (
          await appFetch("/api/transactions", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              account_id: chk.id,
              posted_date: todayIso,
              tx_type: "cash_out",
              payee: "Rocky Mountain Heating",
              amount: -1000,
              category: "housing",
            }),
          })
        ).json();
        await win.WC.api.refreshDashboard({ resetDirtyForms: true });
        await doc.flush();

        const dueSel = doc.querySelector('select[data-due-capex-tx-select]');
        const linkBtn = doc.querySelector('button[data-link-due-capex]');
        const candidatePopulated =
          Boolean(dueSel && linkBtn) &&
          String(dueSel.value) === String(paidTxResp.id);
        linkBtn.click();
        await doc.flush();

        const acctsAfterLink = await (await appFetch("/api/accounts")).json();
        const chkAfterLink = acctsAfterLink.find((a) => Number(a.id) === Number(chk.id));
        const dueBannerGone =
          doc.querySelector('[data-accounting-prompt="due-big-purchase"]') === null;
        checks.linkingPaidEntryResolvesDueItemWithoutDoubleCounting =
          candidatePopulated &&
          dueBannerGone &&
          Math.abs(Number(chkAfterLink.total_balance) - 9000) < 0.01 &&
          Math.abs(Number(chkAfterLink.balance_after_capex) - 9000) < 0.01 &&
          Math.abs(Number(chkAfterLink.capex_reserved_dollars)) < 0.01;

        // Switch to Projections, create a second due item, and exercise `[data-complete-capex]` (`Mark completed`)
        await goTab(doc, "projections");
        doc.getElementById("btn-open-add-capex").click();
        await doc.flush();
        doc.getElementById("capex-edit-name").value = "Garage Door Opener";
        doc.getElementById("capex-edit-cost").value = "-650";
        doc.getElementById("capex-edit-target-date").value = todayIso;
        doc.getElementById("capex-edit-created-date").value = tenDaysAgoIso;
        doc.getElementById("capex-edit-funding-account").value = String(chk.id);
        submitFormElement(doc.getElementById("capex-edit-form"));
        await doc.flush();

        const garageRow = doc
          .querySelectorAll('[data-widget-id="capex_register"] tbody tr')
          .find((tr) => tr.textContent.includes("Garage Door Opener"));
        const completeBtn = garageRow?.querySelector("[data-complete-capex]");
        const hadDueBadgeOnProj = Boolean(garageRow && garageRow.textContent.includes("Due") && completeBtn);
        completeBtn.click();
        await doc.flush();
        const garageRowAfter = doc
          .querySelectorAll('[data-widget-id="capex_register"] tbody tr')
          .find((tr) => tr.textContent.includes("Garage Door Opener"));
        checks.projectionsCompleteBtnRetiresOneTimeDueItem =
          hadDueBadgeOnProj &&
          Boolean(garageRowAfter && garageRowAfter.textContent.includes("Paused")) &&
          garageRowAfter.querySelector("[data-complete-capex]") === null &&
          httpErrors.length === 0;

        process.stdout.write(JSON.stringify({ checks }));
        """,
    )
    for k, passed in res["checks"].items():
        assert passed is True, f"Check {k!r} failed: got {passed!r}"


def test_live_computed_styles_wrapping_grid_shrink_and_chart_clipping(
    tmp_db_path: Path, tmp_path: Path
) -> None:
    """
    Verifies live computed styles on real rendered DOM elements in headless Chrome
    (replacing former regex checks on `styles.css` source text):
      - `body` `overflow-wrap: anywhere` vs `table.data-table td` `overflow-wrap: normal`
      - Sticky first-column `tbody th:first-child:not([colspan])` bounded `max-inline-size` & `anywhere` wrap
      - Single-column `minmax(0, 1fr)` grid display & `min-inline-size: 0px` shrink safety on cards,
        filter bars, warning/error banners, and chart hosts
      - `.form-field` `align-content: start` and `.form-grid` positive row/column gaps
      - `.plotly-chart-host` / `.plotly-sankey-host` `overflow: clip`
      - `.dialog-header` / `.dialog-footer-actions` `flex-wrap: wrap` + `min-inline-size: 0px`
    """
    import json
    from tests.e2e._cdp_helper import (
        DESKTOP_VIEWPORT,
        CdpBrowser,
        LiveAppServer,
        find_chrome_binary,
        find_node_binary,
    )
    from ebenezer.db.backup_io import import_backup_dict
    from ebenezer.main import app

    if not find_chrome_binary() or not find_node_binary():
        pytest.skip("Headless Chrome or Node.js unavailable in this environment.")

    demo_payload = json.loads(
        (REPO_ROOT / "ebenezer" / "data" / "samples" / "demo_data.json").read_text(encoding="utf-8")
    )
    import_backup_dict(demo_payload, db_path=tmp_db_path, import_mode="replace")

    server = LiveAppServer(app).start()
    browser = CdpBrowser(server.base_url, tmp_path / "chrome_computed_styles").start()
    try:
        browser.set_viewport(DESKTOP_VIEWPORT)
        browser.goto("/#overview")
        overview_styles = browser.eval_js(
            """(() => {
                const bodyWrap = getComputedStyle(document.body).overflowWrap;
                const cards = Array.from(document.querySelectorAll("article.widget-card"));
                const cardGridsOk = cards.length > 0 && cards.every((c) => getComputedStyle(c).display === "grid");
                const cardChildrenShrinkOk = cards.every((c) =>
                    Array.from(c.children).every((ch) => getComputedStyle(ch).minInlineSize === "0px")
                );
                const sankeyHosts = Array.from(document.querySelectorAll(".plotly-sankey-host"));
                const sankeyClipOk = sankeyHosts.length > 0 && sankeyHosts.every((h) => {
                    const cs = getComputedStyle(h);
                    return cs.overflowX === "clip" && cs.overflowY === "clip" && cs.minInlineSize === "0px";
                });
                const hiddenLeaks = Array.from(document.querySelectorAll("[hidden]"))
                    .filter((el) => getComputedStyle(el).display !== "none")
                    .map((el) => el.id || el.tagName);
                return { bodyWrap, cardGridsOk, cardChildrenShrinkOk, sankeyClipOk, hiddenLeaks };
            })()"""
        )
        assert overview_styles["bodyWrap"] == "anywhere"
        assert overview_styles["cardGridsOk"] is True
        assert overview_styles["cardChildrenShrinkOk"] is True
        assert overview_styles["sankeyClipOk"] is True
        assert overview_styles["hiddenLeaks"] == []

        browser.navigate_tab("accounts")
        accounts_styles = browser.eval_js(
            """(() => {
                const td = document.querySelector("table.data-table td");
                const tdWrap = td ? getComputedStyle(td).overflowWrap : null;
                const rowTh = document.querySelector("table.data-table tbody th:first-child:not([colspan])");
                const rowThCs = rowTh ? getComputedStyle(rowTh) : null;
                const stickyThOk = Boolean(
                    rowThCs && rowThCs.overflowWrap === "anywhere" && rowThCs.maxInlineSize !== "none"
                );
                const dateCell = document.querySelector(".register-date-cell");
                const dateNowrap = dateCell ? getComputedStyle(dateCell).whiteSpace === "nowrap" : false;
                const shrinkTargets = [
                    ".account-detail",
                    ".register-filter-bar",
                    ".register-filter-controls",
                    "#register-account-filter",
                ];
                const shrinkMissing = shrinkTargets.filter((sel) => {
                    const el = document.querySelector(sel);
                    return !el || getComputedStyle(el).minInlineSize !== "0px";
                });

                const dlg = document.getElementById("transaction-add-dialog");
                dlg.showModal();
                const ff = dlg.querySelector(".form-field");
                const ffCs = ff ? getComputedStyle(ff) : null;
                const formFieldOk = Boolean(ffCs && ffCs.display === "grid" && ffCs.alignContent === "start");
                const hdrCs = getComputedStyle(dlg.querySelector(".dialog-header"));
                const ftrCs = getComputedStyle(dlg.querySelector(".dialog-footer-actions"));
                const dialogWrapOk = (
                    hdrCs.flexWrap === "wrap" &&
                    hdrCs.minInlineSize === "0px" &&
                    ftrCs.flexWrap === "wrap" &&
                    ftrCs.minInlineSize === "0px"
                );
                const errBanner = document.querySelector(".dialog-error-banner");
                const warnBox = document.querySelector(".ui-warning-box");
                const bannersShrinkOk = (
                    Boolean(errBanner && getComputedStyle(errBanner).minInlineSize === "0px") &&
                    Boolean(!warnBox || getComputedStyle(warnBox).minInlineSize === "0px")
                );
                dlg.close();
                return {
                    tdWrap,
                    stickyThOk,
                    dateNowrap,
                    shrinkMissing,
                    formFieldOk,
                    dialogWrapOk,
                    bannersShrinkOk,
                };
            })()"""
        )
        assert accounts_styles["tdWrap"] == "normal"
        assert accounts_styles["stickyThOk"] is True
        assert accounts_styles["dateNowrap"] is True
        assert accounts_styles["shrinkMissing"] == []
        assert accounts_styles["formFieldOk"] is True
        assert accounts_styles["dialogWrapOk"] is True
        assert accounts_styles["bannersShrinkOk"] is True

        browser.navigate_tab("settings")
        settings_styles = browser.eval_js(
            """(() => {
                const fg = Array.from(document.querySelectorAll(".form-grid"))
                    .find((el) => getComputedStyle(el).display !== "none");
                const fgCs = fg ? getComputedStyle(fg) : null;
                const rg = fgCs ? parseFloat(fgCs.rowGap) : 0;
                const cg = fgCs ? parseFloat(fgCs.columnGap) : 0;
                return {
                    rg,
                    cg,
                    formGridGapsOk: Boolean(fgCs && rg > 0 && cg >= 10 && cg > rg),
                };
            })()"""
        )
        assert settings_styles["formGridGapsOk"] is True, f"Unexpected .form-grid gaps: {settings_styles}"

        browser.navigate_tab("projections")
        proj_styles = browser.eval_js(
            """(() => {
                const chartHosts = Array.from(document.querySelectorAll(".plotly-chart-host"));
                const chartClipOk = chartHosts.length > 0 && chartHosts.every((h) => {
                    const cs = getComputedStyle(h);
                    return cs.overflowX === "clip" && cs.overflowY === "clip" && cs.minInlineSize === "0px";
                });
                const subSec = document.querySelector(".sub-card-section");
                const subSecOk = !subSec || (
                    getComputedStyle(subSec).display === "grid" &&
                    Array.from(subSec.children).every((ch) => getComputedStyle(ch).minInlineSize === "0px")
                );
                const hasPopovers = document.querySelectorAll("[popover].eb-popover").length >= 5;
                const hasAccordions = document.querySelectorAll("details.eb-accordion").length >= 2;
                return { chartClipOk, subSecOk, hasPopovers, hasAccordions };
            })()"""
        )
        assert proj_styles["chartClipOk"] is True
        assert proj_styles["subSecOk"] is True
        assert proj_styles["hasPopovers"] is True
        assert proj_styles["hasAccordions"] is True
        browser.assert_clean("live_computed_styles")
    finally:
        browser.close()
        server.stop()



