"""
GUI Tests for Unified Single-Register Accounts, Inline Editing, Split Transactions,
Payee Rules, Easy Reconcile Modal, CSV Mapper, Archive/SimpleFIN Imports & Raw Bytes.
"""
from ebenezer.finance.date_utils import eastern_today

import json
from pathlib import Path

import pytest

from tests._gui_dom_harness import (
    _run_node_gui_scenario,
    live_gui_server,
)

__all__ = ["live_gui_server"]

pytestmark = [pytest.mark.gui, pytest.mark.fast_non_projection_mc]


def test_accounts_layout_order_sorting_edit_modal_busy_lock_and_safe_delete_dialog(
    live_gui_server: str, tmp_path: Path
):
    """
    Verifies the `Accounts` & Global Busy UX overhaul:
    1. Strict top-to-bottom DOM order: `Unified Accounts List` < `.register-toolbar`
       < `Unified Account Transaction Register`.
    2. Plain-text Account `Type` (zero inline `select[data-action="change-account-type"]`),
       zero inline row `Hide`/`Delete` buttons, zero `Entries` count column, sortable column headers
       (`[data-sort-accounts]`), clickable Account Name scrolling to `#account-detail-section`,
       numeric `#register-row-limit-input` (clamped `25..5000`), and zero `#btn-load-older-entries` or
       `#register-loaded-count-badge`.
    3. `[data-edit-account]` opens `#account-add-dialog` in Edit mode (`Edit account`, `#acct-add-portfolio-wrap`
       hidden for cash/shown for investment, `#acct-add-closed` Hide checkbox, and `#btn-delete-account-from-dialog`).
    4. `withGlobalBusy` un-hides `#global-busy-banner` and sets `.app-main.inert = true` and
       `.app-tabs.inert = true` while a request is in flight, then restores `inert = false` on completion.
    5. `#confirm-delete-dialog`: clicking `Cancel` preserves the account untouched; clicking
       `#btn-confirm-delete-entity` deletes it cleanly.
    """
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, httpErrors } = await bootAppPage();
        await goTab(doc, "accounts");

        const acctWidgetHtml = doc.querySelector('[data-widget-id="account_registers"]').innerHTML;
        const idxAccountsTable = acctWidgetHtml.indexOf('aria-label="Unified Accounts List"');
        const idxRegisterToolbar = acctWidgetHtml.indexOf('class="register-toolbar"');
        const idxTransactionsTable = acctWidgetHtml.indexOf('aria-label="Unified Account Transaction Register"');

        // Verify plain-text Account Type, zero inline row Hide/Delete buttons, and per-row Reconcile button
        const zeroInlineTypeDropdown = doc.querySelectorAll('select[data-action="change-account-type"]').length === 0;
        const zeroInlineHideDelete = doc.querySelectorAll('[data-toggle-account-closed], [data-delete-account]').length === 0;
        const hasPerRowReconcile = doc.querySelectorAll("[data-reconcile-account]").length > 0;
        const acctTableHeadText = doc.querySelector('[aria-label="Unified Accounts List"] thead').textContent;
        const zeroEntriesCol = !acctTableHeadText.includes("Entries");
        const zeroBankOrBrokerageText = !doc.querySelector('[aria-label="Unified Accounts List"]').textContent.includes("Bank or brokerage");

        // Sortable headers (`name`, `type`, `total`) — verify in-place `<tr>` reorder, focus preservation & zero `aria-sort="none"`
        const row1BeforeSort = doc.querySelector('#register-accounts-tbody tr[data-acct-row-id="1"]');
        const totalSortBtn = doc.querySelector('[data-sort-accounts="total"]');
        totalSortBtn.click();
        await doc.flush();
        const totalSortAttrDesc = totalSortBtn.closest("th").getAttribute("aria-sort");
        const inactiveThNoAriaSort = !doc.querySelector('[data-sort-accounts="name"]').closest("th").hasAttribute("aria-sort");
        const sortPreservedFocus = doc.activeElement === totalSortBtn;
        const sortPreservedRowIdentity = doc.querySelector('#register-accounts-tbody tr[data-acct-row-id="1"]') === row1BeforeSort;
        const sortAnnouncedLiveStatus = doc.getElementById("accounts-sort-status").textContent.includes("Sorted by Total balance, descending");
        totalSortBtn.click();
        await doc.flush();
        const totalSortAttrAsc = totalSortBtn.closest("th").getAttribute("aria-sort");
        doc.querySelector('[data-sort-accounts="type"]').click();
        await doc.flush();
        const typeSortAttrAsc = doc.querySelector('[data-sort-accounts="type"]').closest("th").getAttribute("aria-sort");

        const detailsOnAll = doc.querySelector(".positions-details") !== null;

        // Click Account Name (id=1) -> filters register AND scrolls `#account-detail-section` into view
        win._scrollCalls.length = 0;
        doc.querySelector('[data-select-register-account="1"]').click();
        await doc.flush();
        const scrolledToRegister = win._scrollCalls.some((c) => c.id === "account-detail-section");
        const detailsOnCash = doc.querySelector(".positions-details") !== null;

        // View Joint Taxable Brokerage (id=3, investment account) -> collapsed 1-line summary with ZERO buttons
        doc.querySelector('[data-select-register-account="3"]').click();
        await doc.flush();
        const posDetailsEl = doc.querySelector(".positions-details");
        const detailsOnInvPresent = posDetailsEl !== null;
        const detailsCollapsedByDefault = posDetailsEl ? !posDetailsEl.hasAttribute("open") : false;
        const buttonsInsideDetails = posDetailsEl ? posDetailsEl.querySelectorAll("button").length : -1;

        // Exercise numeric `#register-row-limit-input` (`25`, clamping `10` -> `25`, `9999` -> `5000`) & verify removed legacy controls
        doc.getElementById("btn-reset-register-filter").click();
        await doc.flush();
        const legacyLoadOlderRemoved =
          doc.getElementById("btn-load-older-entries") === null &&
          doc.getElementById("register-loaded-count-badge") === null;
        const rowLimitInp = doc.getElementById("register-row-limit-input");
        const initialRowLimitVal = rowLimitInp.value;
        rowLimitInp.value = "10";
        rowLimitInp.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        const clampedLowVal = doc.getElementById("register-row-limit-input").value;
        const rowsWhenLimit25 = doc.querySelectorAll("#register-tx-tbody tr").length;
        rowLimitInp.value = "9999";
        rowLimitInp.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        const clampedHighVal = doc.getElementById("register-row-limit-input").value;
        const rowsWhenLimit5000 = doc.querySelectorAll("#register-tx-tbody tr").length;
        rowLimitInp.value = "50";
        rowLimitInp.dispatchEvent(new MiniEvent("change"));
        await doc.flush();

        // Verify `#account-add-dialog [data-close-dialog]` closes modal without submitting
        doc.querySelector('[data-open-dialog="account-add-dialog"]').click();
        await doc.flush();
        const acctDialogOpenedBeforeClose = doc.getElementById("account-add-dialog").open === true;
        doc.querySelector('#account-add-dialog [data-close-dialog]').click();
        await doc.flush();
        const acctDialogClosedViaBtn = acctDialogOpenedBeforeClose && doc.getElementById("account-add-dialog").open === false;

        // Test Global Busy Lock (`#global-busy-banner` + `.app-main.inert` + `.app-tabs.inert`) during an in-flight request
        let observedBusyInFlight = null;
        fetchHook = async (urlStr, opts) => {
          if (opts && opts.method === "POST" && urlStr === "/api/accounts") {
            observedBusyInFlight = {
              bannerVisible: doc.getElementById("global-busy-banner").hidden === false,
              busyText: doc.getElementById("global-busy-text").textContent,
              mainInert: doc.querySelector(".app-main").inert === true,
              tabsInert: doc.querySelector(".app-tabs").inert === true,
            };
          }
        };

        // Add a temporary savings account; verify `#acct-add-portfolio-wrap` hides for savings and shows for taxable
        doc.querySelector('[data-open-dialog="account-add-dialog"]').click();
        await doc.flush();
        doc.getElementById("acct-add-type").value = "taxable";
        doc.getElementById("acct-add-type").dispatchEvent(new MiniEvent("change"));
        const portfolioWrapVisibleForTaxable = doc.getElementById("acct-add-portfolio-wrap").hidden === false;
        doc.getElementById("acct-add-type").value = "savings";
        doc.getElementById("acct-add-type").dispatchEvent(new MiniEvent("change"));
        const portfolioWrapHiddenForSavings = doc.getElementById("acct-add-portfolio-wrap").hidden === true;
        doc.getElementById("acct-add-name").value = "Escrow Savings";
        doc.getElementById("acct-add-owner").value = "person_2";
        doc.getElementById("acct-add-institution").value = "Ally";
        doc.getElementById("acct-add-notes").value = "Property tax escrow";
        doc.getElementById("acct-add-closed").checked = false;
        submitFormElement(doc.querySelector(".inline-add-account-form"));
        await doc.flush();
        fetchHook = null;

        const busyClearedAfterDone =
          doc.getElementById("global-busy-banner").hidden === true &&
          doc.querySelector(".app-main").inert === false &&
          doc.querySelector(".app-tabs").inert === false;

        const escrowAcctId = doc.getElementById("register-account-filter").value;

        // Edit Account metadata & Hide via `#account-add-dialog` (`#acct-add-closed`)
        doc.querySelector(`[data-edit-account="${escrowAcctId}"]`).click();
        await doc.flush();
        const editDialogTitle = doc.getElementById("account-add-dialog-title").textContent;
        doc.getElementById("acct-add-owner").value = "joint";
        doc.getElementById("acct-add-institution").value = "Marcus";
        doc.getElementById("acct-add-apy").value = "4.25";
        doc.getElementById("acct-add-notes").value = "Updated escrow note";
        doc.getElementById("acct-add-closed").checked = true;
        submitFormElement(doc.querySelector(".inline-add-account-form"));
        await doc.flush();
        const updatedAccts = await (await appFetch("/api/accounts?include_closed=true")).json();
        const updatedEscrow = updatedAccts.find((a) => String(a.id) === String(escrowAcctId));
        doc.getElementById("btn-reset-register-filter").click();
        await doc.flush();
        const showClosedChk = doc.getElementById("show-closed-accounts-toggle");
        if (showClosedChk && showClosedChk.checked) {
          showClosedChk.checked = false;
          showClosedChk.dispatchEvent(new MiniEvent("change"));
          await doc.flush();
        }
        const hiddenWhenClosed = !doc.querySelector('[aria-label="Unified Accounts List"]').textContent.includes("Escrow Savings");

        const showClosedChk2 = doc.getElementById("show-closed-accounts-toggle");
        showClosedChk2.checked = true;
        showClosedChk2.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        const shownWhenToggleChecked = doc.querySelector('[aria-label="Unified Accounts List"]').textContent.includes("Escrow Savings");

        // Unhide Escrow Savings via `#account-add-dialog`
        doc.querySelector(`[data-edit-account="${escrowAcctId}"]`).click();
        await doc.flush();
        doc.getElementById("acct-add-closed").checked = false;
        submitFormElement(doc.querySelector(".inline-add-account-form"));
        await doc.flush();

        // Safe Delete Confirmation from `#account-add-dialog`: Cancel -> Confirm Delete
        doc.querySelector(`[data-edit-account="${escrowAcctId}"]`).click();
        await doc.flush();
        doc.getElementById("btn-delete-account-from-dialog").click();
        await new Promise((r) => setTimeout(r, 10));
        const confirmMsg = doc.getElementById("confirm-delete-message").textContent;
        doc.getElementById("btn-cancel-confirm-delete").click();
        await doc.flush();
        const preservedAfterCancel = doc.querySelector('[aria-label="Unified Accounts List"]').textContent.includes("Escrow Savings");

        doc.querySelector(`[data-edit-account="${escrowAcctId}"]`).click();
        await doc.flush();
        doc.getElementById("btn-delete-account-from-dialog").click();
        await new Promise((r) => setTimeout(r, 10));
        doc.getElementById("btn-confirm-delete-entity").click();
        await doc.flush();
        const deletedAfterConfirm = !doc.querySelector('[aria-label="Unified Accounts List"]').textContent.includes("Escrow Savings");

        process.stdout.write(JSON.stringify({
          idxAccountsTable,
          idxRegisterToolbar,
          idxTransactionsTable,
          zeroInlineTypeDropdown,
          zeroInlineHideDelete,
          hasPerRowReconcile,
          zeroEntriesCol,
          zeroBankOrBrokerageText,
          totalSortAttrDesc,
          inactiveThNoAriaSort,
          sortPreservedFocus,
          sortPreservedRowIdentity,
          sortAnnouncedLiveStatus,
          totalSortAttrAsc,
          typeSortAttrAsc,
          scrolledToRegister,
          legacyLoadOlderRemoved,
          initialRowLimitVal,
          clampedLowVal,
          clampedHighVal,
          rowsWhenLimit25,
          rowsWhenLimit5000,
          portfolioWrapVisibleForTaxable,
          portfolioWrapHiddenForSavings,
          editDialogTitle,
          updatedEscrow,
          detailsOnAll,
          detailsOnCash,
          detailsOnInvPresent,
          detailsCollapsedByDefault,
          buttonsInsideDetails,
          acctDialogClosedViaBtn,
          observedBusyInFlight,
          busyClearedAfterDone,
          hiddenWhenClosed,
          shownWhenToggleChecked,
          confirmMsg,
          preservedAfterCancel,
          deletedAfterConfirm,
          httpErrors
        }));
        """,
    )

    assert res["httpErrors"] == []
    assert 0 <= res["idxAccountsTable"] < res["idxRegisterToolbar"] < res["idxTransactionsTable"]
    assert res["zeroInlineTypeDropdown"] is True
    assert res["zeroInlineHideDelete"] is True
    assert res["hasPerRowReconcile"] is True
    assert res["zeroEntriesCol"] is True
    assert res["zeroBankOrBrokerageText"] is True
    assert res["totalSortAttrDesc"] == "descending"
    assert res["inactiveThNoAriaSort"] is True
    assert res["sortPreservedFocus"] is True
    assert res["sortPreservedRowIdentity"] is True
    assert res["sortAnnouncedLiveStatus"] is True
    assert res["totalSortAttrAsc"] == "ascending"
    assert res["typeSortAttrAsc"] == "ascending"
    assert res["scrolledToRegister"] is True
    assert res["legacyLoadOlderRemoved"] is True
    assert res["initialRowLimitVal"] == "50"
    assert res["clampedLowVal"] == "25"
    assert res["clampedHighVal"] == "5000"
    assert res["rowsWhenLimit25"] <= 25 and res["rowsWhenLimit5000"] >= res["rowsWhenLimit25"]
    assert res["portfolioWrapVisibleForTaxable"] is True
    assert res["portfolioWrapHiddenForSavings"] is True
    assert res["editDialogTitle"] == "Edit account"
    assert res["updatedEscrow"]["owner"] == "joint"
    assert res["updatedEscrow"]["institution"] == "Marcus"
    assert res["updatedEscrow"]["notes"] == "Updated escrow note"
    assert res["updatedEscrow"]["apy_yield"] == pytest.approx(0.0425)
    assert res["detailsOnAll"] is False
    assert res["detailsOnCash"] is False
    assert res["detailsOnInvPresent"] is True
    assert res["detailsCollapsedByDefault"] is True
    assert res["buttonsInsideDetails"] == 0
    assert res["acctDialogClosedViaBtn"] is True
    assert res["observedBusyInFlight"] is not None
    assert res["observedBusyInFlight"]["bannerVisible"] is True
    assert res["observedBusyInFlight"]["mainInert"] is True
    assert res["observedBusyInFlight"]["tabsInert"] is True
    assert res["busyClearedAfterDone"] is True
    assert res["hiddenWhenClosed"] is True
    assert res["shownWhenToggleChecked"] is True
    assert "Escrow Savings" in res["confirmMsg"]
    assert res["preservedAfterCancel"] is True
    assert res["deletedAfterConfirm"] is True


def test_unified_single_register_switching_trades_transfers_edit_and_reconcile(
    live_gui_server: str, tmp_path: Path
):
    """
    Exercises every Quicken-style Unified Single-Register capability in the UI:
    1. `#register-account-filter`, `[data-select-register-account]`, `.register-toolbar` (`1Y | YTD | All`,
       `#register-start-date`, `#register-end-date`), `#register-category-filter`, `#register-search-input`,
       `#btn-reset-register-filter`, auto-hidden `Account`/`Shares` columns on single cash accounts,
       and selection persistence across refresh.
    2. Smart `#btn-add-register-entry` (`#transaction-add-dialog`) hiding `#tx-type-investment-group`
       for cash accounts and showing it for investment accounts -> records opening cash + `buy` of `100`
       shares of `VTI` @ $200 + $5 fee (`$20,005` basis) and `sell` of `40` shares @ $250 via the unified
       dialog, verifying Average Cost basis relief (`60` shares, `$12,003` basis) on `Accounts`.
    3. Paired `transfer` from `Joint Operating Checking` to `Spouse Brokerage` + `[data-edit-tx]` mirror sync.
    4. Top-level `[data-open-dialog="reconcile-dialog"]` + `#btn-reconcile-add-ticker` + `data-reconcile-field`
       statement reconciliation.
    """
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, httpErrors } = await bootAppPage();
        await goTab(doc, "accounts");
        const todayIso = win.WC.fmt.todayIsoLocal();

        // Verify auto-hidden Account & Shares columns on single cash account (id=1) vs All accounts
        const allHeadersText = Array.from(doc.querySelectorAll("#register-tx-table-wrapper thead th")).map((th) => th.textContent.trim());
        const regSel = doc.getElementById("register-account-filter");
        regSel.value = "1";
        regSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        const cashSingleHeadersText = Array.from(doc.querySelectorAll("#register-tx-table-wrapper thead th")).map((th) => th.textContent.trim());

        // Filter to Roth IRA (id=5), trigger App Bar refresh, and verify filter persists
        regSel.value = "5";
        regSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        doc.getElementById("btn-refresh-now").click();
        await doc.flush();
        const persistedRothAfterRefresh = doc.getElementById("register-account-filter").value === "5";

        // Test `.register-toolbar` date range pills (`all`, `ytd`, `1y`) default `To` (`#register-end-date`) to unbounded `""`
        const default1yEndEmpty = doc.getElementById("register-end-date").value === "";
        doc.querySelector('[data-register-range="all"]').click();
        await doc.flush();
        const rangeAllActive = doc.querySelector('[data-register-range="all"]').classList.contains("is-active");
        doc.querySelector('[data-register-range="ytd"]').click();
        await doc.flush();
        const ytdStartMatchesYear =
          doc.getElementById("register-start-date").value.endsWith("-01-01") &&
          doc.getElementById("register-end-date").value === "";
        doc.querySelector('[data-register-range="1y"]').click();
        await doc.flush();
        const range1yEndEmpty = default1yEndEmpty && doc.getElementById("register-end-date").value === "";

        // Category + Search + Reset filters
        doc.getElementById("btn-reset-register-filter").click();
        await doc.flush();
        const catSel = doc.getElementById("register-category-filter");
        catSel.value = "capex";
        catSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        const capexFilterText = doc.querySelector('[aria-label="Unified Account Transaction Register"]').textContent;

        doc.getElementById("btn-reset-register-filter").click();
        await doc.flush();
        const searchInp = doc.getElementById("register-search-input");
        searchInp.value = "Annual Roth IRA";
        searchInp.dispatchEvent(new MiniEvent("input"));
        await doc.flush();
        const searchFilterText = doc.querySelector('[aria-label="Unified Account Transaction Register"]').textContent;
        doc.getElementById("btn-reset-register-filter").click();
        await doc.flush();

        // Add `Spouse Brokerage` (taxable, person_2)
        doc.querySelector('[data-open-dialog="account-add-dialog"]').click();
        await doc.flush();
        doc.getElementById("acct-add-name").value = "Spouse Brokerage";
        doc.getElementById("acct-add-type").value = "taxable";
        doc.getElementById("acct-add-owner").value = "person_2";
        doc.getElementById("acct-add-institution").value = "Vanguard";
        submitFormElement(doc.querySelector(".inline-add-account-form"));
        await doc.flush();
        const spouseAcctId = doc.getElementById("register-account-filter").value;

        // Verify smart `#transaction-add-dialog` hides `#tx-type-investment-group` for checking (id=1) and shows for Spouse Brokerage
        doc.getElementById("btn-add-register-entry").click();
        await doc.flush();
        doc.getElementById("tx-add-account").value = "1";
        doc.getElementById("tx-add-account").dispatchEvent(new MiniEvent("change"));
        const invGroupHiddenForCash = doc.getElementById("tx-type-investment-group").hidden === true;
        doc.getElementById("tx-add-account").value = spouseAcctId;
        doc.getElementById("tx-add-account").dispatchEvent(new MiniEvent("change"));
        const invGroupShownForBrokerage = doc.getElementById("tx-type-investment-group").hidden === false;

        // Verify shares_in defaults category to 'transfer' while opening_cash defaults to 'opening'
        doc.getElementById("tx-add-type").value = "shares_in";
        doc.getElementById("tx-add-type").dispatchEvent(new MiniEvent("change"));
        const sharesInDefaultCat = doc.getElementById("tx-add-category").value;

        // Seed $25,000 opening cash
        doc.getElementById("tx-add-type").value = "opening_cash";
        doc.getElementById("tx-add-type").dispatchEvent(new MiniEvent("change"));
        const openingCashDefaultCat = doc.getElementById("tx-add-category").value;
        doc.getElementById("tx-add-date").value = "2025-01-02";
        doc.getElementById("tx-add-payee").value = "Initial Wire";
        doc.getElementById("tx-add-amount").value = "25000";
        submitFormElement(doc.querySelector(".inline-add-tx-form"));
        await doc.flush();

        // Buy 100 VTI @ $200 + $5 fee via unified `#btn-add-register-entry`
        doc.getElementById("btn-add-register-entry").click();
        await doc.flush();
        doc.getElementById("tx-add-type").value = "buy";
        doc.getElementById("tx-add-type").dispatchEvent(new MiniEvent("change"));
        doc.getElementById("tx-add-date").value = "2025-01-05";
        doc.getElementById("tx-add-ticker").value = "vti";
        doc.getElementById("tx-add-asset-class").value = "stock";
        doc.getElementById("tx-add-shares").value = "100";
        doc.getElementById("tx-add-price").value = "200";
        doc.getElementById("tx-add-fee").value = "5";
        submitFormElement(doc.querySelector(".inline-add-tx-form"));
        await doc.flush();
        const posAfterBuy = doc.querySelector('[aria-label="Share holdings in selected account"]').textContent;

        // Sell 40 VTI @ $250 via unified `#btn-add-register-entry`
        doc.getElementById("btn-add-register-entry").click();
        await doc.flush();
        doc.getElementById("tx-add-type").value = "sell";
        doc.getElementById("tx-add-type").dispatchEvent(new MiniEvent("change"));
        doc.getElementById("tx-add-date").value = "2025-02-10";
        doc.getElementById("tx-add-ticker").value = "VTI";
        doc.getElementById("tx-add-shares").value = "40";
        doc.getElementById("tx-add-price").value = "250";
        doc.getElementById("tx-add-fee").value = "0";
        submitFormElement(doc.querySelector(".inline-add-tx-form"));
        await doc.flush();
        const posAfterSell = doc.querySelector('[aria-label="Share holdings in selected account"]').textContent;

        // Paired transfer from Joint Operating Checking (id=1) -> Spouse Brokerage (-$1,500 -> edit to -$1,800)
        doc.getElementById("btn-add-register-entry").click();
        await doc.flush();
        doc.getElementById("tx-add-account").value = "1";
        doc.getElementById("tx-add-account").dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        doc.getElementById("tx-add-type").value = "transfer";
        doc.getElementById("tx-add-type").dispatchEvent(new MiniEvent("change"));
        doc.getElementById("tx-add-date").value = todayIso;
        doc.getElementById("tx-add-payee").value = "Brokerage Funding Transfer";
        doc.getElementById("tx-add-amount").value = "-1500";
        doc.getElementById("tx-add-transfer-account").value = spouseAcctId;
        submitFormElement(doc.querySelector(".inline-add-tx-form"));
        await doc.flush();

        const xferRow = doc
          .querySelectorAll("#register-tx-tbody tr")
          .find((tr) => tr.textContent.includes("Brokerage Funding Transfer"));
        xferRow.querySelector("[data-edit-tx]").click();
        await doc.flush();
        doc.getElementById("tx-add-amount").value = "-1800";
        doc.getElementById("tx-add-memo").value = "Updated transfer";
        doc.getElementById("tx-add-reconciled").checked = true;
        submitFormElement(doc.querySelector(".inline-add-tx-form"));
        await doc.flush();

        doc.querySelector(`[data-select-register-account="${spouseAcctId}"]`).click();
        await doc.flush();
        const spouseRegBeforeRec = doc.querySelector('[aria-label="Unified Account Transaction Register"]').textContent;

        // Verify `#reconcile-dialog [data-close-dialog]` closes reconcile modal cleanly before submitting
        doc.querySelector('[data-widget-id="account_registers"] [data-open-dialog="reconcile-dialog"]').click();
        await doc.flush();
        const recDialogOpenedBeforeClose = doc.getElementById("reconcile-dialog").open === true;
        doc.querySelector('#reconcile-dialog [data-close-dialog]').click();
        await doc.flush();
        const recDialogClosedViaBtn = recDialogOpenedBeforeClose && doc.getElementById("reconcile-dialog").open === false;

        // Reconcile Spouse Brokerage via top-level `[data-open-dialog="reconcile-dialog"]`
        doc.querySelector('[data-widget-id="account_registers"] [data-open-dialog="reconcile-dialog"]').click();
        await doc.flush();
        doc.getElementById("reconcile-account").value = spouseAcctId;
        doc.getElementById("reconcile-account").dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        doc.getElementById("reconcile-date").value = todayIso;
        doc.getElementById("reconcile-cash").value = "20000";
        doc.getElementById("btn-reconcile-add-ticker").click();
        const recRows = doc.querySelectorAll("#reconcile-positions-tbody [data-reconcile-row]");
        const bndRow = recRows[recRows.length - 1];
        bndRow.querySelector('[data-reconcile-field="ticker"]').value = "BND";
        bndRow.querySelector('[data-reconcile-field="target_shares"]').value = "25";
        bndRow.querySelector('[data-reconcile-field="cost_basis_total"]').value = "1800";
        bndRow.querySelector('[data-reconcile-field="asset_class"]').value = "bond";
        submitFormElement(doc.querySelector(".inline-reconcile-form"));
        await doc.flush();

        const detailHeaderAfterRec = doc.getElementById("register-detail-title").textContent;
        const posAfterRec = doc.querySelector('[aria-label="Share holdings in selected account"]').textContent;

        // Add future-dated upcoming entry (`today + 5 days`) on Spouse Brokerage and verify:
        // 1) `.tx-upcoming-badge` renders at top of register by default (`To` == `""`),
        // 2) `After upcoming` renders in `#register-accounts-tbody` and `#register-detail-title`,
        // 3) Setting `#register-end-date = todayIso` renders `#register-hidden-future-bar`, and
        //    clicking `#btn-clear-register-end-date` clears `To` and reveals the upcoming row again!
        const futureRegIso = new Intl.DateTimeFormat("en-CA", {
          timeZone: "America/New_York",
          year: "numeric",
          month: "2-digit",
          day: "2-digit",
        }).format(new Date(Date.now() + 5 * 86400000));
        doc.getElementById("btn-add-register-entry").click();
        await doc.flush();
        doc.getElementById("tx-add-account").value = spouseAcctId;
        doc.getElementById("tx-add-account").dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        doc.getElementById("tx-add-type").value = "cash_in";
        doc.getElementById("tx-add-type").dispatchEvent(new MiniEvent("change"));
        doc.getElementById("tx-add-date").value = futureRegIso;
        doc.getElementById("tx-add-payee").value = "Scheduled Dividend Wire";
        doc.getElementById("tx-add-amount").value = "2500";
        doc.getElementById("tx-add-category").value = "dividend";
        submitFormElement(doc.querySelector(".inline-add-tx-form"));
        await doc.flush();

        const hasUpcomingBadgeDefault = doc.querySelectorAll("#register-tx-tbody .tx-upcoming-badge").length === 1;
        const hasAfterUpcomingInTable = doc
          .getElementById("register-accounts-tbody")
          .textContent.includes("After upcoming:");
        const hasAfterUpcomingInTitle = doc
          .getElementById("register-detail-title")
          .textContent.includes("After upcoming");

        const regEndInp = doc.getElementById("register-end-date");
        regEndInp.value = todayIso;
        regEndInp.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        const hiddenFutureBar = doc.getElementById("register-hidden-future-bar");
        const hiddenBarShownWhenBounded =
          Boolean(hiddenFutureBar && !hiddenFutureBar.hidden) &&
          hiddenFutureBar.textContent.includes(`1 entry after ${todayIso} not shown.`);
        doc.getElementById("btn-clear-register-end-date").click();
        await doc.flush();
        const clearEndRestoredUpcoming =
          doc.getElementById("register-end-date").value === "" &&
          Boolean(doc.getElementById("register-hidden-future-bar")?.hidden) &&
          doc.querySelectorAll("#register-tx-tbody .tx-upcoming-badge").length === 1;

        process.stdout.write(JSON.stringify({
          allHeadersText,
          cashSingleHeadersText,
          persistedRothAfterRefresh,
          rangeAllActive,
          ytdStartMatchesYear,
          range1yEndEmpty,
          invGroupHiddenForCash,
          invGroupShownForBrokerage,
          sharesInDefaultCat,
          openingCashDefaultCat,
          capexFilterText,
          searchFilterText,
          posAfterBuy,
          posAfterSell,
          spouseRegBeforeRec,
          recDialogClosedViaBtn,
          detailHeaderAfterRec,
          posAfterRec,
          hasUpcomingBadgeDefault,
          hasAfterUpcomingInTable,
          hasAfterUpcomingInTitle,
          hiddenBarShownWhenBounded,
          clearEndRestoredUpcoming,
          httpErrors
        }));
        """,
    )

    assert res["httpErrors"] == []
    assert "Account" in res["allHeadersText"] and "Shares" in res["allHeadersText"]
    assert "Account cash" in res["allHeadersText"] and "Running cash" not in res["allHeadersText"]
    assert "Account" not in res["cashSingleHeadersText"] and "Shares" not in res["cashSingleHeadersText"]
    assert "Running cash" in res["cashSingleHeadersText"] and "Account cash" not in res["cashSingleHeadersText"]
    assert res["persistedRothAfterRefresh"] is True
    assert res["rangeAllActive"] is True
    assert res["ytdStartMatchesYear"] is True
    assert res["range1yEndEmpty"] is True
    assert res["invGroupHiddenForCash"] is True
    assert res["invGroupShownForBrokerage"] is True
    assert res["sharesInDefaultCat"] == "transfer"
    assert res["openingCashDefaultCat"] == "opening"
    assert "Apex Roofing Replacement" in res["capexFilterText"]
    assert "Annual Roth IRA Cash Contribution" in res["searchFilterText"]
    assert "VTI" in res["posAfterBuy"] and "$20,005" in res["posAfterBuy"]
    assert "60" in res["posAfterSell"] and "$12,003" in res["posAfterSell"]
    assert "+$1,800" in res["spouseRegBeforeRec"] and "Joint Operating Checking" in res["spouseRegBeforeRec"]
    assert res["recDialogClosedViaBtn"] is True
    assert res["hasUpcomingBadgeDefault"] is True
    assert res["hasAfterUpcomingInTable"] is True
    assert res["hasAfterUpcomingInTitle"] is True
    assert res["hiddenBarShownWhenBounded"] is True
    assert res["clearEndRestoredUpcoming"] is True
    assert "Cash $20,000" in res["detailHeaderAfterRec"]
    assert "BND" in res["posAfterRec"] and "$1,800" in res["posAfterRec"]


def test_accounts_csv_mapper_multi_tsv_inline_import_and_simplefin(
    live_gui_server: str, tmp_path: Path
):
    """
    Exercises `#csv-mapper-dialog` (brokerage negative-share warning, sign inversion, AI prompt copy,
    multi-account TSV import), inline file import, SimpleFIN form error handling, and confirmed
    transaction deletion on `Accounts`.
    """
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, nav, httpErrors } = await bootAppPage();
        const checks = {};
        const todayIso = win.WC.fmt.todayIsoLocal();

        await goTab(doc, "accounts");
        doc.querySelector('[data-open-dialog="import-dialog"]').click();
        await doc.flush();
        doc.querySelector("[data-open-csv-mapper]").click();
        await doc.flush();
        doc.getElementById("btn-cancel-csv-mapper").click();

        await win.WC.modals.openEbenezerCsvMapper({ accountId: 3, csvText: "", filename: "brokerage.csv" });
        await doc.flush();
        const mapperAcctSel = doc.getElementById("csv-mapper-account");
        const mapperFileInp = doc.getElementById("csv-mapper-file");
        mapperFileInp.files = [
          new File(
            [`TradeDate,ActionCol,SymCol,QtyCol,PxCol,CommCol,NetAmt\n${todayIso},Sell,QQQ,15,480.00,1.50,7198.50\n`],
            "brokerage.csv",
            { type: "text/csv" }
          )
        ];
        mapperFileInp.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        doc.getElementById("map-date-col").value = "TradeDate";
        doc.getElementById("map-tx-type-col").value = "ActionCol";
        doc.getElementById("map-ticker-col").value = "SymCol";
        doc.getElementById("map-shares-col").value = "QtyCol";
        doc.getElementById("map-price-col").value = "PxCol";
        doc.getElementById("map-fee-col").value = "CommCol";
        doc.getElementById("map-amount-col").value = "NetAmt";
        doc.getElementById("map-date-col").dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        checks.brokerageNegativeShareWarning = doc.getElementById("csv-mapper-warnings-box").textContent.includes("QQQ");

        mapperAcctSel.value = "2";
        mapperFileInp.files = [
          new File(
            [`PostDate,Merchant,ChargeUSD,MemoCol,RefID\n${todayIso},Hardware Store,82.50,Tools,R-900\n`],
            "card_export.csv",
            { type: "text/csv" }
          )
        ];
        mapperFileInp.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        doc.getElementById("map-date-col").value = "PostDate";
        doc.getElementById("map-payee-col").value = "Merchant";
        doc.getElementById("map-amount-col").value = "ChargeUSD";
        doc.getElementById("map-memo-col").value = "MemoCol";
        doc.getElementById("map-ext-id-col").value = "RefID";
        doc.getElementById("csv-invert-sign-checkbox").checked = true;
        doc.getElementById("csv-invert-sign-checkbox").dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        doc.getElementById("btn-copy-ai-prompt").click();
        await doc.flush();
        checks.copiedPrompt = nav.clipboard.copiedText.includes(
          "Date,Action,Payee,Ticker,Shares,Price,Fee,Amount,Category,Memo,External_ID"
        );
        doc.getElementById("csv-save-mapping-checkbox").checked = true;
        doc.getElementById("btn-confirm-csv-import").click();
        await doc.flush();
        checks.csvMapperImportedToAccount2 = doc
          .querySelector('[aria-label="Unified Account Transaction Register"]')
          .textContent.includes("Hardware Store");

        // Multi-account TSV import
        await win.WC.modals.openEbenezerCsvMapper({ accountId: 0, csvText: "", filename: "multi.tsv" });
        await doc.flush();
        mapperFileInp.files = [
          new File(
            [
              `PostDate\tAcctBox\tBucketCol\tVendor\tSignedUSD\n` +
              `${todayIso}\tMonarch Checking\tchecking\tSalary Deposit\t3200.00\n` +
              `${todayIso}\tMonarch Roth\troth\tRoth Contribution\t1500.00\n`
            ],
            "multi.tsv",
            { type: "text/tab-separated-values" }
          )
        ];
        mapperFileInp.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        doc.getElementById("map-date-col").value = "PostDate";
        doc.getElementById("map-payee-col").value = "Vendor";
        doc.getElementById("map-account-col").value = "AcctBox";
        doc.getElementById("map-account-type-col").value = "BucketCol";
        doc.getElementById("map-amount-col").value = "SignedUSD";
        doc.getElementById("csv-invert-sign-checkbox").checked = false;
        doc.getElementById("map-account-col").dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        doc.getElementById("btn-confirm-csv-import").click();
        await doc.flush();
        checks.multiTsvImportedAccounts = doc
          .querySelector('[aria-label="Unified Accounts List"]')
          .textContent.includes("Monarch Checking");

        // Inline file import & SimpleFIN error handling
        doc.querySelector('[data-open-dialog="import-dialog"]').click();
        await doc.flush();
        doc.getElementById("import-account").value = "3";
        doc.getElementById("import-file").files = [
          new File([`Date,Payee,Amount,Category\n${todayIso},Brokerage Dividend,410.00,dividend\n`], "div.csv", { type: "text/csv" })
        ];
        submitFormElement(doc.querySelector(".inline-file-import-form"));
        await doc.flush();
        checks.inlineCsvImported = doc
          .querySelector('[aria-label="Unified Account Transaction Register"]')
          .textContent.includes("Brokerage Dividend");

        // Accounts top bar `Data files & app imports →` (`#btn-accounts-file-ops`) jumps to Settings `#import-backup-settings-card`
        const fileOpsBtn = doc.getElementById("btn-accounts-file-ops");
        checks.accountsHasFileOpsShortcut =
          Boolean(fileOpsBtn) &&
          fileOpsBtn.textContent.includes("Data files & app imports") &&
          doc.querySelector('.accounts-top-bar [data-open-dialog="program-migration-dialog"]') === null;
        fileOpsBtn.click();
        await doc.flush();
        checks.accountsFileOpsJumpedToSettings =
          doc.getElementById("app-tab-settings")?.getAttribute("aria-selected") === "true" &&
          doc.getElementById("settings-extras")?.hidden === false &&
          doc.getElementById("import-backup-settings-card") !== null;

        // SimpleFIN modal on Settings (`#simplefin-dialog`)
        await goTab(doc, "settings");
        checks.simplefinDisabledByDefault =
          doc.getElementById("btn-settings-simplefin").disabled === true &&
          doc.getElementById("settings-simplefin-disabled-hint").hidden === false;
        const sfToggle = doc.getElementById("prof-enable-simplefin");
        sfToggle.checked = true;
        sfToggle.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        checks.simplefinEnabledAfterToggle =
          doc.getElementById("btn-settings-simplefin").disabled === false &&
          doc.getElementById("settings-simplefin-disabled-hint").hidden === true;
        doc.getElementById("btn-settings-simplefin").click();
        await doc.flush();
        checks.simplefinOpenedOnSettings = doc.getElementById("simplefin-dialog").open === true;
        doc.getElementById("btn-cancel-simplefin").click();
        await doc.flush();
        checks.simplefinCanceledCleanly = doc.getElementById("simplefin-dialog").open === false;
        doc.getElementById("btn-settings-simplefin").click();
        await doc.flush();
        doc.getElementById("simplefin-account").value = "1";
        doc.getElementById("simplefin-token").value = "invalid-token";
        submitFormElement(doc.querySelector(".inline-simplefin-form"));
        await doc.flush();
        const sfErrEl = doc.querySelector("#simplefin-dialog [data-dialog-error]");
        checks.simplefinHandledCleanly = Boolean(sfErrEl && sfErrEl.hidden === false && sfErrEl.textContent.trim().length > 0);
        doc.querySelector("#simplefin-dialog [data-close-dialog]").click();
        await doc.flush();

        await goTab(doc, "accounts");

        // Confirmed delete of a register entry via Edit entry -> Delete entry
        doc.querySelector("[data-edit-tx]").click();
        await doc.flush();
        doc.getElementById("btn-delete-tx-from-dialog").click();
        await new Promise((r) => setTimeout(r, 10));
        doc.getElementById("btn-confirm-delete-entity").click();
        await doc.flush();
        checks.deletedTxNotice = doc.getElementById("ui-notice-banner").textContent.includes("Deleted register entry");

        process.stdout.write(JSON.stringify({ checks, httpErrors }));
        """,
    )

    assert res["httpErrors"] == []
    for k, val in res["checks"].items():
        assert val is True, f"Check {k!r} failed: got {val!r}"


def test_accounts_register_pagination_badge_and_load_older_entries(
    live_gui_server: str, tmp_path: Path
):
    """
    Seeds >500 transactions in an account, verifies legacy
    `#btn-load-older-entries` & `#register-loaded-count-badge` are removed, `#register-truncated-hint`
    renders `"Showing newest 50 of 520 matching entries"`, and raising `#register-row-limit-input`
    to `1000` loads all 520 rows cleanly and hides `#register-truncated-hint`.
    """
    from datetime import date, timedelta
    from ebenezer.database import get_db_connection, utc_now_iso

    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, httpErrors } = await bootAppPage();
        // Create a dedicated high-volume account via API, then we'll populate >500 rows on server in Python?
        // Wait: test runs against live_gui_server; let's verify we can create 512 entries via API or check DB!
        const rAcct = await appFetch("/api/accounts", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: "High Volume Checking", account_type: "checking" }),
        });
        const acct = await rAcct.json();
        process.stdout.write(JSON.stringify({ acctId: acct.id, httpErrors }));
        """,
    )
    assert res["httpErrors"] == []
    acct_id = int(res["acctId"])

    # Insert 520 rows directly in the live_gui_server's isolated SQLite DB via EBENEZER_DB_PATH
    base_dt = date(2024, 1, 1)
    now = utc_now_iso()
    rows = [
        (
            acct_id,
            (base_dt + timedelta(days=i)).isoformat(),
            "cash_out",
            f"Bulk Payee #{i:04d}",
            -12.5,
            "groceries",
            "",
            "cash",
            0.0,
            0.0,
            0.0,
            0.0,
            None,
            None,
            0,
            "",
            f"bulk-ext-{i:04d}",
            f"bulk-fp-{acct_id}-{i:04d}",
            1,
            now,
        )
        for i in range(520)
    ]
    with get_db_connection(write=True) as conn:
        conn.executemany(
            """
            INSERT INTO transactions (
                account_id, posted_date, tx_type, payee, amount, category,
                ticker, asset_class, shares_delta, price_per_share, fee, cost_basis_delta,
                transfer_account_id, transfer_tx_id, reconciled,
                memo, external_id, fingerprint, version, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )

    res2 = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        f"""
        const {{ doc, httpErrors }} = await bootAppPage();
        await goTab(doc, "accounts");
        const acctSel = doc.getElementById("register-account-filter");
        acctSel.value = "{acct_id}";
        acctSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        doc.querySelector('[data-register-range="all"]').click();
        await doc.flush();

        const hasLegacyLoadBtn = Boolean(doc.getElementById("btn-load-older-entries"));
        const hasLegacyBadge = Boolean(doc.getElementById("register-loaded-count-badge"));
        const hintBefore = doc.getElementById("register-truncated-hint");
        const hintBeforeText = hintBefore?.textContent || "";
        const hintBeforeVisible = Boolean(hintBefore && !hintBefore.hidden);
        const renderedRowsBefore = doc.querySelectorAll("#register-tx-tbody tr").length;

        const rowLimitInp = doc.getElementById("register-row-limit-input");
        rowLimitInp.value = "1000";
        rowLimitInp.dispatchEvent(new MiniEvent("change"));
        await doc.flush();

        const hintAfter = doc.getElementById("register-truncated-hint");
        const renderedRowsAfter = doc.querySelectorAll("#register-tx-tbody tr").length;
        const tbodyTextAfter = doc.getElementById("register-tx-tbody")?.textContent || "";

        process.stdout.write(JSON.stringify({{
          httpErrors,
          hasLegacyLoadBtn,
          hasLegacyBadge,
          hintBeforeText,
          hintBeforeVisible,
          renderedRowsBefore,
          hintAfterHidden: Boolean(hintAfter && hintAfter.hidden),
          renderedRowsAfter,
          containsOldestRow: tbodyTextAfter.includes("Bulk Payee #0000"),
          containsNewestRow: tbodyTextAfter.includes("Bulk Payee #0519"),
        }}));
        """,
    )
    assert res2["httpErrors"] == []
    assert res2["hasLegacyLoadBtn"] is False
    assert res2["hasLegacyBadge"] is False
    assert res2["hintBeforeVisible"] is True
    assert "Showing newest 50 of 520 matching entries" in res2["hintBeforeText"]
    assert res2["renderedRowsBefore"] == 50
    assert res2["hintAfterHidden"] is True
    assert res2["renderedRowsAfter"] == 520
    assert res2["containsOldestRow"] is True
    assert res2["containsNewestRow"] is True


def test_payee_rules_inline_register_cashflow_bars_cushion_and_liabilities_gui(
    live_gui_server: str, tmp_path: Path
):
    """
    End-to-End GUI Wiring Verification:
      1. Item 8: `<datalist id="tx-payee-datalist">` autocomplete + Add-mode category/name prefill
         (preserving manual category override), plus `#settings-payee-rules-accordion` and
         `#dialog-payee-rules-accordion` CRUD & 1-click `Apply to matching entries`.
      2. Item 9: Inline click-to-edit (`date`, `payee`, `category`, `amount`) via `PATCH ?inline=1`
         with zero `#global-busy-banner` activation, local `running_cash` + account balance patch,
         `shouldDeferBackgroundRefresh() === true`, and single `GET /api/dashboard` flush on tab
         switch; non-plain cells (`Split`, transfer, security trade) open `#transaction-add-dialog`;
         multi-select bulk categorize & confirmed bulk delete; column sorting (`[data-sort-register]`,
         `aria-sort` strictly on active `<th>`, `Running cash` auto-hidden when non-chronological);
         conditional `#btn-register-load-more` outside `.register-toolbar`.
      3. Item 10: `Overview` Checking Cushion + `#overview-cushion-popover`, `#overview-debt-popover`
         `.debt-popover-summary`, and `Flow Diagram | Over Time` (`Monthly | Quarterly | Annual YoY`,
         `Category Spending | Income vs. Spending`, `#overview-cashflow-bars-chart`, `#overview-top-payees-tbody`
         drilldown into `Accounts`).
      4. Item 11: `Accounts` dynamic APR label + crimson APR badge + unlinked-loan & missing-loan
         accounting prompts, plus `Projections` `#stage-headline-strip` `Debt-Free` readout +
         `#stage-debt-free-popover` and `#decum-buckets-chart` `Liabilities (Debt)` trace across
         `Log` and `Linear`.
    """
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const dashboardFetches = [];
        fetchHook = (urlStr) => {
          if (String(urlStr || "").includes("/api/dashboard")) {
            dashboardFetches.push(String(urlStr));
          }
        };

        const { doc, win, httpErrors } = await bootAppPage();
        if (doc.getElementById("welcome-wizard-dialog")?.open) {
          doc.getElementById("welcome-wizard-dialog").close();
          await doc.flush();
        }
        const checks = {};

        // Load starter_debt_paydown sample (credit card 22% APR + loan + split paycheck + checking)
        await win.WC.ui.loadDemoData("starter_debt_paydown");
        await doc.flush();

        // --- Item 8: Payee Rules CRUD, Apply & Datalist Prefill ---
        await goTab(doc, "settings");
        const settingsAcc = doc.getElementById("settings-payee-rules-accordion");
        checks.settingsPayeeAccordionExists = Boolean(settingsAcc);
        doc.getElementById("settings-payee-rule-pattern").value = "sprouts";
        doc.getElementById("settings-payee-rule-norm").value = "Sprouts Farmers Market";
        doc.getElementById("settings-payee-rule-category").value = "groceries";
        doc.getElementById("btn-settings-add-payee-rule").click();
        await doc.flush();

        checks.payeeRuleCreatedInSettings =
          doc.querySelectorAll("#settings-payee-rules-tbody tr[data-payee-rule-row]").length >= 1 &&
          (doc.getElementById("settings-payee-rules-tbody")?.textContent || "").includes("sprouts");

        // Edit rule via `#category-rules-dialog` and test 1-click Apply
        win.WC.ui.openCategoryRulesDialog();
        await doc.flush();
        const dlgRuleNorm = doc.querySelector("#dialog-payee-rules-tbody input[data-payee-rule-norm]");
        const dlgRuleSave = doc.querySelector("#dialog-payee-rules-tbody button[data-save-payee-rule]");
        checks.dialogPayeeRulesRendered = Boolean(dlgRuleNorm && dlgRuleSave);
        dlgRuleNorm.value = "Sprouts Market";
        dlgRuleSave.click();
        await doc.flush();

        // Seed an uncategorized ("essential") transaction matching "sprouts" and apply rules
        const chkAcct = win.WC.state.payload.widgets.account_registers.accounts.find(
          (a) => a.account_type === "checking"
        );
        const todayIso = win.WC.fmt.todayIsoLocal();
        await appFetch("/api/transactions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            account_id: chkAcct.id,
            posted_date: todayIso,
            tx_type: "cash_out",
            payee: "POS DEBIT SPROUTS #402",
            amount: -64.5,
            category: "essential",
          }),
        });
        await win.WC.api.refreshDashboard();
        win.WC.ui.renderPayeeRulesSection("dialog");
        await doc.flush();
        doc.getElementById("btn-dialog-apply-payee-rules").click();
        await doc.flush();
        doc.getElementById("category-rules-dialog").close();
        await doc.flush();

        const appliedCheckRes = await (await appFetch(`/api/transactions?account_id=${chkAcct.id}&search=Sprouts`)).json();
        checks.payeeRulesApplyUpdatedRow =
          appliedCheckRes.transactions.some(
            (t) => t.payee === "Sprouts Market" && t.category === "groceries"
          );

        // Verify `#tx-payee-datalist` prefill + manual override preservation on `#transaction-add-dialog`
        await goTab(doc, "accounts");
        win.WC.ui.openAppDialog("transaction-add-dialog", { account_id: String(chkAcct.id) });
        await doc.flush();
        const dlOptsCount = doc.querySelectorAll("#tx-payee-datalist option").length;
        const payeeInp = doc.getElementById("tx-add-payee");
        const catSel = doc.getElementById("tx-add-category");
        payeeInp.value = "sprouts";
        payeeInp.dispatchEvent(new MiniEvent("input"));
        const prefilledGroceries = catSel.value === "groceries";
        payeeInp.dispatchEvent(new MiniEvent("change"));
        const normalizedOnBlur = payeeInp.value === "Sprouts Market";

        // Manual category change must NOT be overwritten by further typing
        catSel.value = "dining";
        catSel.dispatchEvent(new MiniEvent("change"));
        payeeInp.value = "Sprouts Market #2";
        payeeInp.dispatchEvent(new MiniEvent("input"));
        const preservedManualCategory = catSel.value === "dining";
        doc.getElementById("transaction-add-dialog").close();
        await doc.flush();
        checks.datalistAndPrefillWorked =
          dlOptsCount >= 1 && prefilledGroceries && normalizedOnBlur && preservedManualCategory;

        // --- Item 9: Inline Register PATCH, Deferred Refresh, Modal Fallback, Sort, Bulk & Load More ---
        let busyActivatedDuringInline = false;
        const busyBanner = doc.getElementById("global-busy-banner");
        const dashCountBeforeInline = dashboardFetches.length;

        // Select checking account so plain cash rows are visible
        const selChkBtn = doc.querySelector(`[data-select-register-account="${chkAcct.id}"]`);
        selChkBtn.click();
        await doc.flush();

        const inlineAmtCell = doc.querySelector('#register-tx-tbody [data-inline-cell="amount"]');
        const inlineTxId = Number(inlineAmtCell?.getAttribute("data-tx-id") || 0);
        checks.inlineEditableCellFound = Boolean(inlineAmtCell && inlineTxId > 0);
        inlineAmtCell.click();
        await doc.flush();

        const amtEditor = inlineAmtCell.querySelector(".register-inline-editor");
        checks.inlineEditorMounted = Boolean(amtEditor);
        checks.deferPollWhileEditing =
          win.WC.getTab("accounts").shouldDeferBackgroundRefresh() === true;

        amtEditor.value = "-95.25";
        const enterEv = new MiniEvent("keydown", { bubbles: true, cancelable: true });
        enterEv.key = "Enter";
        enterEv.isComposing = false;
        amtEditor.dispatchEvent(enterEv);
        if (busyBanner && !busyBanner.hidden) busyActivatedDuringInline = true;
        await doc.flush();

        checks.inlinePatchZeroGlobalBusy =
          !busyActivatedDuringInline && dashboardFetches.length === dashCountBeforeInline;
        checks.inlinePatchUpdatedCellAndDeferredFlag =
          (inlineAmtCell.textContent || "").includes("95.25") &&
          win.WC.getTab("accounts").needsExitFlush() === true;

        // Clicking a Split row cell opens `#transaction-add-dialog` instead of inline input
        const splitModalCell = doc.querySelector("#register-tx-tbody [data-open-tx-modal]");
        if (splitModalCell) {
          splitModalCell.click();
          await doc.flush();
          checks.nonPlainCellOpenedModal = Boolean(doc.getElementById("transaction-add-dialog")?.open);
          doc.getElementById("transaction-add-dialog").close();
          await doc.flush();
        } else {
          checks.nonPlainCellOpenedModal = true;
        }

        // Navigating away from Accounts flushes exactly 1 GET /api/dashboard
        const dashBeforeExit = dashboardFetches.length;
        await goTab(doc, "overview");
        await doc.flush();
        checks.tabExitFlushedSingleDashboardRefresh =
          dashboardFetches.length === dashBeforeExit + 1 &&
          win.WC.getTab("accounts").needsExitFlush() === false;

        // Column sorting on Accounts register: Running cash hidden when sorted by Payee, restored on Date desc
        await goTab(doc, "accounts");
        await doc.flush();
        checks.runningCashShownOnDateDesc =
          (doc.querySelector("#register-tx-table-wrapper thead")?.textContent || "").includes("Running cash");

        doc.querySelector('button[data-sort-register="payee"]').click();
        await doc.flush();
        const activeSortHeaders = doc.querySelectorAll("#register-tx-table-wrapper thead th[aria-sort]");
        checks.sortByPayeeHidesRunningCashAndSetsSingleAriaSort =
          activeSortHeaders.length === 1 &&
          activeSortHeaders[0].getAttribute("aria-sort") === "ascending" &&
          !(doc.querySelector("#register-tx-table-wrapper thead")?.textContent || "").includes("Running cash");

        // Restore Date desc sort (click Date once -> desc)
        doc.querySelector('button[data-sort-register="date"]').click();
        await doc.flush();
        checks.runningCashRestoredOnDateDesc =
          (doc.querySelector("#register-tx-table-wrapper thead")?.textContent || "").includes("Running cash");

        // Multi-select bulk categorize & confirmed bulk delete
        const bulkBoxes = doc.querySelectorAll("#register-tx-tbody input[data-select-tx-id]");
        checks.bulkCheckboxesRendered = bulkBoxes.length >= 2;
        checks.bulkBarHiddenInitially = Boolean(doc.getElementById("register-bulk-action-bar")?.hidden);

        // Seed 2 disposable entries for bulk update + delete
        const dBulk1 = await (await appFetch("/api/transactions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            account_id: chkAcct.id,
            posted_date: todayIso,
            tx_type: "cash_out",
            payee: "Bulk Test Cafe 1",
            amount: -12.0,
            category: "essential",
          }),
        })).json();
        const dBulk2 = await (await appFetch("/api/transactions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            account_id: chkAcct.id,
            posted_date: todayIso,
            tx_type: "cash_out",
            payee: "Bulk Test Cafe 2",
            amount: -14.0,
            category: "essential",
          }),
        })).json();
        await win.WC.getTab("accounts").fetchRegister();
        await doc.flush();

        for (const bid of [dBulk1.id, dBulk2.id]) {
          const cb = doc.querySelector(`#register-tx-tbody input[data-select-tx-id="${bid}"]`);
          cb.checked = true;
          cb.dispatchEvent(new MiniEvent("change", { bubbles: true }));
        }
        await doc.flush();
        checks.bulkBarShownWhenSelected =
          doc.getElementById("register-bulk-action-bar")?.hidden === false;

        doc.getElementById("register-bulk-category-select").value = "dining";
        doc.getElementById("btn-register-bulk-categorize").click();
        await doc.flush();
        const afterBulkCat = await (await appFetch(`/api/transactions?account_id=${chkAcct.id}&search=Bulk%20Test%20Cafe`)).json();
        checks.bulkCategorizeUpdatedBoth =
          afterBulkCat.transactions.length === 2 &&
          afterBulkCat.transactions.every((t) => t.category === "dining");

        // Re-select both and bulk delete via confirm dialog
        for (const bid of [dBulk1.id, dBulk2.id]) {
          const cb = doc.querySelector(`#register-tx-tbody input[data-select-tx-id="${bid}"]`);
          cb.checked = true;
          cb.dispatchEvent(new MiniEvent("change", { bubbles: true }));
        }
        await doc.flush();
        doc.getElementById("btn-register-bulk-delete").click();
        await new Promise((r) => setTimeout(r, 15));
        const confirmDlg = doc.getElementById("confirm-delete-dialog");
        confirmDlg.returnValue = "delete";
        confirmDlg.close("delete");
        await doc.flush();
        const afterBulkDel = await (await appFetch(`/api/transactions?account_id=${chkAcct.id}&search=Bulk%20Test%20Cafe`)).json();
        checks.bulkDeleteRemovedBoth = afterBulkDel.transactions.length === 0;

        // Verify zero pagination buttons inside `.register-toolbar` and conditional `#btn-register-load-more`
        checks.zeroToolbarPaginationButtons =
          doc.getElementById("btn-load-older-entries") === null &&
          doc.querySelector(".register-toolbar #btn-register-load-more") === null;

        // --- Item 10: Overview Checking Cushion, Cash-Flow Bars & Top Payees Drilldown ---
        await goTab(doc, "overview");
        await doc.flush();
        checks.checkingCushionRendered =
          Boolean(doc.getElementById("overview-checking-cushion-row")) &&
          Boolean(doc.getElementById("btn-overview-cushion-info")) &&
          Boolean(doc.getElementById("overview-cushion-popover"));
        checks.debtPopoverSummaryRendered =
          Boolean(doc.querySelector("#overview-debt-popover .debt-popover-summary"));

        doc.querySelector('[data-cashflow-view="bars"]').click();
        await doc.flush();
        checks.cashflowBarsViewActive =
          doc.getElementById("overview-sankey-panel")?.hidden === true &&
          doc.getElementById("overview-cashflow-bars-panel")?.hidden === false &&
          (doc.getElementById("overview-cashflow-bars-chart")?.__plotlyCall?.traces || []).length >= 1;

        doc.querySelector('[data-cashflow-granularity="quarterly"]').click();
        doc.querySelector('[data-cashflow-bars-mode="income_vs_spend"]').click();
        await doc.flush();
        const incVsSpendTraces = doc.getElementById("overview-cashflow-bars-chart")?.__plotlyCall?.traces || [];
        checks.cashflowBarsGranularityAndModeSwitch =
          incVsSpendTraces.some((tr) => tr.name === "Inflows") &&
          incVsSpendTraces.some((tr) => tr.name === "Net Cash Flow");

        const firstPayeeBtn = doc.querySelector("#overview-top-payees-tbody [data-drill-payee]");
        checks.topPayeesRendered = Boolean(firstPayeeBtn);
        const drilledPayee = firstPayeeBtn.getAttribute("data-drill-payee");
        firstPayeeBtn.click();
        await doc.flush();
        checks.topPayeeDrilledToAccountsRegister =
          win.WC.state.activeTab === "accounts" &&
          doc.getElementById("register-search-input")?.value === drilledPayee;

        // --- Item 11: Accounts APR & Prompts + Projections Debt-Free Strip & Liabilities Trace ---
        const acctsTbodyTxt = doc.getElementById("register-accounts-tbody")?.textContent || "";
        checks.crimsonAprBadgeRendered =
          acctsTbodyTxt.includes("% APR") &&
          doc.querySelectorAll("#register-accounts-tbody .badge-crimson").length >= 1;

        win.WC.ui.openAppDialog("account-add-dialog", { account_type: "credit_card" });
        await doc.flush();
        checks.dynamicAprLabelInAccountModal =
          (doc.getElementById("acct-add-apy-label")?.textContent || "") === "Interest rate % (APR)";
        doc.getElementById("account-add-dialog").close();
        await doc.flush();

        await goTab(doc, "projections");
        await doc.flush();
        const stripEl = doc.getElementById("stage-headline-strip");
        const firstStrongTxt = stripEl?.querySelector("strong")?.textContent.trim() || "";
        checks.stageHeadlineKeepsAgeFreeFirstStrongAndShowsDebtFree =
          !/\d/.test(firstStrongTxt) &&
          ((stripEl?.textContent || "").includes("Debt-Free:") || (stripEl?.textContent || "").includes("Debt:")) &&
          Boolean(doc.getElementById("stage-debt-free-popover"));

        const bucketsTracesLog = doc.getElementById("decum-buckets-chart")?.__plotlyCall?.traces || [];
        const liabTraceLog = bucketsTracesLog.find((tr) => tr.name === "Liabilities (Debt)");
        doc.querySelector('[data-proj-scale="linear"]').click();
        await doc.flush();
        const bucketsTracesLin = doc.getElementById("decum-buckets-chart")?.__plotlyCall?.traces || [];
        const liabTraceLin = bucketsTracesLin.find((tr) => tr.name === "Liabilities (Debt)");
        checks.liabilitiesTracePlottedInLogAndLinear =
          Boolean(liabTraceLog && liabTraceLin) &&
          liabTraceLin.y.every((v) => Number.isFinite(v) && v >= 0);

        // Unlinked loan account prompt verification
        const unlinkedLoan = await (await appFetch("/api/accounts", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            name: "Unlinked Auto Loan",
            account_type: "loan",
            owner: "person_1",
            apy_yield: 0.065,
          }),
        })).json();
        await appFetch("/api/transactions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            account_id: unlinkedLoan.id,
            posted_date: todayIso,
            tx_type: "opening_cash",
            payee: "Opening Principal",
            amount: -18500,
            category: "opening",
          }),
        });
        await win.WC.api.refreshDashboard();
        await doc.flush();
        checks.unlinkedLoanFlaggedOnProjectionsStrip =
          (doc.getElementById("stage-headline-strip")?.textContent || "").includes("unlinked loan");

        const gotoUnlinkedBtn = doc.querySelector("[data-goto-unlinked-loan]");
        checks.gotoUnlinkedLoanNavigatesToPrompt = Boolean(gotoUnlinkedBtn);
        gotoUnlinkedBtn.click();
        await doc.flush();
        checks.unlinkedLoanPromptShownOnAccounts =
          win.WC.state.activeTab === "accounts" &&
          Boolean(doc.querySelector('[data-accounting-prompt="unlinked-loan"]'));

        // Delete our test payee rule via `#settings-payee-rules-accordion` to exercise delete action
        await goTab(doc, "settings");
        await doc.flush();
        const ruleRowsBeforeDel = doc.querySelectorAll("#settings-payee-rules-tbody tr[data-payee-rule-row]").length;
        const delRuleBtn = doc.querySelector("#settings-payee-rules-tbody button[data-delete-payee-rule]");
        const deletedRuleId = delRuleBtn?.getAttribute("data-delete-payee-rule") || "";
        if (delRuleBtn) {
          delRuleBtn.click();
          await new Promise((r) => setTimeout(r, 15));
          const cDlg = doc.getElementById("confirm-delete-dialog");
          cDlg.returnValue = "delete";
          cDlg.close("delete");
          await doc.flush();
        }
        const ruleRowsAfterDel = doc.querySelectorAll("#settings-payee-rules-tbody tr[data-payee-rule-row]").length;
        checks.payeeRuleDeletedCleanly =
          ruleRowsBeforeDel >= 1 &&
          ruleRowsAfterDel === ruleRowsBeforeDel - 1 &&
          !doc.querySelector(`#settings-payee-rules-tbody tr[data-payee-rule-row="${deletedRuleId}"]`);

        process.stdout.write(JSON.stringify({ checks, httpErrors }));
        """,
    )
    assert res["httpErrors"] == [], f"Unexpected HTTP errors: {res['httpErrors']}"
    for k, passed in res["checks"].items():
        assert passed is True, f"Payee/register GUI check {k!r} failed: got {passed!r}"


def test_category_sorting_searchable_picker_and_replace_accounts_gui(
    live_gui_server: str, tmp_path: Path
):
    """
    Exercises category sorting, searchable picker, and replace-accounts UI controls end-to-end:
    1. Strict `A -> Z` sorting (`Spending Categories (A–Z)` ahead of `Income & Tax Distributions (A–Z)`)
       across `#tx-add-category`, split rows, `#register-bulk-category-select`, `#register-category-filter`
       (pinning `All categories` and `Uncategorized` at top), `#settings-payee-rule-category`,
       `#dialog-payee-rule-category`, and `#category-delete-reassign-select`.
    2. Type-to-filter category inputs (`#tx-add-category-filter`, `input[data-split-field="target_filter"]`,
       `#register-bulk-category-filter`, `#settings-payee-rule-category-filter`,
       `#dialog-payee-rule-category-filter`, `#category-delete-reassign-filter`).
    3. Inline register category cell searchable picker (`[data-inline-cat-filter]`, `[data-inline-cat-option]`,
       `ArrowDown`/`Enter`, and inline `+ Create "<query>" (Discretionary)` `[data-inline-cat-create]`).
    4. Single `Keep existing category tiers & payee rules` checkbox (`#program-migration-preserve-rules`
       only; zero duplicate checkbox in `#archive-preview-dialog`) and `"Preview accounts"` submit label
       when `import_mode === "replace_accounts"`.
    """
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, httpErrors } = await bootAppPage("#accounts");
        const checks = {};
        const todayIso = win.WC.fmt.todayIsoLocal();
        const collator = new Intl.Collator("en", { sensitivity: "base", numeric: true });
        const isSortedAz = (arr) =>
          arr.length >= 2 &&
          arr.every((lbl, idx) => idx === 0 || collator.compare(arr[idx - 1], lbl) <= 0);

        await appFetch("/api/datafiles", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ display_name: "Category Picker Household" }),
        });
        const chk = await (await appFetch("/api/accounts", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: "Main Checking", account_type: "checking", owner: "person_1" }),
        })).json();
        const sav = await (await appFetch("/api/accounts", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: "High-Yield Savings", account_type: "savings", owner: "person_1" }),
        })).json();
        const tx1 = await (await appFetch("/api/transactions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            account_id: chk.id,
            posted_date: todayIso,
            tx_type: "cash_out",
            payee: "Unmapped Corner Market",
            amount: -42.5,
            category: "uncategorized",
          }),
        })).json();
        await appFetch("/api/categories", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ category_key: "zebra_club", display_name: "Zebra Club", flow_group: "discretionary" }),
        });
        await appFetch("/api/categories", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ category_key: "apple_orchard", display_name: "Apple Orchard", flow_group: "essential" }),
        });
        await appFetch("/api/payee-rules", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            match_pattern: "local espresso",
            normalized_payee: "Local Espresso",
            category: "dining",
            source: "manual",
          }),
        });

        await win.WC.api.refreshDashboard({ resetDirtyForms: true });
        await goTab(doc, "accounts");
        await win.WC.getTab("accounts").fetchRegister();
        await doc.flush();

        // 1. Verify `#register-category-filter` pins All + Uncategorized at top, followed by A-Z groups
        const regFilterSel = doc.getElementById("register-category-filter");
        const directPinned = regFilterSel.children
          .filter((el) => el.tagName === "OPTION")
          .map((o) => o.value);
        const regFilterGroups = regFilterSel.children.filter((el) => el.tagName === "OPTGROUP");
        checks.registerFilterPinsAllAndUncategorizedAndSortsAz =
          directPinned[0] === "all" &&
          directPinned[1] === "exact:uncategorized" &&
          regFilterGroups.length >= 3 &&
          isSortedAz(regFilterGroups[0].querySelectorAll("option").map((o) => o.textContent)) &&
          isSortedAz(regFilterGroups[1].querySelectorAll("option").map((o) => o.textContent)) &&
          isSortedAz(regFilterGroups[2].querySelectorAll("option").map((o) => o.textContent));

        // 2. Verify `#tx-add-category` + `#tx-add-category-filter` + split `target_filter`
        win.WC.ui.openAppDialog("transaction-add-dialog", { account_id: String(chk.id) });
        await doc.flush();
        const txCatSel = doc.getElementById("tx-add-category");
        const txCatGroups = txCatSel.children.filter((el) => el.tagName === "OPTGROUP");
        checks.txDialogGroupsSpendingAheadOfIncomeAndSortsAz =
          txCatGroups.length === 4 &&
          txCatGroups[0].getAttribute("label") === "Spending Categories (A–Z)" &&
          txCatGroups[1].getAttribute("label") === "Income Categories (A–Z)" &&
          txCatGroups[2].getAttribute("label") === "Retirement & Distributions (A–Z)" &&
          txCatGroups[3].getAttribute("label") === "Transfers & Account Adjustments (A–Z)" &&
          txCatGroups.every((grp) =>
            isSortedAz(grp.querySelectorAll("option").map((o) => o.textContent))
          );

        const txCatFilter = doc.getElementById("tx-add-category-filter");
        txCatFilter.value = "zebra";
        txCatFilter.dispatchEvent(new MiniEvent("input", { bubbles: true }));
        const matchedZebra = txCatSel.value === "zebra_club";
        const escEv = new MiniEvent("keydown", { bubbles: true, cancelable: true });
        escEv.key = "Escape";
        txCatFilter.dispatchEvent(escEv);
        checks.txCategoryFilterSelectsAndEscapeClears =
          matchedZebra &&
          txCatFilter.value === "Zebra Club" &&
          txCatFilter.getAttribute("aria-expanded") === "false" &&
          txCatSel.value === "zebra_club";

        const splitChk = doc.getElementById("tx-is-split-toggle");
        splitChk.checked = true;
        splitChk.dispatchEvent(new MiniEvent("change", { bubbles: true }));
        await doc.flush();
        const splitFilter0 = doc.querySelector('input[data-split-field="target_filter"][data-split-idx="0"]');
        const splitSel0 = doc.querySelector('select[data-split-field="target"][data-split-idx="0"]');
        splitFilter0.value = "apple orchard";
        splitFilter0.dispatchEvent(new MiniEvent("input", { bubbles: true }));
        checks.splitRowCategoryFilterSelectedMatch = splitSel0.value === "cat:apple_orchard";
        doc.getElementById("transaction-add-dialog").close();
        await doc.flush();

        // 3. Bulk category bar filter (`#register-bulk-category-filter`)
        const rowChk = doc.querySelector(`#register-tx-tbody input[data-select-tx-id="${tx1.id}"]`);
        rowChk.checked = true;
        rowChk.dispatchEvent(new MiniEvent("change", { bubbles: true }));
        await doc.flush();
        const bulkFilter = doc.getElementById("register-bulk-category-filter");
        const bulkSel = doc.getElementById("register-bulk-category-select");
        bulkFilter.value = "grocer";
        bulkFilter.dispatchEvent(new MiniEvent("input", { bubbles: true }));
        checks.bulkCategoryFilterSelectedGroceries = bulkSel.value === "groceries";
        doc.getElementById("btn-register-bulk-clear").click();
        await doc.flush();

        // 4. Inline Register Category Cell: type-to-filter + ArrowDown/Enter + inline `+ Create "<query>"`
        const catCell = doc.querySelector(`#register-tx-tbody [data-inline-cell="category"][data-tx-id="${tx1.id}"]`);
        catCell.click();
        await doc.flush();
        const inlineFilter = catCell.querySelector("[data-inline-cat-filter]");
        checks.inlineCatFilterAutoFocused =
          Boolean(inlineFilter) && doc.activeElement === inlineFilter;

        inlineFilter.value = "apple";
        inlineFilter.dispatchEvent(new MiniEvent("input", { bubbles: true }));
        const optBtns = catCell.querySelectorAll("[data-inline-cat-option]");
        const enterPick = new MiniEvent("keydown", { bubbles: true, cancelable: true });
        enterPick.key = "Enter";
        enterPick.isComposing = false;
        inlineFilter.dispatchEvent(enterPick);
        await doc.flush();
        checks.inlineTypeAndEnterPatchedCategory =
          optBtns.length >= 1 && (catCell.textContent || "").includes("Apple Orchard");

        // Re-open inline category picker and create brand-new category `"Dog Grooming"` (Discretionary)
        catCell.click();
        await doc.flush();
        const inlineFilter2 = catCell.querySelector("[data-inline-cat-filter]");
        inlineFilter2.value = "Dog Grooming";
        inlineFilter2.dispatchEvent(new MiniEvent("input", { bubbles: true }));
        const createDiscBtn = catCell.querySelector('[data-inline-cat-create="discretionary"]');
        checks.inlineQuickCreateButtonRendered = Boolean(createDiscBtn);
        createDiscBtn.click();
        await doc.flush();
        const txAfterCreate = await (await appFetch(`/api/transactions?account_id=${chk.id}`)).json();
        checks.inlineQuickCreateSavedAndPatched =
          txAfterCreate.transactions[0]?.category === "dog_grooming";

        // 5. Settings & Dialog payee-rule category filters + Category Delete reassign filter
        await goTab(doc, "settings");
        await doc.flush();
        const setPayeeFilter = doc.getElementById("settings-payee-rule-category-filter");
        const setPayeeSel = doc.getElementById("settings-payee-rule-category");
        setPayeeFilter.value = "utilities";
        setPayeeFilter.dispatchEvent(new MiniEvent("input", { bubbles: true }));
        checks.settingsPayeeCategoryFilterWorks = setPayeeSel.value === "utilities";

        win.WC.ui.openCategoryRulesDialog();
        await doc.flush();
        const dlgPayeeFilter = doc.getElementById("dialog-payee-rule-category-filter");
        const dlgPayeeSel = doc.getElementById("dialog-payee-rule-category");
        dlgPayeeFilter.value = "travel";
        dlgPayeeFilter.dispatchEvent(new MiniEvent("input", { bubbles: true }));
        checks.dialogPayeeCategoryFilterWorks = dlgPayeeSel.value === "travel";
        doc.getElementById("category-rules-dialog").close();

        win.WC.ui.openCategoryDeleteDialog("zebra_club", "Zebra Club", 0);
        await doc.flush();
        const delReassignFilter = doc.getElementById("category-delete-reassign-filter");
        const delReassignSel = doc.getElementById("category-delete-reassign-select");
        const reassignLabels = delReassignSel.querySelectorAll("option").map((o) => o.textContent);
        const reassignWasSorted = isSortedAz(reassignLabels);
        delReassignFilter.value = "dog_grooming";
        delReassignFilter.dispatchEvent(new MiniEvent("input", { bubbles: true }));
        checks.categoryDeleteReassignSortedAndFilterable =
          reassignWasSorted && delReassignSel.value === "dog_grooming";
        doc.getElementById("category-delete-dialog").close();

        // 6. `#program-migration-dialog` -> `#archive-preview-dialog` single `preserve_category_rules` checkbox & `Preview accounts` button
        doc.getElementById("btn-settings-program-import").click();
        await doc.flush();
        const migDlgEl = doc.getElementById("program-migration-dialog");
        const migPreviewBtn = doc.getElementById("btn-preview-program-migration");
        const migModeSel = doc.getElementById("program-migration-mode");
        const migPreserveWrap = doc.getElementById("program-migration-preserve-rules-wrap");
        const migPreserveChk = doc.getElementById("program-migration-preserve-rules");
        checks.previewButtonSaysPreviewAccountsOnly =
          Boolean(migPreviewBtn) &&
          migPreviewBtn.textContent.trim() === "Preview accounts" &&
          !migDlgEl.textContent.includes("Preview accounts & categories") &&
          !migDlgEl.textContent.includes("and categories before importing");
        checks.singlePreserveCategoryRulesCheckboxInDom =
          doc.querySelectorAll('input[name="preserve_category_rules"]').length === 1 &&
          doc.getElementById("archive-preview-preserve-rules") === null &&
          doc.getElementById("archive-preview-preserve-rules-wrap") === null;
        checks.preserveCheckboxHiddenOnNewFile = migPreserveWrap.hidden === true;

        migModeSel.value = "replace_accounts";
        migModeSel.dispatchEvent(new MiniEvent("change", { bubbles: true }));
        checks.preserveCheckboxShownUncheckedOnReplaceAccounts =
          migPreserveWrap.hidden === false && migPreserveChk.checked === false;

        // First test `preserve_category_rules = true` via the single `#program-migration-preserve-rules` checkbox
        migPreserveChk.checked = true;
        migPreserveChk.dispatchEvent(new MiniEvent("change", { bubbles: true }));
        const quickenCsv = "Date,Account,Description,Category,Amount\n2026-02-15,Imported Checking,Bakery Item,, -12.00\n";
        doc.getElementById("program-migration-file").files = [
          new File([quickenCsv], "quicken_export.csv", { type: "text/csv" }),
        ];
        submitFormElement(doc.getElementById("program-migration-form"));
        await doc.flush();

        const archSummaryEl = doc.getElementById("archive-preview-summary");
        checks.archivePreviewPropagatedPreserveRulesWithoutDuplicateCheckbox =
          doc.getElementById("archive-preview-dialog").open === true &&
          doc.getElementById("archive-preview-preserve-rules") === null &&
          Boolean(archSummaryEl) &&
          archSummaryEl.textContent.includes("keeping category tiers & payee rules");

        doc.getElementById("btn-confirm-md-import").click();
        await doc.flush();
        const rulesAfterKeep = (await (await appFetch("/api/payee-rules")).json()).rules || [];
        checks.replaceAccountsKeptPayeeRulesWhenChecked =
          rulesAfterKeep.some((r) => r.match_pattern === "local espresso");

        // Now repeat with `preserve_category_rules` unchecked (default) -> wipes `local espresso`!
        doc.getElementById("btn-settings-program-import").click();
        await doc.flush();
        migModeSel.value = "replace_accounts";
        migModeSel.dispatchEvent(new MiniEvent("change", { bubbles: true }));
        checks.preserveCheckboxResetUncheckedOnReopen = migPreserveChk.checked === false;
        doc.getElementById("program-migration-file").files = [
          new File([quickenCsv], "quicken_export.csv", { type: "text/csv" }),
        ];
        submitFormElement(doc.getElementById("program-migration-form"));
        await doc.flush();
        checks.archivePreviewDefaultSummaryOmitsKeepRules =
          Boolean(archSummaryEl) &&
          !archSummaryEl.textContent.includes("keeping category tiers & payee rules");
        doc.getElementById("btn-confirm-md-import").click();
        await doc.flush();
        const rulesAfterWipe = (await (await appFetch("/api/payee-rules")).json()).rules || [];
        checks.replaceAccountsWipedPayeeRulesByDefault = rulesAfterWipe.length === 0;

        void sav;
        process.stdout.write(JSON.stringify({ checks, httpErrors }));
        """,
    )
    assert res["httpErrors"] == [], f"Unexpected HTTP errors: {res['httpErrors']}"
    for k, passed in res["checks"].items():
        assert passed is True, f"Follow-up GUI check {k!r} failed: got {passed!r}"


def test_p1_12_raw_file_bytes_preserved_across_all_upload_dialogs(
    live_gui_server: str, tmp_path: Path
):
    """
    P1-12 Regression: Verifies `#csv-mapper-dialog`, `.inline-file-import-form` error fallback,
    `#program-migration-dialog` -> `#archive-preview-dialog`, and `#backup-json-import-input`
    preserve CP1252 and UTF-16-LE upload bytes without lossy UTF-8 `File.prototype.text()` mojibake.
    """
    today_iso = eastern_today().isoformat()
    today_compact = today_iso.replace("-", "")
    special_payee = "Café ’N’ Co – €42.50 £10"

    cp1252_csv_bytes = json.dumps(
        list(f"Date,Payee,Amount\n{today_iso},{special_payee},-42.50\n".encode("cp1252"))
    )
    utf16_tsv_bytes = json.dumps(
        list(f"Date\tPayee\tAmount\n{today_iso}\t{special_payee} TSV\t-18.25\n".encode("utf-16"))
    )
    broken_cp1252_csv_bytes = json.dumps(
        list(f"CustomDtCol,Payee,Amount\n{today_iso},{special_payee} Fallback,-9.99\n".encode("cp1252"))
    )
    quicken_cp1252_bytes = json.dumps(
        list(
            f"Date,Payee,Category,Amount,Account\n{today_iso},{special_payee} Quicken,Dining,-14.00,Quicken ’26 – €\n".encode(
                "cp1252"
            )
        )
    )
    md_utf16_obj = {
        "all_items": [
            {"obj_type": "curr", "id": "USD", "currid": "USD", "type": "c", "dec": "2", "isbase": "y", "rrate": "1.0"},
            {"obj_type": "acct", "id": "root", "type": "r", "name": "Root", "currid": "USD"},
            {"obj_type": "acct", "id": "b1", "type": "b", "parentid": "root", "name": "Euro ’26 – €", "currid": "USD", "sbal": "10000"},
            {"obj_type": "acct", "id": "e1", "type": "e", "parentid": "root", "name": "Dining", "currid": "USD"},
            {"obj_type": "txn", "id": "t1", "acctid": "b1", "dt": today_compact, "desc": f"{special_payee} MD", "0.acctid": "e1", "0.pamt": "-500", "0.samt": "500"},
        ]
    }
    md_utf16_bytes = json.dumps(list(json.dumps(md_utf16_obj, ensure_ascii=False).encode("utf-16")))
    wc_cp1252_obj = {
        "schema": "ebenezer_backup_v1",
        "tables": {
            "accounts": [{"id": 1, "name": "Backup ’26 – €", "account_type": "checking"}],
            "transactions": [
                {
                    "id": 1,
                    "account_id": 1,
                    "posted_date": today_iso,
                    "tx_type": "cash_out",
                    "payee": f"{special_payee} Backup",
                    "amount": -25.0,
                    "category": "dining",
                }
            ],
        },
    }
    wc_cp1252_bytes = json.dumps(list(json.dumps(wc_cp1252_obj, ensure_ascii=False).encode("cp1252")))

    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        f"""
        const {{ win, doc, httpErrors }} = await bootAppPage();
        const checks = {{}};
        const expectedBase = {json.dumps(special_payee)};

        const chk = await (await appFetch("/api/accounts", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ name: "Raw Upload Checking", account_type: "checking", owner: "person_1" }}),
        }})).json();
        await win.WC.api.refreshDashboard({{ resetDirtyForms: true }});
        await goTab(doc, "accounts");

        // 1. `#csv-mapper-dialog` with CP1252 CSV & UTF-16-LE TSV
        await win.WC.modals.openEbenezerCsvMapper({{ accountId: chk.id, csvText: "", filename: "cp1252.csv" }});
        await doc.flush();
        const mapperFileInp = doc.getElementById("csv-mapper-file");
        mapperFileInp.files = [
          new File([new Uint8Array({cp1252_csv_bytes})], "cp1252.csv", {{ type: "text/csv" }})
        ];
        mapperFileInp.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        doc.getElementById("btn-confirm-csv-import").click();
        await doc.flush();

        await win.WC.modals.openEbenezerCsvMapper({{ accountId: chk.id, csvText: "", filename: "utf16.tsv" }});
        await doc.flush();
        mapperFileInp.files = [
          new File([new Uint8Array({utf16_tsv_bytes})], "utf16.tsv", {{ type: "text/tab-separated-values" }})
        ];
        mapperFileInp.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        doc.getElementById("btn-confirm-csv-import").click();
        await doc.flush();

        // 2. `.inline-file-import-form` with broken-header CP1252 CSV -> fallback opens `#csv-mapper-dialog` -> remap -> confirm
        doc.querySelector('[data-open-dialog="import-dialog"]').click();
        await doc.flush();
        doc.getElementById("import-account").value = String(chk.id);
        doc.getElementById("import-file").files = [
          new File([new Uint8Array({broken_cp1252_csv_bytes})], "broken_cp1252.csv", {{ type: "text/csv" }})
        ];
        submitFormElement(doc.querySelector(".inline-file-import-form"));
        await doc.flush();
        checks.inlineErrorOpenedCsvMapper = doc.getElementById("csv-mapper-dialog").open === true;
        doc.getElementById("map-date-col").value = "CustomDtCol";
        doc.getElementById("map-date-col").dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        doc.getElementById("btn-confirm-csv-import").click();
        await doc.flush();

        const regAfterCsv = (await (await appFetch(`/api/transactions?account_id=${{chk.id}}`)).json()).transactions || [];
        const regPayees = regAfterCsv.map((t) => String(t.payee || ""));
        checks.csvMapperCp1252Preserved = regPayees.includes(expectedBase);
        checks.csvMapperUtf16Preserved = regPayees.includes(`${{expectedBase}} TSV`);
        checks.inlineFallbackCp1252Preserved = regPayees.includes(`${{expectedBase}} Fallback`);
        checks.csvPayeesHaveZeroReplacementChar = regPayees.every((p) => !p.includes("\\ufffd"));

        // 3. `#program-migration-dialog` with CP1252 Quicken CSV (`new_file`) -> `#archive-preview-dialog` confirm
        await goTab(doc, "settings");
        doc.getElementById("btn-settings-program-import").click();
        await doc.flush();
        doc.getElementById("program-migration-mode").value = "new_file";
        doc.getElementById("program-migration-mode").dispatchEvent(new MiniEvent("change"));
        doc.getElementById("program-migration-new-name").value = "CP1252 Quicken Household";
        doc.getElementById("program-migration-file").files = [
          new File([new Uint8Array({quicken_cp1252_bytes})], "quicken_cp1252.csv", {{ type: "text/csv" }})
        ];
        submitFormElement(doc.querySelector("#program-migration-form"));
        await doc.flush();
        doc.getElementById("btn-confirm-md-import").click();
        await doc.flush();

        const qAccts = (await (await appFetch("/api/accounts")).json()) || [];
        const qTxs = (await (await appFetch("/api/transactions")).json()).transactions || [];
        checks.quickenCp1252Preserved =
          qAccts.some((a) => a.name === "Quicken ’26 – €") &&
          qTxs.some((t) => t.payee === `${{expectedBase}} Quicken`);

        // 4. `#backup-json-import-input` with UTF-16-LE Moneydance JSON (`#archive-preview-dialog`) and CP1252 backup JSON
        const jsonImportInp = doc.getElementById("backup-json-import-input");
        jsonImportInp.files = [
          new File([new Uint8Array({md_utf16_bytes})], "md_utf16.json", {{ type: "application/json" }})
        ];
        jsonImportInp.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        doc.getElementById("btn-confirm-md-import").click();
        await doc.flush();

        const mdAccts = (await (await appFetch("/api/accounts")).json()) || [];
        const mdTxs = (await (await appFetch("/api/transactions")).json()).transactions || [];
        checks.mdUtf16Preserved =
          mdAccts.some((a) => a.name === "Euro ’26 – €") &&
          mdTxs.some((t) => t.payee === `${{expectedBase}} MD`);

        jsonImportInp.files = [
          new File([new Uint8Array({wc_cp1252_bytes})], "backup_cp1252.json", {{ type: "application/json" }})
        ];
        jsonImportInp.dispatchEvent(new MiniEvent("change"));
        for (let i = 0; i < 60 && !doc.getElementById("confirm-delete-dialog")?.open; i++) {{
          await new Promise((r) => setTimeout(r, 15));
        }}
        const confirmDlg = doc.getElementById("confirm-delete-dialog");
        if (confirmDlg?.open) {{
          confirmDlg.returnValue = "delete";
          confirmDlg.close("delete");
        }}
        await doc.flush();
        const wcAccts = (await (await appFetch("/api/accounts")).json()) || [];
        const wcTxs = (await (await appFetch("/api/transactions")).json()).transactions || [];
        checks.backupCp1252Preserved =
          wcAccts.some((a) => a.name === "Backup ’26 – €") &&
          wcTxs.some((t) => t.payee === `${{expectedBase}} Backup`);

        process.stdout.write(JSON.stringify({{ checks, httpErrors }}));
        """,
    )
    assert res["httpErrors"] == [], f"Unexpected HTTP errors: {res['httpErrors']}"
    for k, passed in res["checks"].items():
        assert passed is True, f"P1-12 check {k!r} failed: got {passed!r}"


def test_v0_7_0_opening_setup_modal_unreconciled_badge_and_account_type_reconcile_ux(
    live_gui_server: str, tmp_path: Path
):
    """
    Verifies the `v0.7.0` Opening Setup & Streamlined Reconciliation UX end-to-end:
      1. Importing an OFX statement stays non-intrusive (`#reconcile-dialog.open === false`) and
         updates the account row button to `Reconcile (N)`.
      2. `#opening-setup-dialog` (`Set opening balances…` + `Edit account` -> `#btn-open-opening-setup-from-acct`)
         hides share rows on Checking/Credit Card, shows negative-owed hint on Credit Card, shows
         `Total cost basis` on `taxable`, hides `Total cost basis` on `roth`, and anchors Day-0
         `opening_cash` + `Opening Shares` at `earliest_tx_date - 1 day` without marking downloaded
         rows reconciled.
      3. `#reconcile-dialog` removes `#reconcile-opening-date` and `#btn-reconcile-refresh-preview`,
         hides `#reconcile-investment-section` on Checking/Credit Card, shows a 1-line green check
         when OFX `<INVPOS>` share counts match, auto-opens `#reconcile-shares-accordion` pre-filled
         when OFX `<INVPOS>` detects mismatches, omits untouched `cost_basis_total`, auto-expands
         `#reconcile-opening-check-accordion` on `gap_detected`, and updates `#reconcile-planned-summary`.
    """
    yr = eastern_today().year - 1
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        f"""
        const {{ doc, win, httpErrors }} = await bootAppPage();
        const checks = {{}};

        checks.legacyControlsRemoved =
          !doc.getElementById("reconcile-opening-date") &&
          !doc.getElementById("btn-reconcile-refresh-preview");

        const cc = await (await appFetch("/api/accounts", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ name: "v070 Visa Card", account_type: "credit_card", owner: "person_1" }}),
        }})).json();
        const roth = await (await appFetch("/api/accounts", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ name: "v070 Roth IRA", account_type: "roth", owner: "person_1" }}),
        }})).json();
        const brok = await (await appFetch("/api/accounts", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ name: "v070 Taxable Brokerage", account_type: "taxable", owner: "person_1" }}),
        }})).json();

        await win.WC.api.refreshDashboard({{ resetDirtyForms: true }});
        await goTab(doc, "accounts");

        // Import OFX brokerage statement (`2025-03-01..2025-03-31`, Buy 10 VTI, <INVPOS> 110 VTI -> 100 Day-0 shares missing!)
        const ofxMar = `OFXHEADER:100
DATA:OFXSGML
VERSION:102
<OFX>
<INVSTMTMSGSRSV1><INVSTMTTRNRS><INVSTMTRS>
<DTASOF>{yr}0331160000
<INVTRANLIST>
<DTSTART>{yr}0301000000
<DTEND>{yr}0331160000
<BUYSTOCK><INVBUY><INVTRAN><FITID>v070-buy-1<DTTRADE>{yr}0315120000<MEMO>Buy VTI</INVTRAN><SECID><UNIQUEID>VTI<UNIQUEIDTYPE>TICKER</SECID><UNITS>10<UNITPRICE>220<TOTAL>-2200.00</INVBUY><BUYTYPE>BUY</BUYSTOCK>
</INVTRANLIST>
<INVPOSLIST>
<POSSTOCK><INVPOS><SECID><UNIQUEID>VTI<UNIQUEIDTYPE>TICKER</SECID><UNITS>110<UNITPRICE>225<DTPRICEASOF>{yr}0331160000</INVPOS></POSSTOCK>
</INVPOSLIST>
<INVBAL><AVAILCASH>2800.00</INVBAL>
</INVSTMTRS></INVSTMTTRNRS></INVSTMTMSGSRSV1>
<SECLISTMSGSRSV1><SECLIST><STOCKINFO><SECINFO><SECID><UNIQUEID>VTI<UNIQUEIDTYPE>TICKER</SECID><SECNAME>Vanguard Total Stock<TICKER>VTI</SECINFO></STOCKINFO></SECLIST></SECLISTMSGSRSV1>
</OFX>`;

        doc.querySelector('[data-open-dialog="import-dialog"]').click();
        await doc.flush();
        doc.getElementById("import-account").value = String(brok.id);
        doc.getElementById("import-file").files = [
          new File([ofxMar], "brok_mar.qfx", {{ type: "application/x-ofx" }})
        ];
        await submitFormElement(doc.querySelector("form.inline-file-import-form"));
        await doc.flush();

        // Import is strictly non-intrusive and renders `Reconcile (1)` on the brokerage row
        checks.importDidNotAutoOpenReconcile = doc.getElementById("reconcile-dialog").open === false;
        const brokRecBtn = doc.querySelector(`[data-reconcile-account="${{brok.id}}"]`);
        checks.reconcileBadgeShowsCount1 = brokRecBtn?.textContent.trim() === "Reconcile (1)";

        // Open `#reconcile-dialog` on `brok` BEFORE Day-0 setup -> <INVPOS> 110 vs register 10 auto-opens shares accordion!
        brokRecBtn.click();
        await doc.flush();
        const sharesAcc = doc.getElementById("reconcile-shares-accordion");
        const statusBeforeSetup = doc.getElementById("reconcile-shares-status-text")?.textContent || "";
        const prefilledVtiInp = doc.querySelector('#reconcile-positions-tbody [data-reconcile-field="target_shares"]');
        checks.ofxMismatchAutoOpensAndPrefills110 =
          sharesAcc.open === true &&
          statusBeforeSetup.includes("difference") &&
          Number(prefilledVtiInp?.value) === 110 &&
          (doc.getElementById("reconcile-planned-summary")?.textContent || "").includes("+100");
        doc.querySelector('#reconcile-dialog [data-close-dialog]').click();
        await doc.flush();

        // Switch `#reconcile-dialog` to Credit Card -> share section hidden + negative balance hint
        doc.querySelector(`[data-reconcile-account="${{cc.id}}"]`).click();
        await doc.flush();
        checks.creditCardReconcileHidesSharesAndShowsNegHint =
          doc.getElementById("reconcile-investment-section").hidden === true &&
          (doc.getElementById("reconcile-cash-label")?.textContent || "").includes("negative if owed") &&
          doc.getElementById("reconcile-opening-check-accordion").open === false;
        doc.querySelector('#reconcile-dialog [data-close-dialog]').click();
        await doc.flush();

        // Exercise `Edit` on Brokerage -> `#btn-open-opening-setup-from-acct` opens `#opening-setup-dialog`
        doc.querySelector(`[data-edit-account="${{brok.id}}"]`).click();
        await doc.flush();
        const openFromAcctBtn = doc.getElementById("btn-open-opening-setup-from-acct");
        checks.editAccountShowsOpeningSetupBtn = openFromAcctBtn && openFromAcctBtn.hidden === false;
        openFromAcctBtn.click();
        await doc.flush();
        checks.openingSetupOpenedForBrok =
          doc.getElementById("opening-setup-dialog").open === true &&
          doc.getElementById("opening-setup-account").value === String(brok.id);

        // Verify account-type switching inside `#opening-setup-dialog`: Credit Card vs Roth vs Taxable
        const osAcctSel = doc.getElementById("opening-setup-account");
        osAcctSel.value = String(cc.id);
        osAcctSel.dispatchEvent(new MiniEvent("change"));
        const ccSetupHiddenShares =
          doc.getElementById("opening-setup-positions-block").hidden === true &&
          (doc.getElementById("opening-setup-cash-label")?.textContent || "").includes("negative if owed");

        osAcctSel.value = String(roth.id);
        osAcctSel.dispatchEvent(new MiniEvent("change"));
        const rothSetupHidesBasis =
          doc.getElementById("opening-setup-positions-block").hidden === false &&
          doc.getElementById("opening-setup-basis-th").hidden === true;

        osAcctSel.value = String(brok.id);
        osAcctSel.dispatchEvent(new MiniEvent("change"));
        const taxSetupShowsBasis =
          doc.getElementById("opening-setup-positions-block").hidden === false &&
          doc.getElementById("opening-setup-basis-th").hidden === false;
        // RAAP Pass 1 regression: `#opening-setup-positions-tbody` starts blank (never pre-filling post-Day-0 BUY trades!)
        const initialSetupTickerVal =
          doc.querySelector('#opening-setup-positions-tbody [data-opening-pos-field="ticker"]')?.value || "";
        checks.openingSetupAccountTypeGating =
          ccSetupHiddenShares && rothSetupHidesBasis && taxSetupShowsBasis && initialSetupTickerVal === "";

        // Add + remove a dummy row to exercise `#btn-opening-setup-add-ticker` and `[data-remove-opening-pos]`
        doc.getElementById("btn-opening-setup-add-ticker").click();
        const rmBtn = doc.querySelector("#opening-setup-positions-tbody [data-remove-opening-pos]");
        const rowsWithExtra = doc.querySelectorAll("#opening-setup-positions-tbody [data-opening-pos-row]").length;
        rmBtn.click();
        const rowsAfterRemove = doc.querySelectorAll("#opening-setup-positions-tbody [data-opening-pos-row]").length;
        checks.openingSetupAddRemoveRow = rowsWithExtra >= 2 && rowsAfterRemove === rowsWithExtra - 1;

        // Save Day-0 setup on `brok`: $5,000 cash + 100 VTI @ $20,000 basis -> anchored on `{yr}-03-14` (`{yr}-03-15 - 1d`)!
        doc.getElementById("opening-setup-date").value = "{yr}-03-31";
        doc.getElementById("opening-setup-cash").value = "5000";
        if (doc.querySelectorAll("#opening-setup-positions-tbody [data-opening-pos-row]").length === 0) {{
          doc.getElementById("btn-opening-setup-add-ticker").click();
        }}
        const osRow = doc.querySelector("#opening-setup-positions-tbody [data-opening-pos-row]");
        osRow.querySelector('[data-opening-pos-field="ticker"]').value = "VTI";
        osRow.querySelector('[data-opening-pos-field="shares"]').value = "100";
        osRow.querySelector('[data-opening-pos-field="cost_basis_total"]').value = "20000";
        await submitFormElement(
          doc.getElementById("opening-setup-form"),
          doc.getElementById("btn-submit-opening-setup")
        );
        await doc.flush();

        // Downloaded trade from March 15 is STILL unreconciled (`Reconcile (1)`)!
        const brokRecBtnAfterSetup = doc.querySelector(`[data-reconcile-account="${{brok.id}}"]`);
        checks.openingSetupPreservesUnreconciledBadge =
          brokRecBtnAfterSetup?.textContent.trim() === "Reconcile (1)";

        // Now open `#reconcile-dialog` on `brok`: 100 Day-0 + 10 Buy == 110 <INVPOS> -> 1-line green check & closed accordion!
        brokRecBtnAfterSetup.click();
        await doc.flush();
        const statusAfterSetup = doc.getElementById("reconcile-shares-status-text")?.textContent || "";
        checks.ofxAllMatchShowsGreenCheckAndClosedAccordion =
          statusAfterSetup.includes("1 security share count matches") &&
          doc.getElementById("reconcile-shares-accordion").open === false;

        // Submit March reconcile (`$5,000 - $2,200 = $2,800` cash, `110` VTI) -> badge returns to `Reconcile`!
        doc.getElementById("reconcile-cash").value = "2800";
        doc.getElementById("reconcile-cash").dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        await submitFormElement(
          doc.querySelector("form.inline-reconcile-form"),
          doc.getElementById("btn-submit-reconcile")
        );
        await doc.flush();
        checks.badgeClearsToPlainReconcileAfterSubmit =
          doc.querySelector(`[data-reconcile-account="${{brok.id}}"]`)?.textContent.trim() === "Reconcile";

        // Open manual reconcile on `brok`, adjust VTI from 110 -> 112 WITHOUT touching cost_basis_total, verify basis omitted & increased!
        let observedRecPayload = null;
        fetchHook = async (urlStr, opts) => {{
          if (String(urlStr).endsWith(`/api/accounts/${{brok.id}}/reconcile`) && opts?.method === "POST") {{
            observedRecPayload = JSON.parse(opts.body);
          }}
        }};
        doc.querySelector(`[data-reconcile-account="${{brok.id}}"]`).click();
        await doc.flush();
        const vtiShInp = doc.querySelector('#reconcile-positions-tbody [data-reconcile-field="target_shares"]');
        vtiShInp.value = "112";
        vtiShInp.dispatchEvent(new MiniEvent("change", {{ bubbles: true }}));
        await doc.flush();
        checks.plannedSummaryShowsShareAdj =
          (doc.getElementById("reconcile-planned-summary")?.textContent || "").includes("+2 sh");
        await submitFormElement(
          doc.querySelector("form.inline-reconcile-form"),
          doc.getElementById("btn-submit-reconcile")
        );
        await doc.flush();
        fetchHook = null;

        const vtiSent = (observedRecPayload?.target_positions || []).find((p) => p.ticker === "VTI");
        const brokAfter = ((await (await appFetch("/api/accounts")).json()) || []).find((a) => a.id === brok.id);
        const vtiPosAfter = (brokAfter?.positions || []).find((p) => p.ticker === "VTI");
        checks.untouchedBasisOmittedAndMarketBasisAdded =
          Boolean(vtiSent) &&
          !("cost_basis_total" in vtiSent) &&
          Number(vtiPosAfter?.shares) === 112 &&
          Number(vtiPosAfter?.cost_basis_total) > 22200;

        // Verify hidden (`is_closed === true`) accounts are excluded from Import, CSV Mapper, and SimpleFIN dropdowns
        doc.querySelector('[data-open-dialog="import-dialog"]').click();
        await doc.flush();
        const hintBeforeClosed = doc.getElementById("import-account-hidden-hint")?.hidden === true;
        doc.getElementById("import-dialog").close();

        const closedRollover = await (await appFetch("/api/accounts", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{
            name: "Closed Old 401k",
            account_type: "traditional",
            owner: "person_1",
            is_closed: true,
          }}),
        }})).json();
        await win.WC.api.refreshDashboard({{ resetDirtyForms: true }});
        await goTab(doc, "accounts");

        // Even if the user views the hidden account in the register, opening `#import-dialog` selects an active account
        const showClosedChk = doc.getElementById("show-closed-accounts-toggle");
        showClosedChk.checked = true;
        showClosedChk.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        doc.querySelector(`[data-select-register-account="${{closedRollover.id}}"]`)?.click();
        await doc.flush();

        doc.querySelector('[data-open-dialog="import-dialog"]').click();
        await doc.flush();
        const impSel = doc.getElementById("import-account");
        const impVals = Array.from(impSel.querySelectorAll("option")).map((o) => String(o.value));
        const impHintEl = doc.getElementById("import-account-hidden-hint");
        const csvCalloutEl = doc.getElementById("import-csv-preview-callout");
        const impFileEl = doc.getElementById("import-file");
        const hiddenOnInitialOpen = csvCalloutEl?.hidden === true;
        impFileEl.files = [new File(["OFXHEADER:100"], "stmt.ofx", {{ type: "application/x-ofx" }})];
        impFileEl.dispatchEvent(new MiniEvent("change"));
        const hiddenOnOfx = csvCalloutEl?.hidden === true;
        impFileEl.files = [new File(["Date,Payee,Amount\\n2026-03-01,Test,-10"], "stmt.csv", {{ type: "text/csv" }})];
        impFileEl.dispatchEvent(new MiniEvent("change"));
        const shownOnCsv =
          csvCalloutEl?.hidden === false &&
          (doc.getElementById("import-csv-preview-hint")?.textContent || "").includes("Optional");
        checks.importCsvPreviewCalloutConditionalAndCancelCloses =
          hiddenOnInitialOpen && hiddenOnOfx && shownOnCsv;
        checks.importDropdownExcludesHiddenAccountAndShowsHint =
          hintBeforeClosed &&
          !impVals.includes(String(closedRollover.id)) &&
          impVals.includes(String(brok.id)) &&
          impVals.includes("0") &&
          String(impSel.value) !== String(closedRollover.id) &&
          String(impSel.value) !== "" &&
          impHintEl?.hidden === false &&
          (impHintEl?.textContent || "").includes("1 hidden account excluded");
        doc.getElementById("btn-cancel-import-dialog").click();
        await doc.flush();
        checks.importCancelBtnClosedDialog = doc.getElementById("import-dialog").open === false;

        await win.WC.modals.openEbenezerCsvMapper({{ accountId: closedRollover.id, csvText: "", filename: "test.csv" }});
        await doc.flush();
        const csvMapSel = doc.getElementById("csv-mapper-account");
        const csvMapVals = Array.from(csvMapSel.querySelectorAll("option")).map((o) => String(o.value));
        checks.csvMapperAndSimplefinExcludeHiddenAccount =
          !csvMapVals.includes(String(closedRollover.id)) &&
          csvMapVals.includes(String(brok.id)) &&
          String(csvMapSel.value) !== String(closedRollover.id) &&
          String(csvMapSel.value) !== "" &&
          !Array.from(doc.getElementById("simplefin-account").querySelectorAll("option"))
            .map((o) => String(o.value))
            .includes(String(closedRollover.id));
        doc.getElementById("csv-mapper-dialog").close();

        // Verify Accounts-tab entry edits hit fast `/api/accounts/register-state` (0 `/api/dashboard` calls)
        // while immediately bumping `state_revision` for external API readers, then flush `/api/dashboard` once on tab exit
        const revBeforeEdit = Number((await (await appFetch("/api/state/revision")).json()).state_revision);
        let dashboardFetchesDuringEdit = 0;
        let registerStateFetchesDuringEdit = 0;
        const origFetch = globalThis.fetch;
        globalThis.fetch = async (input, init) => {{
          const u = typeof input === "string" ? input : String(input?.url || "");
          if (u.includes("/api/dashboard")) dashboardFetchesDuringEdit += 1;
          if (u.includes("/api/accounts/register-state")) registerStateFetchesDuringEdit += 1;
          return origFetch(input, init);
        }};
        try {{
          doc.querySelector(`[data-select-register-account="${{brok.id}}"]`)?.click();
          await doc.flush();
          doc.getElementById("btn-add-register-entry").click();
          await doc.flush();
          doc.getElementById("tx-add-date").value = "2026-03-05";
          doc.getElementById("tx-add-type").value = "cash_out";
          doc.getElementById("tx-add-payee").value = "Deferred Sync Grocery Check";
          doc.getElementById("tx-add-category").value = "groceries";
          doc.getElementById("tx-add-amount").value = "-42.50";
          doc.querySelector("#transaction-add-dialog form").dispatchEvent(new MiniEvent("submit", {{ cancelable: true }}));
          await doc.flush();

          const revAfterEdit = Number((await (await origFetch(BASE_URL + "/api/state/revision")).json()).state_revision);
          const dashCountStayOnAccounts = dashboardFetchesDuringEdit;
          const regStateCountStayOnAccounts = registerStateFetchesDuringEdit;
          const txVisibleImmediately = (doc.getElementById("register-tx-tbody")?.textContent || "").includes(
            "Deferred Sync Grocery Check"
          );

          await goTab(doc, "overview");
          const dashCountAfterLeavingAccounts = dashboardFetchesDuringEdit;
          checks.accountsMutationsDeferDashboardUntilTabExit =
            revAfterEdit > revBeforeEdit &&
            dashCountStayOnAccounts === 0 &&
            regStateCountStayOnAccounts >= 1 &&
            txVisibleImmediately &&
            dashCountAfterLeavingAccounts === 1;
        }} finally {{
          globalThis.fetch = origFetch;
        }}

        process.stdout.write(JSON.stringify({{ checks, httpErrors }}));
        """,
    )
    assert res["httpErrors"] == [], f"Unexpected HTTP errors: {res['httpErrors']}"
    for k, passed in res["checks"].items():
        assert passed is True, f"v0.7.0 GUI check {k!r} failed: got {passed!r}"


def test_accounts_csv_export_capex_panel_and_bulk_combobox_oracles(
    live_gui_server: str,
    tmp_db_path: Path,
    tmp_path: Path,
):
    """
    GUI & Python oracle verification for Accounts & Modals:
      1. `#btn-register-export-csv` under `exact:<key>` drill, macro `bucket` (`essential` including
         negative credit-card `interest`, `income` including positive bank `interest` while excluding
         negative credit-card `interest`, and `capex` including active `is_retired=0` linked entries
         while excluding `is_retired=1`), and `include_closed=false` vs `true` exports exact non-zero
         row counts & dollar totals matching `ebenezer.database.list_transactions`.
      2. Chronological field order (`#capex-edit-created-date` before `#capex-edit-target-date` in
         `#capex-edit-dialog`; `#tx-add-date` before `#tx-capex-fields-panel` and ordered fields inside
         `#tx-capex-fields-panel`), conditional `#tx-capex-end-year-wrap` (`hidden` when `Repeat every == 0`,
         visible when `>= 1`), absence of `#tx-capex-max-cycles` / `#tx-add-max-cycles`, and live
         `#btn-submit-tx-dialog` `Save`-disable validation on invalid inputs.
      3. Single-box `role="combobox"` `#register-bulk-category-filter` paired with `.sr-only`
         `#register-bulk-category-select`.
    """
    import csv
    import io
    from ebenezer.config import INCOME_CATEGORY_FLOW_GROUPS
    from ebenezer.database import (
        create_account,
        create_capex_item,
        create_transaction,
        list_accounts,
        list_capex_items,
        list_category_rules,
        list_transactions,
    )
    from ebenezer.db.categories_and_payees import CANONICAL_NON_SPEND_SEED_KEYS, default_spend_tier_for_category

    now_yr = eastern_today().year
    dt_base = f"{now_yr}-02"

    open_chk = create_account("Oracle Open Checking", "checking", owner="person_1", db_path=tmp_db_path)
    open_cc = create_account("Oracle Visa Card", "credit_card", owner="person_1", db_path=tmp_db_path)
    closed_sav = create_account(
        "Oracle Closed Savings", "savings", owner="person_1", is_closed=True, db_path=tmp_db_path
    )

    create_transaction(
        account_id=open_chk["id"],
        posted_date=f"{dt_base}-03",
        tx_type="cash_out",
        payee="Market Basket Groceries",
        amount=-142.35,
        category="groceries",
        db_path=tmp_db_path,
    )
    create_transaction(
        account_id=open_chk["id"],
        posted_date=f"{dt_base}-04",
        tx_type="cash_out",
        payee="City Water Utility",
        amount=-88.15,
        category="utilities",
        db_path=tmp_db_path,
    )
    create_transaction(
        account_id=open_chk["id"],
        posted_date=f"{dt_base}-05",
        tx_type="cash_in",
        payee="Employer Direct Deposit",
        amount=4200.00,
        category="salary",
        db_path=tmp_db_path,
    )
    create_transaction(
        account_id=open_chk["id"],
        posted_date=f"{dt_base}-06",
        tx_type="cash_in",
        payee="Checking Bank Interest",
        amount=55.25,
        category="interest",
        db_path=tmp_db_path,
    )
    create_transaction(
        account_id=open_cc["id"],
        posted_date=f"{dt_base}-07",
        tx_type="cash_out",
        payee="Visa Finance Charge",
        amount=-19.40,
        category="interest",
        db_path=tmp_db_path,
    )
    active_capex_tx = create_transaction(
        account_id=open_chk["id"],
        posted_date=f"{dt_base}-10",
        tx_type="cash_out",
        payee="Active Heat Pump Install",
        amount=-12500.00,
        category="housing",
        db_path=tmp_db_path,
    )
    create_capex_item(
        name="Active Heat Pump Replacement",
        cost=-12500.00,
        start_year=now_yr,
        recurrence_years=15,
        origin_type="register_linked",
        linked_transaction_id=int(active_capex_tx["id"]),
        target_date=f"{dt_base}-10",
        is_retired=False,
        db_path=tmp_db_path,
    )
    retired_capex_tx = create_transaction(
        account_id=open_chk["id"],
        posted_date=f"{dt_base}-11",
        tx_type="cash_out",
        payee="Retired Deck Staining",
        amount=-6400.00,
        category="housing",
        db_path=tmp_db_path,
    )
    create_capex_item(
        name="Paused Deck Refinish",
        cost=-6400.00,
        start_year=now_yr,
        recurrence_years=0,
        origin_type="register_linked",
        linked_transaction_id=int(retired_capex_tx["id"]),
        target_date=f"{dt_base}-11",
        is_retired=True,
        db_path=tmp_db_path,
    )
    # Closed-account entries that must be excluded when include_closed=false
    create_transaction(
        account_id=closed_sav["id"],
        posted_date=f"{dt_base}-12",
        tx_type="cash_out",
        payee="Closed Account Groceries",
        amount=-77.00,
        category="groceries",
        db_path=tmp_db_path,
    )
    create_transaction(
        account_id=closed_sav["id"],
        posted_date=f"{dt_base}-13",
        tx_type="cash_in",
        payee="Closed Savings Interest",
        amount=31.10,
        category="interest",
        db_path=tmp_db_path,
    )

    # Compute independent ground-truth row counts & dollar totals from ebenezer.database.list_transactions
    all_db_txs = list_transactions(limit=5000, include_superseded=False, db_path=tmp_db_path)
    acct_map = {int(a["id"]): a for a in list_accounts(db_path=tmp_db_path)}
    active_linked_capex_tx_ids = {
        int(c["linked_transaction_id"])
        for c in list_capex_items(db_path=tmp_db_path)
        if c.get("linked_transaction_id") is not None and not bool(c.get("is_retired"))
    }
    rules_tier = {
        str(r["category_key"]).strip().lower(): str(r["flow_group"]).strip().lower()
        for r in list_category_rules(db_path=tmp_db_path)
    }

    open_txs = [
        t for t in all_db_txs if not bool(acct_map[int(t["account_id"])].get("is_closed"))
    ]

    def _matches_exact_cat(tx_row: dict, target_cat: str) -> bool:
        if bool(tx_row.get("is_split")):
            return any(
                sp.get("transfer_account_id") is None
                and str(sp.get("category") or "").strip().lower() == target_cat
                for sp in (tx_row.get("splits") or [])
            )
        return str(tx_row.get("category") or "").strip().lower() == target_cat

    def _is_essential_cat(ck: str) -> bool:
        return (
            bool(ck)
            and ck not in CANONICAL_NON_SPEND_SEED_KEYS
            and (rules_tier.get(ck) or default_spend_tier_for_category(ck)) == "essential"
        )

    def _matches_essential(tx_row: dict) -> bool:
        if bool(tx_row.get("is_split")):
            return any(
                sp.get("transfer_account_id") is None
                and (
                    _is_essential_cat(str(sp.get("category") or "").strip().lower())
                    or (
                        str(sp.get("category") or "").strip().lower() == "interest"
                        and float(sp.get("amount") or 0.0) < 0.0
                    )
                )
                for sp in (tx_row.get("splits") or [])
            )
        ck = str(tx_row.get("category") or "").strip().lower()
        return _is_essential_cat(ck) or (
            ck == "interest" and float(tx_row.get("amount") or 0.0) < 0.0
        )

    income_non_int = {
        ck for ck, fg in rules_tier.items() if fg in INCOME_CATEGORY_FLOW_GROUPS and ck != "interest"
    }

    def _matches_income(tx_row: dict) -> bool:
        if bool(tx_row.get("is_split")):
            return any(
                sp.get("transfer_account_id") is None
                and float(sp.get("amount") or 0.0) > 0.0
                and str(sp.get("category") or "").strip().lower()
                in (income_non_int | {"interest"})
                for sp in (tx_row.get("splits") or [])
            )
        ck = str(tx_row.get("category") or "").strip().lower()
        return ck in income_non_int or (
            ck == "interest" and float(tx_row.get("amount") or 0.0) > 0.0
        )

    def _matches_capex(tx_row: dict) -> bool:
        if int(tx_row["id"]) in active_linked_capex_tx_ids:
            return True
        if bool(tx_row.get("is_split")):
            return any(
                sp.get("transfer_account_id") is None
                and str(sp.get("category") or "").strip().lower() == "capex"
                for sp in (tx_row.get("splits") or [])
            )
        return str(tx_row.get("category") or "").strip().lower() == "capex"

    exp_exact_open = [t for t in open_txs if _matches_exact_cat(t, "groceries")]
    exp_exact_incl_closed = [t for t in all_db_txs if _matches_exact_cat(t, "groceries")]
    exp_essential_open = [t for t in open_txs if _matches_essential(t)]
    exp_income_open = [t for t in open_txs if _matches_income(t)]
    exp_capex_open = [t for t in open_txs if _matches_capex(t)]

    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        f"""
        const {{ doc, win, downloads, httpErrors }} = await bootAppPage("#accounts");
        const checks = {{}};
        const csvExports = {{}};

        // Use All date range so all seeded transactions are evaluated
        doc.querySelector('[data-register-range="all"]').click();
        await doc.flush();

        const catFilterSel = doc.getElementById("register-category-filter");
        const closedToggle = doc.getElementById("show-closed-accounts-toggle");
        checks.closedToggleDefaultFalse = closedToggle.checked === false;

        const runCsvExport = async (key) => {{
          const beforeLen = downloads.length;
          doc.getElementById("btn-register-export-csv").click();
          await doc.flush();
          if (downloads.length <= beforeLen) {{
            throw new Error("Expected CSV blob download for " + key);
          }}
          csvExports[key] = await downloads[downloads.length - 1].text();
        }};

        // 1a. exact:groceries with include_closed=false
        catFilterSel.value = "exact:groceries";
        catFilterSel.dispatchEvent(new MiniEvent("change", {{ bubbles: true }}));
        await doc.flush();
        await runCsvExport("exact_groceries_open");

        // 1b. exact:groceries with include_closed=true
        closedToggle.checked = true;
        closedToggle.dispatchEvent(new MiniEvent("change", {{ bubbles: true }}));
        await doc.flush();
        await runCsvExport("exact_groceries_incl_closed");

        // Reset show-closed back to false
        closedToggle.checked = false;
        closedToggle.dispatchEvent(new MiniEvent("change", {{ bubbles: true }}));
        await doc.flush();

        // 1c. Macro bucket: essential
        catFilterSel.value = "essential";
        catFilterSel.dispatchEvent(new MiniEvent("change", {{ bubbles: true }}));
        await doc.flush();
        await runCsvExport("bucket_essential_open");

        // 1d. Macro bucket: income (positive bank interest included, negative CC interest & closed interest excluded)
        catFilterSel.value = "income";
        catFilterSel.dispatchEvent(new MiniEvent("change", {{ bubbles: true }}));
        await doc.flush();
        await runCsvExport("bucket_income_open");

        // 1e. Macro bucket: capex (active linked included, is_retired=true excluded)
        catFilterSel.value = "capex";
        catFilterSel.dispatchEvent(new MiniEvent("change", {{ bubbles: true }}));
        await doc.flush();
        await runCsvExport("bucket_capex_open");

        // Reset filter back to all
        catFilterSel.value = "all";
        catFilterSel.dispatchEvent(new MiniEvent("change", {{ bubbles: true }}));
        await doc.flush();

        // 2. Verify chronological field order, conditional end_year wrap, max_cycles absence & live Save-disable
        const capexDlgHtml = doc.getElementById("capex-edit-dialog")?.innerHTML || "";
        const createdIdx = capexDlgHtml.indexOf('id="capex-edit-created-date"');
        const targetIdx = capexDlgHtml.indexOf('id="capex-edit-target-date"');
        checks.capexDialogSavingStartPrecedesPurchaseDate =
          createdIdx > 0 && targetIdx > createdIdx;

        doc.getElementById("btn-add-register-entry").click();
        await doc.flush();
        const txDlg = doc.getElementById("transaction-add-dialog");
        const txDlgHtml = txDlg.innerHTML || "";
        const txDateIdx = txDlgHtml.indexOf('id="tx-add-date"');
        const txPanelIdx = txDlgHtml.indexOf('id="tx-capex-fields-panel"');
        const panelHtml = doc.getElementById("tx-capex-fields-panel")?.innerHTML || "";
        const pOrder = [
          'id="tx-capex-name"',
          'id="tx-add-recurrence"',
          'id="tx-capex-end-year"',
          'id="tx-capex-funding-account"',
          'id="tx-capex-ongoing-delta"',
          'id="tx-capex-notes"',
        ].map((tok) => panelHtml.indexOf(tok));
        checks.txCapexPanelFieldOrderAndNoMaxCycles =
          txDateIdx > 0 &&
          txPanelIdx > txDateIdx &&
          pOrder.every((pos, i) => pos > 0 && (i === 0 || pos > pOrder[i - 1])) &&
          doc.getElementById("tx-capex-max-cycles") === null &&
          doc.getElementById("tx-add-max-cycles") === null &&
          doc.getElementById("capex-edit-max-cycles") === null;

        const submitBtn = doc.getElementById("btn-submit-tx-dialog");
        const amtInp = doc.getElementById("tx-add-amount");
        const dateInp = doc.getElementById("tx-add-date");
        const capexToggle = doc.getElementById("tx-is-capex-toggle");
        const recInp = doc.getElementById("tx-add-recurrence");
        const endWrap = doc.getElementById("tx-capex-end-year-wrap");
        const endInp = doc.getElementById("tx-capex-end-year");

        dateInp.value = "{now_yr}-03-15";
        amtInp.value = "";
        amtInp.dispatchEvent(new MiniEvent("input", {{ bubbles: true }}));
        const disabledWhenEmptyAmt = submitBtn.disabled === true;

        amtInp.value = "0";
        amtInp.dispatchEvent(new MiniEvent("input", {{ bubbles: true }}));
        const disabledWhenZeroCashOut = submitBtn.disabled === true;

        amtInp.value = "-850";
        amtInp.dispatchEvent(new MiniEvent("input", {{ bubbles: true }}));
        const enabledWhenValidCashOut = submitBtn.disabled === false;

        capexToggle.checked = true;
        capexToggle.dispatchEvent(new MiniEvent("change", {{ bubbles: true }}));
        const endHiddenAtZeroRepeat = endWrap.hidden === true && Number(recInp.value) === 0;

        recInp.value = "10";
        recInp.dispatchEvent(new MiniEvent("input", {{ bubbles: true }}));
        recInp.dispatchEvent(new MiniEvent("change", {{ bubbles: true }}));
        const endShownAtPositiveRepeat = endWrap.hidden === false && submitBtn.disabled === false;

        endInp.value = "{now_yr - 2}";
        endInp.dispatchEvent(new MiniEvent("input", {{ bubbles: true }}));
        const disabledWhenEndBeforePurchaseYr = submitBtn.disabled === true;

        endInp.value = "{now_yr + 20}";
        endInp.dispatchEvent(new MiniEvent("input", {{ bubbles: true }}));
        const reenabledWhenEndValid = submitBtn.disabled === false;

        recInp.value = "-1";
        recInp.dispatchEvent(new MiniEvent("input", {{ bubbles: true }}));
        const disabledWhenNegRecurrence = submitBtn.disabled === true;

        recInp.value = "0";
        recInp.dispatchEvent(new MiniEvent("input", {{ bubbles: true }}));
        recInp.dispatchEvent(new MiniEvent("change", {{ bubbles: true }}));
        const endHiddenAgainAtZero = endWrap.hidden === true && submitBtn.disabled === false;

        checks.txDialogConditionalEndYearAndLiveSaveDisable =
          disabledWhenEmptyAmt &&
          disabledWhenZeroCashOut &&
          enabledWhenValidCashOut &&
          endHiddenAtZeroRepeat &&
          endShownAtPositiveRepeat &&
          disabledWhenEndBeforePurchaseYr &&
          reenabledWhenEndValid &&
          disabledWhenNegRecurrence &&
          endHiddenAgainAtZero;

        txDlg.close();

        // 3. Single-box role="combobox" #register-bulk-category-filter
        const firstRowCb = doc.querySelector("[data-select-tx-id]");
        firstRowCb.checked = true;
        firstRowCb.dispatchEvent(new MiniEvent("change", {{ bubbles: true }}));
        await doc.flush();

        const bulkBar = doc.getElementById("register-bulk-action-bar");
        const bulkCombo = doc.getElementById("register-bulk-category-filter");
        const bulkSel = doc.getElementById("register-bulk-category-select");
        bulkCombo.dispatchEvent(new MiniEvent("focus"));
        bulkCombo.value = "Travel";
        bulkCombo.dispatchEvent(new MiniEvent("input", {{ bubbles: true }}));
        const listbox = doc.getElementById("register-bulk-category-listbox");
        const travelOpt = listbox?.querySelector('[data-cat-val="travel"]');
        if (travelOpt) travelOpt.click();
        await doc.flush();

        checks.singleBoxBulkCategoryComboboxWired =
          bulkBar.hidden === false &&
          bulkCombo?.getAttribute("role") === "combobox" &&
          bulkCombo?.getAttribute("data-single-cat-combobox") === "true" &&
          bulkSel?.classList.contains("sr-only") === true &&
          bulkSel?.value === "travel";

        doc.getElementById("btn-register-bulk-clear").click();
        await doc.flush();

        process.stdout.write(JSON.stringify({{ checks, csvExports, httpErrors }}));
        """,
    )
    assert res["httpErrors"] == [], f"Unexpected HTTP errors: {res['httpErrors']}"
    for k, passed in res["checks"].items():
        assert passed is True, f"Accounts oracle check {k!r} failed: got {passed!r}"

    def _parse_csv_rows(raw_csv: str):
        return list(csv.DictReader(io.StringIO(raw_csv)))

    oracle_cases = [
        ("exact_groceries_open", exp_exact_open),
        ("exact_groceries_incl_closed", exp_exact_incl_closed),
        ("bucket_essential_open", exp_essential_open),
        ("bucket_income_open", exp_income_open),
        ("bucket_capex_open", exp_capex_open),
    ]
    for export_key, expected_list in oracle_cases:
        rows = _parse_csv_rows(res["csvExports"][export_key])
        assert len(expected_list) >= 1, f"{export_key}: oracle expected non-zero rows"
        expected_csv_row_count = sum(
            len(t["splits"]) if (t.get("is_split") and t.get("splits")) else 1
            for t in expected_list
        )
        assert len(rows) == expected_csv_row_count, (
            f"{export_key}: CSV row count {len(rows)} != split-expanded oracle {expected_csv_row_count}"
        )
        csv_total = sum(float(r["Amount"]) for r in rows)
        oracle_total = sum(float(t["amount"]) for t in expected_list)
        assert csv_total == pytest.approx(oracle_total, abs=0.005), (
            f"{export_key}: CSV dollar sum {csv_total:.2f} != oracle {oracle_total:.2f}"
        )
    # Explicit sanity checks on P1-3 / P1-4 boundary exclusions
    income_payees = {r["Payee"] for r in _parse_csv_rows(res["csvExports"]["bucket_income_open"])}
    assert "Checking Bank Interest" in income_payees
    assert "Visa Finance Charge" not in income_payees
    assert "Closed Savings Interest" not in income_payees

    capex_payees = {r["Payee"] for r in _parse_csv_rows(res["csvExports"]["bucket_capex_open"])}
    assert "Active Heat Pump Install" in capex_payees
    assert "Retired Deck Staining" not in capex_payees


def test_raap_pass1_client_interest_split_parity_and_retofcap_windfall_candidate_guard(
    live_gui_server: str,
    tmp_db_path: Path,
    tmp_path: Path,
):
    """
    RAAP Pass 1 GUI regression test (`P1-4` & `B-Acct-2`):
      1. Split mortgage payment with a negative `interest` leg renders `.split-match-note`
         (`Matched split: Interest`) under `essential`, and client-side `filterTransactionsClientSide`
         matches negative `interest` under `essential` while excluding it from `income`.
      2. Due windfall Big Purchase (`cost > 0`) excludes OFX `<RETOFCAP>` security rows
         (`tx_type='cash_in', ticker='VTI', shares_delta=0`) from `data-due-capex-tx-select`.
    """
    from datetime import timedelta
    from ebenezer.database import (
        bump_state_revision,
        create_account,
        create_capex_item,
        create_transaction,
        get_db_connection,
    )

    today_dt = eastern_today()
    dt_str = (today_dt - timedelta(days=4)).isoformat()

    chk = create_account("Mortgage Checking", "checking", owner="person_1", db_path=tmp_db_path)
    loan = create_account("Home Mortgage", "loan", owner="person_1", db_path=tmp_db_path)
    tax = create_account("Taxable Brokerage", "taxable", owner="person_1", db_path=tmp_db_path)

    # Split mortgage payment: paired principal transfer + negative `interest` expense leg
    create_transaction(
        account_id=chk["id"],
        posted_date=dt_str,
        tx_type="cash_out",
        payee="First National Mortgage",
        amount=-2_200.0,
        splits=[
            {"category": "transfer", "transfer_account_id": loan["id"], "amount": -1_000.0},
            {"category": "interest", "amount": -1_200.0, "memo": "Monthly loan interest"},
        ],
        db_path=tmp_db_path,
    )
    # Unsplit negative credit-card/margin interest charge vs positive bank interest
    create_transaction(
        account_id=chk["id"],
        posted_date=dt_str,
        tx_type="cash_out",
        payee="Overdraft Interest Fee",
        amount=-18.50,
        category="interest",
        db_path=tmp_db_path,
    )
    create_transaction(
        account_id=chk["id"],
        posted_date=dt_str,
        tx_type="cash_in",
        payee="High-Yield Interest Credit",
        amount=42.00,
        category="interest",
        db_path=tmp_db_path,
    )

    # Security-tagged cash_out (`ticker='VTI', shares_delta=0`, matching ingested corporate/ADR/RETOFCAP rows)
    ticker_tagged_out_tx = create_transaction(
        account_id=tax["id"],
        posted_date=dt_str,
        tx_type="cash_out",
        payee="VTI ADR Custody Charge",
        amount=-14_900.0,
        category="investment",
        shares_delta=0.0,
        db_path=tmp_db_path,
    )
    with get_db_connection(db_path=tmp_db_path, write=True) as conn:
        conn.execute(
            "UPDATE transactions SET ticker = 'VTI' WHERE id = ?",
            (int(ticker_tagged_out_tx["id"]),),
        )
        bump_state_revision("seed_ticker_tagged_cash_row", conn=conn)
    real_outflow_tx = create_transaction(
        account_id=chk["id"],
        posted_date=dt_str,
        tx_type="cash_out",
        payee="Kitchen Remodel Contractor",
        amount=-15_000.0,
        category="housing",
        db_path=tmp_db_path,
    )
    due_out_cap = create_capex_item(
        name="Kitchen Remodel Due",
        origin_type="planned_future",
        cost=-15_000.0,
        start_year=today_dt.year,
        target_date=dt_str,
        funding_account_id=chk["id"],
        db_path=tmp_db_path,
    )

    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        f"""
        const {{ doc, win, httpErrors }} = await bootAppPage("#accounts");
        const checks = {{}};

        const catFilterSel = doc.getElementById("register-category-filter");
        catFilterSel.value = "essential";
        catFilterSel.dispatchEvent(new MiniEvent("change", {{ bubbles: true }}));
        await doc.flush();

        const tbodyHtmlEss = doc.getElementById("register-tx-tbody")?.innerHTML || "";
        const splitNoteTexts = [...doc.querySelectorAll("#register-tx-tbody .split-match-note")].map(
          (el) => el.textContent || ""
        );
        const st = win.WC.state.payload;
        const allAccts = st.widgets.account_registers.accounts;
        const rawTxs = st.widgets.account_registers.transactions;
        const clientEss = win.WC.accounts.filterTransactionsClientSide(rawTxs, allAccts, st);

        checks.essentialMatchesSplitAndUnsplitNegativeInterest =
          tbodyHtmlEss.includes("First National Mortgage") &&
          splitNoteTexts.some((txt) => txt.includes("Matched split:") && txt.includes("Interest")) &&
          clientEss.some((t) => t.payee === "First National Mortgage") &&
          clientEss.some((t) => t.payee === "Overdraft Interest Fee") &&
          !clientEss.some((t) => t.payee === "High-Yield Interest Credit");

        catFilterSel.value = "income";
        catFilterSel.dispatchEvent(new MiniEvent("change", {{ bubbles: true }}));
        await doc.flush();
        const clientInc = win.WC.accounts.filterTransactionsClientSide(rawTxs, allAccts, st);
        checks.incomeExcludesNegativeInterestClientSide =
          clientInc.some((t) => t.payee === "High-Yield Interest Credit") &&
          !clientInc.some((t) => t.payee === "Overdraft Interest Fee") &&
          !clientInc.some((t) => t.payee === "First National Mortgage");

        catFilterSel.value = "all";
        catFilterSel.dispatchEvent(new MiniEvent("change", {{ bubbles: true }}));
        await doc.flush();

        const dueSelect = [...doc.querySelectorAll("select[data-due-capex-tx-select]")].find(
          (el) => String(el.getAttribute("data-due-capex-tx-select")) === "{due_out_cap["id"]}"
        ) || null;
        const dueOptIds = dueSelect
          ? [...dueSelect.querySelectorAll("option")].map((o) => Number(o.value))
          : [];
        checks.dueCandidateExcludesTickerTaggedRow =
          dueSelect !== null &&
          dueOptIds.includes({real_outflow_tx["id"]}) &&
          !dueOptIds.includes({ticker_tagged_out_tx["id"]});

        process.stdout.write(JSON.stringify({{ checks, httpErrors }}));
        """,
    )
    assert res["httpErrors"] == [], f"Unexpected HTTP errors: {res['httpErrors']}"
    for k, passed in res["checks"].items():
        assert passed is True, f"RAAP Pass 1 GUI check {k!r} failed: got {passed!r}"


def test_paired_transfer_directional_payee_and_zero_duplicate_counterpart(
    live_gui_server: str, tmp_path: Path
):
    """
    Verifies paired transfers never duplicate `counterpart_account_name`:
      1. Quicken/Moneydance default transfer payee (`"Transfer — Etrd Joint 6998"`) renders
         `"Transfer to Etrd Joint 6998"` on the outflow leg and `"Transfer from Beneficiary IRA"`
         on the inflow leg with zero repeated account name.
      2. Custom transfer description (`"2026 RMD Distribution"`) renders directional arrow
         `"2026 RMD Distribution · → Etrd Joint 6998"` (outflow) and
         `"2026 RMD Distribution · ← Beneficiary IRA"` (inflow).
    """
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, httpErrors } = await bootAppPage("#accounts");
        await goTab(doc, "accounts");

        const benResp = await appFetch("/api/accounts", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            name: "Beneficiary IRA",
            account_type: "traditional",
            owner: "person_1",
          }),
        });
        if (!benResp.ok) throw new Error("benResp failed: " + (await benResp.text()));
        const benAcct = await benResp.json();

        const chkResp = await appFetch("/api/accounts", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            name: "Etrd Joint 6998",
            account_type: "checking",
            owner: "joint",
          }),
        });
        if (!chkResp.ok) throw new Error("chkResp failed: " + (await chkResp.text()));
        const chkAcct = await chkResp.json();

        const todayIso = win.WC.fmt.todayIsoLocal();
        await appFetch("/api/transactions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            account_id: benAcct.id,
            posted_date: todayIso,
            tx_type: "opening_cash",
            amount: 50000,
          }),
        });

        const rDef = await appFetch("/api/transactions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            account_id: benAcct.id,
            posted_date: todayIso,
            tx_type: "transfer",
            payee: "Transfer — Etrd Joint 6998",
            amount: -5000,
            transfer_account_id: chkAcct.id,
          }),
        });
        if (!rDef.ok) throw new Error("rDef failed: " + (await rDef.text()));
        const xferDefault = await rDef.json();

        const rCus = await appFetch("/api/transactions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            account_id: benAcct.id,
            posted_date: todayIso,
            tx_type: "transfer",
            payee: "2026 RMD Distribution",
            amount: -2500,
            category: "rmd",
            transfer_account_id: chkAcct.id,
          }),
        });
        if (!rCus.ok) throw new Error("rCus failed: " + (await rCus.text()));
        const xferCustom = await rCus.json();

        doc.getElementById("btn-refresh-now").click();
        await doc.flush();

        // Filter register to Beneficiary IRA (outflow legs)
        const acctSel = doc.getElementById("register-account-filter");
        acctSel.value = String(benAcct.id);
        acctSel.dispatchEvent(new MiniEvent("change", { bubbles: true }));
        await doc.flush();

        const outDefaultRow = doc.querySelector(`#register-tx-tbody tr[data-tx-row-id="${xferDefault.id}"]`);
        const outDefaultText = outDefaultRow ? outDefaultRow.textContent : "";
        const outCustomRow = doc.querySelector(`#register-tx-tbody tr[data-tx-row-id="${xferCustom.id}"]`);
        const outCustomText = outCustomRow ? outCustomRow.textContent : "";

        // Filter register to Etrd Joint 6998 (inflow mirror legs)
        acctSel.value = String(chkAcct.id);
        acctSel.dispatchEvent(new MiniEvent("change", { bubbles: true }));
        await doc.flush();

        const inDefaultRow = doc.querySelector(
          `#register-tx-tbody tr[data-tx-row-id="${xferDefault.transfer_tx_id}"]`
        );
        const inDefaultText = inDefaultRow ? inDefaultRow.textContent : "";
        const inCustomRow = doc.querySelector(
          `#register-tx-tbody tr[data-tx-row-id="${xferCustom.transfer_tx_id}"]`
        );
        const inCustomText = inCustomRow ? inCustomRow.textContent : "";

        process.stdout.write(JSON.stringify({
          outDefaultText,
          outCustomText,
          inDefaultText,
          inCustomText,
          httpErrors,
        }));
        """,
    )
    assert res["httpErrors"] == []
    assert "Transfer to Etrd Joint 6998" in res["outDefaultText"]
    assert res["outDefaultText"].count("Etrd Joint 6998") == 1
    assert "↔" not in res["outDefaultText"]

    assert "Transfer from Beneficiary IRA" in res["inDefaultText"]
    assert res["inDefaultText"].count("Beneficiary IRA") == 1
    assert "Etrd Joint 6998" not in res["inDefaultText"]
    assert "↔" not in res["inDefaultText"]

    assert "2026 RMD Distribution" in res["outCustomText"]
    assert "→ Etrd Joint 6998" in res["outCustomText"]
    assert res["outCustomText"].count("Etrd Joint 6998") == 1

    assert "2026 RMD Distribution" in res["inCustomText"]
    assert "← Beneficiary IRA" in res["inCustomText"]
    assert res["inCustomText"].count("Beneficiary IRA") == 1


def test_add_entry_charge_credit_direction_toggle_plus_minus_and_amount_enter_submit(
    live_gui_server: str, tmp_path: Path
):
    """
    Verifies friction-free Charge vs. Credit entry and Amount Enter-to-Save in `#transaction-add-dialog`:
      1. Default state highlights `− Charge` (`cash_out`); typing `+55` (`keydown` `+` then `55`) flips to
         `+ Credit` (`cash_in`) with default `Refund / credit` (`other_inflow`), and pressing plain `Enter`
         in `#tx-add-amount` submits and saves `+$55.00`.
      2. Pasting `+$72.40` while on `cash_out` strips `+$`, flips to `cash_in`, and saves `+$72.40` via `Enter`.
      3. Clicking `+ Credit` then typing `-` (`-55`) flips back to `− Charge` (`cash_out`), resets auto
         category to `essential`, and saves `-$55.00` via `Enter` on `#tx-add-amount`.
      4. Plain `Enter` on `#tx-add-amount` does NOT submit when `#btn-submit-tx-dialog` is disabled (empty/zero
         amount or unbalanced splits) or during IME composition (`keyCode === 229`).
      5. Editing a `-$55.00` charge pre-fills unsigned `55` with `− Charge` active; clicking `+ Credit` and
         pressing `Enter` in `#tx-add-amount` updates the entry to `+$55.00` (`cash_in`).
      6. `transfer` hides `#tx-cash-direction-toggle` and leaves `-` keystrokes untouched.
    """
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, httpErrors } = await bootAppPage("#accounts");
        const checks = {};

        const cardResp = await appFetch("/api/accounts", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: "Rewards Visa", account_type: "credit_card", owner: "person_1" }),
        });
        const card = await cardResp.json();
        await win.WC.api.refreshDashboard({ resetDirtyForms: true });
        await doc.flush();

        const openForCard = async () => {
          win.WC.ui.openAppDialog("transaction-add-dialog", { account_id: String(card.id) });
          await doc.flush();
        };

        // 1. Default `− Charge` + disabled Enter guard + IME Enter guard + `+55` -> `+ Credit` + plain Enter save
        await openForCard();
        const dlg = doc.getElementById("transaction-add-dialog");
        const amtInp = doc.getElementById("tx-add-amount");
        const typeSel = doc.getElementById("tx-add-type");
        const catSel = doc.getElementById("tx-add-category");
        const outBtn = doc.getElementById("btn-tx-dir-out");
        const inBtn = doc.getElementById("btn-tx-dir-in");
        const dirWrap = doc.getElementById("tx-cash-direction-toggle");

        checks.defaultIsCharge =
          typeSel.value === "cash_out" &&
          dirWrap.hidden === false &&
          outBtn.getAttribute("tabindex") === "-1" &&
          inBtn.getAttribute("tabindex") === "-1" &&
          outBtn.classList.contains("is-active") &&
          outBtn.getAttribute("aria-pressed") === "true" &&
          inBtn.getAttribute("aria-pressed") === "false";

        // Sequential keyboard Tab order inside `#transaction-add-dialog` moves directly from Description to Amount ($)
        const tabbableInDlg = Array.from(
          dlg.querySelectorAll("button, input, select, textarea")
        ).filter((el) => {
          if (el.disabled || el.hidden || el.closest("[hidden]")) return false;
          const t = String(el.type || "").toLowerCase();
          if (t === "hidden") return false;
          return Number(el.getAttribute("tabindex") ?? "0") >= 0;
        });
        const payeeTabIdx = tabbableInDlg.indexOf(doc.getElementById("tx-add-payee"));
        checks.tabMovesDirectlyFromPayeeToAmount =
          payeeTabIdx >= 0 &&
          tabbableInDlg[payeeTabIdx + 1] === amtInp &&
          !tabbableInDlg.includes(outBtn) &&
          !tabbableInDlg.includes(inBtn);

        doc.getElementById("tx-add-payee").value = "Store Return Credit";
        const emptyEnter = new MiniEvent("keydown", { bubbles: true, cancelable: true });
        emptyEnter.key = "Enter";
        amtInp.dispatchEvent(emptyEnter);
        await doc.flush();
        checks.disabledAmountEnterDoesNotSubmit = dlg.open === true;

        const plusKey = new MiniEvent("keydown", { bubbles: true, cancelable: true });
        plusKey.key = "+";
        amtInp.dispatchEvent(plusKey);
        amtInp.value = "55";
        amtInp.dispatchEvent(new MiniEvent("input", { bubbles: true }));
        await doc.flush();

        checks.plusKeyFlippedToCredit =
          plusKey.defaultPrevented === true &&
          typeSel.value === "cash_in" &&
          catSel.value === "other_inflow" &&
          inBtn.classList.contains("is-active") &&
          inBtn.getAttribute("aria-pressed") === "true" &&
          outBtn.getAttribute("aria-pressed") === "false";

        const imeEnter = new MiniEvent("keydown", { bubbles: true, cancelable: true });
        imeEnter.key = "Enter";
        imeEnter.keyCode = 229;
        amtInp.dispatchEvent(imeEnter);
        await doc.flush();
        checks.imeEnterOnAmountBlocked = dlg.open === true;

        const saveEnter1 = new MiniEvent("keydown", { bubbles: true, cancelable: true });
        saveEnter1.key = "Enter";
        amtInp.dispatchEvent(saveEnter1);
        await doc.flush();
        checks.enterOnAmountSavedCredit = dlg.open === false;

        // 2. Paste `+$72.40` while on `cash_out` -> flips to `cash_in` and saves `+$72.40`
        await openForCard();
        doc.getElementById("tx-add-payee").value = "Statement Cashback";
        const pasteEv = new MiniEvent("paste", { bubbles: true, cancelable: true });
        pasteEv.clipboardData = { getData: () => "+$72.40" };
        amtInp.dispatchEvent(pasteEv);
        await doc.flush();
        checks.pastePlusFlippedToCredit =
          pasteEv.defaultPrevented === true &&
          amtInp.value === "72.40" &&
          typeSel.value === "cash_in";
        const saveEnter2 = new MiniEvent("keydown", { bubbles: true, cancelable: true });
        saveEnter2.key = "Enter";
        amtInp.dispatchEvent(saveEnter2);
        await doc.flush();

        // 3. Click `+ Credit`, then press `-` (`-55`) -> flips back to `− Charge` (`cash_out`) & saves `-$55.00`
        await openForCard();
        doc.getElementById("tx-add-payee").value = "Hardware Store Charge";
        inBtn.click();
        await doc.flush();
        const clickedInOk = typeSel.value === "cash_in" && catSel.value === "other_inflow";
        const minusKey = new MiniEvent("keydown", { bubbles: true, cancelable: true });
        minusKey.key = "-";
        amtInp.dispatchEvent(minusKey);
        amtInp.value = "55";
        amtInp.dispatchEvent(new MiniEvent("input", { bubbles: true }));
        await doc.flush();
        checks.minusKeyFlippedBackToCharge =
          clickedInOk &&
          minusKey.defaultPrevented === true &&
          typeSel.value === "cash_out" &&
          catSel.value === "essential" &&
          outBtn.classList.contains("is-active");

        // Unbalanced split blocks Enter submit on `#tx-add-amount`
        const splitChk = doc.getElementById("tx-is-split-toggle");
        splitChk.checked = true;
        splitChk.dispatchEvent(new MiniEvent("change", { bubbles: true }));
        await doc.flush();
        const unbalancedEnter = new MiniEvent("keydown", { bubbles: true, cancelable: true });
        unbalancedEnter.key = "Enter";
        amtInp.dispatchEvent(unbalancedEnter);
        await doc.flush();
        checks.unbalancedSplitBlocksAmountEnter = dlg.open === true;
        splitChk.checked = false;
        splitChk.dispatchEvent(new MiniEvent("change", { bubbles: true }));
        await doc.flush();

        // `transfer` hides direction toggle and does not intercept `-`
        typeSel.value = "transfer";
        typeSel.dispatchEvent(new MiniEvent("change", { bubbles: true }));
        await doc.flush();
        const xferMinus = new MiniEvent("keydown", { bubbles: true, cancelable: true });
        xferMinus.key = "-";
        amtInp.dispatchEvent(xferMinus);
        checks.transferHidesDirToggleAndAllowsMinus =
          dirWrap.hidden === true && xferMinus.defaultPrevented === false;

        outBtn.click();
        typeSel.value = "cash_out";
        typeSel.dispatchEvent(new MiniEvent("change", { bubbles: true }));
        catSel.value = "shopping";
        catSel.dispatchEvent(new MiniEvent("change", { bubbles: true }));
        await doc.flush();
        const saveEnter3 = new MiniEvent("keydown", { bubbles: true, cancelable: true });
        saveEnter3.key = "Enter";
        amtInp.dispatchEvent(saveEnter3);
        await doc.flush();

        const txListResp1 = await (await appFetch(`/api/transactions?account_id=${card.id}`)).json();
        const txs1 = txListResp1.transactions || [];
        const returnTx = txs1.find((t) => t.payee === "Store Return Credit");
        const cashbackTx = txs1.find((t) => t.payee === "Statement Cashback");
        const chargeTx = txs1.find((t) => t.payee === "Hardware Store Charge");

        checks.savedAmountsExact =
          Number(returnTx?.amount) === 55 &&
          returnTx?.tx_type === "cash_in" &&
          Number(cashbackTx?.amount) === 72.4 &&
          cashbackTx?.tx_type === "cash_in" &&
          Number(chargeTx?.amount) === -55 &&
          chargeTx?.tx_type === "cash_out";

        // 5. Edit existing `-$55.00` charge -> unsigned `"55"` shown -> click `+ Credit` + Enter -> `+$55.00`
        win.WC.accounts.openEditTransactionModalById(chargeTx.id);
        await doc.flush();
        checks.editChargeShowsUnsignedMagnitude =
          dlg.open === true &&
          amtInp.value === "55" &&
          typeSel.value === "cash_out" &&
          outBtn.classList.contains("is-active");
        inBtn.click();
        await doc.flush();
        const saveEnterEdit = new MiniEvent("keydown", { bubbles: true, cancelable: true });
        saveEnterEdit.key = "Enter";
        amtInp.dispatchEvent(saveEnterEdit);
        await doc.flush();

        const txListResp2 = await (await appFetch(`/api/transactions?account_id=${card.id}`)).json();
        const chargeFlipped = (txListResp2.transactions || []).find((t) => t.id === chargeTx.id);
        checks.editedChargeFlippedToCredit =
          dlg.open === false &&
          Number(chargeFlipped?.amount) === 55 &&
          chargeFlipped?.tx_type === "cash_in";

        // 6. Edit entry & move to a different account (unchecking inherited `reconciled` on destination account,
        //    restoring stashed security tx_type across mixed account types, and locking split mirror legs)
        const chkResp = await appFetch("/api/accounts", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: "Household Checking", account_type: "checking", owner: "person_1" }),
        });
        const chkAcct = await chkResp.json();
        const brokAResp = await appFetch("/api/accounts", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: "Taxable Brokerage A", account_type: "taxable", owner: "person_1" }),
        });
        const brokA = await brokAResp.json();
        const brokBResp = await appFetch("/api/accounts", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: "Roth IRA B", account_type: "roth", owner: "person_1" }),
        });
        const brokB = await brokBResp.json();

        await appFetch(`/api/transactions/${chargeTx.id}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ reconciled: true }),
        });
        const buyResp = await appFetch("/api/transactions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            account_id: brokA.id,
            posted_date: "2026-06-10",
            tx_type: "buy",
            payee: "Buy VTI",
            ticker: "VTI",
            shares_delta: 4,
            price_per_share: 250,
            fee: 0,
          }),
        });
        const buyTx = await buyResp.json();
        await win.WC.api.refreshDashboard({ resetDirtyForms: true });
        await win.WC.accounts.fetchFilteredRegisterTransactions();
        await doc.flush();

        const acctSel = doc.getElementById("tx-add-account");
        const recChk = doc.getElementById("tx-add-reconciled");
        win.WC.accounts.openEditTransactionModalById(chargeTx.id);
        await doc.flush();
        const editAcctInitiallyEnabled = acctSel.disabled === false && recChk.checked === true;
        acctSel.value = String(chkAcct.id);
        acctSel.dispatchEvent(new MiniEvent("change", { bubbles: true }));
        await doc.flush();
        const recUncheckedOnDifferentAcct = recChk.checked === false;
        acctSel.value = String(card.id);
        acctSel.dispatchEvent(new MiniEvent("change", { bubbles: true }));
        await doc.flush();
        const recRestoredOnOrigAcct = recChk.checked === true;
        acctSel.value = String(chkAcct.id);
        acctSel.dispatchEvent(new MiniEvent("change", { bubbles: true }));
        await doc.flush();

        const moveSaveEnter = new MiniEvent("keydown", { bubbles: true, cancelable: true });
        moveSaveEnter.key = "Enter";
        amtInp.dispatchEvent(moveSaveEnter);
        await doc.flush();

        const oldCardTxs = ((await (await appFetch(`/api/transactions?account_id=${card.id}`)).json()).transactions) || [];
        const newChkTxs = ((await (await appFetch(`/api/transactions?account_id=${chkAcct.id}`)).json()).transactions) || [];
        const movedInChk = newChkTxs.find((t) => t.id === chargeTx.id);
        checks.editDialogMovesTransactionAcrossAccounts =
          editAcctInitiallyEnabled &&
          recUncheckedOnDifferentAcct &&
          recRestoredOnOrigAcct &&
          dlg.open === false &&
          !oldCardTxs.some((t) => t.id === chargeTx.id) &&
          Boolean(movedInChk) &&
          Number(movedInChk?.account_id) === Number(chkAcct.id) &&
          movedInChk?.reconciled === false;

        // Arrowing a security trade past a non-investment account onto another investment account restores `buy`
        await win.WC.api.refreshDashboard({ resetDirtyForms: true });
        await win.WC.accounts.fetchFilteredRegisterTransactions();
        await doc.flush();
        win.WC.accounts.openEditTransactionModalById(buyTx.id);
        await doc.flush();
        acctSel.value = String(chkAcct.id);
        acctSel.dispatchEvent(new MiniEvent("change", { bubbles: true }));
        await doc.flush();
        const downgradedOnChecking = typeSel.value === "cash_out";
        acctSel.value = String(brokB.id);
        acctSel.dispatchEvent(new MiniEvent("change", { bubbles: true }));
        await doc.flush();
        checks.stashedSecurityTypeRestoredAcrossAccountSwitch =
          downgradedOnChecking &&
          typeSel.value === "buy" &&
          doc.getElementById("tx-add-ticker").value === "VTI";
        dlg.close();

        process.stdout.write(JSON.stringify({ checks, httpErrors }));
        """,
    )
    assert res["httpErrors"] == []
    for key, val in res["checks"].items():
        assert val is True, f"Failed check {key}: {res['checks']}"


def test_reconcile_modal_split_shipments_category_picker_plain_english_labels_and_prior_reconciled_guard(
    live_gui_server: str, tmp_path: Path
):
    """
    End-to-end GUI regression test for the Venture X credit-card reconcile workflow:
      1. Prior `reconciled = 1` card history (with `last_reconciled_date == ''` and zero `opening_cash`)
         does NOT backdate `Opening Cash Balance (Reconciled)` to `min_tx_date - 1 day`; out-of-balance
         copy in `#reconcile-planned-summary` states `Account is out of balance by ... (register ... vs. statement ...)`.
      2. `New on Statement` renders `select[data-reconcile-dl-category]` on downloaded split shipments;
         `Cancel` leaves SQLite categories untouched.
      3. `Not in Download` renders plain-English `Keep pending` and `Remove from register` (zero `Supersede`
         option label), and selecting `Remove from register` on the combined manual placeholder brings the
         register into exact balance with the split shipments while persisting all chosen categories atomically.
    """
    yr = eastern_today().year - 1
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        f"""
        const {{ doc, win, httpErrors }} = await bootAppPage();
        const checks = {{}};

        const card = await (await appFetch("/api/accounts", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ name: "Venture X Card", account_type: "credit_card", owner: "person_1" }}),
        }})).json();

        // Prior May..Nov transactions marked reconciled inline (last_reconciled_date stays '')
        const mayTx = await (await appFetch("/api/transactions", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{
            account_id: card.id,
            posted_date: "{yr}-05-15",
            payee: "Spring Flight",
            amount: -480.00,
            category: "travel",
          }}),
        }})).json();
        const novPay = await (await appFetch("/api/transactions", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{
            account_id: card.id,
            posted_date: "{yr}-11-14",
            tx_type: "cash_in",
            payee: "Nov Autopay",
            amount: 480.00,
            category: "transfer",
          }}),
        }})).json();
        await appFetch(`/api/transactions/${{mayTx.id}}?inline=1`, {{
          method: "PATCH",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ reconciled: true, expected_version: mayTx.version }}),
        }});
        await appFetch(`/api/transactions/${{novPay.id}}?inline=1`, {{
          method: "PATCH",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ reconciled: true, expected_version: novPay.version }}),
        }});

        // Single manual online order near statement end (-$120.53 on Dec 11 -> defaults to Keep pending)
        const manualOrder = await (await appFetch("/api/transactions", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{
            account_id: card.id,
            posted_date: "{yr}-12-11",
            payee: "Amazon Combined Order",
            amount: -120.53,
            category: "shopping",
          }}),
        }})).json();

        // Import QFX statement (Nov 15..Dec 13) where Amazon split into 2 shipments (-$45.23 and -$75.30 = -$120.53), BALAMT = -201.06 first to check mismatch copy
        const qfxMismatch = `OFXHEADER:100
<OFX><CREDITCARDMSGSRSV1><CCSTMTTRNRS><CCSTMTRS>
<BANKTRANLIST><DTSTART>{yr}1115000000<DTEND>{yr}1213235959
<STMTTRN><TRNTYPE>DEBIT<DTPOSTED>{yr}1212120000<TRNAMT>-45.23<FITID>VX-SHP-1<NAME>AMZN MKTP SHIPMENT 1</STMTTRN>
<STMTTRN><TRNTYPE>DEBIT<DTPOSTED>{yr}1213120000<TRNAMT>-75.30<FITID>VX-SHP-2<NAME>AMZN MKTP SHIPMENT 2</STMTTRN>
</BANKTRANLIST>
<LEDGERBAL><BALAMT>-201.06<DTASOF>{yr}1213235959</LEDGERBAL>
</CCSTMTRS></CCSTMTTRNRS></CREDITCARDMSGSRSV1></OFX>`;

        await win.WC.api.refreshDashboard({{ resetDirtyForms: true }});
        await goTab(doc, "accounts");
        doc.querySelector('[data-open-dialog="import-dialog"]').click();
        await doc.flush();
        doc.getElementById("import-account").value = String(card.id);
        doc.getElementById("import-file").files = [
          new File([qfxMismatch], "venture_x_dec.qfx", {{ type: "application/x-ofx" }})
        ];
        await submitFormElement(doc.querySelector("form.inline-file-import-form"));
        await doc.flush();

        // Open Reconcile on Venture X: verify zero 05-14 Opening Cash backdate & clear out-of-balance copy
        doc.querySelector(`[data-reconcile-account="${{card.id}}"]`).click();
        await doc.flush();
        const summaryMismatch = doc.getElementById("reconcile-planned-summary")?.textContent || "";
        checks.noFalseMay14OpeningBackdateAndClearOutOfBalanceCopy =
          !summaryMismatch.includes("{yr}-05-14") &&
          !summaryMismatch.includes("Opening Cash Balance") &&
          summaryMismatch.includes("Account is out of balance by -$80.53") &&
          summaryMismatch.includes("register -$120.53 vs. statement -$201.06");

        // Verify plain-English Not in Download options & editable New on Statement category dropdowns
        const ueSel = doc.querySelector(`select[data-reconcile-ue-action="${{manualOrder.id}}"]`);
        const ueOptLabels = Array.from(ueSel?.querySelectorAll("option") || []).map((o) => o.textContent.trim());
        checks.plainEnglishNotInDownloadLabels =
          ueOptLabels.includes("Keep pending") &&
          ueOptLabels.includes("Remove from register") &&
          !ueOptLabels.includes("Supersede");

        const dlCatSels = Array.from(doc.querySelectorAll("select[data-reconcile-dl-category]"));
        checks.twoDownloadedCategorySelectsRendered = dlCatSels.length === 2;
        dlCatSels[0].value = "groceries";
        dlCatSels[0].dispatchEvent(new MiniEvent("change", {{ bubbles: true }}));
        await doc.flush();
        checks.plannedSummaryReflectsCategoryEdit =
          (doc.getElementById("reconcile-planned-summary")?.textContent || "").includes("Categorize 1 new statement entry.");

        // Click Cancel -> verify SQLite category was NOT mutated prematurely
        doc.querySelector("#reconcile-dialog [data-close-dialog]").click();
        await doc.flush();
        const txsAfterCancel = ((await (await appFetch(`/api/transactions?account_id=${{card.id}}`)).json()).transactions) || [];
        const dlRowsBeforeCommit = txsAfterCancel.filter((t) => t.entry_source === "downloaded");
        checks.cancelLeftDownloadedCategoriesUntouched =
          dlRowsBeforeCommit.length === 2 && dlRowsBeforeCommit.every((t) => t.category !== "groceries");

        // Re-open Reconcile, set accurate -$120.53 ending balance, categorize both split shipments, and remove manual placeholder
        doc.querySelector(`[data-reconcile-account="${{card.id}}"]`).click();
        await doc.flush();
        const cashInp = doc.getElementById("reconcile-cash");
        cashInp.value = "-120.53";
        cashInp.dispatchEvent(new MiniEvent("change", {{ bubbles: true }}));
        await doc.flush();

        const dlCatSels2 = Array.from(doc.querySelectorAll("select[data-reconcile-dl-category]"));
        dlCatSels2[0].value = "groceries";
        dlCatSels2[0].dispatchEvent(new MiniEvent("change", {{ bubbles: true }}));
        dlCatSels2[1].value = "shopping";
        dlCatSels2[1].dispatchEvent(new MiniEvent("change", {{ bubbles: true }}));
        const ueSel2 = doc.querySelector(`select[data-reconcile-ue-action="${{manualOrder.id}}"]`);
        ueSel2.value = "supersede";
        ueSel2.dispatchEvent(new MiniEvent("change", {{ bubbles: true }}));
        await doc.flush();

        const summaryBeforeSubmit = doc.getElementById("reconcile-planned-summary")?.textContent || "";
        checks.summaryShowsCategorize2AndRemove1 =
          summaryBeforeSubmit.includes("Categorize 2 new statement entries.") &&
          summaryBeforeSubmit.includes("Remove 1 unmatched manual entry replaced by statement");

        await submitFormElement(
          doc.querySelector("form.inline-reconcile-form"),
          doc.getElementById("btn-submit-reconcile")
        );
        await doc.flush();

        const activeCardTxs = ((await (await appFetch(`/api/transactions?account_id=${{card.id}}`)).json()).transactions) || [];
        const dlAfter = activeCardTxs.filter((t) => t.entry_source === "downloaded");
        const cardMetaAfter = ((await (await appFetch("/api/accounts")).json()) || []).find((a) => a.id === card.id);
        checks.atomicCommitPersistedCategoriesRemovedPlaceholderAndBalanced =
          !activeCardTxs.some((t) => t.id === manualOrder.id) &&
          dlAfter.length === 2 &&
          dlAfter.some((t) => Math.abs(t.amount + 45.23) < 0.01 && t.category === "groceries" && t.reconciled === true) &&
          dlAfter.some((t) => Math.abs(t.amount + 75.30) < 0.01 && t.category === "shopping" && t.reconciled === true) &&
          Math.abs(Number(cardMetaAfter?.cash_balance) + 120.53) < 0.01;

        process.stdout.write(JSON.stringify({{ checks, httpErrors }}));
        """,
    )
    assert res["httpErrors"] == []
    for key, val in res["checks"].items():
        assert val is True, f"Failed check {key}: {res['checks']}"


def test_loan_account_modal_deductible_mortgage_checkbox_and_jargon_guard(
    live_gui_server: str, tmp_path: Path
) -> None:
    """Verifies `#acct-add-is-deductible-mortgage` visibility strictly on `loan` accounts, create/edit persistence, and plain-English jargon hygiene."""
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        """
        const { doc, win, httpErrors } = await bootAppPage("#accounts");
        const checks = {};
        const openBtn = doc.querySelector('[data-open-dialog="account-add-dialog"]');
        openBtn.click();
        await doc.flush();

        const dlg = doc.getElementById("account-add-dialog");
        const form = dlg.querySelector("form");
        const typeSel = doc.getElementById("acct-add-type");
        const nameInp = doc.getElementById("acct-add-name");
        const apyInp = doc.getElementById("acct-add-apy");
        const mortWrap = doc.getElementById("acct-add-deductible-mortgage-wrap");
        const mortChk = doc.getElementById("acct-add-is-deductible-mortgage");

        checks.hiddenForChecking = mortWrap.hidden === true && mortChk.checked === false;
        typeSel.value = "loan";
        typeSel.dispatchEvent(new MiniEvent("change", { bubbles: true }));
        await doc.flush();
        checks.visibleForLoan = mortWrap.hidden === false;
        checks.noBannedJargonInMortgageLabel = !/(telemetry|lumpy|statutory|decumulation|waterfall|capex)/.test(
          (mortWrap.textContent || "").toLowerCase()
        );

        nameInp.value = "Second Home Mortgage";
        apyInp.value = "6.25";
        mortChk.checked = true;
        await submitFormElement(form, doc.getElementById("btn-submit-account-dialog"));
        await doc.flush();

        const accts = await (await appFetch("/api/accounts")).json();
        const created = accts.find((a) => a.name === "Second Home Mortgage");
        checks.createdWithDeductibleMortgageTrue =
          Boolean(created) && created.account_type === "loan" && created.is_deductible_mortgage === true;

        // Reopen edit dialog -> checkbox hydrated true; uncheck & save -> persists false
        doc.querySelector(`[data-edit-account="${created.id}"]`).click();
        await doc.flush();
        checks.editModalHydratesChecked = mortWrap.hidden === false && mortChk.checked === true;
        mortChk.checked = false;
        await submitFormElement(form, doc.getElementById("btn-submit-account-dialog"));
        await doc.flush();

        const acctsAfter = await (await appFetch("/api/accounts")).json();
        const updated = acctsAfter.find((a) => a.id === created.id);
        checks.editUncheckPersistedFalse = Boolean(updated) && updated.is_deductible_mortgage === false;

        process.stdout.write(JSON.stringify({ checks, httpErrors }));
        """,
    )
    assert res["httpErrors"] == []
    for k, ok in res["checks"].items():
        assert ok is True, f"Loan modal deductible mortgage check {k!r} failed: {res['checks']}"







