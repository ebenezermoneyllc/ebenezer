"""
Unit Oracles: Single Declarative `<dialog>` Account `<select>` Policy Helper.

Exercises `DIALOG_ACCOUNT_SELECT_POLICIES`, `filterDialogAccounts`, `resolveDialogAccountSelect`,
`applyDialogAccountSelect`, and `syncDialogAccountSelects` in `ebenezer/static/js/eb_dialogs_and_sync.js`
inside Node across:
  1. All 3 canonical policies (`active_only`, `respect_show_hidden`, `preserve_historical_edit`)
     crossed with `showHidden` (`false` / `true`).
  2. Empty (`0` accounts), all-closed (`0` open accounts), and mixed open/closed/inherited/debt/retirement
     account sets.
  3. Add vs. Historical Edit (`isHistoricalEdit`) on `#tx-add-account`, `#tx-add-transfer-account`,
     `#tx-splits-rows` (`tx-split-transfer-target`), and `#portfolio-manage-dialog` (`investment` filter).
  4. Explicit row-action target preservation (`isExplicitTarget`) on `#opening-setup-account` and
     `#reconcile-account` when `showHidden` is `false`.
  5. SimpleFIN preview mapping (`simplefin-preview-map`): closed `matched_account_id` falls back
     cleanly to `"0"` (`Skip — do not import`) with `<option value="0" selected>` rather than
     leaving no option selected or mapping onto an unrelated open account.
  6. CapEx sinking-fund eligibility (`tx-capex-funding-account`, `capex-edit-funding-account`):
     excludes `traditional`, `roth`, `hsa`, `credit_card`, `loan`, `other_asset`, `is_inherited`,
     and `is_closed` accounts even on edit.
  7. Fail-fast `Error` on unknown policy names or unregistered select keys.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_declarative_dialog_account_select_policy_matrix_in_node() -> None:
    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("Node.js is required for JS dialog account policy unit tests.")

    js_dialogs_path = REPO_ROOT / "ebenezer" / "static" / "js" / "eb_dialogs_and_sync.js"
    script = r"""
const fs = require("fs");
const vm = require("vm");

const elements = new Map();
function makeEl(id, tag = "SELECT", extra = {}) {
  const el = {
    id,
    tagName: tag,
    value: "",
    innerHTML: "",
    hidden: false,
    textContent: "",
    open: false,
    hasAttribute(attr) { return attr === "open" && Boolean(this.open); },
    addEventListener() {},
    querySelectorAll() { return []; },
    ...extra,
  };
  elements.set(id, el);
  return el;
}

[
  ["transaction-add-dialog", "DIALOG"],
  ["opening-setup-dialog", "DIALOG"],
  ["reconcile-dialog", "DIALOG"],
  ["import-dialog", "DIALOG"],
  ["csv-mapper-dialog", "DIALOG"],
  ["simplefin-dialog", "DIALOG"],
  ["capex-edit-dialog", "DIALOG"],
  ["confirm-delete-dialog", "DIALOG"],
  ["tx-add-account", "SELECT"],
  ["tx-add-transfer-account", "SELECT"],
  ["tx-capex-funding-account", "SELECT"],
  ["opening-setup-account", "SELECT"],
  ["reconcile-account", "SELECT"],
  ["import-account", "SELECT"],
  ["csv-mapper-account", "SELECT"],
  ["simplefin-account", "SELECT"],
  ["capex-edit-funding-account", "SELECT"],
  ["tx-edit-id", "INPUT"],
  ["import-account-hidden-hint", "SPAN"],
].forEach(([id, tag]) => makeEl(id, tag));

const acctLabels = {
  checking: "Checking",
  savings: "Savings",
  cash: "Cash",
  taxable: "Taxable Brokerage",
  traditional: "Traditional IRA / 401(k)",
  roth: "Roth IRA / 401(k)",
  hsa: "HSA",
  credit_card: "Credit Card",
  loan: "Loan / Mortgage",
  other_asset: "Home / Other Asset",
};

const WC = {
  state: {
    busyDepth: 0,
    revision: 1,
    datafileSlug: "test",
    activeTab: "accounts",
    defaults: {
      eligible_capex_funding_account_types: ["checking", "savings", "cash", "taxable"],
    },
    payload: { widgets: { account_registers: { accounts: [] } } },
  },
  fmt: {
    escapeHtml(s) {
      return String(s ?? "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    },
    currency(n) {
      const v = Math.round(Number(n || 0));
      return (v < 0 ? "-$" : "$") + Math.abs(v).toLocaleString("en-US");
    },
    todayIsoLocal() {
      return "2026-12-05";
    },
  },
  domain: {
    INVESTMENT_ACCOUNT_TYPES: new Set(["taxable", "traditional", "roth", "hsa"]),
    CATEGORY_COLLATOR: new Intl.Collator("en-US", { numeric: true, sensitivity: "base" }),
    acctTypeLabel(t) {
      return acctLabels[String(t || "").toLowerCase()] || String(t || "");
    },
  },
  accounts: {
    state: {
      SHOW_CLOSED_ACCOUNTS: false,
      SELECTED_REGISTER_ACCOUNT_ID: "all",
      ACTIVE_TARGET_ACCOUNT_ID: null,
    },
  },
  api: {},
  ui: {
    showNotice() {},
    syncSharedSelects() {},
    renderHeader() {},
    createSyntheticDomEvent(type) { return { type }; },
  },
  getTab() { return null; },
  registerCoreInit() {},
};

const sandbox = {
  window: { WC },
  document: {
    getElementById(id) { return elements.get(id) || null; },
    querySelectorAll() { return []; },
    addEventListener() {},
  },
  process,
  Intl,
  Set,
  Map,
  Object,
  Array,
  Number,
  String,
  Boolean,
  Math,
  Date,
  Error,
  Promise,
  AbortController,
  setInterval() { return 0; },
  clearInterval() {},
  setTimeout() { return { unref() {} }; },
  clearTimeout() {},
  fetch: async () => ({ ok: false }),
};

vm.runInNewContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const ui = WC.ui;

const mixedAccounts = [
  { id: 1, name: "Zulu Checking", account_type: "checking", is_closed: false, is_inherited: false, total_balance: 4200, portfolio_id: null },
  { id: 2, name: "Alpha Savings", account_type: "savings", is_closed: false, is_inherited: false, total_balance: 18500, portfolio_id: null },
  { id: 3, name: "Beta Brokerage", account_type: "taxable", is_closed: false, is_inherited: false, total_balance: 95000, portfolio_id: "primary" },
  { id: 4, name: "Inherited Cash-Type", account_type: "taxable", is_closed: false, is_inherited: true, total_balance: 12000, portfolio_id: "primary" },
  { id: 5, name: "Workplace 401k", account_type: "traditional", is_closed: false, is_inherited: false, total_balance: 210000, portfolio_id: "primary" },
  { id: 6, name: "Visa Card", account_type: "credit_card", is_closed: false, is_inherited: false, total_balance: -850, portfolio_id: null },
  { id: 7, name: "Closed Checking", account_type: "checking", is_closed: true, is_inherited: false, total_balance: 0, portfolio_id: null },
  { id: 8, name: "Closed Roth", account_type: "roth", is_closed: true, is_inherited: false, total_balance: 0, portfolio_id: "tactical" },
];

WC.state.payload.widgets.account_registers.accounts = mixedAccounts;

const out = {};

// 1. Registered keys & canonical policies
out.policyKeys = Object.keys(ui.DIALOG_ACCOUNT_SELECT_POLICIES).sort();
out.policyNames = Array.from(ui.DIALOG_ACCOUNT_POLICY_NAMES);

// 2. Empty (`0` accounts) and all-closed (`0` open accounts) placeholders
const emptyTx = ui.resolveDialogAccountSelect("tx-add-account", { accounts: [], showHidden: false });
const emptyImp = ui.resolveDialogAccountSelect("import-account", { accounts: [], showHidden: false });
const allClosedOnly = mixedAccounts.filter((a) => a.is_closed);
const closedOnlyTx = ui.resolveDialogAccountSelect("tx-add-account", { accounts: allClosedOnly, showHidden: true });
const closedOnlyRecHiddenOff = ui.resolveDialogAccountSelect("reconcile-account", { accounts: allClosedOnly, showHidden: false });
const closedOnlyRecHiddenOn = ui.resolveDialogAccountSelect("reconcile-account", { accounts: allClosedOnly, showHidden: true });
out.emptyAndAllClosed = {
  emptyTxOpts: emptyTx.options.map((o) => o.value),
  emptyTxVal: emptyTx.selectedValue,
  emptyImpOpts: emptyImp.options.map((o) => o.value),
  emptyImpVal: emptyImp.selectedValue,
  closedOnlyTxOpts: closedOnlyTx.options.map((o) => o.value),
  closedOnlyRecOffOpts: closedOnlyRecHiddenOff.options.map((o) => o.value),
  closedOnlyRecOnOpts: closedOnlyRecHiddenOn.options.map((o) => o.value),
};

// 3. Add vs Historical Edit on `preserve_historical_edit`
const txAddClosedReq = ui.resolveDialogAccountSelect("tx-add-account", {
  selectedAccountId: "7",
  isHistoricalEdit: false,
  showHidden: true,
});
const txEditClosedReq = ui.resolveDialogAccountSelect("tx-add-account", {
  selectedAccountId: "7",
  isHistoricalEdit: true,
  showHidden: false,
});
const xferAddClosedReq = ui.resolveDialogAccountSelect("tx-add-transfer-account", {
  excludeAccountId: 1,
  selectedAccountId: "7",
  isHistoricalEdit: false,
});
const xferEditClosedReq = ui.resolveDialogAccountSelect("tx-add-transfer-account", {
  excludeAccountId: 1,
  selectedAccountId: "7",
  isHistoricalEdit: true,
});
const splitAddOpts = ui.resolveDialogAccountSelect("tx-split-transfer-target", {
  excludeAccountId: 1,
  selectedAccountId: "7",
  isHistoricalEdit: false,
});
const splitEditOpts = ui.resolveDialogAccountSelect("tx-split-transfer-target", {
  excludeAccountId: 1,
  selectedAccountId: "xfer:7",
  isHistoricalEdit: true,
});
out.historicalEdit = {
  txAddClosedExcluded: !txAddClosedReq.options.some((o) => o.value === "7") && txAddClosedReq.selectedValue === "1",
  txEditClosedPreserved: txEditClosedReq.options.some((o) => o.value === "7") && !txEditClosedReq.options.some((o) => o.value === "8") && txEditClosedReq.selectedValue === "7",
  xferAddClosedExcluded: !xferAddClosedReq.options.some((o) => o.value === "7") && xferAddClosedReq.selectedValue === "",
  xferEditClosedPreserved: xferEditClosedReq.options.some((o) => o.value === "7") && !xferEditClosedReq.options.some((o) => o.value === "1") && xferEditClosedReq.selectedValue === "7",
  splitAddSortedOpen: splitAddOpts.options.map((o) => o.value),
  splitEditSortedWithClosed: splitEditOpts.options.map((o) => o.value),
  splitEditSelected: splitEditOpts.selectedValue,
  splitHasOptgroup: splitEditOpts.html.startsWith('<optgroup label="Transfer to / from account (A–Z)">'),
};

// 4. `respect_show_hidden` + explicit row-action override (`isExplicitTarget`)
const openSetupOff = ui.resolveDialogAccountSelect("opening-setup-account", { showHidden: false });
const openSetupOn = ui.resolveDialogAccountSelect("opening-setup-account", { showHidden: true, selectedRegisterAccountId: "7" });
const openSetupExplicitClosed = ui.resolveDialogAccountSelect("opening-setup-account", {
  showHidden: false,
  selectedAccountId: "7",
  isExplicitTarget: true,
});
out.respectShowHidden = {
  offIds: openSetupOff.options.map((o) => o.value),
  onIds: openSetupOn.options.map((o) => o.value),
  onSelectedClosedRegister: openSetupOn.selectedValue,
  explicitClosedWhileHiddenOff: openSetupExplicitClosed.options.map((o) => o.value),
  explicitSelected: openSetupExplicitClosed.selectedValue,
};

// 5. SimpleFIN preview mapping edge cases (closed matched_account_id vs single-row fallback)
const sfinClosedMatch = ui.resolveDialogAccountSelect("simplefin-preview-map", {
  selectedAccountId: "7",
  fallbackAccountId: "",
});
const sfinSingleFallback = ui.resolveDialogAccountSelect("simplefin-preview-map", {
  selectedAccountId: "",
  fallbackAccountId: "2",
});
out.simplefinMap = {
  closedMatchSelected: sfinClosedMatch.selectedValue,
  closedMatchSkipHasSelectedAttr: sfinClosedMatch.html.includes('<option value="0" selected>Skip — do not import</option>'),
  closedMatchExcludesClosed: !sfinClosedMatch.options.some((o) => o.value === "7"),
  singleFallbackSelected: sfinSingleFallback.selectedValue,
};

// 6. CapEx funding eligibility (`active_only` + `capex_funding` filter)
const capexEditClosed = ui.resolveDialogAccountSelect("capex-edit-funding-account", {
  selectedAccountId: "7",
  isHistoricalEdit: true,
  showHidden: true,
});
out.capexFunding = {
  ids: capexEditClosed.options.map((o) => o.value),
  labels: capexEditClosed.options.map((o) => o.label),
  selected: capexEditClosed.selectedValue,
};

// 7. Portfolio manage checklist `investment` filter (`preserve_historical_edit`)
const portCreate = ui.filterDialogAccounts(
  { policy: "preserve_historical_edit", accountFilter: "investment" },
  { isHistoricalEdit: false, preservedAccountIds: ["8"] }
);
const portRenameSecondary = ui.filterDialogAccounts(
  { policy: "preserve_historical_edit", accountFilter: "investment" },
  { isHistoricalEdit: true, preservedAccountIds: ["8"] }
);
out.portfolioFilter = {
  createIds: portCreate.map((a) => a.id),
  renameSecondaryIds: portRenameSecondary.map((a) => a.id),
};

// 8. `syncDialogAccountSelects` DOM sync + hidden import hint (2 closed accounts)
WC.accounts.state.SELECTED_REGISTER_ACCOUNT_ID = "7";
WC.accounts.state.SHOW_CLOSED_ACCOUNTS = false;
ui.syncDialogAccountSelects();
out.domSync = {
  hintHidden: elements.get("import-account-hidden-hint").hidden,
  hintText: elements.get("import-account-hidden-hint").textContent,
  importSelectVal: elements.get("import-account").value,
  csvMapperSelectVal: elements.get("csv-mapper-account").value,
  txAddSelectVal: elements.get("tx-add-account").value,
  reconcileSelectVal: elements.get("reconcile-account").value,
};

// 8b. Mid-dialog refresh (`isDlgOpen === true`) preserves active selections across all 9 static dialog selects
elements.get("opening-setup-dialog").open = true;
elements.get("opening-setup-account").value = "7";
elements.get("reconcile-dialog").open = true;
elements.get("reconcile-account").value = "2";
elements.get("import-dialog").open = true;
elements.get("import-account").value = "3";
elements.get("simplefin-dialog").open = true;
elements.get("simplefin-account").value = "2";
ui.syncDialogAccountSelects();
const openDlgPreserved = {
  openingSetupClosedPreserved: elements.get("opening-setup-account").value,
  reconcileOpenPreserved: elements.get("reconcile-account").value,
  importOpenPreserved: elements.get("import-account").value,
  simplefinOpenPreserved: elements.get("simplefin-account").value,
};
elements.get("opening-setup-dialog").open = false;
elements.get("reconcile-dialog").open = false;
elements.get("import-dialog").open = false;
elements.get("simplefin-dialog").open = false;
ui.syncDialogAccountSelects();
out.openDlgPreservation = {
  ...openDlgPreserved,
  openingSetupAfterClose: elements.get("opening-setup-account").value,
};

// 9. Fail-fast on unknown policy or key
let unknownPolicyThrew = false;
let unknownKeyThrew = false;
try { ui.filterDialogAccounts("bogus_policy"); } catch (_) { unknownPolicyThrew = true; }
try { ui.resolveDialogAccountSelect("nonexistent-select-id"); } catch (_) { unknownKeyThrew = true; }
out.failFast = { unknownPolicyThrew, unknownKeyThrew };

process.stdout.write(JSON.stringify(out));
""";

    proc = subprocess.run(
        [node_bin, "-e", script, str(js_dialogs_path)],
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    res = json.loads(proc.stdout)

    assert res["policyNames"] == [
        "active_only",
        "respect_show_hidden",
        "preserve_historical_edit",
    ]
    assert res["policyKeys"] == sorted(
        [
            "capex-edit-funding-account",
            "csv-mapper-account",
            "import-account",
            "opening-setup-account",
            "reconcile-account",
            "simplefin-account",
            "simplefin-preview-map",
            "tx-add-account",
            "tx-add-transfer-account",
            "tx-capex-funding-account",
            "tx-split-transfer-target",
        ]
    )

    assert res["emptyAndAllClosed"] == {
        "emptyTxOpts": ["0"],
        "emptyTxVal": "0",
        "emptyImpOpts": ["0"],
        "emptyImpVal": "0",
        "closedOnlyTxOpts": ["0"],
        "closedOnlyRecOffOpts": ["0"],
        "closedOnlyRecOnOpts": ["7", "8"],
    }

    hist = res["historicalEdit"]
    assert hist["txAddClosedExcluded"] is True
    assert hist["txEditClosedPreserved"] is True
    assert hist["xferAddClosedExcluded"] is True
    assert hist["xferEditClosedPreserved"] is True
    # Sorted A-Z excluding source id=1 (Zulu Checking) and closed id=7/8 in Add mode:
    # Alpha Savings (2), Beta Brokerage (3), Inherited Cash-Type (4), Visa Card (6), Workplace 401k (5)
    assert hist["splitAddSortedOpen"] == ["xfer:2", "xfer:3", "xfer:4", "xfer:6", "xfer:5"]
    assert hist["splitEditSortedWithClosed"] == [
        "xfer:2",
        "xfer:3",
        "xfer:7",
        "xfer:4",
        "xfer:6",
        "xfer:5",
    ]
    assert hist["splitEditSelected"] == "xfer:7"
    assert hist["splitHasOptgroup"] is True

    rsh = res["respectShowHidden"]
    assert rsh["offIds"] == ["1", "2", "3", "4", "5", "6"]
    assert rsh["onIds"] == ["1", "2", "3", "4", "5", "6", "7", "8"]
    assert rsh["onSelectedClosedRegister"] == "7"
    assert rsh["explicitClosedWhileHiddenOff"] == ["1", "2", "3", "4", "5", "6", "7"]
    assert rsh["explicitSelected"] == "7"

    assert res["simplefinMap"] == {
        "closedMatchSelected": "0",
        "closedMatchSkipHasSelectedAttr": True,
        "closedMatchExcludesClosed": True,
        "singleFallbackSelected": "2",
    }

    # Only open, non-inherited checking/savings/cash/taxable accounts (ids 1, 2, 3) qualify
    assert res["capexFunding"] == {
        "ids": ["", "1", "2", "3"],
        "labels": [
            "General portfolio (no account)",
            "Zulu Checking ($4,200)",
            "Alpha Savings ($18,500)",
            "Beta Brokerage ($95,000)",
        ],
        "selected": "",
    }

    assert res["portfolioFilter"] == {
        "createIds": [3, 4, 5],
        "renameSecondaryIds": [3, 4, 5, 8],
    }

    # Viewing closed account 7 in register with show_hidden=false still defaults active-only / hidden-off dialogs to open account 1
    assert res["domSync"] == {
        "hintHidden": False,
        "hintText": "2 hidden accounts excluded — unhide in Edit to import into them.",
        "importSelectVal": "1",
        "csvMapperSelectVal": "1",
        "txAddSelectVal": "1",
        "reconcileSelectVal": "1",
    }

    assert res["openDlgPreservation"] == {
        "openingSetupClosedPreserved": "7",
        "reconcileOpenPreserved": "2",
        "importOpenPreserved": "3",
        "simplefinOpenPreserved": "2",
        "openingSetupAfterClose": "1",
    }

    assert res["failFast"] == {"unknownPolicyThrew": True, "unknownKeyThrew": True}
