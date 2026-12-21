/**
 * Ebenezer Money Accounts & Register Coordinator (`tab_accounts.js`)
 *
 * Thin coordinator wiring the `accounts/*` modules (`WC.accounts`, `WC.modals`)
 * into `WC.registerTab("accounts", ...)`.
 *
 * Zero raw hex or hardcoded rgba literals.
 */

(function () {
  "use strict";

  const WC = window.WC;
  if (!WC || !WC.accounts) {
    throw new Error("eb_core.js and accounts/* modules must load before tab_accounts.js");
  }

  const A = WC.accounts;
  const S = A.state;
  const { showFormError, runUiAsync, withGlobalBusy, syncSharedSelects } = WC.ui;

  function syncAccountExpectedVersionInput(accountInputId, versionInputId) {
    const acctId = String(document.getElementById(accountInputId)?.value || "").trim();
    const accts = WC.state.payload?.widgets?.account_registers?.accounts || [];
    const freshAcct = accts.find((a) => String(a.id) === acctId);
    const verInp = document.getElementById(versionInputId);
    if (freshAcct && verInp) {
      verInp.value = String(freshAcct.version ?? 1);
    }
  }

  function init() {
    A.registerTxAndAccountDialogs();
    A.registerReconcileDialog();
    A.registerImportDialogs();
    A.setupArchivePreviewDialog();
    A.setupProgramMigrationDialog();
    A.setupCsvMapperDialog();
    A.refreshPortfoliosList();

    A.bindTxAndAccountDialogListeners();
    A.bindReconcileDialogListeners();
    A.bindImportDialogListeners();

    const grid = document.getElementById("dashboard-grid");
    if (grid && !grid.__wcAccountsBound) {
      grid.__wcAccountsBound = true;

      grid.addEventListener(
        "change",
        runUiAsync(async (e) => {
          if (WC.state.activeTab !== "accounts" || !e.target) return;

          if (
            e.target.closest(".register-inline-editor") ||
            e.target.closest(".inline-cat-picker")
          ) {
            return;
          }

          if (e.target.id === "register-select-all-checkbox") {
            const checked = Boolean(e.target.checked);
            document.querySelectorAll("#register-tx-tbody input[data-select-tx-id]").forEach((chk) => {
              const id = Number(chk.getAttribute("data-select-tx-id"));
              chk.checked = checked;
              if (id > 0) {
                if (checked) S.SELECTED_TX_IDS.add(id);
                else S.SELECTED_TX_IDS.delete(id);
              }
            });
            A.syncRegisterBulkActionBarDom();
            return;
          }

          const rowSelectChk = e.target.closest("input[data-select-tx-id]");
          if (rowSelectChk) {
            const id = Number(rowSelectChk.getAttribute("data-select-tx-id"));
            if (id > 0) {
              if (rowSelectChk.checked) S.SELECTED_TX_IDS.add(id);
              else S.SELECTED_TX_IDS.delete(id);
            }
            const allBoxes = Array.from(
              document.querySelectorAll("#register-tx-tbody input[data-select-tx-id]")
            );
            const selAll = document.getElementById("register-select-all-checkbox");
            if (selAll) {
              selAll.checked = allBoxes.length > 0 && allBoxes.every((b) => Boolean(b.checked));
            }
            A.syncRegisterBulkActionBarDom();
            return;
          }

          if (e.target.id === "register-start-date" || e.target.id === "register-end-date") {
            const startDate = document.getElementById("register-start-date")?.value || "";
            const endDate = document.getElementById("register-end-date")?.value || "";
            if (startDate && endDate && startDate > endDate) {
              WC.ui.showNotice("Start date cannot be after end date.", true);
              return;
            }
            S.REGISTER_RANGE = "custom";
            S.REGISTER_START_DATE = startDate;
            S.REGISTER_END_DATE = endDate;
            await A.fetchFilteredRegisterTransactions();
            return;
          }

          const action = e.target.getAttribute("data-action");
          if (action === "toggle-show-closed") {
            S.SHOW_CLOSED_ACCOUNTS = Boolean(e.target.checked);
            if (!S.SHOW_CLOSED_ACCOUNTS && S.SELECTED_REGISTER_ACCOUNT_ID !== "all") {
              const allAccounts = WC.state.payload?.widgets?.account_registers?.accounts || [];
              const selAcct = allAccounts.find(
                (a) => String(a.id) === String(S.SELECTED_REGISTER_ACCOUNT_ID)
              );
              if (selAcct && Boolean(selAcct.is_closed)) {
                S.SELECTED_REGISTER_ACCOUNT_ID = "all";
                const firstOpen = allAccounts.find((a) => !a.is_closed);
                S.ACTIVE_TARGET_ACCOUNT_ID = firstOpen ? Number(firstOpen.id) : null;
              }
            }
            WC.renderAll();
            syncSharedSelects();
            await A.fetchFilteredRegisterTransactions();
          } else if (action === "toggle-show-superseded") {
            S.SHOW_SUPERSEDED_ENTRIES = Boolean(e.target.checked);
            await A.fetchFilteredRegisterTransactions();
          } else if (action === "filter-register-account") {
            S.SELECTED_REGISTER_ACCOUNT_ID = e.target.value;
            if (e.target.value !== "all") {
              S.ACTIVE_TARGET_ACCOUNT_ID = Number(e.target.value);
            }
            syncSharedSelects();
            A.updateRegisterTableDomOnly();
            await A.fetchFilteredRegisterTransactions();
          } else if (action === "filter-register-category") {
            const val = e.target.value;
            const hadParentOpt = Boolean(e.target.querySelector?.('option[value^="parent:"]'));
            if (val.startsWith("exact:")) {
              S.SELECTED_REGISTER_CATEGORY = val;
              S.SELECTED_EXACT_CATEGORY_KEY = val.slice("exact:".length);
            } else {
              S.SELECTED_REGISTER_CATEGORY = val;
              S.SELECTED_EXACT_CATEGORY_KEY = "";
            }
            if (hadParentOpt && !val.startsWith("parent:")) {
              e.target.innerHTML = A.buildRegisterCategoryFilterOptionsHtml();
              e.target.value = S.SELECTED_REGISTER_CATEGORY;
            }
            await A.fetchFilteredRegisterTransactions();
          } else if (action === "change-register-row-limit") {
            const [minRowLim, maxRowLim] = WC.bounds.range("register_row_limit");
            const rawNum = Math.round(Number(e.target.value || 50));
            S.REGISTER_ROW_LIMIT = Number.isFinite(rawNum)
              ? Math.min(maxRowLim, Math.max(minRowLim, rawNum))
              : 50;
            e.target.value = String(S.REGISTER_ROW_LIMIT);
            await A.fetchFilteredRegisterTransactions();
          } else if (action === "search-register") {
            S.REGISTER_SEARCH_QUERY = e.target.value || "";
            await A.fetchFilteredRegisterTransactions();
          }
        })
      );

      grid.addEventListener("input", (e) => {
        if (WC.state.activeTab !== "accounts" || !e.target) return;
        const action = e.target.getAttribute("data-action");
        if (action === "search-register") {
          S.REGISTER_SEARCH_QUERY = e.target.value || "";
          if (S.REGISTER_SEARCH_TIMER) clearTimeout(S.REGISTER_SEARCH_TIMER);
          S.REGISTER_SEARCH_TIMER = setTimeout(() => {
            A.fetchFilteredRegisterTransactions();
          }, 160);
        }
      });

      grid.addEventListener(
        "click",
        runUiAsync(async (e) => {
          if (WC.state.activeTab !== "accounts" || WC.state.busyDepth > 0) return;

          if (
            e.target.closest(".register-inline-editor") ||
            e.target.closest(".inline-cat-picker") ||
            e.target.closest("input[data-select-tx-id]") ||
            e.target.id === "register-select-all-checkbox"
          ) {
            return;
          }

          if (await A.handleAccountsGridClick(e)) return;
          if (await A.handleRegisterBulkActionClick(e)) return;
          if (await A.handleRegisterToolbarAndSortClick(e)) return;

          const editTxBtn = e.target.closest("[data-edit-tx]");
          if (editTxBtn) {
            const txId = Number(editTxBtn.getAttribute("data-edit-tx"));
            if (txId) A.openEditTransactionModalById(txId);
            return;
          }

          const inlineCell = e.target.closest("[data-inline-cell]");
          if (inlineCell && !e.target.closest("button, a, input, select")) {
            await A.startInlineCellEdit(inlineCell);
            return;
          }

          const openModalCell = e.target.closest("[data-open-tx-modal]");
          if (openModalCell && !e.target.closest("button, a, input, select")) {
            const txId = Number(openModalCell.getAttribute("data-open-tx-modal"));
            if (txId) A.openEditTransactionModalById(txId);
            return;
          }
        })
      );
    }

    document.addEventListener("submit", async (e) => {
      const form = e.target;
      const ACCOUNTS_FORMS = [
        "inline-add-account-form",
        "inline-add-tx-form",
        "inline-opening-setup-form",
        "inline-reconcile-form",
        "inline-file-import-form",
        "inline-simplefin-form",
      ];
      if (!form || !form.classList || !ACCOUNTS_FORMS.some((c) => form.classList.contains(c))) return;
      e.preventDefault();
      if (WC.state.busyDepth > 0) return;

      try {
        if (form.classList.contains("inline-add-account-form")) {
          await A.submitAccountForm(form);
        } else if (form.classList.contains("inline-add-tx-form")) {
          await A.submitTxForm(form);
        } else if (form.classList.contains("inline-opening-setup-form")) {
          await A.submitOpeningSetupForm(form);
        } else if (form.classList.contains("inline-reconcile-form")) {
          await A.submitReconcileForm(form);
        } else if (form.classList.contains("inline-file-import-form")) {
          await A.submitImportForm(form);
        } else if (form.classList.contains("inline-simplefin-form")) {
          await A.submitSimplefinForm(form);
        }
      } catch (err) {
        showFormError(form, (err && (err.userMessage || err.message)) || String(err));
        if (err && err.status === 409) {
          await withGlobalBusy("Refreshing latest data…", async () => {
            S.REGISTER_QUERY_RESULT = null;
            await WC.api.refreshAccountsOrDeferDashboard({ resetDirtyForms: false, skipRegisterFetch: true });
            if (WC.state.activeTab === "accounts") {
              await A.fetchFilteredRegisterTransactions();
            }
            if (form.classList.contains("inline-add-account-form")) {
              syncAccountExpectedVersionInput("acct-edit-id", "acct-expected-version");
            } else if (form.classList.contains("inline-opening-setup-form")) {
              syncAccountExpectedVersionInput(
                "opening-setup-account",
                "opening-setup-expected-version"
              );
            } else if (form.classList.contains("inline-reconcile-form")) {
              await A.refreshReconcilePreviewForDialog({ applySuggestedDefaults: false });
            } else if (form.classList.contains("inline-add-tx-form")) {
              const editTxId = String(document.getElementById("tx-edit-id")?.value || "").trim();
              const freshTx = A.findTransactionById(Number(editTxId));
              const verInp = document.getElementById("tx-expected-version");
              if (freshTx && verInp) {
                verInp.value = String(freshTx.version ?? 1);
              }
            }
          });
        }
      }
    });
  }

  function onStateUpdated({ resetDirtyForms, payload }) {
    S.PENDING_ACCOUNTS_RECALC = false;
    A.syncAccountsDeferredRefreshNoteDom?.();
    if (resetDirtyForms) {
      A.cancelInlineCellEdit?.();
      S.ACTIVE_INLINE_EDIT = null;
      S.SELECTED_TX_IDS.clear();
      S.DISMISSED_MISSING_LOAN_PROMPT = false;
    }
    S.PORTFOLIOS_LOADED = false;
    A.syncPortfoliosFromPayload(payload);
    A.populatePayeeDatalist();
    S.REGISTER_QUERY_RESULT = null;
  }

  function onAccountsStatePatched({ snap }) {
    S.PENDING_ACCOUNTS_RECALC = true;
    A.syncAccountsDeferredRefreshNoteDom?.();
    if (Array.isArray(snap?.portfolios)) {
      S.PORTFOLIOS_FETCH_SEQ += 1;
      S.PORTFOLIOS_LIST = snap.portfolios;
      S.PORTFOLIOS_LOADED = true;
      A.populateAccountDialogPortfolios();
    }
    A.populatePayeeDatalist();
    S.REGISTER_QUERY_RESULT = null;
  }

  function onDashboardPrewarmed({ payload }) {
    S.PENDING_ACCOUNTS_RECALC = false;
    A.syncAccountsDeferredRefreshNoteDom?.();
    A.syncPortfoliosFromPayload(payload);
    A.populatePayeeDatalist();
  }

  WC.registerTab("accounts", {
    init,
    renderGrid: A.renderGrid,
    syncSelects: A.syncAllDialogAccountSelects,
    onStateUpdated,
    onAccountsStatePatched,
    onDashboardPrewarmed,
    applyDrillFilter: A.applyDrillFilter,
    focusUnlinkedLoanAccount: A.focusUnlinkedLoanAccount,
    selectAccountInRegister: A.selectAccountInRegister,
    resetFilters: A.resetFilters,
    hasActiveInlineEdit: A.hasActiveInlineEdit,
    shouldDeferBackgroundRefresh: A.shouldDeferBackgroundRefresh,
    needsExitFlush: A.needsExitFlush,
    flushPendingSaveOnly: A.flushPendingSaveOnly,
    flushPendingAndRecalculate: A.flushPendingAndRecalculate,
    getTargetAccountId: () => S.ACTIVE_TARGET_ACCOUNT_ID,
    fetchRegister: A.fetchFilteredRegisterTransactions,
  });
})();
