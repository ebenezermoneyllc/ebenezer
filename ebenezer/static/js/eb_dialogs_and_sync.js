/**
 * Ebenezer Money Modal `<dialog>` / `.eb-popover` Lifecycle, Busy Lock, Idle Pre-Warm & Revision Sync (`eb_dialogs_and_sync.js`).
 * Loaded immediately after `eb_core.js` so `window.WC.ui` and `window.WC.api` expose all dialog & sync primitives.
 */
(function () {
  "use strict";

  const WC = window.WC;
  if (!WC || !WC.state) {
    throw new Error("eb_dialogs_and_sync.js requires window.WC from eb_core.js");
  }

  let BUSY_PROGRESS_TIMER = null;
  let BUSY_PROGRESS_IN_FLIGHT = false;
  let BUSY_LAST_SEQ = -1;
  let IDLE_PREWARM_TIMER = null;
  let IDLE_PREWARM_ABORT = null;
  let REVISION_WATCHER_TIMER = null;
  const IDLE_PREWARM_DELAY_MS = 3000;

  const DIALOG_HOOKS = new Map();
  const DIALOG_DEFAULTS = {
    "save-strategy-dialog": { name: "" },
    "capex-edit-dialog": {
      edit_capex_id: "",
      expected_version: "",
      name: "",
      origin_type: "planned_future",
      funding_source: "standard",
      owner: "person_1",
      funding_account_id: "",
      cost: "",
      target_date: () => `${Number(WC.fmt.todayIsoLocal().slice(0, 4)) + 1}-07-01`,
      created_date: () => WC.fmt.todayIsoLocal(),
      recurrence_years: "0",
      ongoing_annual_spend_delta: "0",
      end_year: "",
      notes: "",
      is_retired: false,
    },
  };

  // -------------------------------------------------------------------------
  // Global Busy Lock, Live Operation Progress & Destructive Confirmation
  // -------------------------------------------------------------------------
  const BUSY_PROGRESS_POLL_MS = 500;
  const BUSY_PROGRESS_INITIAL_MS = 100;
  let BUSY_PROGRESS_INITIAL_TIMER = null;
  let BUSY_CANCEL_CTRL = null;
  let BUSY_IS_CANCELLABLE = false;

  function syncBusyCancelButton(cancellable, cancelRequested = false) {
    const btn = document.getElementById("btn-global-busy-cancel");
    if (!btn) return;
    const show = Boolean(cancellable && WC.state.busyDepth > 0);
    btn.hidden = !show;
    btn.disabled = Boolean(!show || cancelRequested);
    btn.textContent = cancelRequested ? "Cancelling…" : "Cancel";
  }

  function resetBusyProgressIndicators() {
    const progEl = document.getElementById("global-busy-progress");
    const pctEl = document.getElementById("global-busy-pct");
    if (progEl) {
      progEl.removeAttribute("value");
    }
    if (pctEl) {
      pctEl.hidden = true;
      pctEl.textContent = "";
    }
  }

  function applyBusyProgressSnapshot(snap) {
    if (!snap || typeof snap !== "object" || !snap.active) {
      resetBusyProgressIndicators();
      return;
    }
    const textEl = document.getElementById("global-busy-text");
    const progEl = document.getElementById("global-busy-progress");
    const pctEl = document.getElementById("global-busy-pct");
    if (textEl && typeof snap.message === "string" && snap.message.trim()) {
      textEl.textContent = snap.message.trim();
    }
    if (
      !snap.indeterminate &&
      typeof snap.percent === "number" &&
      Number.isFinite(snap.percent)
    ) {
      const clamped = Math.max(0, Math.min(100, snap.percent));
      if (progEl) {
        progEl.setAttribute("value", String(clamped));
      }
      if (pctEl) {
        pctEl.textContent = `${Math.round(clamped)}%`;
        pctEl.hidden = false;
      }
    } else {
      resetBusyProgressIndicators();
    }
    if (BUSY_IS_CANCELLABLE || Boolean(snap.cancellable)) {
      syncBusyCancelButton(true, Boolean(snap.cancel_requested));
    }
  }

  async function pollBusyProgressOnce() {
    if (
      WC.state.busyDepth <= 0 ||
      WC.state.runtimeConfig?.mode === "snapshot" ||
      WC.isStaticDemo?.() ||
      BUSY_PROGRESS_IN_FLIGHT
    ) {
      return null;
    }
    BUSY_PROGRESS_IN_FLIGHT = true;
    try {
      const resp = await fetch("/api/progress", {
        method: "GET",
        credentials: "same-origin",
        cache: "no-store",
        headers: { Accept: "application/json" },
      });
      if (!resp || !resp.ok || WC.state.busyDepth <= 0) {
        return null;
      }
      const snap = await resp.json();
      if (WC.state.busyDepth <= 0) {
        return null;
      }
      if (snap && typeof snap === "object") {
        if (typeof snap.seq === "number") {
          if (snap.seq < BUSY_LAST_SEQ) {
            return snap;
          }
          BUSY_LAST_SEQ = snap.seq;
        }
        applyBusyProgressSnapshot(snap);
      }
      return snap;
    } catch (_) {
      return null;
    } finally {
      BUSY_PROGRESS_IN_FLIGHT = false;
    }
  }

  function startBusyProgressPolling() {
    if (BUSY_PROGRESS_TIMER !== null || WC.state.runtimeConfig?.mode === "snapshot" || WC.isStaticDemo?.()) {
      return;
    }
    const setInt =
      typeof window !== "undefined" && typeof window.setInterval === "function"
        ? window.setInterval.bind(window)
        : typeof setInterval === "function"
          ? setInterval
          : null;
    if (!setInt) return;
    const setTm =
      typeof window !== "undefined" && typeof window.setTimeout === "function"
        ? window.setTimeout.bind(window)
        : null;
    if (setTm && BUSY_PROGRESS_INITIAL_TIMER === null) {
      BUSY_PROGRESS_INITIAL_TIMER = setTm(() => {
        BUSY_PROGRESS_INITIAL_TIMER = null;
        if (WC.state.busyDepth > 0) {
          void pollBusyProgressOnce();
        }
      }, BUSY_PROGRESS_INITIAL_MS);
    }
    BUSY_PROGRESS_TIMER = setInt(() => {
      if (WC.state.busyDepth <= 0) {
        stopBusyProgressPolling();
        return;
      }
      void pollBusyProgressOnce();
    }, BUSY_PROGRESS_POLL_MS);
    if (BUSY_PROGRESS_TIMER && typeof BUSY_PROGRESS_TIMER.unref === "function") {
      BUSY_PROGRESS_TIMER.unref();
    }
  }

  function stopBusyProgressPolling() {
    if (BUSY_PROGRESS_INITIAL_TIMER !== null) {
      const clrTm =
        typeof window !== "undefined" && typeof window.clearTimeout === "function"
          ? window.clearTimeout.bind(window)
          : typeof clearTimeout === "function"
            ? clearTimeout
            : null;
      if (clrTm) {
        clrTm(BUSY_PROGRESS_INITIAL_TIMER);
      }
      BUSY_PROGRESS_INITIAL_TIMER = null;
    }
    if (BUSY_PROGRESS_TIMER !== null) {
      const clrInt =
        typeof window !== "undefined" && typeof window.clearInterval === "function"
          ? window.clearInterval.bind(window)
          : typeof clearInterval === "function"
            ? clearInterval
            : null;
      if (clrInt) {
        clrInt(BUSY_PROGRESS_TIMER);
      }
      BUSY_PROGRESS_TIMER = null;
    }
    BUSY_LAST_SEQ = -1;
    resetBusyProgressIndicators();
  }

  function setGlobalBusyState(isBusy, label = "Working…") {
    const banner = document.getElementById("global-busy-banner");
    const textEl = document.getElementById("global-busy-text");
    const mainEl = document.querySelector(".app-main");
    const tabsEl = document.querySelector(".app-tabs");
    const refreshBtn = document.getElementById("btn-refresh-now");

    if (textEl && label) {
      textEl.textContent = label;
    }
    if (!isBusy) {
      resetBusyProgressIndicators();
      syncBusyCancelButton(false, false);
    }
    if (banner) {
      banner.hidden = !isBusy;
    }
    if (mainEl) {
      mainEl.inert = Boolean(isBusy);
      mainEl.setAttribute("aria-busy", isBusy ? "true" : "false");
    }
    if (tabsEl) {
      tabsEl.inert = Boolean(isBusy);
    }
    document.querySelectorAll("dialog").forEach((dlg) => {
      if (isBusy && dlg.open) {
        dlg.inert = true;
      } else if (!isBusy) {
        dlg.inert = false;
      }
    });
    if (refreshBtn) {
      refreshBtn.disabled = Boolean(isBusy);
    }
  }

  async function withGlobalBusy(label, asyncFn, options = {}) {
    const opts = options && typeof options === "object" ? options : {};
    const isCancellable = Boolean(opts.cancellable);
    const prevCtrl = BUSY_CANCEL_CTRL;
    const prevCancellable = BUSY_IS_CANCELLABLE;
    const ctrl =
      isCancellable && typeof AbortController === "function" ? new AbortController() : null;
    BUSY_CANCEL_CTRL = ctrl || prevCtrl;
    BUSY_IS_CANCELLABLE = isCancellable || prevCancellable;
    cancelIdleDashboardPrewarm();
    WC.state.busyDepth = WC.state.busyDepth + 1;
    resetBusyProgressIndicators();
    setGlobalBusyState(true, label);
    syncBusyCancelButton(BUSY_IS_CANCELLABLE, false);
    startBusyProgressPolling();
    try {
      return await asyncFn({ signal: ctrl ? ctrl.signal : undefined });
    } finally {
      WC.state.busyDepth = Math.max(0, WC.state.busyDepth - 1);
      BUSY_CANCEL_CTRL = prevCtrl;
      BUSY_IS_CANCELLABLE = prevCancellable;
      if (WC.state.busyDepth === 0) {
        stopBusyProgressPolling();
        syncBusyCancelButton(false, false);
        setGlobalBusyState(false, "Working…");
      } else {
        syncBusyCancelButton(BUSY_IS_CANCELLABLE, false);
      }
    }
  }

  function confirmDestructiveAction({
    title = "Confirm delete",
    message = "Are you sure you want to delete this item?",
    confirmLabel = "Delete",
  }) {
    const dialog = document.getElementById("confirm-delete-dialog");
    if (!dialog || typeof dialog.showModal !== "function") {
      return Promise.resolve(true);
    }
    const titleEl = document.getElementById("confirm-delete-title");
    const msgEl = document.getElementById("confirm-delete-message");
    const confirmBtn = document.getElementById("btn-confirm-delete-entity");

    if (titleEl) titleEl.textContent = title;
    if (msgEl) msgEl.textContent = message;
    if (confirmBtn) confirmBtn.textContent = confirmLabel;

    dialog.returnValue = "";
    return new Promise((resolve) => {
      const onClose = () => {
        dialog.removeEventListener("close", onClose);
        const accepted = dialog.returnValue === "delete";
        dialog.returnValue = "";
        resolve(accepted);
      };
      dialog.addEventListener("close", onClose);
      if (!dialog.open) {
        dialog.showModal();
      }
    });
  }

  function cancelIdleDashboardPrewarm() {
    if (IDLE_PREWARM_TIMER !== null) {
      clearTimeout(IDLE_PREWARM_TIMER);
      IDLE_PREWARM_TIMER = null;
    }
    if (IDLE_PREWARM_ABORT) {
      try { IDLE_PREWARM_ABORT.abort(); } catch (_) {}
      IDLE_PREWARM_ABORT = null;
    }
  }

  function isActiveTabActivelyEditing() {
    const h = !WC.state.activeLegalSlug ? WC.getTab(WC.state.activeTab) : null;
    return Boolean(
      (h && typeof h.hasActiveInlineEdit === "function" && h.hasActiveInlineEdit()) ||
      (h && typeof h.hasUncommittedOrInFlight === "function" && h.hasUncommittedOrInFlight())
    );
  }

  async function runIdleDashboardPrewarmNow() {
    if (WC.isStaticDemo?.()) return null;
    if (IDLE_PREWARM_TIMER !== null) {
      clearTimeout(IDLE_PREWARM_TIMER);
      IDLE_PREWARM_TIMER = null;
    }
    if (WC.state.busyDepth > 0 || !WC.state.payload || hasOpenModalDialog()) return null;
    const settingsH = WC.getTab("settings");
    if (settingsH?.hasUncommittedOrInFlight?.() || settingsH?.hasInvalidSettingsInputs?.()) return null;
    const needsAnyFlush = WC.getRegisteredTabs().some(
      (h) => h && typeof h.needsExitFlush === "function" && h.needsExitFlush()
    );
    if (!needsAnyFlush) return null;
    if (isActiveTabActivelyEditing()) {
      scheduleIdleDashboardPrewarm();
      return null;
    }
    const startRev = WC.state.revision;
    const startSlug = WC.state.datafileSlug;
    const ctrl = typeof AbortController === "function" ? new AbortController() : null;
    IDLE_PREWARM_ABORT = ctrl;
    try {
      const payload = await WC.api.fetchJson("/api/dashboard?prewarm=1", {
        priority: "low",
        ...(ctrl ? { signal: ctrl.signal } : {}),
      });
      const respRev = Number(payload?.system_state?.state_revision || 0);
      const respSlug = String(payload?.datafiles?.active_slug || "");
      if (
        !payload || payload.superseded || !payload.widgets ||
        (startSlug && respSlug && respSlug !== startSlug) ||
        (WC.state.datafileSlug && respSlug && respSlug !== WC.state.datafileSlug) ||
        respRev !== WC.state.revision || respRev < startRev ||
        WC.state.busyDepth > 0 || hasOpenModalDialog() || isActiveTabActivelyEditing() ||
        settingsH?.hasUncommittedOrInFlight?.() || settingsH?.hasInvalidSettingsInputs?.()
      ) {
        return null;
      }
      WC.state.payload = payload;
      WC.state.accountsDirtyForFullPayload = false;
      WC.state.projectionsPreviewPayload = null;
      WC.state.datafileSlug = String(payload.datafiles?.active_slug || WC.state.datafileSlug || "my_household");
      for (const handlers of WC.getRegisteredTabs()) {
        if (handlers && typeof handlers.onDashboardPrewarmed === "function") {
          await handlers.onDashboardPrewarmed({ payload });
        }
      }
      const ovFn = window.WC?.overview?.onStateUpdated || WC.getTab("overview")?.onStateUpdated;
      if (typeof ovFn === "function") await ovFn({ resetDirtyForms: false, payload });
      const pfProfFn = window.WC?.portfolios?.onProfileSynced || WC.getTab("portfolios")?.onProfileSynced;
      if (typeof pfProfFn === "function") pfProfFn(payload.user_profile);
      const pfStFn = window.WC?.portfolios?.onStateUpdated || WC.getTab("portfolios")?.onStateUpdated;
      if (typeof pfStFn === "function") await pfStFn({ resetDirtyForms: false, payload });
      const prStFn = window.WC?.projections?.onStateUpdated || WC.getTab("projections")?.onStateUpdated;
      if (typeof prStFn === "function") await prStFn({ payload });
      if (typeof settingsH?.onStateUpdated === "function") {
        await settingsH.onStateUpdated({ resetDirtyForms: false, payload });
      }
      WC.ui.renderHeader();
      return payload;
    } catch (_) {
      return null;
    } finally {
      if (IDLE_PREWARM_ABORT === ctrl) IDLE_PREWARM_ABORT = null;
    }
  }

  function scheduleIdleDashboardPrewarm(delayMs = IDLE_PREWARM_DELAY_MS) {
    cancelIdleDashboardPrewarm();
    if (WC.isStaticDemo?.()) return;
    if (WC.getTab("settings")?.hasInvalidSettingsInputs?.()) return;
    const setTm =
      typeof window !== "undefined" && typeof window.setTimeout === "function"
        ? window.setTimeout.bind(window)
        : typeof setTimeout === "function" ? setTimeout : null;
    if (!setTm) return;
    IDLE_PREWARM_TIMER = setTm(() => {
      IDLE_PREWARM_TIMER = null;
      void runIdleDashboardPrewarmNow();
    }, Math.max(0, Number(delayMs) || IDLE_PREWARM_DELAY_MS));
    if (IDLE_PREWARM_TIMER && typeof IDLE_PREWARM_TIMER.unref === "function") {
      IDLE_PREWARM_TIMER.unref();
    }
  }

  function hasOpenModalDialog() {
    return Array.from(document.querySelectorAll("dialog")).some(
      (d) => Boolean(d.open) || d.hasAttribute("open")
    );
  }

  const DIALOG_ACCOUNT_POLICY_NAMES = Object.freeze([
    "active_only",
    "respect_show_hidden",
    "preserve_historical_edit",
  ]);
  const DIALOG_ACCOUNT_POLICY_SET = new Set(DIALOG_ACCOUNT_POLICY_NAMES);
  const DEFAULT_CAPEX_FUNDING_TYPES = Object.freeze(["checking", "savings", "cash", "taxable"]);
  const DEFAULT_INVESTMENT_TYPES = Object.freeze(["taxable", "traditional", "roth", "hsa"]);
  const FALLBACK_NAME_COLLATOR = new Intl.Collator(undefined, { numeric: true, sensitivity: "base" });
  const NO_ACTIVE_ACCTS_OPT = Object.freeze({
    value: "0",
    label: "No active accounts — add or unhide an account first",
  });
  const MULTI_ACCT_OPT = Object.freeze({ value: "0", label: "Multiple accounts (Account column)" });
  const GENERAL_PORTFOLIO_OPT = Object.freeze({ value: "", label: "General portfolio (no account)" });
  const EXTERNAL_XFER_OPT = Object.freeze({ value: "", label: "Outside bank / external account" });
  const SKIP_SFIN_OPT = Object.freeze({ value: "0", label: "Skip — do not import" });

  const defSelPolicy = (dialogId, selectId, policy, extra = {}) =>
    Object.freeze({
      dialogId,
      selectId,
      policy,
      labelFormat: "name_and_type",
      defaultMode: "preferred",
      ...extra,
    });

  const DIALOG_ACCOUNT_SELECT_POLICIES = Object.freeze({
    "tx-add-account": defSelPolicy("transaction-add-dialog", "tx-add-account", "preserve_historical_edit", {
      emptyPlaceholder: NO_ACTIVE_ACCTS_OPT,
    }),
    "tx-add-transfer-account": defSelPolicy("transaction-add-dialog", "tx-add-transfer-account", "preserve_historical_edit", {
      isCounterpart: true,
      defaultMode: "explicit_or_leading",
      leadingOption: EXTERNAL_XFER_OPT,
    }),
    "tx-split-transfer-target": defSelPolicy("transaction-add-dialog", null, "preserve_historical_edit", {
      isCounterpart: true,
      sortAlphabetical: true,
      valuePrefix: "xfer:",
      labelPrefix: "Transfer: ",
      optgroupLabel: "Transfer to / from account (A–Z)",
      defaultMode: "explicit_only",
    }),
    "tx-capex-funding-account": defSelPolicy("transaction-add-dialog", "tx-capex-funding-account", "active_only", {
      accountFilter: "capex_funding",
      labelFormat: "name_and_balance",
      defaultMode: "explicit_or_leading",
      leadingOption: GENERAL_PORTFOLIO_OPT,
    }),
    "opening-setup-account": defSelPolicy("opening-setup-dialog", "opening-setup-account", "respect_show_hidden", {
      preserveExplicitTarget: true,
      emptyPlaceholder: NO_ACTIVE_ACCTS_OPT,
    }),
    "reconcile-account": defSelPolicy("reconcile-dialog", "reconcile-account", "respect_show_hidden", {
      preserveExplicitTarget: true,
      emptyPlaceholder: NO_ACTIVE_ACCTS_OPT,
    }),
    "import-account": defSelPolicy("import-dialog", "import-account", "active_only", {
      defaultMode: "preferred_or_multi",
      trailingOption: MULTI_ACCT_OPT,
    }),
    "csv-mapper-account": defSelPolicy("csv-mapper-dialog", "csv-mapper-account", "active_only", {
      defaultMode: "preferred_or_multi",
      trailingOption: MULTI_ACCT_OPT,
    }),
    "simplefin-account": defSelPolicy("simplefin-dialog", "simplefin-account", "active_only", {
      emptyPlaceholder: NO_ACTIVE_ACCTS_OPT,
    }),
    "simplefin-preview-map": defSelPolicy("simplefin-dialog", null, "active_only", {
      defaultMode: "explicit_or_leading",
      leadingOption: SKIP_SFIN_OPT,
    }),
    "capex-edit-funding-account": defSelPolicy("capex-edit-dialog", "capex-edit-funding-account", "active_only", {
      accountFilter: "capex_funding",
      labelFormat: "name_and_balance",
      defaultMode: "explicit_or_leading",
      leadingOption: GENERAL_PORTFOLIO_OPT,
    }),
  });

  function resolveDialogAccountsList(ctx = {}) {
    if (Array.isArray(ctx.accounts)) return ctx.accounts;
    const st = ctx.state || WC.state.payload;
    return st?.widgets?.account_registers?.accounts || [];
  }

  function resolveDialogDefaultAccountIds(ctx = {}) {
    const accounts = resolveDialogAccountsList(ctx).filter(Boolean);
    const openAccounts = accounts.filter((a) => !a.is_closed);
    const closedCount = accounts.length - openAccounts.length;
    const defaultOpen = openAccounts[0] || accounts[0] || null;
    const acctState = WC.accounts?.state;
    const selRegId = String(
      ctx.selectedRegisterAccountId ?? acctState?.SELECTED_REGISTER_ACCOUNT_ID ?? "all"
    );
    const activeTargetId = ctx.activeTargetAccountId ?? acctState?.ACTIVE_TARGET_ACCOUNT_ID;
    const preferred =
      selRegId !== "all" && accounts.some((a) => String(a.id) === selRegId)
        ? Number(selRegId)
        : activeTargetId && accounts.some((a) => Number(a.id) === Number(activeTargetId))
          ? Number(activeTargetId)
          : defaultOpen
            ? Number(defaultOpen.id)
            : 0;
    const openPreferred = openAccounts.some((a) => Number(a.id) === Number(preferred))
      ? preferred
      : openAccounts[0]
        ? Number(openAccounts[0].id)
        : 0;
    return { accounts, openAccounts, closedCount, preferred, openPreferred };
  }

  function normalizePolicySpec(specOrPolicy) {
    const spec =
      typeof specOrPolicy === "string"
        ? DIALOG_ACCOUNT_SELECT_POLICIES[specOrPolicy] || { policy: specOrPolicy }
        : specOrPolicy || {};
    const policy = String(spec.policy || "");
    if (!DIALOG_ACCOUNT_POLICY_SET.has(policy)) {
      throw new Error(`Unknown dialog account policy: ${policy}`);
    }
    return spec;
  }

  function filterDialogAccounts(specOrPolicy, ctx = {}) {
    const spec = normalizePolicySpec(specOrPolicy);
    const policy = spec.policy;
    const accounts = resolveDialogAccountsList(ctx);
    const showHidden = Boolean(ctx.showHidden ?? WC.accounts?.state?.SHOW_CLOSED_ACCOUNTS);
    const rawEx = ctx.excludeAccountId;
    const excludeIdStr =
      (spec.isCounterpart || rawEx !== undefined) &&
      rawEx !== null &&
      rawEx !== undefined &&
      String(rawEx).trim() !== "" &&
      Number(rawEx) > 0
        ? String(Number(rawEx))
        : "";

    const valPrefix = spec.valuePrefix || "";
    const preservedIds = new Set();
    const addPreserved = (val) => {
      let clean = val === null || val === undefined ? "" : String(val).trim();
      if (valPrefix && clean.startsWith(valPrefix)) {
        clean = clean.slice(valPrefix.length).trim();
      }
      if (clean !== "" && clean !== "0") preservedIds.add(clean);
    };
    if (policy === "preserve_historical_edit" && Boolean(ctx.isHistoricalEdit)) {
      addPreserved(ctx.selectedAccountId);
      if (ctx.preservedAccountIds) {
        for (const pid of ctx.preservedAccountIds) addPreserved(pid);
      }
    } else if (
      policy === "respect_show_hidden" &&
      Boolean(spec.preserveExplicitTarget) &&
      Boolean(ctx.isExplicitTarget)
    ) {
      addPreserved(ctx.selectedAccountId);
    }

    const acctFilter = spec.accountFilter || ctx.accountFilter || "";
    const capexTypes = new Set(
      (
        ctx.eligibleCapexTypes ||
        WC.state.defaults?.eligible_capex_funding_account_types ||
        DEFAULT_CAPEX_FUNDING_TYPES
      ).map((t) => String(t).toLowerCase())
    );
    const invTypes = WC.domain?.INVESTMENT_ACCOUNT_TYPES || new Set(DEFAULT_INVESTMENT_TYPES);

    const filtered = accounts.filter((a) => {
      if (!a) return false;
      const idStr = String(a.id);
      if (excludeIdStr !== "" && idStr === excludeIdStr) return false;
      const acctType = String(a.account_type || "").toLowerCase();
      if (acctFilter === "capex_funding" && (a.is_inherited || !capexTypes.has(acctType))) return false;
      if (acctFilter === "investment" && !invTypes.has(acctType)) return false;
      if (!a.is_closed) return true;
      if (policy === "respect_show_hidden" && showHidden) return true;
      return preservedIds.has(idStr);
    });

    if (spec.sortAlphabetical || ctx.sortAlphabetical) {
      const collator = WC.domain?.CATEGORY_COLLATOR || FALLBACK_NAME_COLLATOR;
      return filtered.slice().sort((a, b) => collator.compare(String(a.name || ""), String(b.name || "")));
    }
    return filtered;
  }

  function formatDialogAccountOptionLabel(acct, labelFormat, labelPrefix = "") {
    const nm = String(acct?.name || "");
    if (labelFormat === "name_and_balance") {
      return `${labelPrefix}${nm} (${WC.fmt.currency(acct?.total_balance)})`;
    }
    const typeLbl = WC.domain?.acctTypeLabel
      ? WC.domain.acctTypeLabel(acct?.account_type)
      : String(acct?.account_type || "");
    return `${labelPrefix}${nm} (${typeLbl})`;
  }

  function resolveDialogAccountSelect(selectKeyOrSpec, ctx = {}) {
    const spec =
      typeof selectKeyOrSpec === "string" ? DIALOG_ACCOUNT_SELECT_POLICIES[selectKeyOrSpec] : selectKeyOrSpec;
    if (!spec) throw new Error(`Unknown dialog account select key: ${selectKeyOrSpec}`);
    normalizePolicySpec(spec);
    const defaults = resolveDialogDefaultAccountIds(ctx);
    const filteredAccounts = filterDialogAccounts(spec, ctx);
    const valPrefix = spec.valuePrefix || "";
    const lblPrefix = spec.labelPrefix || "";
    const showHidden = Boolean(ctx.showHidden ?? WC.accounts?.state?.SHOW_CLOSED_ACCOUNTS);
    const rawSel =
      ctx.selectedAccountId !== undefined && ctx.selectedAccountId !== null
        ? String(ctx.selectedAccountId).trim()
        : null;
    const hasAccountId = (cand) =>
      cand !== null && cand !== "" && filteredAccounts.some((a) => String(a.id) === String(cand));

    let selectedValue = "";
    if (spec.defaultMode === "preferred_or_multi") {
      const multiVal = spec.trailingOption ? spec.trailingOption.value : "0";
      if (rawSel === multiVal || filteredAccounts.length === 0) selectedValue = multiVal;
      else if (hasAccountId(rawSel)) selectedValue = rawSel;
      else if (defaults.openPreferred > 0 && hasAccountId(defaults.openPreferred)) {
        selectedValue = String(defaults.openPreferred);
      } else selectedValue = filteredAccounts[0] ? String(filteredAccounts[0].id) : multiVal;
    } else if (spec.defaultMode === "preferred") {
      const prefId = spec.policy === "respect_show_hidden" && showHidden ? defaults.preferred : defaults.openPreferred;
      if (hasAccountId(rawSel)) selectedValue = rawSel;
      else if (prefId > 0 && hasAccountId(prefId)) selectedValue = String(prefId);
      else if (filteredAccounts[0]) selectedValue = String(filteredAccounts[0].id);
      else selectedValue = spec.emptyPlaceholder ? spec.emptyPlaceholder.value : "";
    } else if (spec.defaultMode === "explicit_or_leading") {
      const leadVal = spec.leadingOption ? spec.leadingOption.value : "";
      const fbRaw = ctx.fallbackAccountId !== undefined && ctx.fallbackAccountId !== null ? String(ctx.fallbackAccountId).trim() : "";
      if (rawSel !== null && rawSel !== "" && rawSel !== leadVal && hasAccountId(rawSel)) selectedValue = rawSel;
      else if (fbRaw !== "" && fbRaw !== leadVal && hasAccountId(fbRaw)) selectedValue = fbRaw;
      else selectedValue = leadVal;
    } else {
      const cleanId = rawSel !== null && valPrefix && rawSel.startsWith(valPrefix) ? rawSel.slice(valPrefix.length) : rawSel;
      selectedValue = hasAccountId(cleanId) ? valPrefix + cleanId : "";
    }

    const options = [];
    if (spec.leadingOption) {
      options.push({ ...spec.leadingOption, selected: selectedValue === spec.leadingOption.value });
    }
    filteredAccounts.forEach((a) => {
      const val = valPrefix + String(a.id);
      options.push({
        value: val,
        label: formatDialogAccountOptionLabel(a, spec.labelFormat, lblPrefix),
        selected: val === selectedValue,
      });
    });
    if (spec.trailingOption) {
      options.push({ ...spec.trailingOption, selected: selectedValue === spec.trailingOption.value });
    } else if (filteredAccounts.length === 0 && !spec.leadingOption && spec.emptyPlaceholder) {
      options.push({ ...spec.emptyPlaceholder, selected: true });
    }

    const esc = WC.fmt.escapeHtml;
    const rawHtml = options
      .map((o) => `<option value="${esc(o.value)}"${o.selected ? " selected" : ""}>${esc(o.label)}</option>`)
      .join("");
    const html = spec.optgroupLabel
      ? options.length > 0
        ? `<optgroup label="${esc(spec.optgroupLabel)}">${rawHtml}</optgroup>`
        : ""
      : rawHtml;

    return {
      policy: spec.policy,
      filteredAccounts,
      options,
      selectedValue,
      html,
      closedCount: defaults.closedCount,
      preferred: defaults.preferred,
      openPreferred: defaults.openPreferred,
    };
  }

  function applyDialogAccountSelect(selectElOrId, selectKey, ctx = {}) {
    const sel = typeof selectElOrId === "string" ? document.getElementById(selectElOrId) : selectElOrId;
    const resolved = resolveDialogAccountSelect(selectKey || (sel && sel.id) || "", ctx);
    if (sel) {
      sel.innerHTML = resolved.html;
      sel.value = resolved.selectedValue;
    }
    return resolved;
  }

  function syncDialogAccountSelects(ctx = {}) {
    const defaults = resolveDialogDefaultAccountIds(ctx);
    if (WC.accounts?.state && ctx.syncState !== false) {
      WC.accounts.state.ACTIVE_TARGET_ACCOUNT_ID = defaults.preferred || null;
    }
    const hiddenImportHint = document.getElementById("import-account-hidden-hint");
    if (hiddenImportHint) {
      hiddenImportHint.hidden = defaults.closedCount === 0;
      hiddenImportHint.textContent =
        defaults.closedCount === 0
          ? ""
          : defaults.closedCount === 1
            ? "1 hidden account excluded — unhide in Edit to import into it."
            : `${defaults.closedCount} hidden accounts excluded — unhide in Edit to import into them.`;
    }
    Object.entries(DIALOG_ACCOUNT_SELECT_POLICIES).forEach(([key, spec]) => {
      if (!spec.selectId) return;
      const sel = document.getElementById(spec.selectId);
      if (!sel) return;
      const dlg = spec.dialogId ? document.getElementById(spec.dialogId) : null;
      const isDlgOpen = Boolean(dlg && (dlg.open || dlg.hasAttribute("open")));
      if (key === "tx-add-transfer-account") {
        const activeTxAcct = isDlgOpen
          ? Number(document.getElementById("tx-add-account")?.value || 0)
          : defaults.openPreferred || defaults.preferred;
        const isEditingTx = isDlgOpen && Boolean((document.getElementById("tx-edit-id")?.value || "").trim());
        const origXferId = String(WC.accounts?.state?.EDIT_TX_ORIGINAL_TRANSFER_ACCOUNT_ID || "").trim();
        applyDialogAccountSelect(sel, key, {
          ...ctx,
          excludeAccountId: activeTxAcct,
          selectedAccountId: isDlgOpen ? sel.value : "",
          isHistoricalEdit: isEditingTx,
          preservedAccountIds: isEditingTx && origXferId ? [origXferId] : undefined,
        });
      } else if (isDlgOpen) {
        const isEditingTx =
          key === "tx-add-account" &&
          Boolean((document.getElementById("tx-edit-id")?.value || "").trim());
        const origAcctId = String(WC.accounts?.state?.EDIT_TX_ORIGINAL_ACCOUNT_ID || "").trim();
        const hasExplicitTarget = Boolean(
          spec.preserveExplicitTarget && sel.value && sel.value !== "0"
        );
        applyDialogAccountSelect(sel, key, {
          ...ctx,
          selectedAccountId: sel.value,
          isHistoricalEdit: isEditingTx,
          isExplicitTarget: hasExplicitTarget,
          preservedAccountIds: isEditingTx && origAcctId ? [origAcctId] : undefined,
        });
      } else {
        applyDialogAccountSelect(sel, key, ctx);
      }
    });
    return defaults;
  }

  function registerDialogHook(dialogId, handlers) {
    DIALOG_HOOKS.set(String(dialogId), handlers || {});
  }

  function registerDialogDefaults(dialogId, defaultsObj) {
    DIALOG_DEFAULTS[String(dialogId)] = defaultsObj || {};
  }

  function openAppDialog(dialogId, overrides = {}) {
    cancelIdleDashboardPrewarm();
    const existingAccounts = WC.state.payload?.widgets?.account_registers?.accounts || [];
    if (
      existingAccounts.length === 0 &&
      (dialogId === "reconcile-dialog" ||
        dialogId === "opening-setup-dialog" ||
        (dialogId === "transaction-add-dialog" && !overrides.edit_tx_id))
    ) {
      WC.ui.showNotice(
        "Add your first account (Step 1), then enter its statement balance or register entries.",
        false
      );
      return openAppDialog("account-add-dialog");
    }

    const dialog = document.getElementById(dialogId);
    if (!dialog) return undefined;

    WC.ui.syncSharedSelects();

    const defaults = DIALOG_DEFAULTS[dialogId] || {};
    dialog.querySelectorAll("input[name], select[name], textarea[name]").forEach((el) => {
      const name = el.getAttribute("name");
      if (name === "account_id") return;
      if (el.type === "checkbox") {
        if (Object.prototype.hasOwnProperty.call(defaults, name)) {
          el.checked = Boolean(defaults[name]);
        } else {
          el.checked = name === "use_opening_date";
        }
        return;
      }
      if (Object.prototype.hasOwnProperty.call(defaults, name)) {
        const d = defaults[name];
        try {
          el.value = typeof d === "function" ? d() : d;
        } catch (_) {
          // file inputs reject programmatic value resets
        }
      }
    });

    const hasExplicitAccountOverride = Boolean(
      overrides.account_id !== undefined &&
      overrides.account_id !== null &&
      String(overrides.account_id).trim() !== ""
    );
    dialog.querySelectorAll('select[name="account_id"]').forEach((sel) => {
      if (sel.id && Object.prototype.hasOwnProperty.call(DIALOG_ACCOUNT_SELECT_POLICIES, sel.id)) {
        applyDialogAccountSelect(sel, sel.id, {
          selectedAccountId: hasExplicitAccountOverride ? String(overrides.account_id) : undefined,
          isHistoricalEdit: Boolean(overrides.edit_tx_id),
          isExplicitTarget: hasExplicitAccountOverride,
        });
      }
    });

    const hook = DIALOG_HOOKS.get(dialogId);
    if (hook && typeof hook.beforeOverrides === "function") hook.beforeOverrides(dialog, overrides);
    Object.entries(overrides).forEach(([name, value]) => {
      if (name === "account_id" || name === "splits") return;
      const el = dialog.querySelector(`[name="${name}"]`);
      if (!el) return;
      if (el.id && Object.prototype.hasOwnProperty.call(DIALOG_ACCOUNT_SELECT_POLICIES, el.id)) {
        return;
      }
      if (el.type === "checkbox") el.checked = Boolean(value);
      else el.value = value ?? "";
    });
    const pendingResult = hook && typeof hook.afterOverrides === "function"
      ? hook.afterOverrides(dialog, overrides) : undefined;
    dialog.querySelectorAll("[data-dialog-error]").forEach((box) => { box.hidden = true; box.textContent = ""; });
    window.WC?.ui?.clearImportDiagnosticAccordion?.(dialog);
    initPopovers(dialog);
    if (typeof dialog.showModal === "function" && !dialog.open) {
      dialog.returnValue = "";
      dialog.showModal();
    }
    return pendingResult;
  }

  function closeFormDialog(form) {
    const dlg = form && form.closest ? form.closest("dialog") : null;
    if (dlg) { dlg.returnValue = ""; if (typeof dlg.close === "function") dlg.close(); }
  }

  function showFormError(form, message) {
    window.WC?.ui?.clearImportDiagnosticAccordion?.(form);
    const box = form && form.querySelector ? form.querySelector("[data-dialog-error]") : null;
    if (box) { box.textContent = message; box.hidden = false; }
    else WC.ui.showNotice(message, true);
  }

  function initPopovers(rootEl = document) {
    if (!rootEl || typeof rootEl.querySelectorAll !== "function") return;
    rootEl.querySelectorAll("[popovertarget]").forEach((btn) => {
      if (btn.__wcPopoverBound) return;
      btn.__wcPopoverBound = true;
      const targetId = btn.getAttribute("popovertarget");
      const target = targetId ? document.getElementById(targetId) : null;
      if (!target) return;
      if (typeof target.showPopover !== "function") {
        btn.addEventListener("click", () => {
          target.toggleAttribute("data-popover-fallback-open");
          target.hidden = !target.hasAttribute("data-popover-fallback-open");
        });
      }
    });
  }

  function hasOpenPopover() {
    return Array.from(document.querySelectorAll("[popover]")).some((pop) => {
      if (pop.hasAttribute("data-popover-open") || pop.hasAttribute("data-popover-fallback-open")) {
        return true;
      }
      if (typeof pop.matches === "function") {
        try {
          return pop.matches(":popover-open");
        } catch (_) {
          return false;
        }
      }
      return false;
    });
  }

  function closeOpenPopovers() {
    document.querySelectorAll("[popover]").forEach((pop) => {
      let isOpen =
        pop.hasAttribute("data-popover-open") || pop.hasAttribute("data-popover-fallback-open");
      if (!isOpen && typeof pop.matches === "function") {
        try {
          isOpen = pop.matches(":popover-open");
        } catch (_) {
          isOpen = false;
        }
      }
      if (isOpen && typeof pop.hidePopover === "function") {
        try {
          pop.hidePopover();
        } catch (_) { }
      }
      if (pop.hasAttribute("data-popover-open")) {
        pop.removeAttribute("data-popover-open");
      }
      if (pop.hasAttribute("data-popover-fallback-open")) {
        pop.removeAttribute("data-popover-fallback-open");
        pop.hidden = true;
      }
    });
  }

  async function applyBackgroundRevisionRefresh(targetRev) {
    WC.state.revision = targetRev;
    WC.state.deferredDialogRefreshRev = 0;
    const activeHandler = !WC.state.activeLegalSlug ? WC.getTab(WC.state.activeTab) : null;
    if (!WC.state.activeLegalSlug && WC.state.activeTab === "accounts") {
      await WC.api.refreshAccountsOrDeferDashboard({ resetDirtyForms: false, skipRegisterFetch: true });
      if (activeHandler && typeof activeHandler.fetchRegister === "function") {
        await activeHandler.fetchRegister();
      }
    } else {
      await WC.api.refreshDashboard({ resetDirtyForms: false });
    }
  }

  async function flushDeferredDialogRefresh() {
    if (!WC.state.deferredDialogRefreshRev || WC.state.busyDepth > 0 || hasOpenModalDialog()) return;
    const activeHandler = !WC.state.activeLegalSlug ? WC.getTab(WC.state.activeTab) : null;
    if (activeHandler?.shouldDeferBackgroundRefresh?.()) return;
    const targetRev = WC.state.deferredDialogRefreshRev;
    WC.state.deferredDialogRefreshRev = 0;
    if (targetRev > WC.state.revision) {
      try {
        await applyBackgroundRevisionRefresh(targetRev);
      } catch (_) {}
    }
  }

  function stopMultiClientRevisionWatcher() {
    if (REVISION_WATCHER_TIMER !== null) {
      clearInterval(REVISION_WATCHER_TIMER);
      REVISION_WATCHER_TIMER = null;
    }
  }

  function startMultiClientRevisionWatcher() {
    if (WC.isStaticDemo?.()) return;
    stopMultiClientRevisionWatcher();
    REVISION_WATCHER_TIMER = setInterval(async () => {
      if (WC.state.busyDepth > 0) return;
      try {
        const st = await WC.api.fetchJson("/api/state/revision");
        const remoteRev = Number(st.state_revision || 1);
        const remoteSlug = String(st.active_datafile_slug || "");
        const slugChanged = Boolean(
          remoteSlug && WC.state.datafileSlug && remoteSlug !== WC.state.datafileSlug
        );
        if (slugChanged) {
          closeOpenPopovers();
          document.querySelectorAll("dialog").forEach((dlg) => {
            if (dlg.open || dlg.hasAttribute("open")) {
              dlg.returnValue = "";
              if (typeof dlg.close === "function") dlg.close();
              else dlg.removeAttribute("open");
            }
          });
          WC.state.deferredDialogRefreshRev = 0;
          WC.state.revision = remoteRev;
          WC.state.datafileSlug = remoteSlug;
          WC.ui.resetLoadedDatafileUiState();
          await WC.api.refreshDashboard({ resetDirtyForms: true });
          return;
        }
        const targetRev = Math.max(remoteRev, WC.state.deferredDialogRefreshRev);
        if (targetRev > WC.state.revision) {
          if (hasOpenModalDialog()) {
            WC.state.deferredDialogRefreshRev = targetRev;
            return;
          }
          const activeHandler = !WC.state.activeLegalSlug ? WC.getTab(WC.state.activeTab) : null;
          if (activeHandler?.shouldDeferBackgroundRefresh?.()) {
            return;
          }
          await applyBackgroundRevisionRefresh(targetRev);
        }
      } catch (_) {
        // Ignore transient offline network blips
      }
    }, 4000);
  }

  function setupDialogAndSyncListeners() {
    initPopovers(document);

    const resetIdlePrewarmOnActivity = () => {
      if (IDLE_PREWARM_TIMER !== null) {
        scheduleIdleDashboardPrewarm();
      }
    };
    document.addEventListener("pointerdown", resetIdlePrewarmOnActivity, true);
    document.addEventListener("input", resetIdlePrewarmOnActivity, true);

    let lastPopoverEscapeTs = 0;

    document.addEventListener(
      "keydown",
      (e) => {
        if (e.key === "Escape" && hasOpenModalDialog() && hasOpenPopover()) {
          lastPopoverEscapeTs = Date.now();
          closeOpenPopovers();
          e.preventDefault();
          e.stopPropagation();
        }
      },
      true
    );

    document.addEventListener(
      "cancel",
      (e) => {
        if (
          e.target &&
          String(e.target.tagName || "").toUpperCase() === "DIALOG" &&
          (hasOpenPopover() || Date.now() - lastPopoverEscapeTs < 120)
        ) {
          lastPopoverEscapeTs = 0;
          closeOpenPopovers();
          e.preventDefault();
          e.stopPropagation();
        }
      },
      true
    );

    document.addEventListener("keydown", (e) => {
      resetIdlePrewarmOnActivity();
      if (e.key !== "Enter" || e.defaultPrevented) return;
      const target = e.target;
      if (!target || typeof target.closest !== "function") return;
      const dlg = target.closest("dialog");
      const form = target.closest("form");
      if (!dlg || !form || dlg.id === "confirm-delete-dialog") return;
      const tag = String(target.tagName || "").toUpperCase();
      if (tag !== "INPUT" && tag !== "SELECT") return;
      const inpType = String(target.type || "").toLowerCase();
      if (inpType === "submit" || inpType === "button" || inpType === "reset") return;
      if (e.isComposing || e.keyCode === 229) return;
      e.preventDefault();
      const visibleFields = Array.from(form.querySelectorAll("input, select, textarea")).filter((el) => {
        if (el.disabled || el.hidden || (typeof el.closest === "function" && el.closest("[hidden]"))) return false;
        const t = String(el.type || "").toLowerCase();
        return t !== "hidden" && t !== "submit" && t !== "button" && t !== "reset" && t !== "checkbox" && t !== "radio";
      });
      const allowAmountEnterSubmit =
        target.id === "tx-add-amount" &&
        !document.getElementById("btn-submit-tx-dialog")?.disabled;
      if (
        e.metaKey ||
        e.ctrlKey ||
        allowAmountEnterSubmit ||
        (tag === "INPUT" && visibleFields.length === 1)
      ) {
        if (typeof form.requestSubmit === "function") form.requestSubmit();
        else form.dispatchEvent(WC.ui.createSyntheticDomEvent("submit"));
      }
    });

    const confirmDialog = document.getElementById("confirm-delete-dialog");
    document.getElementById("btn-cancel-confirm-delete")?.addEventListener("click", () => confirmDialog?.close("cancel"));
    document.getElementById("btn-global-busy-cancel")?.addEventListener("click", () => {
      if (WC.state.busyDepth <= 0 || !BUSY_IS_CANCELLABLE) return;
      syncBusyCancelButton(true, true);
      const activeCtrl = BUSY_CANCEL_CTRL;
      if (!WC.isStaticDemo?.()) {
        void fetch("/api/progress/cancel", {
          method: "POST",
          credentials: "same-origin",
          headers: { Accept: "application/json" },
        }).catch(() => null);
      }
      if (activeCtrl && !activeCtrl.signal.aborted) {
        activeCtrl.abort();
      }
    });

    document.addEventListener(
      "close",
      (e) => {
        if (e.target && String(e.target.tagName || "").toUpperCase() === "DIALOG") {
          return flushDeferredDialogRefresh();
        }
        return undefined;
      },
      true
    );
  }

  Object.assign(WC.api, {
    scheduleIdleDashboardPrewarm,
    cancelIdleDashboardPrewarm,
    runIdleDashboardPrewarmNow,
  });

  Object.assign(WC.ui, {
    DIALOG_ACCOUNT_POLICY_NAMES,
    DIALOG_ACCOUNT_SELECT_POLICIES,
    resolveDialogDefaultAccountIds,
    filterDialogAccounts,
    resolveDialogAccountSelect,
    applyDialogAccountSelect,
    syncDialogAccountSelects,
    hasOpenModalDialog,
    hasOpenPopover,
    setGlobalBusyState,
    withGlobalBusy,
    pollBusyProgressOnce,
    confirmDestructiveAction,
    openAppDialog,
    closeFormDialog,
    showFormError,
    initPopovers,
    closeOpenPopovers,
    flushDeferredDialogRefresh,
    startMultiClientRevisionWatcher,
    stopMultiClientRevisionWatcher,
  });

  WC.registerDialogHook = registerDialogHook;
  WC.registerDialogDefaults = registerDialogDefaults;
  WC.registerCoreInit(setupDialogAndSyncListeners);
})();
