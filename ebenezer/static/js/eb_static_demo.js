/**
 * Ebenezer Money Zero-Backend Static Web Showcase Adapter (`eb_static_demo.js`)
 *
 * Single owner of `static_demo` mode (`WC.isStaticDemo() === true`):
 * - Reveals `#static-demo-banner` and blocks `/api/events/stream` `EventSource` connections.
 * - Supports live client-side switching across all 6 pre-rendered Stage 1–5 household scenarios
 *   via `#app-bar-datafile-select`, `#settings-datafile-select`, or `?scenario=<slug>`.
 * - Resolves read-only `GET /api/*` routes and CSV/JSON exports from pre-rendered 64-bit Python
 *   static fixtures with in-memory `Map` caching (at most 1 `GET` per static fixture).
 * - Filters and sorts register rows strictly via `WC.accounts.filterTransactionsClientSide` and
 *   `WC.accounts.sortTransactionsClientSide` (zero duplicate filter/sort algorithms).
 * - Intercepts mutating endpoints, forms, dialogs, and OS file-open controls cleanly.
 */

(function () {
  "use strict";

  const WC = window.WC;
  if (!WC) throw new Error("eb_core.js must load before eb_static_demo.js");
  if (!WC.isStaticDemo()) return;

  const READ_ONLY_NOTICE = "Read-only in static showcase — use the top-bar household switcher to explore all 6 pre-rendered scenarios.";
  const SANKEY_CUSTOM_NOTICE = "Static showcase includes pre-rendered 12M, Prior Yr, and YTD cash-flow windows. Custom date ranges require a live Ebenezer Money instance.";
  const BACKTEST_ZOOM_NOTICE = "Static showcase includes pre-rendered 1Y, 3Y, 5Y, 10Y, and Max windows. Custom date-zoom backtests require a live Ebenezer Money instance.";
  const MULTI_LEVER_NOTICE = "Static showcase previews one projection lever at a time — switched to your selected option.";
  const WHAT_IF_BASELINE_PIVOT_NOTICE = "Static showcase previews What-If planning modes from the active household baseline.";
  const WHAT_IF_CUSTOM_LEVER_BLOCKED_MSG = "Custom age, spending, income, and windfall numbers compute live in the local Ebenezer Money app. In this browser demo, use Planning mode to preview pre-rendered scenarios.";
  const DEFAULT_SCENARIO_SLUG = "demo_data";

  const STATIC_JSON_CACHE = new Map();
  const STATIC_TEXT_CACHE = new Map();
  const STATIC_INFLIGHT_CACHE = new Map();
  const PROJECTION_OVERRIDE_KEYS = ["optimization_goal", "retirement_return_basis", "return_haircut", "retirement_planning_mode", "dp_precision"];
  const FILE_INPUT_IDS = new Set(["datafile-db-import-input", "backup-json-import-input", "wizard-open-ebenezer-file-input"]);
  const BLOCKED_CLICK_SELECTOR = [
    "#datafile-db-import-input, #lbl-datafile-db-import, #backup-json-import-input, label[for=\"backup-json-import-input\"], label[for=\"datafile-db-import-input\"], #wizard-open-ebenezer-file-input",
    '[data-wizard-path="open_ebenezer_file"], [data-wizard-path="import_migration"], [data-wizard-path="program_migration"], [data-wizard-path="import_statements"]',
    '[data-wizard-path="csv_ofx_paste"], [data-wizard-path="fresh_household"], [data-wizard-path="quick_start"], [data-wizard-path="sample_households"]',
    "#btn-load-demo-data, #btn-settings-program-import, #btn-settings-simplefin, #btn-reopen-welcome-wizard, [data-reopen-welcome-wizard]",
    "#btn-refresh-now, #btn-download-and-update-all, #btn-backfill-historical-prices, [data-action=\"trigger-initial-eod-sync\"]",
    "#btn-datafile-new, #btn-datafile-duplicate, #btn-datafile-rename, #btn-datafile-delete",
    "[data-open-dialog], #btn-add-register-entry, [data-open-tx-modal], [data-open-workplace-contrib], [data-open-loan-transfer-entry]",
    "[data-edit-account], #btn-delete-account, #btn-open-opening-setup, [data-reconcile-account], #btn-prompt-add-loan-account",
    "[data-edit-tx], [data-restore-tx], #btn-delete-tx, #btn-register-bulk-categorize, #btn-register-bulk-delete",
    "#btn-portfolio-new, #btn-portfolio-rename, [data-edit-portfolio-id], #btn-portfolio-delete",
    "[data-open-save-strategy], [data-save-portfolio-strategy], #btn-delete-saved-strategy, [data-delete-saved-strategy]",
    "#btn-open-add-capex, #btn-accounts-add-capex, [data-link-due-capex], [data-complete-capex], [data-edit-capex], [data-toggle-capex-retired], [data-delete-capex]",
    '#btn-proj-override-save, [data-action="save-proj-overrides"], #btn-what-if-apply, #btn-what-if-save-datafile, #btn-run-ss-sweep, #btn-stop-ss-sweep, #btn-resume-ss-sweep, #btn-clear-ss-sweep, #btn-ss-sweep-load-whatif',
    "#btn-reset-stage-override, [data-reset-stage-override], [data-dismiss-transition-notice], #btn-reset-trend-defaults",
    "#btn-network-passcode-reveal, #btn-network-passcode-save, #btn-network-passcode-copy, #btn-network-passcode-regenerate",
    "#btn-settings-consolidate-categories, #btn-dialog-consolidate-categories, [data-save-category], [data-delete-category]",
    "#btn-settings-add-payee-rule, #btn-dialog-add-payee-rule, #btn-settings-apply-payee-rules, #btn-dialog-apply-payee-rules, [data-save-payee-rule], [data-delete-payee-rule]",
  ].join(", ");
  const BLOCKED_SETTINGS_CHANGE_IDS = new Set([
    "market-poll-select", "intraday-poll-select", "projection-poll-select",
    "daily-update-time-input", "prof-enable-simplefin", "network-bind-mode-select",
  ]);

  let ACTIVE_SCENARIO_SLUG = DEFAULT_SCENARIO_SLUG;
  let BASELINE_SNAPSHOT_BY_SLUG = new Map();
  let ACTIVE_DOLLARS_MODE = null;
  let LAST_DEMO_OVR = {};

  function deepClone(obj) {
    return obj === null || obj === undefined || typeof obj !== "object" ? obj : JSON.parse(JSON.stringify(obj));
  }

  function notifyStaticDemoReadOnly(customMessage) { WC.ui.showNotice(customMessage || READ_ONLY_NOTICE, false); }

  function showStaticWhatIfError(customMessage) {
    const msg = customMessage || WHAT_IF_CUSTOM_LEVER_BLOCKED_MSG;
    const errEl = typeof document !== "undefined" ? document.getElementById("what-if-error") : null;
    if (errEl) { errEl.textContent = msg; errEl.hidden = false; }
    return msg;
  }

  function makeBlockedDemoError(customMessage) {
    const msg = customMessage || READ_ONLY_NOTICE;
    notifyStaticDemoReadOnly(msg);
    return Object.assign(new Error(msg), { isStaticDemoBlocked: true, userMessage: msg });
  }

  function scenarioRelPath(relPath, slug = ACTIVE_SCENARIO_SLUG) {
    const cleanRel = String(relPath || "").replace(/^\/+/, "");
    return !slug || slug === DEFAULT_SCENARIO_SLUG ? cleanRel : `scenarios/${encodeURIComponent(slug)}/${cleanRel}`;
  }

  function getAvailableScenarioSlugs() {
    const files = WC.state.payload?.datafiles?.files;
    if (Array.isArray(files) && files.length > 0) return files.map((f) => String(f?.slug || "").trim()).filter(Boolean);
    const rtSlugs = WC.state.runtimeConfig?.static_demo_scenarios;
    return Array.isArray(rtSlugs) && rtSlugs.length > 0 ? rtSlugs.map((s) => String(s || "").trim()).filter(Boolean) : [DEFAULT_SCENARIO_SLUG];
  }

  function resolveStaticAssetUrl(relPath) {
    const cleanRel = String(relPath || "").replace(/^\/+/, "");
    return new URL(`/${cleanRel}`, window.location.origin).toString();
  }

  async function fetchStaticResource(relPath, accept, cacheMap, parseJson) {
    const cleanRel = String(relPath || "").replace(/^\/+/, "");
    if (cacheMap.has(cleanRel)) {
      const hit = cacheMap.get(cleanRel);
      return parseJson ? deepClone(hit) : hit;
    }
    const inflightKey = `${parseJson ? "j" : "t"}:${cleanRel}`;
    let pending = STATIC_INFLIGHT_CACHE.get(inflightKey);
    if (!pending) {
      pending = (async () => {
        const resp = await window.fetch(resolveStaticAssetUrl(cleanRel), {
          method: "GET", credentials: "same-origin", headers: { Accept: accept },
        });
        if (!resp.ok) {
          const err = new Error(`Static showcase asset unavailable: ${cleanRel} (HTTP ${resp.status})`);
          err.status = resp.status;
          throw err;
        }
        const val = parseJson ? await resp.json() : await resp.text();
        cacheMap.set(cleanRel, val);
        return val;
      })().finally(() => STATIC_INFLIGHT_CACHE.delete(inflightKey));
      STATIC_INFLIGHT_CACHE.set(inflightKey, pending);
    }
    const resolved = await pending;
    return parseJson ? deepClone(resolved) : resolved;
  }

  const fetchStaticJson = (relPath) => fetchStaticResource(relPath, "application/json", STATIC_JSON_CACHE, true);
  const fetchStaticText = (relPath) => fetchStaticResource(relPath, "text/csv, text/plain;q=0.9, */*;q=0.1", STATIC_TEXT_CACHE, false);

  function syncInMemoryDollarsMode(mode) {
    ACTIVE_DOLLARS_MODE = mode === "nominal" ? "nominal" : "real";
    if (WC.state.payload?.user_profile) WC.state.payload.user_profile.projection_dollars_mode = ACTIVE_DOLLARS_MODE;
    if (WC.state.projectionsPreviewPayload?.user_profile) {
      WC.state.projectionsPreviewPayload.user_profile.projection_dollars_mode = ACTIVE_DOLLARS_MODE;
    }
  }

  async function getBaselineSnapshotClone(slug = ACTIVE_SCENARIO_SLUG) {
    const targetSlug = String(slug || DEFAULT_SCENARIO_SLUG);
    if (!BASELINE_SNAPSHOT_BY_SLUG.has(targetSlug)) {
      const snap =
        targetSlug === DEFAULT_SCENARIO_SLUG && WC.state.payload?.widgets && String(WC.state.payload?.datafiles?.active_slug || DEFAULT_SCENARIO_SLUG) === DEFAULT_SCENARIO_SLUG
          ? deepClone(WC.state.payload)
          : await fetchStaticJson(scenarioRelPath("demo_snapshot.json", targetSlug));
      BASELINE_SNAPSHOT_BY_SLUG.set(targetSlug, snap);
      if (!ACTIVE_DOLLARS_MODE) {
        ACTIVE_DOLLARS_MODE = String(snap?.user_profile?.projection_dollars_mode || "real");
      }
    }
    const clone = deepClone(BASELINE_SNAPSHOT_BY_SLUG.get(targetSlug));
    if (ACTIVE_DOLLARS_MODE && clone?.user_profile) clone.user_profile.projection_dollars_mode = ACTIVE_DOLLARS_MODE;
    return clone;
  }

  function parseJsonBody(rawBody) {
    if (!rawBody || typeof rawBody !== "string") return null;
    try {
      const parsed = JSON.parse(rawBody);
      return parsed && typeof parsed === "object" && !Array.isArray(parsed) ? parsed : null;
    } catch (_) { return null; }
  }

  function syncProjToolbarOverride(chosenKey = "", val = null) {
    const projOvr = WC.projections?.state?.PROJ_OVERRIDES;
    if (projOvr && typeof projOvr === "object") {
      for (const tk of ["retirement_return_basis", "optimization_goal", "return_haircut"]) projOvr[tk] = tk === chosenKey ? val : null;
    }
  }

  async function switchStaticDemoScenario(rawSlug, { silent = false } = {}) {
    const slug = String(rawSlug || "").trim();
    if (!slug || !getAvailableScenarioSlugs().includes(slug)) { notifyStaticDemoReadOnly(); return false; }
    if (slug === ACTIVE_SCENARIO_SLUG && String(WC.state.payload?.datafiles?.active_slug || "") === slug) return true;

    ACTIVE_DOLLARS_MODE = null;
    const nextSnap = await getBaselineSnapshotClone(slug);
    ACTIVE_SCENARIO_SLUG = slug;
    LAST_DEMO_OVR = {};
    syncProjToolbarOverride();
    WC.projections?.resetSsSweepUiState?.();
    WC.state.projectionsPreviewPayload = null;
    WC.state.whatIfResult = null;
    if (WC.accounts?.state) Object.assign(WC.accounts.state, { SELECTED_REGISTER_ACCOUNT_ID: "all", REGISTER_SEARCH_QUERY: "" });
    if (WC.portfolios?.state) Object.assign(WC.portfolios.state, { ACTIVE_PORTFOLIO_ID: "primary", CUSTOM_ZOOM_WINDOW: null, ACTIVE_TIMEFRAME: "max" });
    WC.state.payload = nextSnap;
    ACTIVE_DOLLARS_MODE = String(nextSnap?.user_profile?.projection_dollars_mode || "real");

    try {
      const nextUrl = new URL(window.location.href);
      if (slug === DEFAULT_SCENARIO_SLUG) nextUrl.searchParams.delete("scenario");
      else nextUrl.searchParams.set("scenario", slug);
      window.history.replaceState(null, "", `${nextUrl.pathname}${nextUrl.search}${nextUrl.hash}`);
    } catch (_) {}

    if (typeof WC.renderAll === "function") WC.renderAll();
    if (WC.getActiveTab?.() !== "settings") {
      const st = WC.getTab?.("settings");
      if (st?.onStateUpdated) st.onStateUpdated({ resetDirtyForms: true, payload: nextSnap });
      else WC.ui.applyStaticDemoSettingsLock?.();
    }
    if (WC.getActiveTab?.() === "accounts") WC.getTab?.("accounts")?.onActivated?.();
    if (!silent) WC.ui.showNotice(`Switched showcase scenario to ${String(nextSnap?.datafiles?.active_display_name || slug)}.`, false);
    return true;
  }

  async function handleStaticWhatIfPost(bodyObj) {
    const baseSnap = await getBaselineSnapshotClone();
    const rawBody = bodyObj && typeof bodyObj === "object" ? bodyObj : {};
    const toolbarKeySet = new Set(["retirement_return_basis", "optimization_goal", "return_haircut", "dp_precision"]);
    if (Object.keys(rawBody).some((k) => k !== "retirement_planning_mode" && !toolbarKeySet.has(k))) {
      throw makeBlockedDemoError(showStaticWhatIfError(WHAT_IF_CUSTOM_LEVER_BLOCKED_MSG));
    }
    if (Object.keys(rawBody).some((k) => toolbarKeySet.has(k))) {
      syncProjToolbarOverride();
      WC.state.projectionsPreviewPayload = null;
      LAST_DEMO_OVR = {};
      WC.ui.showNotice(WHAT_IF_BASELINE_PIVOT_NOTICE, false);
    }
    const baseMode = String(baseSnap?.user_profile?.retirement_planning_mode || "fixed_both").trim().toLowerCase();
    const reqMode = String(rawBody.retirement_planning_mode || baseMode || "fixed_both").trim().toLowerCase();
    const safeMode = reqMode === "solve_age" || reqMode === "solve_spend" ? reqMode : "fixed_both";
    return fetchStaticJson(scenarioRelPath(`api/projections/what_if/${encodeURIComponent(safeMode)}.json`));
  }

  async function resolveStaticTransactions(searchParams) {
    const txBundle = await fetchStaticJson(scenarioRelPath("api/transactions.json"));
    const baseState = WC.state.payload || (await getBaselineSnapshotClone());
    const allTxs = Array.isArray(txBundle?.transactions) ? txBundle.transactions : [];
    const allAccounts = baseState?.widgets?.account_registers?.accounts || [];

    const accountIdParam = searchParams.get("account_id");
    const portfolioIdParam = (searchParams.get("portfolio_id") || "").trim();
    const txTypeParam = (searchParams.get("tx_type") || "").trim().toLowerCase();
    const reconciledParam = searchParams.get("reconciled");
    const includeSuperseded = String(searchParams.get("include_superseded") || "false").toLowerCase() === "true";
    const includeClosedRaw = searchParams.get("include_closed");
    const includeClosed = includeClosedRaw === null || String(includeClosedRaw).toLowerCase() !== "false";
    const startDate = (searchParams.get("start_date") || "").trim().slice(0, 10);
    const endDate = (searchParams.get("end_date") || "").trim().slice(0, 10);
    const categoryParam = (searchParams.get("category") || "").trim();
    const bucketParam = (searchParams.get("bucket") || "").trim();
    const searchQuery = searchParams.get("search") || "";
    const rawSortBy = String(searchParams.get("sort_by") || "date").trim().toLowerCase();
    const normSortBy = ["date", "payee", "category", "amount"].includes(rawSortBy) ? rawSortBy : "date";
    const normSortDir = String(searchParams.get("sort_dir") || "desc").trim().toLowerCase() === "asc" ? "asc" : "desc";
    const offset = Math.max(0, Number(searchParams.get("offset") || 0) || 0);
    const rawLimit = Number(searchParams.get("limit") || 250);
    const limit = Math.min(5000, Math.max(1, Number.isFinite(rawLimit) ? rawLimit : 250));

    const invTypes = WC.domain?.INVESTMENT_ACCOUNT_TYPES;
    const isPortfolioMatch = (a) => (invTypes ? invTypes.has(String(a?.account_type || "").toLowerCase()) : Boolean(a?.portfolio_id)) && String(a.portfolio_id || "primary") === portfolioIdParam;
    const portfolioAcctIds = portfolioIdParam ? new Set(allAccounts.filter(isPortfolioMatch).map((a) => String(a.id))) : null;
    const preFiltered = allTxs.filter((t) => {
      if (portfolioAcctIds && !portfolioAcctIds.has(String(t.account_id))) return false;
      if (txTypeParam && String(t.tx_type || "").toLowerCase() !== txTypeParam) return false;
      if (reconciledParam !== null && reconciledParam !== "") {
        const wantRec = String(reconciledParam).toLowerCase() === "true" || String(reconciledParam) === "1";
        if (Boolean(t.reconciled) !== wantRec) return false;
      }
      return true;
    });

    const acctState = WC.accounts?.state;
    const filterFn = WC.accounts?.filterTransactionsClientSide;
    const sortFn = WC.accounts?.sortTransactionsClientSide;
    if (!acctState || typeof filterFn !== "function" || typeof sortFn !== "function") {
      throw new Error("Accounts register filter/sort helpers are not initialized.");
    }

    const REGISTER_STATE_KEYS = [
      "SELECTED_REGISTER_ACCOUNT_ID", "SHOW_CLOSED_ACCOUNTS", "SHOW_SUPERSEDED_ENTRIES",
      "REGISTER_START_DATE", "REGISTER_END_DATE", "SELECTED_EXACT_CATEGORY_KEY",
      "SELECTED_REGISTER_CATEGORY", "REGISTER_SEARCH_QUERY", "REGISTER_SORT_BY", "REGISTER_SORT_DIR",
    ];
    const saved = {};
    for (const k of REGISTER_STATE_KEYS) saved[k] = acctState[k];

    let sorted = [];
    let hiddenAfterEndCount = 0;
    try {
      acctState.SELECTED_REGISTER_ACCOUNT_ID = accountIdParam !== null && accountIdParam !== "" ? String(accountIdParam) : "all";
      acctState.SHOW_CLOSED_ACCOUNTS = includeClosed;
      acctState.SHOW_SUPERSEDED_ENTRIES = includeSuperseded;
      acctState.REGISTER_START_DATE = startDate;
      acctState.REGISTER_END_DATE = endDate;
      const isParentCat = Boolean(categoryParam && categoryParam.toLowerCase().startsWith("parent:"));
      const rawExact = !isParentCat && categoryParam ? categoryParam : "";
      acctState.SELECTED_EXACT_CATEGORY_KEY = rawExact.toLowerCase().startsWith("exact:") ? rawExact.slice(6).trim() : rawExact;
      acctState.SELECTED_REGISTER_CATEGORY = isParentCat
        ? categoryParam
        : !categoryParam && bucketParam && bucketParam.toLowerCase() !== "all" ? bucketParam : "all";
      acctState.REGISTER_SEARCH_QUERY = searchQuery;
      acctState.REGISTER_SORT_BY = normSortBy;
      acctState.REGISTER_SORT_DIR = normSortDir;

      const baseMatched = filterFn(preFiltered, allAccounts, baseState, { skipDateFilter: true });
      if (endDate) {
        hiddenAfterEndCount = baseMatched.filter((t) => String(t.posted_date || "").slice(0, 10) > endDate).length;
      }
      sorted = sortFn(
        baseMatched.filter((t) => {
          const dt = String(t.posted_date || "").slice(0, 10);
          return (!startDate || dt >= startDate) && (!endDate || dt <= endDate);
        })
      );
    } finally {
      Object.assign(acctState, saved);
    }

    const paged = sorted.slice(offset, offset + limit);
    const supersededCount = Number(
      txBundle?.superseded_transaction_count ?? allTxs.filter((t) => String(t.reconcile_status || "active") === "superseded").length
    );
    return {
      transactions: paged, total_count: sorted.length, truncated: offset + paged.length < sorted.length,
      hidden_after_end_count: hiddenAfterEndCount, superseded_transaction_count: supersededCount,
      sort_by: normSortBy, sort_dir: normSortDir,
    };
  }

  function restoreActiveSankeyPresetDates(byPeriodMap) {
    if (typeof document === "undefined") return "last_12m";
    const preset = document.querySelector("[data-sankey-preset].is-active")?.getAttribute("data-sankey-preset") || "12m";
    const periodKey = preset === "ytd" ? "ytd" : preset === "prior_yr" ? "last_calendar_year" : "last_12m";
    const win = byPeriodMap?.[periodKey];
    const startEl = document.getElementById("sankey-start-date");
    const endEl = document.getElementById("sankey-end-date");
    if (startEl && win?.start_date) startEl.value = String(win.start_date);
    if (endEl && win?.end_date) endEl.value = String(win.end_date);
    return periodKey;
  }

  async function resolveStaticSankey(searchParams) {
    const baseClone = await getBaselineSnapshotClone();
    const byPeriod = baseClone?.widgets?.cash_flow_run_rate?.sankey_by_period || {};
    const startDate = (searchParams.get("start_date") || "").trim().slice(0, 10);
    const endDate = (searchParams.get("end_date") || "").trim().slice(0, 10);
    for (const periodKey of ["last_12m", "last_calendar_year", "ytd"]) {
      const c = byPeriod[periodKey];
      if (c && String(c.start_date || "").slice(0, 10) === startDate && String(c.end_date || "").slice(0, 10) === endDate) {
        return fetchStaticJson(scenarioRelPath(`api/overview/sankey/${periodKey}.json`));
      }
    }
    const fallbackPeriod = restoreActiveSankeyPresetDates(byPeriod);
    WC.ui.showNotice(SANKEY_CUSTOM_NOTICE, false);
    return fetchStaticJson(scenarioRelPath(`api/overview/sankey/${fallbackPeriod}.json`));
  }

  async function resolveStaticBacktest(searchParams) {
    const baseClone = await getBaselineSnapshotClone();
    const pid = String(searchParams.get("portfolio_id") || "primary").trim() || "primary";
    const startParam = (searchParams.get("start") || "").trim().slice(0, 10);
    const endParam = (searchParams.get("end") || "").trim().slice(0, 10);
    if (!startParam && !endParam) {
      return fetchStaticJson(scenarioRelPath(`api/portfolio/backtest/${encodeURIComponent(pid)}/max.json`));
    }

    const portData =
      baseClone?.portfolios_data?.[pid] ||
      baseClone?.widgets?.portfolio_vs_alternatives?.portfolios_data?.[pid] ||
      baseClone?.widgets?.portfolio_vs_alternatives || {};
    const badgeEnd = String(portData?.sample_basis_badge?.end_date || endParam).slice(0, 10);
    const computeRangeFn = WC.portfolios?.computeRangeWindowDates;
    if (typeof computeRangeFn === "function" && badgeEnd) {
      for (const rk of ["1y", "3y", "5y", "10y"]) {
        const win = computeRangeFn(rk, badgeEnd);
        if (win && win.start === startParam && win.end === endParam) {
          return fetchStaticJson(scenarioRelPath(`api/portfolio/backtest/${encodeURIComponent(pid)}/${rk}.json`));
        }
      }
    }

    const curTf = WC.portfolios?.state?.ACTIVE_TIMEFRAME;
    const activeRk = ["1y", "3y", "5y", "10y"].includes(curTf) ? curTf : "max";
    setTimeout(() => {
      if (WC.portfolios?.state) {
        WC.portfolios.state.CUSTOM_ZOOM_WINDOW = null;
        WC.portfolios.state.ACTIVE_TIMEFRAME = activeRk;
        WC.portfolios.refreshActiveToolbarPillsDom?.();
      }
    }, 0);
    WC.ui.showNotice(BACKTEST_ZOOM_NOTICE, false);
    return fetchStaticJson(scenarioRelPath(`api/portfolio/backtest/${encodeURIComponent(pid)}/${activeRk}.json`));
  }

  function mergeProjectionDelta(baseClone, delta) {
    const pick = (k) => (delta[k] !== undefined ? delta[k] : baseClone[k]);
    const merged = {
      ...baseClone, solved_retirement_plan: pick("solved_retirement_plan"),
      active_profile_overrides: pick("active_profile_overrides"), retirement_basis: pick("retirement_basis"),
      plan_assumptions: pick("plan_assumptions"), widgets: { ...(baseClone.widgets || {}), ...(delta.widgets || {}) },
    };
    if (ACTIVE_DOLLARS_MODE && merged.user_profile) merged.user_profile.projection_dollars_mode = ACTIVE_DOLLARS_MODE;
    return merged;
  }

  async function resolveStaticDashboard(searchParams) {
    const baseClone = await getBaselineSnapshotClone();
    const baseProf = baseClone.user_profile || {};
    const defaults = {
      optimization_goal: String(baseProf.optimization_goal || "heirs"),
      retirement_return_basis: String(baseProf.retirement_return_basis || "auto"),
      return_haircut: String(baseProf.return_haircut || "0%"),
      retirement_planning_mode: String(baseProf.retirement_planning_mode || "fixed_both"),
      dp_precision: "standard",
    };
    const activeOvr = {};
    for (const key of PROJECTION_OVERRIDE_KEYS) {
      const val = searchParams.get(key);
      if (val !== null && val !== "" && String(val) !== defaults[key]) activeOvr[key] = String(val);
    }
    const activeKeys = Object.keys(activeOvr);
    if (activeKeys.length === 0) { LAST_DEMO_OVR = {}; return baseClone; }

    const manifest = await fetchStaticJson(scenarioRelPath("api/projections/manifest.json"));
    const overridesMap = (manifest && manifest.overrides) || {};
    const exactKey = activeKeys.sort().map((k) => `${k}=${activeOvr[k]}`).join("&");
    if (Object.prototype.hasOwnProperty.call(overridesMap, exactKey)) {
      LAST_DEMO_OVR = { ...activeOvr };
      return mergeProjectionDelta(baseClone, await fetchStaticJson(scenarioRelPath(`api/projections/overrides/${overridesMap[exactKey]}`)));
    }

    let chosenKey = activeKeys.find((k) => LAST_DEMO_OVR[k] !== activeOvr[k]) || activeKeys[activeKeys.length - 1];
    let singleKey = `${chosenKey}=${activeOvr[chosenKey]}`;
    if (!Object.prototype.hasOwnProperty.call(overridesMap, singleKey)) {
      const fallbackKey = activeKeys.find((k) => Object.prototype.hasOwnProperty.call(overridesMap, `${k}=${activeOvr[k]}`));
      if (!fallbackKey) { syncProjToolbarOverride(); WC.ui.showNotice(MULTI_LEVER_NOTICE, false); LAST_DEMO_OVR = {}; return baseClone; }
      chosenKey = fallbackKey;
      singleKey = `${chosenKey}=${activeOvr[chosenKey]}`;
    }

    syncProjToolbarOverride(chosenKey, activeOvr[chosenKey]);
    LAST_DEMO_OVR = { [chosenKey]: activeOvr[chosenKey] };
    WC.ui.showNotice(MULTI_LEVER_NOTICE, false);
    return mergeProjectionDelta(baseClone, await fetchStaticJson(scenarioRelPath(`api/projections/overrides/${overridesMap[singleKey]}`)));
  }

  const GLOBAL_STATIC_JSON_ROUTES = {
    "/api/network-access": "api/network-access.json", "/api/guides": "api/guides.json",
    "/api/legal": "api/legal.json", "/api/samples": "api/samples.json", "/api/scenarios": "api/scenarios.json",
  };
  const SCENARIO_STATIC_JSON_ROUTES = {
    "/api/accounts": "api/accounts.json", "/api/accounts/register-state": "api/accounts/register-state.json",
    "/api/portfolios": "api/portfolios.json", "/api/backup/export": "api/backup/export.json",
    "/api/overview/net-worth-history": "api/overview/net-worth-history.json",
  };

  async function staticDemoFetch(url, options = {}) {
    const method = String(options?.method || "GET").toUpperCase();
    const parsedUrl = new URL(String(url || ""), window.location.origin);
    const pathname = parsedUrl.pathname.replace(/\/+$/, "") || "/";

    if (method !== "GET" && method !== "HEAD") {
      const bodyObj = parseJsonBody(options?.body);
      if (method === "PATCH" && pathname === "/api/profile" && bodyObj) {
        const nonVerKeys = Object.keys(bodyObj).filter((k) => k !== "expected_version");
        if (nonVerKeys.length === 1 && nonVerKeys[0] === "projection_dollars_mode" && (bodyObj.projection_dollars_mode === "real" || bodyObj.projection_dollars_mode === "nominal")) {
          syncInMemoryDollarsMode(bodyObj.projection_dollars_mode);
          const baseClone = await getBaselineSnapshotClone();
          return { ...(WC.state.payload?.user_profile || baseClone.user_profile || {}) };
        }
      }
      if (method === "POST" && pathname === "/api/projections/what-if") return handleStaticWhatIfPost(bodyObj);
      throw makeBlockedDemoError();
    }

    if (pathname === "/api/runtime-config") return WC.state.runtimeConfig ? deepClone(WC.state.runtimeConfig) : fetchStaticJson("api/runtime-config.json");
    if (pathname === "/api/viz-config") { const v = WC.viz(); return v && Object.keys(v).length > 0 ? deepClone(v) : fetchStaticJson("api/viz-config.json"); }
    if (pathname === "/api/state/revision") return { state_revision: Number(WC.state.payload?.system_state?.state_revision || 1), active_datafile_slug: ACTIVE_SCENARIO_SLUG };
    if (pathname === "/api/progress") return { active: false, seq: 0, message: "", current: 0, total: 0, cancellable: false };
    if (Object.prototype.hasOwnProperty.call(GLOBAL_STATIC_JSON_ROUTES, pathname)) return fetchStaticJson(GLOBAL_STATIC_JSON_ROUTES[pathname]);
    if (Object.prototype.hasOwnProperty.call(SCENARIO_STATIC_JSON_ROUTES, pathname)) return fetchStaticJson(scenarioRelPath(SCENARIO_STATIC_JSON_ROUTES[pathname]));
    if (pathname.startsWith("/api/guides/")) return fetchStaticJson(`api/guides/${encodeURIComponent(decodeURIComponent(pathname.slice("/api/guides/".length)))}.json`);
    if (pathname.startsWith("/api/legal/")) return fetchStaticJson(`api/legal/${encodeURIComponent(decodeURIComponent(pathname.slice("/api/legal/".length)))}.json`);
    if (pathname.startsWith("/api/samples/")) {
      const name = decodeURIComponent(pathname.slice("/api/samples/".length)).replace(/\.json$/i, "");
      return fetchStaticJson(`api/samples/${encodeURIComponent(name)}.json`);
    }
    if (pathname === "/api/overview/sankey") return resolveStaticSankey(parsedUrl.searchParams);
    if (pathname === "/api/portfolio/trades") {
      const pid = String(parsedUrl.searchParams.get("portfolio_id") || "primary").trim() || "primary";
      return fetchStaticJson(scenarioRelPath(`api/portfolio/trades/${encodeURIComponent(pid)}.json`));
    }
    if (pathname === "/api/portfolio/backtest") return resolveStaticBacktest(parsedUrl.searchParams);
    if (pathname === "/api/transactions") return resolveStaticTransactions(parsedUrl.searchParams);
    if (pathname === "/api/projections/ss-sweep") {
      const eff = WC.projections?.getEffectiveProjectionsPayload?.(WC.state.payload) || WC.state.payload || (await getBaselineSnapshotClone());
      const sv = eff?.widgets?.decumulation_tax_projection?.saved_ss_sweep || {};
      const goal = String(parsedUrl.searchParams.get("optimization_goal") || sv.optimization_goal || "heirs");
      return { active_optimization_goal: goal, domain: sv.domain || null, by_goal: { [goal]: { complete: sv.complete || null, partial: sv.partial || null } } };
    }
    if (pathname === "/api/dashboard") return resolveStaticDashboard(parsedUrl.searchParams);
    throw makeBlockedDemoError();
  }

  async function staticDemoDownloadCsv(urlPath, fallbackFilename = "ebenezer_export.csv") {
    const parsedUrl = new URL(String(urlPath || ""), window.location.origin);
    const pathname = parsedUrl.pathname.replace(/\/+$/, "") || "/";
    let relCsv = "";
    let defaultName = fallbackFilename;
    if (pathname === "/api/export/transactions.csv") {
      relCsv = scenarioRelPath("api/export/transactions.csv");
      defaultName = fallbackFilename || "ebenezer_transactions.csv";
    } else if (pathname === "/api/export/positions.csv") {
      const pid = (parsedUrl.searchParams.get("portfolio_id") || "").trim();
      relCsv = scenarioRelPath(pid ? `api/export/positions_${encodeURIComponent(pid)}.csv` : "api/export/positions.csv");
      defaultName = fallbackFilename || "ebenezer_positions.csv";
    } else if (pathname === "/api/export/projections-schedule.csv") {
      const taxMode = parsedUrl.searchParams.get("tax_mode") === "no_conversions" ? "no_conversions" : "optimal";
      const dollarsMode = parsedUrl.searchParams.get("dollars_mode") === "nominal" ? "nominal" : "real";
      relCsv = scenarioRelPath(`api/export/projections-schedule_${taxMode}_${dollarsMode}.csv`);
      defaultName = fallbackFilename || `ebenezer_projections_${taxMode}_${dollarsMode}.csv`;
    } else {
      throw makeBlockedDemoError();
    }

    const csvText = await fetchStaticText(relCsv);
    const filename = defaultName || "ebenezer_export.csv";
    if (typeof document !== "undefined" && typeof Blob === "function" && typeof URL?.createObjectURL === "function") {
      const blob = new Blob([csvText], { type: "text/csv;charset=utf-8" });
      const blobUrl = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = blobUrl;
      anchor.download = filename;
      document.body.appendChild(anchor);
      anchor.click();
      anchor.remove();
      setTimeout(() => URL.revokeObjectURL(blobUrl), 1000);
    }
    return { filename, csvText };
  }

  function revealStaticDemoBanner() {
    if (typeof document === "undefined") return;
    const banner = document.getElementById("static-demo-banner");
    if (banner) banner.hidden = false;
  }

  function guardEventSourceInStaticDemo() {
    if (typeof window === "undefined" || typeof window.EventSource !== "function") return;
    const NativeEventSource = window.EventSource;
    function StaticDemoEventSource(url, cfg) {
      const s = String(url || "");
      if (s.includes("/api/events/stream") || s.startsWith("/api/")) {
        return { url: s, readyState: 2, close() {}, addEventListener() {}, removeEventListener() {} };
      }
      return new NativeEventSource(url, cfg);
    }
    Object.assign(StaticDemoEventSource, { CONNECTING: 0, OPEN: 1, CLOSED: 2 });
    window.EventSource = StaticDemoEventSource;
  }

  function revertSettingsControlsToBaseline() {
    const settingsTab = WC.getTab("settings");
    if (settingsTab && typeof settingsTab.onStateUpdated === "function" && WC.state.payload) {
      settingsTab.onStateUpdated({ resetDirtyForms: true, payload: WC.state.payload });
    } else WC.renderAll();
  }

  function blockDomEventWithNotice(e, customMessage) {
    e.preventDefault();
    e.stopImmediatePropagation();
    notifyStaticDemoReadOnly(customMessage);
  }

  function installStaticDemoInterceptors() {
    if (typeof document === "undefined" || document.__wcStaticDemoBound) return;
    document.__wcStaticDemoBound = true;
    revealStaticDemoBanner();
    WC.ui.openEbenezerDataOrBackupFile = async () => { notifyStaticDemoReadOnly(); return null; };

    document.addEventListener("click", (e) => {
      const target = e.target;
      if (!target || typeof target.closest !== "function") return;
      if (target.closest("[data-inline-cell]") && !target.closest("[data-toggle-split-tx], a[href]")) { blockDomEventWithNotice(e); return; }
      const portPill = target.closest("[data-select-portfolio-id]");
      if (portPill) {
        const activePid = String(WC.portfolios?.resolveActivePortfolioId?.(WC.state.payload) || "primary");
        if (portPill.getAttribute("data-select-portfolio-id") === activePid) { blockDomEventWithNotice(e); return; }
      }
      if (target.closest("#btn-run-what-if") && typeof WC.projections?.buildWhatIfRequestPayload === "function") {
        let reqPayload = null;
        try {
          const eff = WC.projections.getEffectiveProjectionsPayload ? WC.projections.getEffectiveProjectionsPayload(WC.state.payload) : WC.state.payload;
          reqPayload = WC.projections.buildWhatIfRequestPayload(eff) || {};
        } catch (_) { return; }
        const allowed = new Set(PROJECTION_OVERRIDE_KEYS);
        if (Object.keys(reqPayload).some((k) => !allowed.has(k))) {
          blockDomEventWithNotice(e, showStaticWhatIfError(WHAT_IF_CUSTOM_LEVER_BLOCKED_MSG));
          return;
        }
      }
      if (target.closest(BLOCKED_CLICK_SELECTOR)) blockDomEventWithNotice(e);
    }, true);

    document.addEventListener("dblclick", (e) => {
      const target = e.target;
      if (target?.closest?.("[data-inline-cell]") && !target.closest("[data-toggle-split-tx], a[href]")) blockDomEventWithNotice(e);
    }, true);

    document.addEventListener("keydown", (e) => {
      if (e.key !== "Enter") return;
      const target = e.target;
      if (!target || typeof target.closest !== "function") return;
      if (target.closest("#spending-categories-settings-card tr[data-settings-cat-row]")) { revertSettingsControlsToBaseline(); blockDomEventWithNotice(e); return; }
      if (target.matches?.('[id$="-payee-rule-pattern"], [id$="-payee-rule-norm"]')) blockDomEventWithNotice(e);
    }, true);

    document.addEventListener("input", (e) => { if (e.target && e.target.id === "prof-dollars-mode") e.stopImmediatePropagation(); }, true);

    document.addEventListener("submit", (e) => {
      const form = e.target;
      if (form && typeof form.closest === "function" && (form.matches("#profile-form, #settings-category-add-form") || form.closest("dialog"))) {
        blockDomEventWithNotice(e);
      }
    }, true);

    document.addEventListener("change", (e) => {
      const target = e.target;
      if (!target || typeof target.closest !== "function") return;
      const elId = String(target.id || "");
      if (elId === "sankey-start-date" || elId === "sankey-end-date") {
        restoreActiveSankeyPresetDates(WC.state.payload?.widgets?.cash_flow_run_rate?.sankey_by_period);
        e.preventDefault(); e.stopImmediatePropagation(); WC.ui.showNotice(SANKEY_CUSTOM_NOTICE, false); return;
      }
      if (elId === "app-bar-datafile-select" || elId === "settings-datafile-select") {
        e.preventDefault(); e.stopImmediatePropagation();
        const chosen = String(target.value || "").trim();
        switchStaticDemoScenario(chosen).catch(() => { target.value = ACTIVE_SCENARIO_SLUG; notifyStaticDemoReadOnly(); });
        return;
      }
      if (FILE_INPUT_IDS.has(elId)) { try { target.value = ""; } catch (_) {} blockDomEventWithNotice(e); return; }
      if (target.getAttribute("data-action") === "toggle-stage3-sepp") { target.checked = Boolean(WC.state.payload?.user_profile?.enable_sepp); blockDomEventWithNotice(e); return; }
      if (target.closest("#spending-categories-settings-card tr[data-settings-cat-row]")) { revertSettingsControlsToBaseline(); blockDomEventWithNotice(e); return; }
      if (elId === "prof-dollars-mode") {
        syncInMemoryDollarsMode(target.value); revertSettingsControlsToBaseline(); WC.projections?.rerenderProjectionsTab?.(); e.stopImmediatePropagation(); return;
      }
      if (BLOCKED_SETTINGS_CHANGE_IDS.has(elId) || target.closest("#profile-form")) { revertSettingsControlsToBaseline(); blockDomEventWithNotice(e); }
    }, true);

    document.addEventListener("focusout", (e) => {
      const target = e.target;
      if (!target || typeof target.closest !== "function") return;
      const catRow = target.closest("#spending-categories-settings-card tr[data-settings-cat-row]");
      if (catRow) {
        if (catRow.isConnected && WC.ui.hasDirtySettingsCategoryRows?.()) { revertSettingsControlsToBaseline(); notifyStaticDemoReadOnly(); }
        e.preventDefault(); e.stopImmediatePropagation(); return;
      }
      if (target.closest("#profile-form")) {
        const tag = String(target.tagName || "").toUpperCase();
        if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") {
          const st = WC.getTab("settings");
          if (st?.hasUncommittedOrInFlight?.() || st?.hasInvalidSettingsInputs?.()) { revertSettingsControlsToBaseline(); notifyStaticDemoReadOnly(); }
          e.stopImmediatePropagation();
        }
      }
    }, true);
  }

  function applyInitialUrlScenarioIfPresent() {
    try {
      const reqSlug = String(new URLSearchParams(window.location.search).get("scenario") || "").trim();
      if (!reqSlug || reqSlug === DEFAULT_SCENARIO_SLUG) return;
      if (WC.state.payload?.widgets) {
        switchStaticDemoScenario(reqSlug, { silent: true }).catch(() => {});
      } else if (getAvailableScenarioSlugs().includes(reqSlug)) {
        ACTIVE_SCENARIO_SLUG = reqSlug;
      }
    } catch (_) {}
  }

  const initStaticDemoDom = () => { revealStaticDemoBanner(); installStaticDemoInterceptors(); };
  WC.staticDemoFetch = staticDemoFetch;
  WC.staticDemoDownloadCsv = staticDemoDownloadCsv;
  WC.switchStaticDemoScenario = switchStaticDemoScenario;
  guardEventSourceInStaticDemo();
  revealStaticDemoBanner();
  if (typeof document !== "undefined") {
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", revealStaticDemoBanner, { once: true });
    installStaticDemoInterceptors();
  }
  WC.registerCoreInit(() => { initStaticDemoDom(); applyInitialUrlScenarioIfPresent(); WC.ui.applyStaticDemoSettingsLock?.(); });
})();
