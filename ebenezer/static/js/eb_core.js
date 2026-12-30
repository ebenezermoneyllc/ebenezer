/**
 * Ebenezer Money Core Runtime (`eb_core.js`) — shared `window.WC` namespace, visual token hydration,
 * API transport, busy lock, confirmations, freshness popover, tab routing, and revision watcher.
 */
(function () {
  "use strict";

  const TEXT_KEY = window.EB_TEXT_KEY;
  if (!TEXT_KEY || typeof TEXT_KEY.key !== "function" || typeof TEXT_KEY.display !== "function") {
    throw new Error("eb_text_key.js must load before eb_core.js");
  }

  const TAB_IDS = ["overview", "accounts", "portfolios", "projections", "reports", "guides", "settings"];
  const WIDE_WIDGET_IDS = new Set([
    "net_worth_history", "cash_flow_sankey", "account_registers", "portfolio_vs_alternatives",
    "monte_carlo_cones", "lifecycle_telemetry", "decumulation_tax_projection", "capex_register",
  ]);
  const LEGAL_SLUGS = ["about", "privacy", "terms", "disclaimer"];
  const HEX_VALID_RE = new RegExp("^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$");
  const FIELD_LABELS = {
    plan_end_age: "Plan through age", spouse_plan_end_age: "Partner plan through age",
    retirement_age: "Retirement age", spouse_retirement_age: "Partner retirement age",
    birth_year: "Birth year", spouse_birth_year: "Partner birth year",
    age: "Current age", spouse_age: "Partner age",
    person_1_name: "Person 1 name", person_2_name: "Person 2 name",
    filing_status: "Tax filing status", household_size: "Tax household size",
    state: "State", state_tax_rate: "State tax rate", local_tax_rate: "Local / city tax rate",
    future_state: "Planned future state", future_state_year: "Move year", extend_salt_cap: "Extend $40,000 SALT cap",
    asset_location_mode: "Account asset placement", itemized_deduction_mode: "Itemized deductions mode",
    starting_property_tax_annual: "Estimated property tax", starting_mortgage_interest_annual: "Estimated mortgage interest",
    starting_charitable_annual: "Estimated charitable gifts", starting_medical_annual: "Estimated medical expenses",
    override_property_tax_annual: "Custom property tax", override_mortgage_interest_annual: "Custom mortgage interest",
    override_charitable_annual: "Custom charitable gifts", override_medical_annual: "Custom medical expenses",
    is_deductible_mortgage: "Deductible home mortgage", user_timezone: "Household time zone",
    swr_target_pct: "Target withdrawal rate", planned_retirement_spend: "Planned retirement budget",
    retirement_spend_mode: "Retirement budget mode", bootstrap_threshold_months: "Starting estimates threshold",
    starting_net_pay_annual: "Estimated net take-home pay",
    starting_spending_annual: "Estimated yearly spending",
    starting_trad_contrib_annual: "Estimated pre-tax contributions",
    starting_roth_hsa_contrib_annual: "Estimated Roth / HSA contributions",
    joint_paycheck_p1_share_pct: "Joint paycheck Person 1 share",
    ss_annual_fra: "Social Security at age 67",
    spouse_ss_annual_fra: "Partner Social Security at age 67",
    ss_claim_age: "Social Security claiming age",
    spouse_ss_claim_age: "Partner Social Security claiming age",
    pension_annual: "Annual pension",
    spouse_pension_annual: "Partner annual pension",
    pension_start_age: "Pension start age",
    pension_end_age: "Pension end age",
    spouse_pension_start_age: "Partner pension start age",
    spouse_pension_end_age: "Partner pension end age",
    aca_benchmark_premium: "Pre-65 health benchmark",
    prior_2yr_magi: "2-year lookback MAGI",
    prior_1yr_magi: "Prior-year MAGI",
    legacy_tax_rate: "Heir marginal tax rate",
    optimization_goal: "Tax planning goal",
    inflation_rate: "Assumed inflation rate",
    projection_dollars_mode: "Projection dollars mode",
    spending_policy: "Retirement spending rule",
    swr_adjustment: "Guardrail adjustment share",
    change_cap_upper: "Max yearly spending raise",
    change_cap_lower: "Max yearly spending cut",
    withdrawal_floor: "Minimum spending floor",
    mc_runs: "Monte Carlo runs",
    slippage_rate_pct: "Trading slippage rate",
    defensive_sweep_ticker: "Defensive cash ticker",
    tracked_market_tickers: "Market strip tickers",
    return_haircut: "Return stress adjustment",
    retirement_return_basis: "Historical return basis",
    net_take_home_pay: "Net take-home pay",
    annual_spending: "Annual spending",
    account_id: "Account",
    "accounts.name": "Account name",
    account_type: "Account type",
    owner: "Account owner",
    apy_percent: "Interest rate (APY)",
    inherited_death_year: "Original owner death year",
    inherited_rule: "Inherited withdrawal rule",
    inherited_final_year: "Final distribution year",
    inherited_initial_divisor: "Starting Table I factor",
    posted_date: "Date",
    tx_type: "Entry type",
    amount: "Amount",
    description: "Description",
    category: "Category",
    ticker: "Ticker symbol",
    shares_delta: "Shares",
    price_per_share: "Price per share",
    fee: "Commission / fee",
    cost_basis_delta: "Cost basis change",
    transfer_account_id: "Transfer account",
    as_of_date: "Statement date",
    target_cash_balance: "Statement ending cash",
    statement_opening_balance: "Statement opening balance",
    opening_cash_balance: "Opening cash balance",
    target_positions: "Statement holdings",
    opening_positions: "Opening holdings",
    "target_positions.target_shares": "Statement shares",
    target_shares: "Statement shares",
    shares: "Shares",
    cost_basis_total: "Total cost basis",
    cost_basis: "Cost basis",
    "capex_link.end_year": "End year",
    "capex_link.recurrence_years": "Repeat every (years)",
    "capex_link.ongoing_annual_spend_delta": "Ongoing yearly spending change",
    end_year: "End year",
    start_year: "Start year",
    target_date: "Target date",
    created_date: "Saving start date",
    recurrence_years: "Repeat every (years)",
    ongoing_annual_spend_delta: "Ongoing yearly spending change",
    cost: "Cost or proceeds",
    funding_source: "Funding source",
    funding_account_id: "Funding account",
    annual_max_dollars: "Annual Max",
    flow_group: "Flow group",
    tax_group: "Tax schedule / form",
    category_key: "Category key",
    new_category_key: "Category key",
    display_name: "Display name",
    match_pattern: "Payee match text",
    normalized_payee: "Clean display name",
  };
  function isJointPartnerActive(filingStatus, hasPartner) {
    return Boolean(hasPartner) && String(filingStatus || "").trim().toLowerCase() === "married_filing_jointly";
  }
  const isStaticDemo = () => RUNTIME_CONFIG?.mode === "static_demo";

  function parseJsonScriptElement(elementId, fallbackObj) {
    if (typeof document === "undefined") return fallbackObj;
    const el = document.getElementById(elementId);
    if (!el || !el.textContent || !el.textContent.trim()) return fallbackObj;
    try {
      const parsed = JSON.parse(el.textContent);
      return parsed && typeof parsed === "object" ? parsed : fallbackObj;
    } catch (_) {
      return fallbackObj;
    }
  }

  let RUNTIME_CONFIG = { mode: "local", ...parseJsonScriptElement("runtime-config-data", {}) };
  let VIZ_CONFIG = parseJsonScriptElement("ebenezer-viz-config", null);
  if (!VIZ_CONFIG || typeof VIZ_CONFIG !== "object" || !VIZ_CONFIG.semantic) {
    VIZ_CONFIG = (RUNTIME_CONFIG && RUNTIME_CONFIG.viz_config) || {};
  }
  window.EBENEZER_VIZ_CONFIG = VIZ_CONFIG;

  let STATE = null;
  let CURRENT_REVISION = 1;
  let CURRENT_DATAFILE_SLUG = "";
  let PROJECTIONS_PREVIEW_PAYLOAD = null;
  let WHAT_IF_RESULT = null;
  let WHAT_IF_SOURCE_REVISION = 0;
  let BUSY_DEPTH = 0;
  let NOTICE_TIMER = null;
  let DEFERRED_DIALOG_REFRESH_REV = 0;
  let ACTIVE_LEGAL_SLUG = null;
  let LAST_APP_TAB = "overview";
  let TAB_NAV_SEQ = 0;
  let PROJECTIONS_HYDRATE_PROMISE = null;
  let SUPPRESSED_PROGRAMMATIC_HASH = null;
  let SUPPRESSED_HASH_CLEAR_TIMER = null;

  const TAB_REGISTRY = new Map();
  const CORE_INIT_HOOKS = [];

  function normalizeHashToken(rawHash) {
    return String(rawHash || "")
      .replace(/^#\/?/, "")
      .split("?")[0]
      .trim()
      .replace(/\/+$/, "")
      .toLowerCase();
  }

  function legalSlugFromHash(rawHash) {
    const clean = normalizeHashToken(rawHash);
    return LEGAL_SLUGS.includes(clean) ? clean : null;
  }

  function normalizeTabId(rawTab) {
    const clean = normalizeHashToken(rawTab);
    if (clean === "portfolio") return "portfolios";
    if (clean === "retirement") return "projections";
    if (clean === "reports" || clean.startsWith("reports/")) return "reports";
    if (clean === "guides" || clean.startsWith("guides/")) return "guides";
    return TAB_IDS.includes(clean) ? clean : "overview";
  }

  function tabFromHash() {
    if (typeof window === "undefined") return "overview";
    return normalizeTabId(window.location.hash || "");
  }

  let ACTIVE_TAB = tabFromHash();
  LAST_APP_TAB = ACTIVE_TAB;
  if (typeof window !== "undefined") {
    ACTIVE_LEGAL_SLUG = legalSlugFromHash(window.location.hash || "");
  }

  function viz() {
    return VIZ_CONFIG || window.EBENEZER_VIZ_CONFIG || {};
  }

  function rgba(hexColor, alpha) {
    const clean = String(hexColor || "").trim();
    if (!HEX_VALID_RE.test(clean)) {
      throw new Error(`Invalid hex color token: ${clean}`);
    }
    const alphaNum = Number(alpha);
    if (!Number.isFinite(alphaNum) || alphaNum < 0 || alphaNum > 1) {
      throw new Error(`Invalid alpha value: ${alpha}`);
    }
    let digits = clean.slice(1);
    if (digits.length === 3) {
      digits = digits[0] + digits[0] + digits[1] + digits[1] + digits[2] + digits[2];
    }
    const r = parseInt(digits.slice(0, 2), 16);
    const g = parseInt(digits.slice(2, 4), 16);
    const b = parseInt(digits.slice(4, 6), 16);
    const aStr = Number(alphaNum.toFixed(4)).toString();
    return ["rg", "ba(", r, ", ", g, ", ", b, ", ", aStr, ")"].join("");
  }

  // -------------------------------------------------------------------------
  // Formatters & Utilities
  // -------------------------------------------------------------------------
  function fmtCurrency(val) {
    const n = Number(val || 0);
    const sign = n < 0 ? "-" : "";
    return sign + "$" + Math.abs(n).toLocaleString("en-US", { maximumFractionDigits: 0 });
  }

  function fmtCurrencyExact(val) {
    const n = Number(val || 0);
    const sign = n < 0 ? "-" : "";
    const absVal = Math.abs(n);
    const hasCents = Math.abs(absVal - Math.round(absVal)) > 0.004;
    return (
      sign +
      "$" +
      absVal.toLocaleString("en-US", {
        minimumFractionDigits: hasCents ? 2 : 0,
        maximumFractionDigits: hasCents ? 2 : 0,
      })
    );
  }

  function fmtSignedCurrency(val) {
    const n = Number(val || 0);
    if (Math.abs(n) < 0.5) return "$0";
    return (n > 0 ? "+" : "") + fmtCurrency(n);
  }

  function fmtSignedCurrencyExact(val) {
    const n = Number(val || 0);
    if (Math.abs(n) < 0.005) return "$0";
    return (n > 0 ? "+" : "") + fmtCurrencyExact(n);
  }

  function fmtShares(val) {
    const n = Number(val || 0);
    return n.toLocaleString("en-US", { maximumFractionDigits: 4 });
  }

  function fmtPct(val, digits = 1) {
    return Number(val || 0).toFixed(digits) + "%";
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function escapePlotlyText(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  const LEGACY_TZ_MAP = {
    "Etc/UTC": "UTC", "US/Eastern": "America/New_York", "US/Central": "America/Chicago",
    "US/Mountain": "America/Denver", "US/Arizona": "America/Phoenix",
    "US/Pacific": "America/Los_Angeles", "US/Alaska": "America/Anchorage", "US/Hawaii": "Pacific/Honolulu",
  };

  function normalizeClientTimezone(rawTz) {
    const clean = LEGACY_TZ_MAP[String(rawTz || "").trim()] || String(rawTz || "").trim();
    if (!clean || clean.length > 64 || /\s|\\|\.\.|\/\/|^\/|\/$|^Etc\/GMT|^(?:[+-]|(?:UTC|GMT)[+-])/i.test(clean)) return "";
    if (clean !== "UTC" && !clean.includes("/")) return "";
    const ianaList = RUNTIME_CONFIG?.defaults?.iana_timezones;
    if (Array.isArray(ianaList) && ianaList.length > 0 && !ianaList.includes(clean)) return "";
    try { new Intl.DateTimeFormat("en-CA", { timeZone: clean }); return clean; } catch (_) { return ""; }
  }

  function detectBrowserTimezone() {
    try {
      const detected = normalizeClientTimezone(Intl.DateTimeFormat().resolvedOptions().timeZone);
      if (detected) return detected;
    } catch (_) { /* ignore */ }
    return normalizeClientTimezone(RUNTIME_CONFIG?.defaults?.default_user_timezone) || "America/New_York";
  }

  function resolveUserTimezone() {
    const saved = normalizeClientTimezone(STATE?.user_profile?.user_timezone);
    if (saved) return saved;
    return normalizeClientTimezone(RUNTIME_CONFIG?.defaults?.default_user_timezone) || "America/New_York";
  }

  function todayIsoLocal(tzOverride) {
    const activeTz = normalizeClientTimezone(tzOverride) || resolveUserTimezone();
    try {
      const parts = new Intl.DateTimeFormat("en-CA", {
        timeZone: activeTz, year: "numeric", month: "2-digit", day: "2-digit",
      }).formatToParts(new Date());
      const yr = parts.find((p) => p.type === "year")?.value;
      const mo = parts.find((p) => p.type === "month")?.value;
      const dy = parts.find((p) => p.type === "day")?.value;
      if (yr && mo && dy) return `${yr}-${mo}-${dy}`;
    } catch (_e) { /* fallback below */ }
    const d = new Date();
    return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
  }

  function humanizeValidationText(rawText) {
    let out = String(rawText || "");
    for (const [k, label] of Object.entries(FIELD_LABELS)) {
      if (k.includes(".")) {
        out = out.replace(new RegExp(`\\b${k.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}\\b`, "g"), label);
      }
    }
    for (const [k, label] of Object.entries(FIELD_LABELS)) {
      if (!k.includes(".") && k.includes("_")) {
        out = out.replace(new RegExp(`\\b${k}\\b`, "g"), label);
      }
    }
    return out;
  }

  function formatValidationLoc(rawLoc) {
    if (!Array.isArray(rawLoc) || rawLoc.length === 0) return "";
    const parts = rawLoc.filter((s) => s !== "body" && s !== "query" && s !== "path");
    if (parts.length === 0) return "";
    const joined = parts.join(".");
    if (FIELD_LABELS[joined]) return FIELD_LABELS[joined];
    const nonNumeric = parts.filter((s) => !/^\d+$/.test(String(s))).map(String);
    const numericIdx = parts.find((s) => /^\d+$/.test(String(s)));
    const collapsedKey = nonNumeric.join(".");
    const leafKey = nonNumeric[nonNumeric.length - 1] || "";
    const baseLabel =
      FIELD_LABELS[collapsedKey] ||
      FIELD_LABELS[leafKey] ||
      humanizeValidationText(leafKey || joined);
    if (numericIdx !== undefined && baseLabel) {
      return `${baseLabel} (row ${Number(numericIdx) + 1})`;
    }
    return baseLabel;
  }

  function formatApiErrorDetail(errBody, fallback) {
    const det = errBody?.detail;
    if (typeof det === "string" && det.trim()) return humanizeValidationText(det);
    if (Array.isArray(det) && det.length > 0) {
      return det
        .map((it) => {
          if (typeof it === "string") return humanizeValidationText(it);
          const friendlyLoc = formatValidationLoc(it?.loc);
          const msg = humanizeValidationText(String(it?.msg || JSON.stringify(it)));
          return friendlyLoc ? `${friendlyLoc}: ${msg}` : msg;
        })
        .join("; ");
    }
    return det ? JSON.stringify(det) : fallback;
  }

  function triggerJsonDownload(filename, dataObj) {
    const blob = new Blob([JSON.stringify(dataObj, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = filename;
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  async function downloadCsvFromUrl(urlPath, fallbackFilename = "ebenezer_export.csv") {
    if (isStaticDemo() && typeof window.WC?.staticDemoDownloadCsv === "function") return window.WC.staticDemoDownloadCsv(urlPath, fallbackFilename);
    const resp = await fetch(urlPath, {
      method: "GET",
      credentials: "same-origin",
      headers: { Accept: "text/csv, text/plain;q=0.9, */*;q=0.1" },
    });
    if (!resp.ok) {
      let detail = `CSV export failed (HTTP ${resp.status})`;
      try {
        const errJson = await resp.json();
        detail = formatApiErrorDetail(errJson, detail);
      } catch (_) {
        // Non-JSON error body
      }
      const err = new Error(detail);
      err.status = resp.status;
      throw err;
    }
    const csvText = await resp.text();
    let resolvedFilename = fallbackFilename;
    const disp =
      (resp.headers &&
        typeof resp.headers.get === "function" &&
        resp.headers.get("content-disposition")) ||
      "";
    const fnameMatch = /filename="?([^";\r\n]+)"?/i.exec(disp);
    if (fnameMatch && fnameMatch[1]) {
      resolvedFilename = fnameMatch[1].trim();
    }
    const blob = new Blob([csvText], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = resolvedFilename;
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    return { filename: resolvedFilename, csvText };
  }

  function showNotice(message, isError = false) {
    const el = document.getElementById("ui-notice-banner");
    if (!el) return;
    if (NOTICE_TIMER) {
      clearTimeout(NOTICE_TIMER);
      NOTICE_TIMER = null;
    }
    if (!message) {
      el.hidden = true;
      el.textContent = "";
      el.classList.remove("is-error");
      return;
    }
    el.textContent = message;
    el.classList.toggle("is-error", Boolean(isError));
    el.hidden = false;
    NOTICE_TIMER = setTimeout(() => {
      if (el.textContent === message) {
        el.hidden = true;
        el.textContent = "";
        el.classList.remove("is-error");
      }
      NOTICE_TIMER = null;
    }, isError ? 6000 : 3500);
  }

  // Local FastAPI Transport
  // -------------------------------------------------------------------------
  const INTERACTIVE_API_TIMEOUT_MS = 30000;
  const LONG_RUNNING_API_PREFIXES = [
    "/api/backup/",
    "/api/transactions/import-",
    "/api/transactions/preview-",
    "/api/market-data/",
    "/api/poll/",
    "/api/portfolio/refresh",
    "/api/dashboard",
    "/api/projections/what-if",
    "/api/datafiles/",
  ];

  function isLongRunningApiRoute(urlStr) {
    const pathOnly = String(urlStr || "").split("?")[0];
    return LONG_RUNNING_API_PREFIXES.some(
      (prefix) => pathOnly === prefix || pathOnly.startsWith(prefix)
    );
  }

  async function serverFetchJson(url, options = {}) {
    if (isStaticDemo() && typeof window.WC?.staticDemoFetch === "function") return window.WC.staticDemoFetch(url, options);
    const { timeoutMs, ...fetchOpts } = options || {};
    const headers = { ...(fetchOpts.headers || {}) };
    if (!(fetchOpts.body instanceof FormData) && !headers["Content-Type"]) {
      headers["Content-Type"] = "application/json";
    }
    const effTimeoutMs =
      timeoutMs !== undefined && timeoutMs !== null
        ? Number(timeoutMs)
        : !fetchOpts.signal &&
            !isLongRunningApiRoute(url) &&
            typeof AbortController === "function"
          ? Number(
              (typeof window !== "undefined" && window.__WC_INTERACTIVE_TIMEOUT_MS) ||
                INTERACTIVE_API_TIMEOUT_MS
            )
          : 0;
    let timeoutCtrl = null;
    let timeoutId = null;
    let timedOut = false;
    if (
      Number.isFinite(effTimeoutMs) &&
      effTimeoutMs > 0 &&
      !fetchOpts.signal &&
      typeof AbortController === "function"
    ) {
      timeoutCtrl = new AbortController();
      const setTm =
        typeof window !== "undefined" && typeof window.setTimeout === "function"
          ? window.setTimeout.bind(window)
          : setTimeout;
      timeoutId = setTm(() => {
        timedOut = true;
        try {
          timeoutCtrl.abort();
        } catch (_) {}
      }, effTimeoutMs);
      if (timeoutId && typeof timeoutId.unref === "function") {
        timeoutId.unref();
      }
    }
    let resp;
    let parsed = null;
    try {
      resp = await fetch(url, {
        credentials: "same-origin",
        ...fetchOpts,
        ...(timeoutCtrl ? { signal: timeoutCtrl.signal } : {}),
        headers,
      });
      try {
        parsed = await resp.json();
      } catch (_) {
        parsed = null;
      }
    } catch (fetchErr) {
      if (timedOut || (timeoutCtrl && fetchErr && fetchErr.name === "AbortError")) {
        const toErr = new Error(
          "Request timed out — your phone or VPN connection may have reconnected. Tap Save again to retry."
        );
        toErr.code = "TIMEOUT";
        throw toErr;
      }
      throw fetchErr;
    } finally {
      if (timeoutId !== null) {
        const clrTm =
          typeof window !== "undefined" && typeof window.clearTimeout === "function"
            ? window.clearTimeout.bind(window)
            : clearTimeout;
        clrTm(timeoutId);
      }
    }
    if (!resp.ok) {
      if (resp.status === 401 && parsed?.error_code === "passcode_required" && typeof window !== "undefined" && typeof window.location?.reload === "function") {
        window.location.reload();
      }
      const err = new Error(formatApiErrorDetail(parsed, `HTTP ${resp.status}`));
      err.status = resp.status;
      err.payload = parsed;
      throw err;
    }
    if (typeof url === "string" && url.includes("/api/snapshot/export") && parsed && typeof parsed === "object") {
      void syncProfileState(parsed, { refreshRevision: false });
    }
    return parsed;
  }

  async function apiRequest(url, options = {}) {
    return serverFetchJson(url, options);
  }

  function clearStaleWhatIfResultIfNeeded(resetDirtyForms = false) {
    if (
      resetDirtyForms ||
      (WHAT_IF_RESULT && WHAT_IF_SOURCE_REVISION > 0 && CURRENT_REVISION > WHAT_IF_SOURCE_REVISION)
    ) {
      WHAT_IF_RESULT = null;
      WHAT_IF_SOURCE_REVISION = 0;
    }
  }

  let ACCOUNTS_DIRTY_FOR_FULL = false;
  function applyLocalRevisionNumber(nextRevRaw, { fullSync = false } = {}) {
    const nextRev = Number(nextRevRaw || 0);
    if (!Number.isFinite(nextRev) || nextRev <= 0) return;
    if (fullSync || nextRev > CURRENT_REVISION) CURRENT_REVISION = nextRev;
    if (fullSync) ACCOUNTS_DIRTY_FOR_FULL = false;
    if (CURRENT_REVISION >= DEFERRED_DIALOG_REFRESH_REV) DEFERRED_DIALOG_REFRESH_REV = 0;
    clearStaleWhatIfResultIfNeeded(false);
    if (STATE?.system_state) STATE.system_state.state_revision = CURRENT_REVISION;
    if (STATE?.widgets?.sync_and_polling_status) {
      STATE.widgets.sync_and_polling_status.state_revision = CURRENT_REVISION;
    }
    if (typeof document !== "undefined") {
      const revEl = document.getElementById("freshness-revision");
      if (revEl) revEl.textContent = `Rev #${CURRENT_REVISION.toLocaleString("en-US")}`;
    }
  }

  function applyUpdatedProfile(updatedProfileOrMeta) {
    if (updatedProfileOrMeta && typeof updatedProfileOrMeta === "object") {
      if (STATE) {
        if (updatedProfileOrMeta.user_profile_version != null) {
          const verNum = Number(updatedProfileOrMeta.user_profile_version);
          if (Number.isFinite(verNum) && verNum > 0) STATE.user_profile = { ...(STATE.user_profile || {}), version: verNum };
        } else {
          const { state_revision: _sr, ok: _ok, ...profFields } = updatedProfileOrMeta;
          if (Object.keys(profFields).length > 0) STATE.user_profile = { ...(STATE.user_profile || {}), ...profFields };
        }
        const syncWid = STATE.widgets?.sync_and_polling_status;
        if (syncWid) {
          for (const k of ["market_poll_interval", "intraday_poll_interval", "projection_poll_interval"]) {
            if (updatedProfileOrMeta[k]) syncWid[k] = updatedProfileOrMeta[k];
          }
          if (updatedProfileOrMeta.enable_simplefin !== undefined) syncWid.enable_simplefin = Boolean(updatedProfileOrMeta.enable_simplefin);
        }
        renderHeaderAndTabs();
      }
      if (updatedProfileOrMeta.state_revision != null) applyLocalRevisionNumber(updatedProfileOrMeta.state_revision);
    }
    for (const handlers of TAB_REGISTRY.values()) {
      handlers?.onProfileSynced?.(STATE?.user_profile || updatedProfileOrMeta);
    }
    return STATE?.user_profile || updatedProfileOrMeta;
  }

  async function syncRevisionFromServer() {
    try {
      const st = await serverFetchJson("/api/state/revision");
      if (st && st.state_revision != null) applyLocalRevisionNumber(st.state_revision);
    } catch (_) { /* Non-fatal if revision endpoint is transiently unreachable */ }
    return CURRENT_REVISION;
  }

  async function syncProfileState(updatedProfileOrMeta, { refreshRevision = true } = {}) {
    const res = applyUpdatedProfile(updatedProfileOrMeta);
    if (refreshRevision && !(updatedProfileOrMeta && updatedProfileOrMeta.state_revision != null)) {
      await syncRevisionFromServer();
    }
    return res;
  }

  async function importTransactionFileUnified({ accountId, filename, fileObj = null, rawText, columnMapping = null, saveMapping = false }) {
    const resolvedName = filename || (fileObj && fileObj.name) || "statement.csv";
    const fd = new FormData();
    fd.append("account_id", String(accountId));
    if (fileObj) fd.append("file", fileObj, resolvedName);
    else if (typeof rawText === "string") fd.append("file", new Blob([rawText], { type: "text/csv" }), resolvedName);
    else throw new Error("Provide a statement file or CSV text to import.");
    if (columnMapping && Object.keys(columnMapping).length > 0) fd.append("column_mapping_json", JSON.stringify(columnMapping));
    if (saveMapping) fd.append("save_mapping", "true");
    return serverFetchJson("/api/transactions/import-file", { method: "POST", body: fd });
  }

  function needsProjectionsHydration(stateObj = STATE) {
    if (!stateObj || !Boolean(stateObj.projections_deferred)) return false;
    if (isStaticDemo() || RUNTIME_CONFIG?.mode === "snapshot") return false;
    if (
      Boolean(stateObj?.market_price_freshness?.requires_initial_eod_sync) ||
      Boolean(stateObj?.widgets?.lifecycle_telemetry?.requires_initial_eod_sync) ||
      Boolean(stateObj?.widgets?.decumulation_tax_projection?.requires_initial_eod_sync)
    ) {
      return false;
    }
    return true;
  }

  async function refreshDashboardPayload({ resetDirtyForms = false, includeProjections } = {}) {
    window.WC?.api?.cancelIdleDashboardPrewarm?.();
    const wantProjections =
      includeProjections !== undefined
        ? Boolean(includeProjections)
        : Boolean(!ACTIVE_LEGAL_SLUG && ACTIVE_TAB === "projections");
    const payload = await apiRequest(
      wantProjections ? "/api/dashboard" : "/api/dashboard?include_projections=0"
    );
    STATE = payload;
    ACCOUNTS_DIRTY_FOR_FULL = false;
    CURRENT_REVISION = Number(payload.system_state?.state_revision || 1);
    if (CURRENT_REVISION >= DEFERRED_DIALOG_REFRESH_REV) DEFERRED_DIALOG_REFRESH_REV = 0;
    clearStaleWhatIfResultIfNeeded(resetDirtyForms);
    CURRENT_DATAFILE_SLUG = String(payload.datafiles?.active_slug || CURRENT_DATAFILE_SLUG || "my_household");
    for (const handlers of TAB_REGISTRY.values()) {
      if (handlers && typeof handlers.onStateUpdated === "function") {
        await handlers.onStateUpdated({ resetDirtyForms, payload });
      }
    }
    renderAll();
    return payload;
  }

  function ensureProjectionsHydrated() {
    if (!needsProjectionsHydration(STATE)) return Promise.resolve(STATE);
    if (PROJECTIONS_HYDRATE_PROMISE) return PROJECTIONS_HYDRATE_PROMISE;
    const runHydrate = () => refreshDashboardPayload({ resetDirtyForms: false, includeProjections: true });
    const p = (
      typeof window.WC?.ui?.withGlobalBusy === "function"
        ? window.WC.ui.withGlobalBusy("Calculating projections…", runHydrate)
        : runHydrate()
    ).finally(() => {
      if (PROJECTIONS_HYDRATE_PROMISE === p) PROJECTIONS_HYDRATE_PROMISE = null;
    });
    PROJECTIONS_HYDRATE_PROMISE = p;
    return p;
  }

  async function refreshAccountsOrDeferDashboard({
    resetDirtyForms = false,
    skipRegisterFetch = false,
  } = {}) {
    if (ACTIVE_LEGAL_SLUG || ACTIVE_TAB !== "accounts" || !STATE || !STATE.widgets) {
      return refreshDashboardPayload({ resetDirtyForms });
    }
    window.WC?.api?.cancelIdleDashboardPrewarm?.();
    const snap = await apiRequest("/api/accounts/register-state?lightweight=1");
    ACCOUNTS_DIRTY_FOR_FULL = true;
    if (resetDirtyForms) clearStaleWhatIfResultIfNeeded(true);
    const accountsHandler = TAB_REGISTRY.get("accounts");
    if (snap && typeof snap === "object") {
      if (snap.system_state) {
        STATE.system_state = snap.system_state;
        applyLocalRevisionNumber(snap.system_state.state_revision);
      }
      if (snap.user_profile) {
        STATE.user_profile = snap.user_profile;
      }
      if (Array.isArray(snap.payee_rules)) {
        STATE.payee_rules = snap.payee_rules;
      }
      if (snap.account_registers) {
        const prevTxs = STATE.widgets.account_registers?.transactions;
        STATE.widgets.account_registers = {
          ...snap.account_registers,
          transactions:
            snap.account_registers.transactions_omitted && Array.isArray(prevTxs)
              ? prevTxs
              : snap.account_registers.transactions || [],
        };
      }
      if (snap.net_worth_buckets) {
        STATE.widgets.net_worth_buckets = snap.net_worth_buckets;
      }
      if (snap.cash_flow_run_rate) {
        STATE.widgets.cash_flow_run_rate = snap.cash_flow_run_rate;
      }
      if (Array.isArray(snap.capex_items) && STATE.widgets.capex_register) {
        STATE.widgets.capex_register.items = snap.capex_items;
        if (snap.capex_sinking_fund && typeof snap.capex_sinking_fund === "object") {
          STATE.widgets.capex_register.due_capex_items = snap.capex_sinking_fund.due_capex_items || [];
          STATE.widgets.capex_register.total_reserved_dollars = Number(snap.capex_sinking_fund.total_reserved_dollars || 0);
          STATE.widgets.capex_register.total_daily_pace_dollars = Number(snap.capex_sinking_fund.total_daily_pace_dollars || 0);
          STATE.widgets.capex_register.total_monthly_pace_dollars = Number(snap.capex_sinking_fund.total_monthly_pace_dollars || 0);
        }
      }
      if (accountsHandler && typeof accountsHandler.onAccountsStatePatched === "function") {
        await accountsHandler.onAccountsStatePatched({ snap, payload: STATE });
      }
    }
    renderAll();
    if (!skipRegisterFetch && accountsHandler && typeof accountsHandler.fetchRegister === "function") {
      await accountsHandler.fetchRegister();
    }
    window.WC?.api?.scheduleIdleDashboardPrewarm?.();
    return STATE;
  }

  function createSyntheticDomEvent(type, opts = {}) {
    const safeOpts = opts && typeof opts === "object" ? opts : {};
    const bubbles = safeOpts.bubbles !== undefined ? Boolean(safeOpts.bubbles) : true;
    const cancelable = safeOpts.cancelable !== undefined ? Boolean(safeOpts.cancelable) : true;
    if (
      typeof window !== "undefined" &&
      typeof window.HTMLElement === "function" &&
      typeof window.Event === "function"
    ) {
      return new window.Event(type, { bubbles, cancelable });
    }
    return {
      type,
      bubbles,
      cancelable,
      defaultPrevented: false,
      preventDefault() {
        this.defaultPrevented = true;
      },
      stopPropagation() {
        this._stopped = true;
      },
    };
  }

  async function drillToRegisterFilter(filterSpec) {
    const spec = String(filterSpec || "").trim();
    if (!spec) return;
    const navOk = await selectAppTab("accounts");
    if (navOk === false || ACTIVE_TAB !== "accounts") return;
    const accountsTab = TAB_REGISTRY.get("accounts");
    if (accountsTab && typeof accountsTab.applyDrillFilter === "function") {
      const p = accountsTab.applyDrillFilter(spec);
      renderDashboardGrid();
      await p;
    }
    const regSec = document.getElementById("account-detail-section");
    if (regSec && typeof regSec.scrollIntoView === "function") {
      regSec.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }

  function getExternalSourceSettings(stateObj = STATE) {
    const prof = stateObj?.user_profile || {};
    const syncWid = stateObj?.widgets?.sync_and_polling_status || {};
    const rawSf =
      prof.enable_simplefin !== undefined
        ? prof.enable_simplefin
        : syncWid.enable_simplefin;
    return {
      simplefinEnabled: Boolean(rawSf),
    };
  }

  async function focusInlineProfileSettings() {
    if ((await selectAppTab("settings")) === false || ACTIVE_TAB !== "settings") return;
    const card = document.getElementById("profile-settings-card");
    if (card && typeof card.scrollIntoView === "function") card.scrollIntoView({ behavior: "smooth", block: "start" });
    const firstInput = document.getElementById("prof-p1-name");
    if (firstInput && typeof firstInput.focus === "function") firstInput.focus();
  }

  async function jumpToStrategyBacktest() {
    if ((await selectAppTab("portfolios")) === false || ACTIVE_TAB !== "portfolios") return;
    const target =
      document.querySelector('[data-widget-id="portfolio_vs_alternatives"]') ||
      document.getElementById("portfolio-equity-chart");
    if (target && typeof target.scrollIntoView === "function") target.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  async function jumpToCapexSection() {
    const projTab = TAB_REGISTRY.get("projections");
    if ((await selectAppTab("projections")) === false || ACTIVE_TAB !== "projections") return;
    if (projTab && typeof projTab.openCapexAccordion === "function") projTab.openCapexAccordion();
    const capexAcc = document.getElementById("capex-accordion");
    if (capexAcc && capexAcc.tagName === "DETAILS") capexAcc.open = true;
    const target = capexAcc || document.querySelector('[data-widget-id="capex_register"]');
    if (target && typeof target.scrollIntoView === "function") target.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  // -------------------------------------------------------------------------
  // Shared Popovers, Dialogs & Async UI Wrappers
  // -------------------------------------------------------------------------
  function syncSharedSelects() {
    for (const handlers of TAB_REGISTRY.values()) {
      if (handlers && typeof handlers.syncSelects === "function") {
        handlers.syncSelects();
      }
    }
  }

  function runUiAsync(fn) {
    return async function (...args) {
      try {
        return await fn.apply(this, args);
      } catch (err) {
        if (err && err.isStaticDemoBlocked) return undefined;
        showNotice((err && (err.userMessage || err.message)) || String(err), true);
        return undefined;
      }
    };
  }

  function formatFreshnessStamp(rawIso) {
    const clean = String(rawIso || "").trim();
    if (!clean) return "—";
    return clean.replace("T", " ").replace(/\.\d+Z$/, "Z");
  }

  function populateDatafileSelectOptions(selectEl, files, activeSlug, activeDisplayName = "My Household") {
    if (!selectEl) return;
    const list = Array.isArray(files) ? files : [];
    const slug = String(activeSlug || "my_household");
    if (list.length > 0) {
      selectEl.innerHTML = list
        .map((f) => `<option value="${escapeHtml(f.slug)}" ${String(f.slug) === slug ? "selected" : ""}>${escapeHtml(f.display_name || f.slug)}</option>`)
        .join("");
      selectEl.value = slug;
    } else {
      selectEl.innerHTML = `<option value="${escapeHtml(slug)}" selected>${escapeHtml(activeDisplayName || "My Household")}</option>`;
    }
  }

  function resetLoadedDatafileUiState() {
    TAB_REGISTRY.get("accounts")?.resetFilters?.();
    (TAB_REGISTRY.get("projections")?.resetOverrides || window.WC?.projections?.resetOverrides)?.();
    WHAT_IF_RESULT = null;
    PROJECTIONS_PREVIEW_PAYLOAD = null;
    TAB_REGISTRY.get("settings")?.resetLoadedDatafileFlags?.();
  }

  function notifyMarketRefreshResult(res, successMessage, { checkInitialEodSync = false } = {}) {
    const sub = res?.market_result || res?.market_data || res || {};
    const failedList = Array.isArray(sub.failed_tickers) ? sub.failed_tickers : Array.isArray(res?.failed_tickers) ? res.failed_tickers : [];
    const rateLim = Boolean(res?.rate_limited || sub.rate_limited);
    const netUnreach = Boolean(res?.network_unreachable || sub.network_unreachable);
    const allFailed = (res?.refreshed === false || sub.refreshed === false) && failedList.length > 0;
    const isWarn = rateLim || netUnreach || allFailed || (checkInitialEodSync && Boolean(STATE?.market_price_freshness?.requires_initial_eod_sync));
    const sfin =
      res?.simplefin_result && typeof res.simplefin_result === "object"
        ? res.simplefin_result
        : res?.simplefin && typeof res.simplefin === "object"
          ? res.simplefin
          : null;
    const sfinWarns = sfin && Array.isArray(sfin.warnings) ? sfin.warnings.filter(Boolean) : [];
    const sfinImp = Number(sfin?.imported_count || 0);
    const sfinSuffix = sfin
      ? `${sfinImp > 0 ? ` SimpleFIN: ${sfinImp} ${sfinImp === 1 ? "entry" : "entries"} imported.` : " SimpleFIN synced."}${sfinWarns.length > 0 ? ` SimpleFIN notice: ${sfinWarns[0]}` : ""}`
      : "";
    showNotice(
      rateLim
        ? "Market quote downloads are temporarily paused due to provider rate limits — try again shortly."
        : isWarn
          ? "Closing market prices could not be downloaded right now — check your network connection and try again."
          : `${successMessage}${sfinSuffix}`,
      isWarn || sfinWarns.length > 0
    );
  }

  function renderHeaderAndTabs() {
    if (!STATE) return;
    const sys = STATE.system_state || {};
    const rev = Number(sys.state_revision || 1);
    const df = STATE.datafiles || {};
    const dfFiles = Array.isArray(df.files) ? df.files : [];
    const activeSlug = String(df.active_slug || CURRENT_DATAFILE_SLUG || "my_household");
    const activeDispName = String(df.active_display_name || "My Household");
    CURRENT_DATAFILE_SLUG = activeSlug;

    populateDatafileSelectOptions(document.getElementById("app-bar-datafile-select"), dfFiles, activeSlug, activeDispName);
    const freshnessDfEl = document.getElementById("freshness-datafile-name");
    if (freshnessDfEl) freshnessDfEl.textContent = activeDispName;

    const taxModelYr = Number(RUNTIME_CONFIG?.statutory_tax_model_year);
    if (Number.isInteger(taxModelYr) && taxModelYr > 0) {
      const brandSubEl = document.getElementById("brand-tax-year-subtitle");
      const freshTaxEl = document.getElementById("freshness-tax-year");
      if (brandSubEl) brandSubEl.textContent = `${taxModelYr} Tax Rules`;
      if (freshTaxEl) freshTaxEl.textContent = `${taxModelYr} IRS / SSA / CMS`;
    }
    const appVer = String(RUNTIME_CONFIG?.app_version || STATE?.app?.version || sys.app_version || "").trim();
    if (appVer) {
      const freshVerEl = document.getElementById("freshness-app-version");
      const footerVerEl = document.getElementById("footer-app-version");
      if (freshVerEl) freshVerEl.textContent = `v${appVer}`;
      if (footerVerEl) footerVerEl.textContent = `Ebenezer Money v${appVer}`;
    }
    const mktFresh = STATE.market_price_freshness || STATE.widgets?.sync_and_polling_status?.market_price_freshness || STATE.widgets?.portfolio_vs_alternatives?.market_price_freshness || null;
    const mktStatusState = String(mktFresh?.status_state || "current");
    const mktIsStale = Boolean(mktFresh?.is_stale);

    const freshnessBtn = document.getElementById("btn-app-freshness");
    if (freshnessBtn) {
      freshnessBtn.textContent = "Data status";
      freshnessBtn.classList.toggle("is-stale", mktIsStale);
      freshnessBtn.setAttribute("data-freshness-state", mktStatusState);
    }

    const pricesThroughEl = document.getElementById("freshness-prices-through");
    if (pricesThroughEl) {
      const throughLabel = String(mktFresh?.prices_through_label || "").trim();
      const showLabel = mktIsStale || mktStatusState === "prior_close" || Boolean(mktFresh?.intraday_active);
      pricesThroughEl.textContent = (showLabel && throughLabel) ? throughLabel : (String(mktFresh?.latest_eod_date || "").trim() || "—");
    }

    const priceStatusEl = document.getElementById("freshness-price-status");
    if (priceStatusEl) {
      priceStatusEl.setAttribute("class", mktStatusState === "current" ? "badge-green" : "badge-amber");
      priceStatusEl.textContent = String(mktFresh?.status_badge_label || (mktStatusState === "current" ? "Current" : "Stale"));
    }

    const mktAt = document.getElementById("freshness-market-at");
    if (mktAt) {
      const locTs = String(mktFresh?.last_market_poll_local || "").trim();
      const rawTs = String(sys.last_market_poll_at || mktFresh?.last_market_poll_at || "").trim();
      const sameTs = !sys.last_market_poll_at || !mktFresh?.last_market_poll_at || sys.last_market_poll_at === mktFresh.last_market_poll_at;
      mktAt.textContent = (locTs && sameTs) ? locTs : (rawTs ? formatFreshnessStamp(rawTs) : "Not yet refreshed");
    }

    const projAt = document.getElementById("freshness-projection-at");
    if (projAt) projAt.textContent = formatFreshnessStamp(sys.last_projection_poll_at);

    const extFlags = getExternalSourceSettings(STATE);
    const sfStEl = document.getElementById("freshness-simplefin-status");
    if (sfStEl) {
      if (!extFlags.simplefinEnabled) {
        sfStEl.textContent = "Disabled in Settings";
      } else {
        const hasSfCreds = Boolean(STATE?.user_profile?.has_simplefin_credentials);
        const sfAccts = STATE?.widgets?.account_registers?.accounts;
        const sfMapped = Array.isArray(sfAccts)
          ? sfAccts.filter((a) => a && !a.is_closed && String(a.simplefin_account_id || "").trim()).length
          : 0;
        sfStEl.textContent = !hasSfCreds
          ? "Enabled (not connected)"
          : sfMapped === 0
            ? "Token saved (map accounts)"
            : `Connected (${sfMapped} ${sfMapped === 1 ? "account" : "accounts"})`;
      }
    }

    const revEl = document.getElementById("freshness-revision");
    if (revEl) revEl.textContent = `Rev #${rev.toLocaleString("en-US")}`;

    document.querySelectorAll("[data-app-tab]").forEach((tab) => {
      const tabId = tab.getAttribute("data-app-tab");
      const isSelected = !ACTIVE_LEGAL_SLUG && tabId === ACTIVE_TAB;
      tab.setAttribute("aria-selected", isSelected ? "true" : "false");
      tab.tabIndex = isSelected || (ACTIVE_LEGAL_SLUG && tabId === LAST_APP_TAB) ? 0 : -1;
    });

    const grid = document.getElementById("dashboard-grid");
    if (grid) {
      grid.setAttribute("aria-labelledby", `app-tab-${ACTIVE_TAB}`);
    }
  }

  async function flushPendingTabsSaveOnly() {
    for (const handlers of TAB_REGISTRY.values()) {
      if (!handlers) continue;
      if (typeof handlers.flushPendingSaveOnly === "function") {
        const res = await handlers.flushPendingSaveOnly();
        if (res === false || res?.ok === false) return false;
      }
    }
    return true;
  }

  function getActiveTabExitFlushFn(nextTabId = "") {
    if (ACTIVE_LEGAL_SLUG && !nextTabId) return null;
    if (nextTabId && !ACTIVE_LEGAL_SLUG && ACTIVE_TAB === nextTabId) return null;
    const activeHandler = TAB_REGISTRY.get(ACTIVE_TAB);
    if (
      activeHandler &&
      typeof activeHandler.needsExitFlush === "function" &&
      activeHandler.needsExitFlush() &&
      typeof activeHandler.flushPendingAndRecalculate === "function"
    ) {
      return () => activeHandler.flushPendingAndRecalculate(nextTabId);
    }
    return null;
  }

  function renderWidgetCard({ widgetId, title, headerHtml = "", bodyHtml = "", isWide = false }) {
    const rosterItem = (STATE?.widget_roster || []).find((r) => r.widget_id === widgetId) || {};
    const heading = title || rosterItem.title || widgetId;
    const wideCls = isWide || WIDE_WIDGET_IDS.has(widgetId) ? "is-wide" : "";
    return `
      <article class="widget-card ${wideCls}" data-widget-id="${escapeHtml(widgetId)}">
        <header>
          <div style="display:flex;align-items:center;gap:0.45rem;flex-wrap:wrap;">
            <h2>${escapeHtml(heading)}</h2>
            ${headerHtml}
          </div>
        </header>
        <div>${bodyHtml}</div>
      </article>
    `;
  }

  function mountActiveTabPlotlyCharts() {
    if (!STATE) return;
    if (ACTIVE_TAB === "guides") {
      const detail = window.WC?.guides?.getActiveDetail?.();
      if (detail && typeof window.WC?.guides?.mountPlotlyCharts === "function") {
        window.WC.guides.mountPlotlyCharts(detail.charts || {});
      }
      return;
    }
    const activeHandler = TAB_REGISTRY.get(ACTIVE_TAB);
    if (activeHandler && typeof activeHandler.mountCharts === "function") {
      activeHandler.mountCharts(STATE);
    }
  }

  function renderDashboardGrid(opts = {}) {
    const grid = document.getElementById("dashboard-grid");
    const reportsPanel = document.getElementById("reports-panel");
    const guidesPanel = document.getElementById("guides-panel");
    const legalPanel = document.getElementById("legal-panel");
    const extras = document.getElementById("settings-extras");
    const communityCallout = document.getElementById("overview-community-callout");
    if (communityCallout && (ACTIVE_LEGAL_SLUG || ACTIVE_TAB !== "overview")) {
      communityCallout.hidden = true;
    }
    if (!grid) return undefined;

    if (ACTIVE_LEGAL_SLUG) {
      grid.hidden = true;
      grid.innerHTML = "";
      if (reportsPanel) reportsPanel.hidden = true;
      if (guidesPanel) guidesPanel.hidden = true;
      if (extras) extras.hidden = true;
      if (legalPanel) legalPanel.hidden = false;
      syncSharedSelects();
      if (typeof window.WC?.legal?.ensureLoadedAndRender === "function") {
        return window.WC.legal.ensureLoadedAndRender(ACTIVE_LEGAL_SLUG);
      }
      return undefined;
    }

    if (legalPanel) {
      legalPanel.hidden = true;
      legalPanel.innerHTML = "";
    }

    if (!STATE) return undefined;

    if (ACTIVE_TAB === "reports") {
      grid.hidden = true;
      grid.innerHTML = "";
      if (guidesPanel) guidesPanel.hidden = true;
      if (extras) extras.hidden = true;
      if (reportsPanel) reportsPanel.hidden = false;
      syncSharedSelects();
      return TAB_REGISTRY.get("reports")?.render?.(reportsPanel, { fromHashChange: Boolean(opts?.fromHashChange) });
    }
    if (reportsPanel) reportsPanel.hidden = true;

    if (ACTIVE_TAB === "guides") {
      grid.hidden = true;
      grid.innerHTML = "";
      if (extras) extras.hidden = true;
      const wasHidden = Boolean(guidesPanel && guidesPanel.hidden);
      if (guidesPanel) guidesPanel.hidden = false;
      syncSharedSelects();
      if (typeof window.WC?.guides?.ensureLoadedAndRender === "function") {
        return window.WC.guides.ensureLoadedAndRender({ wasHidden, fromHashChange: Boolean(opts?.fromHashChange) });
      }
      return undefined;
    }

    if (guidesPanel) {
      guidesPanel.hidden = true;
    }

    if (ACTIVE_TAB === "settings") {
      grid.hidden = true;
      grid.innerHTML = "";
      if (extras) {
        extras.hidden = false;
        window.WC?.ui?.initPopovers?.(extras);
      }
      const settingsHandler = TAB_REGISTRY.get("settings");
      if (settingsHandler && typeof settingsHandler.renderGrid === "function") {
        settingsHandler.renderGrid(grid, STATE);
      }
      mountActiveTabPlotlyCharts();
      syncSharedSelects();
      return undefined;
    }

    grid.hidden = false;
    if (extras) {
      extras.hidden = true;
    }

    const activeHandler = TAB_REGISTRY.get(ACTIVE_TAB);
    if (activeHandler && typeof activeHandler.renderGrid === "function") {
      activeHandler.renderGrid(grid, STATE);
    } else {
      const widgets = (STATE.widget_roster || []).filter((w) => w.tab === ACTIVE_TAB);
      grid.innerHTML = widgets
        .map((w) =>
          renderWidgetCard({
            widgetId: w.widget_id,
            title: w.title,
            bodyHtml: `<p class="field-hint">Section ${escapeHtml(w.title || w.widget_id)}</p>`,
          })
        )
        .join("");
    }

    window.WC?.ui?.initPopovers?.(grid);
    mountActiveTabPlotlyCharts();
    syncSharedSelects();
    return undefined;
  }

  function renderAll() {
    renderHeaderAndTabs();
    return renderDashboardGrid();
  }

  function replaceWindowHashInPlace(targetHash) {
    const cleanHash = String(targetHash || "").startsWith("#") ? String(targetHash) : `#${String(targetHash || "")}`;
    if (typeof window === "undefined" || window.location.hash === cleanHash) return;
    if (typeof window.history?.replaceState === "function") {
      window.history.replaceState(null, "", cleanHash);
    } else {
      window.location.hash = cleanHash;
    }
  }

  function selectAppTab(tabId, { updateHash = true, replaceHash = false, guideSlug = null, fromHashChange = false } = {}) {
    const normalized = normalizeTabId(tabId);
    if (!TAB_IDS.includes(normalized)) return undefined;
    const navSeq = ++TAB_NAV_SEQ;
    const cleanGuideSlug = normalized === "guides" && guideSlug ? String(guideSlug).trim() : "";
    const targetHash = cleanGuideSlug ? `#guides/${encodeURIComponent(cleanGuideSlug)}` : `#${normalized}`;
    const commitSelection = () => {
      ACTIVE_LEGAL_SLUG = null;
      ACTIVE_TAB = normalized;
      LAST_APP_TAB = normalized;
      if (replaceHash) replaceWindowHashInPlace(targetHash);
      else if (updateHash && typeof window !== "undefined" && window.location.hash !== targetHash) {
        SUPPRESSED_PROGRAMMATIC_HASH = targetHash;
        if (SUPPRESSED_HASH_CLEAR_TIMER) clearTimeout(SUPPRESSED_HASH_CLEAR_TIMER);
        SUPPRESSED_HASH_CLEAR_TIMER = setTimeout(() => {
          if (SUPPRESSED_PROGRAMMATIC_HASH === targetHash) {
            SUPPRESSED_PROGRAMMATIC_HASH = null;
          }
          SUPPRESSED_HASH_CLEAR_TIMER = null;
        }, 250);
        window.location.hash = targetHash;
      }
      showNotice("");
      renderHeaderAndTabs();
      if (normalized === "projections" && needsProjectionsHydration(STATE)) {
        const joinedInflight = Boolean(PROJECTIONS_HYDRATE_PROMISE);
        return (async () => {
          await ensureProjectionsHydrated();
          if (
            navSeq === TAB_NAV_SEQ &&
            (joinedInflight || !document.getElementById("dashboard-grid")?.children?.length)
          ) {
            renderHeaderAndTabs();
            return renderDashboardGrid({ fromHashChange });
          }
          return undefined;
        })();
      }
      return renderDashboardGrid({ fromHashChange });
    };
    const exitFlushFn = getActiveTabExitFlushFn(normalized);
    if (exitFlushFn) {
      return (async () => {
        const flushOk = await exitFlushFn();
        if (flushOk === false) {
          renderHeaderAndTabs();
          return false;
        }
        if (navSeq !== TAB_NAV_SEQ) return undefined;
        return commitSelection();
      })();
    }
    return commitSelection();
  }

  function registerTab(tabId, handlers) {
    const normalized = normalizeTabId(tabId);
    TAB_REGISTRY.set(normalized, handlers || {});
  }

  function getTab(tabId) {
    return TAB_REGISTRY.get(normalizeTabId(tabId)) || null;
  }

  function registerCoreInit(fn) {
    if (typeof fn === "function") {
      CORE_INIT_HOOKS.push(fn);
    }
  }

  function setupCoreEventListeners() {
    document.getElementById("ui-notice-banner")?.addEventListener("click", () => showNotice(""));

    document.querySelector(".app-tabs")?.addEventListener(
      "click",
      runUiAsync(async (e) => {
        if (BUSY_DEPTH > 0) return;
        const tab = e.target.closest("[data-app-tab]");
        if (tab) await selectAppTab(tab.getAttribute("data-app-tab"));
      })
    );

    document.querySelector(".app-tabs")?.addEventListener(
      "keydown",
      runUiAsync(async (e) => {
        if (BUSY_DEPTH > 0) return;
        if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
        const idx = TAB_IDS.indexOf(ACTIVE_TAB);
        const next =
          TAB_IDS[(idx + (e.key === "ArrowRight" ? 1 : TAB_IDS.length - 1)) % TAB_IDS.length];
        const navRes = await selectAppTab(next);
        if (navRes !== false) {
          document.getElementById(`app-tab-${next}`)?.focus();
        }
      })
    );

    window.addEventListener(
      "hashchange",
      runUiAsync(async () => {
        if (SUPPRESSED_PROGRAMMATIC_HASH && window.location.hash === SUPPRESSED_PROGRAMMATIC_HASH) {
          SUPPRESSED_PROGRAMMATIC_HASH = null;
          if (SUPPRESSED_HASH_CLEAR_TIMER) {
            clearTimeout(SUPPRESSED_HASH_CLEAR_TIMER);
            SUPPRESSED_HASH_CLEAR_TIMER = null;
          }
          return;
        }
        SUPPRESSED_PROGRAMMATIC_HASH = null;
        const rawHash = normalizeHashToken(window.location.hash || "");
        const legalSlug = legalSlugFromHash(rawHash);
        if (legalSlug) {
          if (typeof window.WC?.legal?.openPage === "function") {
            const legalRes = await window.WC.legal.openPage(legalSlug, { updateHash: false });
            if (legalRes === false && window.location.hash !== `#${ACTIVE_TAB}`) {
              window.location.hash = ACTIVE_TAB;
            }
          }
          return;
        }
        const nextTab = tabFromHash();
        const shouldRewrite = rawHash === "portfolio" || rawHash === "retirement";
        const navRes = await selectAppTab(nextTab, { updateHash: false, replaceHash: shouldRewrite, fromHashChange: true });
        if (navRes === false && window.location.hash !== `#${ACTIVE_TAB}`) {
          window.location.hash = `#${ACTIVE_TAB}`;
        }
      })
    );

    const runFullMarketAndProjectionsSync = async (busyLabel) => {
      if ((await flushPendingTabsSaveOnly()) === false) return;
      let pollRes = null;
      await window.WC.ui.withGlobalBusy(busyLabel, async () => {
        pollRes = await apiRequest("/api/poll/trigger?poll_type=both", { method: "POST" });
        await window.WC.api.refreshDashboard({ resetDirtyForms: true });
      });
      notifyMarketRefreshResult(pollRes, "Refreshed market prices and projections.", { checkInitialEodSync: true });
    };

    document.getElementById("btn-refresh-now")?.addEventListener(
      "click",
      runUiAsync(async () => { await runFullMarketAndProjectionsSync("Refreshing prices and projections…"); })
    );

    document.addEventListener(
      "click",
      runUiAsync(async (e) => {
        const initSyncBtn = e.target.closest('[data-action="trigger-initial-eod-sync"]');
        if (initSyncBtn) {
          if (BUSY_DEPTH > 0) return;
          await runFullMarketAndProjectionsSync("Downloading closing market prices and updating calculations…");
          return;
        }
        if (e.target.closest('[data-action="jump-to-strategy-backtest"]')) { await jumpToStrategyBacktest(); return; }
        if (e.target.closest("[data-goto-big-purchases]")) { await jumpToCapexSection(); return; }

        const gotoUnlinkedLoanBtn = e.target.closest("[data-goto-unlinked-loan]");
        if (gotoUnlinkedLoanBtn) {
          window.WC?.ui?.closeOpenPopovers?.();
          const loanId = gotoUnlinkedLoanBtn.getAttribute("data-goto-unlinked-loan") || "";
          const navRes = await selectAppTab("accounts");
          if (navRes === false || ACTIVE_TAB !== "accounts") return;
          await TAB_REGISTRY.get("accounts")?.focusUnlinkedLoanAccount?.(loanId);
          document.getElementById("account-detail-section")?.scrollIntoView?.({ behavior: "smooth", block: "start" });
          return;
        }
        if (e.target.closest("[data-goto-profile-settings]")) { await focusInlineProfileSettings(); return; }
        if (e.target.closest("[data-goto-starting-estimates]")) {
          const settingsMod = getTab("settings");
          if (typeof settingsMod?.revealStartingEstimatesFieldset === "function") await settingsMod.revealStartingEstimatesFieldset();
          else await focusInlineProfileSettings();
          return;
        }
        const openWorkplaceContribBtn = e.target.closest("[data-open-workplace-contrib]");
        if (openWorkplaceContribBtn) {
          const targetAcctId = String(openWorkplaceContribBtn.getAttribute("data-open-workplace-contrib") || "").trim();
          const navRes = await selectAppTab("accounts");
          if (navRes === false || ACTIVE_TAB !== "accounts") return;
          const acctMod = getTab("accounts");
          if (typeof acctMod?.selectAccountInRegister === "function" && targetAcctId) {
            await acctMod.selectAccountInRegister(targetAcctId);
          }
          await window.WC.ui.openAppDialog("transaction-add-dialog", { account_id: targetAcctId, tx_type: "cash_in", category: "contribution" });
          return;
        }
        const openBtn = e.target.closest("[data-open-dialog]");
        if (openBtn) { await window.WC.ui.openAppDialog(openBtn.getAttribute("data-open-dialog")); return; }
        const closeBtn = e.target.closest("[data-close-dialog]");
        if (closeBtn) { closeBtn.closest("dialog")?.close?.(); }
      })
    );

  }
  document.addEventListener("DOMContentLoaded", async () => {
    const parsedRt = parseJsonScriptElement("runtime-config-data", null);
    if (parsedRt) {
      RUNTIME_CONFIG = { ...RUNTIME_CONFIG, ...parsedRt };
    }
    const parsedViz = parseJsonScriptElement("ebenezer-viz-config", null);
    if (parsedViz && parsedViz.semantic) {
      VIZ_CONFIG = parsedViz;
      window.EBENEZER_VIZ_CONFIG = parsedViz;
    } else if (RUNTIME_CONFIG && RUNTIME_CONFIG.viz_config) {
      VIZ_CONFIG = RUNTIME_CONFIG.viz_config;
      window.EBENEZER_VIZ_CONFIG = VIZ_CONFIG;
    }

    const parsedState = parseJsonScriptElement("initial-payload-data", null);
    if (parsedState && parsedState.widgets) {
      STATE = parsedState;
      CURRENT_REVISION = Number(STATE?.system_state?.state_revision || 1);
      CURRENT_DATAFILE_SLUG = String(STATE?.datafiles?.active_slug || "my_household");
    }

    // Normalize legacy hash routes (#portfolio -> #portfolios, #retirement -> #projections) and legal routes
    const rawHash = normalizeHashToken(window.location.hash || "");
    const initialLegalSlug = legalSlugFromHash(rawHash);
    if (initialLegalSlug) {
      ACTIVE_LEGAL_SLUG = initialLegalSlug;
      ACTIVE_TAB = "overview";
      LAST_APP_TAB = "overview";
    } else {
      ACTIVE_LEGAL_SLUG = null;
      ACTIVE_TAB = normalizeTabId(rawHash);
      LAST_APP_TAB = ACTIVE_TAB;
      if (rawHash === "portfolio" || rawHash === "retirement") {
        replaceWindowHashInPlace(`#${ACTIVE_TAB}`);
      }
    }

    setupCoreEventListeners();

    for (const coreInitFn of CORE_INIT_HOOKS) {
      if (typeof coreInitFn === "function") {
        await coreInitFn();
      }
    }

    for (const handlers of TAB_REGISTRY.values()) {
      if (handlers && typeof handlers.init === "function") {
        handlers.init();
      }
      if (STATE && handlers && typeof handlers.onStateUpdated === "function") {
        handlers.onStateUpdated({ resetDirtyForms: true, payload: STATE });
      }
    }

    if (STATE) {
      if (!ACTIVE_LEGAL_SLUG && ACTIVE_TAB === "projections" && needsProjectionsHydration(STATE)) {
        await ensureProjectionsHydrated();
      } else {
        await renderAll();
      }
    } else {
      await refreshDashboardPayload({ resetDirtyForms: true });
    }

    if (
      typeof window.WC?.ui?.shouldAutoOpenWelcomeWizard === "function" &&
      window.WC.ui.shouldAutoOpenWelcomeWizard() &&
      typeof window.WC?.ui?.openWelcomeWizard === "function"
    ) {
      window.WC.ui.openWelcomeWizard(1);
    }

    if (typeof window !== "undefined" && typeof window.addEventListener === "function") {
      const compactBreak = Number(viz().charts?.compact_breakpoint_px || 520);
      let resizeTimer = null;
      let lastCompact = (window.innerWidth || 800) < compactBreak;
      window.addEventListener("resize", () => {
        if (resizeTimer) clearTimeout(resizeTimer);
        resizeTimer = setTimeout(() => {
          const nowCompact = (window.innerWidth || 800) < compactBreak;
          if (nowCompact !== lastCompact) {
            lastCompact = nowCompact;
            mountActiveTabPlotlyCharts();
          }
        }, 160);
      });
    }

    window.WC?.ui?.startMultiClientRevisionWatcher?.();
  });

  // -------------------------------------------------------------------------
  // Shared Canonical Domain Classifiers & Validators (`DRY-24`, `DRY-30`..`DRY-35`, `MF-24`)
  // -------------------------------------------------------------------------
  const SHARED_INDIVIDUAL_ONLY_TYPES = new Set(["traditional", "roth", "hsa"]);

  function isUnquotableSecurityIdentifier(ticker, { allowCash = false } = {}) {
    const sym = String(ticker || "").trim().toUpperCase();
    if (!sym) return true;
    if (sym === "CASH") return !allowCash;
    if (sym.startsWith("MD_")) return true;
    if (sym.length === 9 && /^[A-Z0-9]{9}$/.test(sym) && /\d/.test(sym)) return true;
    return !/^[A-Z0-9.\-^]{1,16}$/.test(sym);
  }

  function computeOneYearAgoStartIso(refIso) {
    const clean = String(refIso || todayIsoLocal()).slice(0, 10);
    const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(clean);
    if (!m) return clean;
    const prevYr = Number(m[1]) - 1;
    const mo = Number(m[2]);
    const dy = Number(m[3]);
    const lastDayPrevYrMo = new Date(Date.UTC(prevYr, mo, 0)).getUTCDate();
    const clampedDay = Math.min(dy, lastDayPrevYrMo);
    const dt = new Date(Date.UTC(prevYr, mo - 1, clampedDay));
    dt.setUTCDate(dt.getUTCDate() + 1);
    return dt.toISOString().slice(0, 10);
  }

  function computeImpliedEndYearFromLegacyMaxCycles(
    originType,
    purchaseYear,
    recurrenceYears,
    maxCycles
  ) {
    const rec = Number(recurrenceYears || 0);
    const mc = Number(maxCycles || 0);
    const yr = Number(purchaseYear || 0);
    if (!Number.isFinite(yr) || yr <= 0 || rec < 1 || mc < 1) return "";
    const cleanOrigin = String(originType || "planned_future").toLowerCase();
    return String(cleanOrigin === "planned_future" ? yr + (mc - 1) * rec : yr + mc * rec);
  }

  function validateCapexScheduleFields({
    recurrenceRaw,
    endYearRaw,
    purchaseYear = 0,
    recurrenceLabel = "Repeat every",
  } = {}) {
    const [minRec, maxRec] = window.WC.bounds.range("capex_recurrence_years");
    const [minYr, maxYr] = window.WC.bounds.range("capex_year");
    const recClean = String(recurrenceRaw ?? "0").trim();
    const recNum = recClean === "" ? 0 : Number(recClean);
    if (!Number.isInteger(recNum) || recNum < minRec || recNum > maxRec) {
      return {
        ok: false,
        error: `${recurrenceLabel} must be a whole number between ${minRec} and ${maxRec}.`,
      };
    }
    const endClean = String(endYearRaw ?? "").trim();
    const endNum = recNum >= 1 && endClean !== "" ? Number(endClean) : null;
    if (endNum !== null) {
      const pYr = Number(purchaseYear || 0);
      const minAllowed = Number.isInteger(pYr) && pYr > 0 ? Math.max(minYr, pYr) : minYr;
      if (!Number.isInteger(endNum) || endNum < minAllowed || endNum > maxYr) {
        return {
          ok: false,
          error:
            Number.isInteger(pYr) && pYr > 0 && endNum >= minYr && endNum < pYr
              ? `Repeat until year (${endNum}) cannot be earlier than the purchase year (${pYr}).`
              : `Repeat until year must be between ${minAllowed} and ${maxYr}.`,
        };
      }
    }
    return { ok: true, recurrenceYears: recNum, endYear: endNum };
  }

  function formatCompactReturnBasisOptionLabel(
    opt,
    { targetStrategyLabel = "Target Strategy" } = {}
  ) {
    const id = String(opt?.id || "");
    const raw = String(opt?.label || id);
    if (id === "auto") {
      return raw
        .replace(/\s*—\s*(?:Pre-Retirement|Retired)/gi, "")
        .replace("Target Portfolio Strategy", "Target Strategy");
    }
    const shortMap = {
      classic_60_40: "Classic 60/40",
      boglehead_3_fund: "Boglehead 3-Fund",
      permanent_portfolio: "Permanent Portfolio",
      sp500_buy_hold: "S&P 500",
      target_strategy: targetStrategyLabel,
    };
    const mps = RUNTIME_CONFIG?.defaults?.model_portfolios;
    if (Array.isArray(mps)) {
      mps.forEach((mp) => {
        if (mp && mp.id && (mp.short_option_label || mp.name)) {
          shortMap[mp.id] = mp.short_option_label || mp.name;
        }
      });
    }
    return shortMap[id] || raw;
  }

  function getStateRatesMap() {
    const map = RUNTIME_CONFIG?.defaults?.default_state_rates_by_code;
    return map && typeof map === "object" ? map : {};
  }

  function populateStateSelectOptions(selectEl, fallbackCode = "CO") {
    if (!selectEl) return;
    const stateMap = getStateRatesMap();
    const entries = Object.entries(stateMap);
    if (entries.length === 0) return;
    const prevVal = String(
      selectEl.value || STATE?.user_profile?.state || fallbackCode || "CO"
    )
      .trim()
      .toUpperCase();
    const sorted = entries
      .slice()
      .sort((a, b) => String(a[1][0]).localeCompare(String(b[1][0])));
    selectEl.innerHTML = sorted
      .map(([code, pair]) => {
        const name = Array.isArray(pair) ? pair[0] : code;
        return `<option value="${escapeHtml(code)}" ${
          code === prevVal ? "selected" : ""
        }>${escapeHtml(name)} (${escapeHtml(code)})</option>`;
      })
      .join("");
    if (stateMap[prevVal]) selectEl.value = prevVal;
  }

  function normalizeAccountOwnerAndPlanFlags(accountType, owner, isEmployerPlan) {
    const cleanType = String(accountType || "checking").trim().toLowerCase();
    const rawOwner = String(owner || "person_1").trim().toLowerCase();
    const normalizedOwner =
      SHARED_INDIVIDUAL_ONLY_TYPES.has(cleanType) && rawOwner === "joint"
        ? "person_1"
        : rawOwner || "person_1";
    const normalizedEmployerPlan =
      (cleanType === "traditional" || cleanType === "roth") && Boolean(isEmployerPlan);
    return {
      accountType: cleanType,
      owner: normalizedOwner,
      isEmployerPlan: normalizedEmployerPlan,
    };
  }

  window.WC = {
    state: {
      get payload() { return STATE; },
      set payload(val) { STATE = val; },
      get projectionsPreviewPayload() { return PROJECTIONS_PREVIEW_PAYLOAD; },
      set projectionsPreviewPayload(val) { PROJECTIONS_PREVIEW_PAYLOAD = val; },
      get whatIfResult() { return WHAT_IF_RESULT; },
      set whatIfResult(val) { WHAT_IF_RESULT = val; },
      get whatIfSourceRevision() { return WHAT_IF_SOURCE_REVISION; },
      set whatIfSourceRevision(val) { WHAT_IF_SOURCE_REVISION = Math.max(0, Number(val || 0)); },
      get activeTab() { return ACTIVE_TAB; },
      set activeTab(val) { ACTIVE_TAB = normalizeTabId(val); },
      get activeLegalSlug() { return ACTIVE_LEGAL_SLUG; },
      set activeLegalSlug(val) { ACTIVE_LEGAL_SLUG = val ? legalSlugFromHash(val) : null; },
      get lastAppTab() { return LAST_APP_TAB; },
      set lastAppTab(val) { LAST_APP_TAB = normalizeTabId(val); },
      get datafileSlug() { return CURRENT_DATAFILE_SLUG; },
      set datafileSlug(val) { CURRENT_DATAFILE_SLUG = String(val || ""); },
      get revision() { return CURRENT_REVISION; },
      set revision(val) { CURRENT_REVISION = Number(val || 1); },
      get busyDepth() { return BUSY_DEPTH; },
      set busyDepth(val) { BUSY_DEPTH = Math.max(0, Number(val || 0)); },
      get deferredDialogRefreshRev() { return DEFERRED_DIALOG_REFRESH_REV; },
      set deferredDialogRefreshRev(val) { DEFERRED_DIALOG_REFRESH_REV = Math.max(0, Number(val || 0)); },
      get accountsDirtyForFullPayload() { return ACCOUNTS_DIRTY_FOR_FULL; },
      set accountsDirtyForFullPayload(val) { ACCOUNTS_DIRTY_FOR_FULL = Boolean(val); },
      get profileDirtyForFullPayload() { const sh = TAB_REGISTRY.get("settings"); return Boolean(sh?.hasUncommittedOrInFlight?.() || sh?.hasInvalidSettingsInputs?.()); },
      get runtimeConfig() { return RUNTIME_CONFIG; },
      get defaults() { return RUNTIME_CONFIG?.defaults || {}; },
      get vizConfig() { return viz(); },
      applyUpdatedProfile, syncRevisionFromServer,
    },
    defaults: () => RUNTIME_CONFIG?.defaults || {},
    isJointPartnerActive, isStaticDemo, getActiveTab: () => ACTIVE_TAB, viz, rgba, text: TEXT_KEY,
    api: {
      fetchJson: serverFetchJson, request: apiRequest, importFile: importTransactionFileUnified,
      refreshDashboard: refreshDashboardPayload, refreshAccountsOrDeferDashboard,
      ensureProjectionsHydrated, needsProjectionsHydration,
      syncProfileState, downloadCsv: downloadCsvFromUrl, formatApiErrorDetail,
    },
    fmt: {
      currency: fmtCurrency, currencyExact: fmtCurrencyExact,
      signedCurrency: fmtSignedCurrency, signedCurrencyExact: fmtSignedCurrencyExact,
      shares: fmtShares, pct: fmtPct, escapeHtml, escapePlotlyText,
      detectBrowserTimezone, resolveUserTimezone, todayIsoLocal, triggerJsonDownload,
    },
    ui: {
      showNotice, runUiAsync, syncSharedSelects, renderHeader: renderHeaderAndTabs,
      renderWidgetCard, drillToRegisterFilter, focusInlineProfileSettings,
      getExternalSourceSettings, jumpToStrategyBacktest,
      jumpToCapexSection, createSyntheticDomEvent, flushPendingTabsSaveOnly,
      getActiveTabExitFlushFn, applyLocalRevisionNumber,
      populateDatafileSelectOptions, resetLoadedDatafileUiState, notifyMarketRefreshResult,
    },
    domain: {
      TAB_IDS, WIDE_WIDGET_IDS, FIELD_LABELS, INDIVIDUAL_ONLY_ACCOUNT_TYPES: SHARED_INDIVIDUAL_ONLY_TYPES,
      isUnquotableSecurityIdentifier,
      computeOneYearAgoStartIso, computeImpliedEndYearFromLegacyMaxCycles,
      validateCapexScheduleFields, formatCompactReturnBasisOptionLabel,
      getStateRatesMap, populateStateSelectOptions,
      normalizeAccountOwnerAndPlanFlags,
    },
    charts: {}, guides: {},
    legal: { slugs: LEGAL_SLUGS, slugFromHash: legalSlugFromHash },
    nav: {
      replaceHashInPlace: replaceWindowHashInPlace,
      nextSeq: () => ++TAB_NAV_SEQ, isSeqCurrent: (seq) => seq === TAB_NAV_SEQ,
    },
    modals: {}, overview: {}, accounts: {}, portfolios: {}, projections: {},
    registerCoreInit, registerTab, getTab,
    getRegisteredTabs: () => Array.from(TAB_REGISTRY.values()),
    selectAppTab, renderAll, renderDashboardGrid, mountActiveTabPlotlyCharts,
  };
})();
