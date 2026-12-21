/**
 * Ebenezer Money Accounts Register Filter, Sort & Drilldown (`accounts/register_filter_sort.js`)
 */

(function () {
  "use strict";

  const WC = window.WC;
  if (!WC) {
    throw new Error("eb_core.js must load before accounts modules");
  }

  const A = (WC.accounts = WC.accounts || {});
  const {
    currency: fmtCurrency,
    currencyExact: fmtCurrencyExact,
    signedCurrencyExact: fmtSignedCurrency,
    shares: fmtShares,
    escapeHtml,
    todayIsoLocal,
  } = WC.fmt;
  const {
    withGlobalBusy,
    confirmDestructiveAction,
    openAppDialog,
    closeFormDialog,
    showFormError,
    showNotice,
    runUiAsync,
    renderThreeMinuteQuickStartHtml,
    renderWidgetCard,
    syncSharedSelects,
  } = WC.ui;
  const {
    INVESTMENT_ACCOUNT_TYPES,
    INDIVIDUAL_ONLY_ACCOUNT_TYPES,
    TAX_SHELTERED_REGISTER_ACCT_TYPES,
    SECURITY_TX_TYPES,
    RETIREMENT_DISTRIBUTION_SPLIT_CATS,
    REGISTER_CATEGORY_BUCKETS,
    SPENDING_FLOW_GROUPS,
    INCOME_FLOW_GROUPS,
    ACCOUNT_TYPE_LABELS,
    acctTypeLabel,
    txTypeLabel,
    txTypePillClass,
    txCategoryLabel,
    buildOwnerOptionsHtml,
    getPayeeRulesFromState,
    getCategoryFlowGroupMap,
    resolveCategoryFlowGroup,
  } = WC.domain;

  const ACCOUNT_TEXT_COLLATOR = new Intl.Collator("en", { numeric: true, sensitivity: "base" });
  const INHERITABLE_ACCOUNT_TYPES = new Set(["traditional", "roth"]);

  function computeRangeDates(rangeKey) {
    const todayStr = todayIsoLocal();
    if (rangeKey === "all") {
      return { start: "", end: "" };
    }
    const nowDt = new Date(todayStr + "T00:00:00Z");
    if (rangeKey === "ytd") {
      return { start: `${nowDt.getUTCFullYear()}-01-01`, end: "" };
    }
    return { start: WC.domain.computeOneYearAgoStartIso(todayStr), end: "" };
  }

  const S = (A.state = A.state || {
    PORTFOLIOS_LIST: [{ id: "primary", name: "Primary Portfolio", is_primary: true }],
    PORTFOLIOS_LOADED: false,
    PORTFOLIOS_FETCH_SEQ: 0,
    SELECTED_REGISTER_ACCOUNT_ID: "all",
    SELECTED_REGISTER_CATEGORY: "all",
    SELECTED_EXACT_CATEGORY_KEY: "",
    REGISTER_RANGE: "1y",
    REGISTER_START_DATE: computeRangeDates("1y").start,
    REGISTER_END_DATE: computeRangeDates("1y").end,
    REGISTER_SEARCH_QUERY: "",
    REGISTER_ROW_LIMIT: 50,
    SHOW_CLOSED_ACCOUNTS: false,
    SHOW_SUPERSEDED_ENTRIES: false,
    ACTIVE_TARGET_ACCOUNT_ID: null,
    REGISTER_QUERY_RESULT: null,
    REGISTER_QUERY_SEQ: 0,
    REGISTER_SEARCH_TIMER: null,
    EXPANDED_SPLIT_TX_IDS: new Set(),
    DRAFT_TX_SPLITS: [],
    ACCOUNT_SORT_COL: "name",
    ACCOUNT_SORT_DIR: "asc",
    ACCOUNT_SORT_ANNOUNCEMENT: "",
    REGISTER_SORT_BY: "date",
    REGISTER_SORT_DIR: "desc",
    REGISTER_SORT_ANNOUNCEMENT: "",
    SELECTED_TX_IDS: new Set(),
    ACTIVE_INLINE_EDIT: null,
    IN_FLIGHT_INLINE_PATCH_COUNT: 0,
    PENDING_ACCOUNTS_RECALC: false,
    INLINE_PATCH_CHAIN: Promise.resolve(),
    TX_DIALOG_CATEGORY_MANUALLY_SET: false,
    TX_DIALOG_RECONCILED_MANUALLY_SET: false,
    EDIT_TX_ORIGINAL_ACCOUNT_ID: "",
    EDIT_TX_ORIGINAL_TRANSFER_ACCOUNT_ID: "",
    EDIT_TX_ORIGINAL_RECONCILED: false,
    EDIT_TX_IS_SPLIT_MIRROR: false,
    STASHED_SECURITY_TX_TYPE: "",
    DISMISSED_MISSING_LOAN_PROMPT: false,
    ACTIVE_CSV_MAPPER_FILE: null,
    ACTIVE_CSV_MAPPER_TEXT: "",
    ACTIVE_CSV_MAPPER_FILENAME: "statement.csv",
    ACTIVE_RECONCILE_PREVIEW: null,
    RECONCILE_PAIR_OVERRIDES: [],
    RECONCILE_UNPAIR_IDS: new Set(),
    RECONCILE_UE_ACTIONS: new Map(),
    RECONCILE_DL_CATEGORIES: new Map(),
    RECONCILE_DL_ORIG_CATEGORIES: new Map(),
    RECONCILE_PREVIEW_SEQ: 0,
    RECONCILE_POSITIONS_DIRTY: false,
    LAST_RECONCILE_POSITIONS_CONTEXT: "",
    PENDING_MD_IMPORT_RAW_PAYLOAD: null,
    PENDING_MD_IMPORT_OPTIONS: { import_mode: "replace", new_datafile_name: "" },
    PENDING_MD_PREVIEW_ROWS: [],
    MD_PREVIEW_SEARCH_QUERY: "",
  });

  function scrollRegisterSectionIntoView() {
    const regSec = document.getElementById("account-detail-section");
    if (regSec && typeof regSec.scrollIntoView === "function") {
      regSec.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }

  function sortAccountsList(accounts) {
    const copy = [...(accounts || [])];
    const dirMul = S.ACCOUNT_SORT_DIR === "desc" ? -1 : 1;
    copy.sort((a, b) => {
      let cmp = 0;
      if (S.ACCOUNT_SORT_COL === "type") {
        cmp = ACCOUNT_TEXT_COLLATOR.compare(
          acctTypeLabel(a.account_type),
          acctTypeLabel(b.account_type)
        );
      } else if (S.ACCOUNT_SORT_COL === "cash") {
        cmp = Number(a.cash_balance || 0) - Number(b.cash_balance || 0);
      } else if (S.ACCOUNT_SORT_COL === "investments") {
        cmp = Number(a.invested_value || 0) - Number(b.invested_value || 0);
      } else if (S.ACCOUNT_SORT_COL === "total") {
        cmp = Number(a.total_balance || 0) - Number(b.total_balance || 0);
      } else {
        cmp = ACCOUNT_TEXT_COLLATOR.compare(String(a.name || ""), String(b.name || ""));
      }
      if (cmp === 0) {
        cmp = ACCOUNT_TEXT_COLLATOR.compare(String(a.name || ""), String(b.name || ""));
      }
      return cmp * dirMul;
    });
    return copy;
  }

  function buildFlowGroupByCatMap(state) {
    const fgByCat = getCategoryFlowGroupMap();
    const catSummaryList = state?.widgets?.cash_flow_run_rate?.category_summary || [];
    catSummaryList.forEach((c) => {
      if (c && c.category_key && c.flow_group) {
        fgByCat.set(String(c.category_key).toLowerCase(), String(c.flow_group));
      }
    });
    return fgByCat;
  }

  function parseExactCategorySet(rawExactKey) {
    if (!rawExactKey) return null;
    const parts = String(rawExactKey)
      .split(",")
      .map((s) => s.trim().toLowerCase())
      .filter(Boolean);
    return parts.length > 0 ? new Set(parts) : null;
  }

  function parseParentCategoryKey(rawRegCat) {
    const raw = String(rawRegCat || "").trim();
    if (!raw.toLowerCase().startsWith("parent:")) return "";
    return WC.text.key(raw.slice("parent:".length));
  }

  function doesSplitLineMatchCategoryFilter(sp, rowAcctType, fgByCat) {
    const sCat = String(sp.category || "").trim().toLowerCase();
    const sNorm = WC.text.key(sp.category) || sCat;
    const isPairedXfer = sp.transfer_account_id !== null && sp.transfer_account_id !== undefined;
    const sAmt = Number(sp.amount || 0);
    const exactSet = parseExactCategorySet(S.SELECTED_EXACT_CATEGORY_KEY);
    if (exactSet) {
      if (exactSet.has("transfer") && (isPairedXfer || sCat === "transfer")) {
        return true;
      }
      if (isPairedXfer && !RETIREMENT_DISTRIBUTION_SPLIT_CATS.has(sCat)) return false;
      return exactSet.has(sCat) || exactSet.has(sNorm);
    }
    const parentKey = parseParentCategoryKey(S.SELECTED_REGISTER_CATEGORY);
    if (parentKey) {
      if (
        parentKey === "transfer" &&
        (isPairedXfer || sNorm === "transfer" || sNorm.startsWith("transfer:"))
      ) {
        return true;
      }
      if (isPairedXfer && !RETIREMENT_DISTRIBUTION_SPLIT_CATS.has(parentKey)) return false;
      return sNorm === parentKey || sNorm.startsWith(`${parentKey}:`);
    }
    if (S.SELECTED_REGISTER_CATEGORY === "all" || S.SELECTED_REGISTER_CATEGORY.startsWith("exact:")) {
      return true;
    }
    if (S.SELECTED_REGISTER_CATEGORY === "trades") {
      return !isPairedXfer && REGISTER_CATEGORY_BUCKETS.trades.has(sCat);
    }
    if (S.SELECTED_REGISTER_CATEGORY === "transfers") {
      return isPairedXfer || REGISTER_CATEGORY_BUCKETS.transfers.has(sCat);
    }
    if (S.SELECTED_REGISTER_CATEGORY === "retirement") {
      return REGISTER_CATEGORY_BUCKETS.retirement.has(sCat);
    }
    if (S.SELECTED_REGISTER_CATEGORY === "capex") {
      return !isPairedXfer && sCat === "capex";
    }
    if (isPairedXfer || sCat === "transfer") {
      return false;
    }
    const fg = resolveCategoryFlowGroup(sNorm, fgByCat);
    if (S.SELECTED_REGISTER_CATEGORY === "taxable_yield") {
      if (fg !== "yield_income") return false;
      if (TAX_SHELTERED_REGISTER_ACCT_TYPES.has(rowAcctType)) return false;
      return sAmt > 0;
    }
    if (S.SELECTED_REGISTER_CATEGORY === "income") {
      return INCOME_FLOW_GROUPS.has(fg) && sAmt > 0;
    }
    if (S.SELECTED_REGISTER_CATEGORY === "earned") {
      if (fg !== "earned_income") return false;
      if (!TAX_SHELTERED_REGISTER_ACCT_TYPES.has(rowAcctType)) return Math.abs(sAmt) > 1e-9;
      return sAmt > 0;
    }
    if (S.SELECTED_REGISTER_CATEGORY === "ss_pension") {
      return (fg === "social_security" || fg === "pension_annuity") && sAmt > 0;
    }
    if (
      S.SELECTED_REGISTER_CATEGORY === "essential" ||
      S.SELECTED_REGISTER_CATEGORY === "discretionary"
    ) {
      if (sCat === "interest") {
        const intFg = fgByCat.get("interest");
        const effIntTier = SPENDING_FLOW_GROUPS.has(intFg) ? intFg : "essential";
        return sAmt < 0 && effIntTier === S.SELECTED_REGISTER_CATEGORY;
      }
      return fg === S.SELECTED_REGISTER_CATEGORY;
    }
    const bucket = REGISTER_CATEGORY_BUCKETS[S.SELECTED_REGISTER_CATEGORY];
    return bucket ? bucket.has(sCat) : true;
  }

  function isBucketFilterActive() {
    return (
      !S.SELECTED_EXACT_CATEGORY_KEY &&
      S.SELECTED_REGISTER_CATEGORY !== "all" &&
      !S.SELECTED_REGISTER_CATEGORY.startsWith("exact:") &&
      !S.SELECTED_REGISTER_CATEGORY.startsWith("parent:")
    );
  }

  function doesRowMatchSearchTokens(t, isSplitRow, queryTokens) {
    if (!queryTokens.length) return true;
    const textKey = WC.text.key;
    const fields = [
      textKey(t.payee),
      textKey(t.memo),
      textKey(t.ticker),
      textKey(t.category),
      textKey(t.account_name),
    ];
    if (isSplitRow && Array.isArray(t.splits)) {
      t.splits.forEach((sp) => {
        fields.push(textKey(sp.memo), textKey(sp.category));
      });
    }
    return queryTokens.every((tok) => fields.some((f) => f.includes(tok)));
  }

  function filterTransactionsClientSide(rawTxs, allAccounts, state, { skipDateFilter = false } = {}) {
    const closedAccountIds = new Set(
      allAccounts.filter((a) => Boolean(a.is_closed)).map((a) => String(a.id))
    );
    const acctTypeById = new Map(
      allAccounts.map((a) => [String(a.id), String(a.account_type || "").toLowerCase()])
    );
    const linkedCapexTxIds = new Set(
      (state?.widgets?.capex_register?.items || [])
        .filter((it) => it && !it.is_retired)
        .map((it) => Number(it.linked_transaction_id))
        .filter((n) => Number.isFinite(n) && n > 0)
    );
    const fgByCat = buildFlowGroupByCatMap(state);
    const hasCategoryFilter =
      Boolean(S.SELECTED_EXACT_CATEGORY_KEY) || S.SELECTED_REGISTER_CATEGORY !== "all";
    const queryKey = WC.text.key(S.REGISTER_SEARCH_QUERY);
    const queryTokens = queryKey ? queryKey.split(" ").filter(Boolean) : [];

    return (rawTxs || []).filter((t) => {
      if (S.SELECTED_REGISTER_ACCOUNT_ID !== "all") {
        if (String(t.account_id) !== String(S.SELECTED_REGISTER_ACCOUNT_ID)) return false;
      } else if (!S.SHOW_CLOSED_ACCOUNTS && closedAccountIds.has(String(t.account_id))) {
        return false;
      }
      const isSuperseded = String(t.reconcile_status || "active") === "superseded";
      if (isSuperseded && !S.SHOW_SUPERSEDED_ENTRIES) {
        return false;
      }
      if (!skipDateFilter) {
        const dt = String(t.posted_date || "");
        if (S.REGISTER_START_DATE && dt < S.REGISTER_START_DATE) return false;
        if (S.REGISTER_END_DATE && dt > S.REGISTER_END_DATE) return false;
      }

      const isSplitRow = Boolean(t.is_split) && Array.isArray(t.splits) && t.splits.length > 0;
      const rowAcctType = acctTypeById.get(String(t.account_id)) || "";

      if (isSplitRow) {
        if (hasCategoryFilter) {
          const anySplitMatched =
            (S.SELECTED_REGISTER_CATEGORY === "capex" && linkedCapexTxIds.has(Number(t.id))) ||
            t.splits.some((sp) => doesSplitLineMatchCategoryFilter(sp, rowAcctType, fgByCat));
          if (!anySplitMatched) return false;
        }
        if (!doesRowMatchSearchTokens(t, true, queryTokens)) return false;
        return true;
      }

      const catKey = String(t.category || "").trim().toLowerCase();
      const catNorm = WC.text.key(t.category) || catKey;
      const exactSet = parseExactCategorySet(S.SELECTED_EXACT_CATEGORY_KEY);
      if (exactSet) {
        if (!exactSet.has(catKey) && !exactSet.has(catNorm)) return false;
      }
      const parentKey = parseParentCategoryKey(S.SELECTED_REGISTER_CATEGORY);
      if (parentKey) {
        if (catNorm !== parentKey && !catNorm.startsWith(`${parentKey}:`)) {
          return false;
        }
      }
      if (S.SELECTED_REGISTER_CATEGORY !== "all" && !parentKey) {
        const fg = resolveCategoryFlowGroup(catNorm, fgByCat);
        if (S.SELECTED_REGISTER_CATEGORY === "trades") {
          const isSec = SECURITY_TX_TYPES.has(String(t.tx_type || "").toLowerCase());
          const inBucket = REGISTER_CATEGORY_BUCKETS.trades.has(catKey);
          if (!isSec && !inBucket) return false;
        } else if (S.SELECTED_REGISTER_CATEGORY === "taxable_yield") {
          if (fg !== "yield_income") return false;
          if (TAX_SHELTERED_REGISTER_ACCT_TYPES.has(rowAcctType)) return false;
          if (!(Number(t.amount || 0) > 0)) return false;
        } else if (S.SELECTED_REGISTER_CATEGORY === "capex") {
          if (!REGISTER_CATEGORY_BUCKETS.capex.has(catKey) && !linkedCapexTxIds.has(Number(t.id))) {
            return false;
          }
        } else if (
          S.SELECTED_REGISTER_CATEGORY === "essential" ||
          S.SELECTED_REGISTER_CATEGORY === "discretionary"
        ) {
          if (catKey === "interest") {
            const intFg = fgByCat.get("interest");
            const effIntTier = SPENDING_FLOW_GROUPS.has(intFg) ? intFg : "essential";
            if (!(Number(t.amount || 0) < 0) || effIntTier !== S.SELECTED_REGISTER_CATEGORY) {
              return false;
            }
          } else if (fg !== S.SELECTED_REGISTER_CATEGORY) {
            return false;
          }
        } else if (S.SELECTED_REGISTER_CATEGORY === "income") {
          if (!INCOME_FLOW_GROUPS.has(fg)) return false;
          if (catKey === "interest" && !(Number(t.amount || 0) > 0)) return false;
        } else if (S.SELECTED_REGISTER_CATEGORY === "earned") {
          if (fg !== "earned_income") return false;
        } else if (S.SELECTED_REGISTER_CATEGORY === "ss_pension") {
          if (fg !== "social_security" && fg !== "pension_annuity") return false;
        } else {
          const bucket = REGISTER_CATEGORY_BUCKETS[S.SELECTED_REGISTER_CATEGORY];
          if (bucket && !bucket.has(catKey)) return false;
        }
      }
      if (!doesRowMatchSearchTokens(t, false, queryTokens)) return false;
      return true;
    });
  }

  async function flushInlineEditsAndPatches() {
    if (typeof A.flushPendingSaveOnly === "function") {
      await A.flushPendingSaveOnly();
      return;
    }
    if (S.ACTIVE_INLINE_EDIT) {
      await A.commitInlineCellEdit();
    }
    if (S.INLINE_PATCH_CHAIN) {
      await S.INLINE_PATCH_CHAIN.catch(() => {});
    }
  }

  function buildRegisterFilterQueryParams({ syncClosedToggleFromDom = false } = {}) {
    const params = new URLSearchParams();
    if (S.SELECTED_REGISTER_ACCOUNT_ID && S.SELECTED_REGISTER_ACCOUNT_ID !== "all") {
      params.set("account_id", String(S.SELECTED_REGISTER_ACCOUNT_ID));
    }
    const closedChk = syncClosedToggleFromDom
      ? document.getElementById("show-closed-accounts-toggle")
      : null;
    const includeClosed = closedChk ? Boolean(closedChk.checked) : Boolean(S.SHOW_CLOSED_ACCOUNTS);
    if (S.SELECTED_REGISTER_ACCOUNT_ID === "all" || syncClosedToggleFromDom) {
      params.set("include_closed", includeClosed ? "true" : "false");
    }
    if (S.REGISTER_START_DATE) {
      params.set("start_date", S.REGISTER_START_DATE);
    }
    if (S.REGISTER_END_DATE) {
      params.set("end_date", S.REGISTER_END_DATE);
    }
    const exactKey =
      S.SELECTED_EXACT_CATEGORY_KEY ||
      (S.SELECTED_REGISTER_CATEGORY.startsWith("exact:")
        ? S.SELECTED_REGISTER_CATEGORY.slice("exact:".length)
        : "");
    if (exactKey) {
      params.set("category", exactKey);
    } else if (S.SELECTED_REGISTER_CATEGORY.startsWith("parent:")) {
      params.set("category", S.SELECTED_REGISTER_CATEGORY);
    } else if (isBucketFilterActive()) {
      params.set("bucket", S.SELECTED_REGISTER_CATEGORY);
    }
    const q = String(S.REGISTER_SEARCH_QUERY || "").trim();
    if (q) {
      params.set("search", q);
    }
    params.set("include_superseded", S.SHOW_SUPERSEDED_ENTRIES ? "true" : "false");
    return params;
  }

  async function fetchFilteredRegisterTransactions({
    skipInlinePatchWait = false,
    autoRevealClosedOnMatch = false,
  } = {}) {
    if (!skipInlinePatchWait) {
      await flushInlineEditsAndPatches();
    }
    const seq = ++S.REGISTER_QUERY_SEQ;
    const params = buildRegisterFilterQueryParams();

    const [minRowLim, maxRowLim] = WC.bounds.range("register_row_limit");
    const clampedLimit = Math.min(
      maxRowLim,
      Math.max(minRowLim, Number(S.REGISTER_ROW_LIMIT || 50))
    );
    params.set("limit", String(clampedLimit));
    params.set("offset", "0");
    params.set("sort_by", S.REGISTER_SORT_BY);
    params.set("sort_dir", S.REGISTER_SORT_DIR);

    try {
      let res = await WC.api.request(`/api/transactions?${params.toString()}`);
      if (seq !== S.REGISTER_QUERY_SEQ) return;
      if (
        autoRevealClosedOnMatch &&
        !S.SHOW_CLOSED_ACCOUNTS &&
        S.SELECTED_REGISTER_ACCOUNT_ID === "all" &&
        (WC.state.payload?.widgets?.account_registers?.accounts || []).some((a) =>
          Boolean(a.is_closed)
        )
      ) {
        const closedParams = new URLSearchParams(params);
        closedParams.set("include_closed", "true");
        const closedRes = await WC.api.request(`/api/transactions?${closedParams.toString()}`);
        if (seq !== S.REGISTER_QUERY_SEQ) return;
        if (Number(closedRes?.total_count || 0) > Number(res?.total_count || 0)) {
          S.SHOW_CLOSED_ACCOUNTS = true;
          res = closedRes;
          const closedChk = document.getElementById("show-closed-accounts-toggle");
          if (closedChk) closedChk.checked = true;
        }
      }
      S.REGISTER_QUERY_RESULT = {
        transactions: Array.isArray(res?.transactions) ? res.transactions : [],
        total_count: Number(res?.total_count || 0),
        truncated: Boolean(res?.truncated),
        hidden_after_end_count: Number(res?.hidden_after_end_count || 0),
      };
      if (WC.state.activeTab === "accounts") {
        A.updateRegisterTableDomOnly();
      }
    } catch (err) {
      if (seq === S.REGISTER_QUERY_SEQ) {
        showNotice(`Could not query register transactions: ${err.message}`, true);
      }
    }
  }

  function isPlainInlineEditableTx(t) {
    if (!t) return false;
    const txType = String(t.tx_type || "").toLowerCase();
    if (txType !== "cash_out" && txType !== "cash_in") return false;
    if (Boolean(t.is_split) || Boolean(t.is_split_mirror_leg)) return false;
    if (t.transfer_account_id !== null && t.transfer_account_id !== undefined) return false;
    if (t.transfer_tx_id !== null && t.transfer_tx_id !== undefined) return false;
    if (String(t.reconcile_status || "active") === "superseded") return false;
    const catKey = String(t.category || "").toLowerCase();
    if (
      catKey === "split" ||
      catKey === "transfer" ||
      catKey === "opening" ||
      catKey === "adjustment" ||
      catKey === "investment"
    ) {
      return false;
    }
    return true;
  }

  // Twin of SQL `ORDER BY EB_LOWER(...)` (`normalize_text_key`); ISO `posted_date` keys are unchanged.
  const cmpSqlText = (av, bv) => {
    const al = WC.text.key(av);
    const bl = WC.text.key(bv);
    return al < bl ? -1 : al > bl ? 1 : 0;
  };

  function sortTransactionsClientSide(txs) {
    const copy = [...(txs || [])];
    const dirMul = S.REGISTER_SORT_DIR === "asc" ? 1 : -1;
    copy.sort((a, b) => {
      let cmp = 0;
      if (S.REGISTER_SORT_BY === "payee") {
        cmp = cmpSqlText(a.payee, b.payee);
      } else if (S.REGISTER_SORT_BY === "category") {
        cmp = cmpSqlText(a.category, b.category);
      } else if (S.REGISTER_SORT_BY === "amount") {
        cmp = Number(a.amount || 0) - Number(b.amount || 0);
      } else {
        cmp = cmpSqlText(a.posted_date, b.posted_date);
      }
      if (cmp !== 0) return cmp * dirMul;
      if (
        S.REGISTER_SORT_BY !== "payee" &&
        S.REGISTER_SORT_BY !== "category" &&
        S.REGISTER_SORT_BY !== "amount"
      ) {
        return (Number(a.id || 0) - Number(b.id || 0)) * dirMul;
      }
      const dtCmp = cmpSqlText(b.posted_date, a.posted_date);
      if (dtCmp !== 0) return dtCmp;
      return Number(b.id || 0) - Number(a.id || 0);
    });
    return copy;
  }

  function buildInlineCategoryOptionsHtml(selectedCategory = "essential") {
    const selKey = String(selectedCategory || "essential").trim().toLowerCase() || "essential";
    return WC.domain.renderGroupedCategoryOptionsHtml({
      selectedCategory: selKey,
      includeSystemCategories: false,
      ensureCategory: selKey,
    });
  }

  function buildRegisterCategoryFilterOptionsHtml() {
    const curVal = String(S.SELECTED_REGISTER_CATEGORY || "all");
    const exactSel = String(S.SELECTED_EXACT_CATEGORY_KEY || "").trim().toLowerCase();
    const catOpt = (value, label) =>
      `<option value="${escapeHtml(value)}" ${curVal === value ? "selected" : ""}>${escapeHtml(
        label
      )}</option>`;

    const groupsSpec = WC.domain.buildGroupedCategorySpec({
      includeSystemCategories: false,
      ensureCategory: exactSel.includes(",") ? "" : exactSel,
    });
    const knownExactKeys = new Set(["uncategorized"]);
    groupsSpec.forEach((g) => {
      g.options.forEach((opt) => knownExactKeys.add(opt.key));
    });

    const pinnedOpts = [
      catOpt("all", "All categories"),
      catOpt("exact:uncategorized", "Uncategorized"),
    ];
    const parentSel = parseParentCategoryKey(curVal);
    if (parentSel) {
      pinnedOpts.push(
        `<option value="parent:${escapeHtml(parentSel)}" selected>Category: ${escapeHtml(
          txCategoryLabel(parentSel)
        )} (all)</option>`
      );
    }
    if (S.SELECTED_EXACT_CATEGORY_KEY && !knownExactKeys.has(exactSel)) {
      const exactDisplay = exactSel.includes(",")
        ? exactSel
            .split(",")
            .map((k) => k.trim())
            .filter(Boolean)
            .map((k) => txCategoryLabel(k))
            .join(" + ")
        : txCategoryLabel(S.SELECTED_EXACT_CATEGORY_KEY);
      pinnedOpts.push(
        `<option value="exact:${escapeHtml(S.SELECTED_EXACT_CATEGORY_KEY)}" selected>Category: ${escapeHtml(
          exactDisplay
        )}</option>`
      );
    }

    const bucketPresets = [
      ["income", "All cash inflows"],
      ["capex", "Big purchases"],
      ["discretionary", "Discretionary spending"],
      ["earned", "Earned income / paychecks"],
      ["essential", "Essential spending"],
      ["retirement", "Retirement withdrawals"],
      ["ss_pension", "Social Security & pension"],
      ["taxable_yield", "Taxable dividends & bank interest"],
      ["trades", "Trades & share entries"],
      ["transfers", "Transfers & contributions"],
    ].sort((a, b) => WC.domain.CATEGORY_COLLATOR.compare(a[1], b[1]));

    const bucketGroupHtml = `<optgroup label="Category Groups (A–Z)">${bucketPresets
      .map(([v, lbl]) => catOpt(v, lbl))
      .join("")}</optgroup>`;

    const exactGroupsHtml = groupsSpec
      .map((g) => {
        const opts = g.options.filter((opt) => opt.key !== "uncategorized");
        if (opts.length === 0) return "";
        return `<optgroup label="${escapeHtml(g.label)}">${opts
          .map((opt) => catOpt(`exact:${opt.key}`, opt.label))
          .join("")}</optgroup>`;
      })
      .filter(Boolean)
      .join("");

    return pinnedOpts.join("") + bucketGroupHtml + exactGroupsHtml;
  }

  function populatePayeeDatalist() {
    const dl = document.getElementById("tx-payee-datalist");
    if (!dl) return;
    const suggestions =
      WC.state.payload?.widgets?.account_registers?.payee_suggestions || [];
    const seen = new Set();
    const opts = [];
    for (let i = 0; i < suggestions.length && opts.length < 200; i += 1) {
      const item = suggestions[i];
      const payee = WC.text.display(item?.payee);
      if (!payee) continue;
      const key = WC.text.key(payee);
      if (seen.has(key)) continue;
      seen.add(key);
      const catLbl = String(item?.category_label || txCategoryLabel(item?.category || ""));
      opts.push(
        `<option value="${escapeHtml(payee)}">${escapeHtml(catLbl)}</option>`
      );
    }
    dl.innerHTML = opts.join("");
  }

  function findPayeePrefillMatch(rawPayeeText) {
    const lower = WC.text.key(rawPayeeText);
    if (!lower) return null;
    const rules = getPayeeRulesFromState();
    for (const r of rules) {
      const pat = WC.text.key(r.match_pattern);
      const norm = WC.text.display(r.normalized_payee);
      const mode = String(r.match_mode || "contains").toLowerCase();
      if (!pat) continue;
      const exactHit = lower === pat || (norm && lower === WC.text.key(norm));
      const containsHit = mode !== "exact" && lower.includes(pat);
      if (exactHit || containsHit) {
        return {
          category: String(r.category || "essential"),
          normalizedPayee: norm,
          isExactPatternMatch: lower === pat,
        };
      }
    }
    const suggestions =
      WC.state.payload?.widgets?.account_registers?.payee_suggestions || [];
    for (const s of suggestions) {
      const sPayee = WC.text.display(s.payee);
      const sPat = WC.text.key(s.match_pattern);
      if (sPayee && WC.text.key(sPayee) === lower) {
        return {
          category: String(s.category || "essential"),
          normalizedPayee: sPayee,
          isExactPatternMatch: false,
        };
      }
      if (sPat && sPat === lower) {
        return {
          category: String(s.category || "essential"),
          normalizedPayee: sPayee,
          isExactPatternMatch: Boolean(sPayee),
        };
      }
    }
    return null;
  }

  function findTransactionById(txId) {
    const queried = S.REGISTER_QUERY_RESULT?.transactions || [];
    const fromQuery = queried.find((item) => Number(item.id) === Number(txId));
    if (fromQuery) return fromQuery;
    const fromState = WC.state.payload?.widgets?.account_registers?.transactions || [];
    return fromState.find((item) => Number(item.id) === Number(txId)) || null;
  }

  function buildExpectedVersionsMap(txIds) {
    const map = {};
    (txIds || []).forEach((id) => {
      const numId = Number(id);
      const tx = findTransactionById(numId);
      if (tx && tx.version !== undefined && tx.version !== null && Number.isFinite(Number(tx.version))) {
        map[String(numId)] = Number(tx.version);
      }
    });
    return map;
  }

  function applyDrillFilter(filterSpec) {
    const spec = String(filterSpec || "").trim();
    if (!spec) return;
    S.SELECTED_REGISTER_ACCOUNT_ID = "all";
    S.SELECTED_TX_IDS.clear();
    S.REGISTER_RANGE = "1y";
    const { start, end } = computeRangeDates("1y");
    S.REGISTER_START_DATE = start;
    S.REGISTER_END_DATE = end;
    if (spec.startsWith("acct:")) {
      const acctPart = spec.slice("acct:".length).trim();
      S.SELECTED_REGISTER_ACCOUNT_ID = acctPart || "all";
      const ytd = computeRangeDates("ytd");
      S.REGISTER_RANGE = "ytd";
      S.REGISTER_START_DATE = ytd.start;
      S.REGISTER_END_DATE = ytd.end;
      S.REGISTER_SEARCH_QUERY = "";
      S.SELECTED_REGISTER_CATEGORY = "all";
      S.SELECTED_EXACT_CATEGORY_KEY = "";
    } else if (spec.startsWith("cat:")) {
      const catLower = spec.slice("cat:".length).trim().toLowerCase();
      const ytd = computeRangeDates("ytd");
      S.REGISTER_RANGE = "ytd";
      S.REGISTER_START_DATE = ytd.start;
      S.REGISTER_END_DATE = ytd.end;
      S.REGISTER_SEARCH_QUERY = "";
      S.SELECTED_EXACT_CATEGORY_KEY = catLower;
      S.SELECTED_REGISTER_CATEGORY = catLower ? "exact:" + catLower : "all";
      if (
        catLower
          .split(",")
          .some((k) => RETIREMENT_DISTRIBUTION_SPLIT_CATS.has(k.trim()))
      ) {
        S.SHOW_CLOSED_ACCOUNTS = true;
      }
    } else if (spec.startsWith("search_period:")) {
      const rawRest = spec.slice("search_period:".length);
      const p1 = rawRest.indexOf("|");
      const p2 = p1 >= 0 ? rawRest.indexOf("|", p1 + 1) : -1;
      const pStart = p1 >= 0 ? rawRest.slice(0, p1).trim() : "";
      const pEnd = p2 >= 0 ? rawRest.slice(p1 + 1, p2).trim() : "";
      const payeeQ = (p2 >= 0 ? rawRest.slice(p2 + 1) : rawRest).trim();
      const ytd = computeRangeDates("ytd");
      const todayIso = todayIsoLocal();
      S.REGISTER_START_DATE = pStart;
      S.REGISTER_END_DATE = pEnd;
      S.REGISTER_RANGE =
        pStart && pStart === ytd.start && (!pEnd || pEnd === todayIso) ? "ytd" : "custom";
      S.REGISTER_SEARCH_QUERY = payeeQ;
      S.SELECTED_REGISTER_CATEGORY = "all";
      S.SELECTED_EXACT_CATEGORY_KEY = "";
    } else if (spec.startsWith("search:")) {
      S.REGISTER_SEARCH_QUERY = spec.slice("search:".length).trim();
      S.SELECTED_REGISTER_CATEGORY = "all";
      S.SELECTED_EXACT_CATEGORY_KEY = "";
    } else if (spec.startsWith("period:")) {
      const parts = spec.slice("period:".length).split("|");
      const ytd = computeRangeDates("ytd");
      const todayIso = todayIsoLocal();
      S.REGISTER_START_DATE = parts[0] || start;
      S.REGISTER_END_DATE = parts[1] || end;
      S.REGISTER_RANGE =
        S.REGISTER_START_DATE === ytd.start &&
        (!S.REGISTER_END_DATE || S.REGISTER_END_DATE === todayIso)
          ? "ytd"
          : "custom";
      S.REGISTER_SEARCH_QUERY = "";
      const catPart = (parts[2] || "").trim();
      if (catPart && catPart !== "all") {
        if (catPart.startsWith("bucket:")) {
          S.SELECTED_REGISTER_CATEGORY = catPart.slice("bucket:".length);
          S.SELECTED_EXACT_CATEGORY_KEY = "";
        } else if (catPart.toLowerCase().startsWith("parent:")) {
          const pKey = WC.text.key(catPart.slice("parent:".length));
          S.SELECTED_EXACT_CATEGORY_KEY = "";
          S.SELECTED_REGISTER_CATEGORY = pKey ? `parent:${pKey}` : "all";
        } else {
          S.SELECTED_EXACT_CATEGORY_KEY = catPart.replace(/^cat:/i, "").toLowerCase();
          S.SELECTED_REGISTER_CATEGORY = "exact:" + S.SELECTED_EXACT_CATEGORY_KEY;
        }
      } else {
        S.SELECTED_REGISTER_CATEGORY = "all";
        S.SELECTED_EXACT_CATEGORY_KEY = "";
      }
    } else if (spec.startsWith("bucket:")) {
      S.REGISTER_SEARCH_QUERY = "";
      S.SELECTED_REGISTER_CATEGORY = spec.slice("bucket:".length);
      S.SELECTED_EXACT_CATEGORY_KEY = "";
    } else if (spec.toLowerCase().startsWith("parent:")) {
      S.REGISTER_SEARCH_QUERY = "";
      const pKey = WC.text.key(spec.slice("parent:".length));
      S.SELECTED_EXACT_CATEGORY_KEY = "";
      S.SELECTED_REGISTER_CATEGORY = pKey ? `parent:${pKey}` : "all";
    } else {
      S.REGISTER_SEARCH_QUERY = "";
      const lower = spec.toLowerCase();
      S.SELECTED_EXACT_CATEGORY_KEY = lower;
      S.SELECTED_REGISTER_CATEGORY = "exact:" + lower;
    }
    S.REGISTER_QUERY_RESULT = null;
    return fetchFilteredRegisterTransactions();
  }

  async function focusUnlinkedLoanAccount(accountId) {
    const cleanId = String(accountId || "").trim();
    S.SELECTED_TX_IDS.clear();
    S.SELECTED_REGISTER_CATEGORY = "all";
    S.SELECTED_EXACT_CATEGORY_KEY = "";
    S.REGISTER_SEARCH_QUERY = "";
    if (cleanId && cleanId !== "all" && Number(cleanId) > 0) {
      S.SELECTED_REGISTER_ACCOUNT_ID = cleanId;
      S.ACTIVE_TARGET_ACCOUNT_ID = Number(cleanId);
    } else {
      S.SELECTED_REGISTER_ACCOUNT_ID = "all";
    }
    S.REGISTER_QUERY_RESULT = null;
    WC.renderDashboardGrid?.();
    await fetchFilteredRegisterTransactions();
  }

  function resetRegisterFilterCriteriaOnly() {
    const defDates = computeRangeDates("1y");
    S.SELECTED_REGISTER_ACCOUNT_ID = "all";
    S.SELECTED_REGISTER_CATEGORY = "all";
    S.SELECTED_EXACT_CATEGORY_KEY = "";
    S.REGISTER_RANGE = "1y";
    S.REGISTER_START_DATE = defDates.start;
    S.REGISTER_END_DATE = defDates.end;
    S.REGISTER_SEARCH_QUERY = "";
  }

  function resetFilters() {
    resetRegisterFilterCriteriaOnly();
    S.REGISTER_SORT_BY = "date";
    S.REGISTER_SORT_DIR = "desc";
    S.REGISTER_SORT_ANNOUNCEMENT = "";
    S.SELECTED_TX_IDS.clear();
    A.cancelInlineCellEdit?.();
    S.ACTIVE_INLINE_EDIT = null;
    S.PENDING_ACCOUNTS_RECALC = false;
    S.SHOW_CLOSED_ACCOUNTS = false;
    S.REGISTER_QUERY_RESULT = null;
  }

  async function selectAccountInRegister(accountId) {
    const cleanId = String(accountId || "").trim();
    if (!cleanId) return;
    S.SELECTED_REGISTER_ACCOUNT_ID = cleanId;
    S.SELECTED_REGISTER_CATEGORY = "all";
    S.SELECTED_EXACT_CATEGORY_KEY = "";
    S.REGISTER_SEARCH_QUERY = "";
    WC.renderAll();
    await fetchFilteredRegisterTransactions();
  }

  async function handleRegisterToolbarAndSortClick(e) {
          if (e.target.closest("#btn-register-export-csv")) {
            const qs = buildRegisterFilterQueryParams({ syncClosedToggleFromDom: true }).toString();
            await withGlobalBusy("Exporting register CSV…", async () => {
              await WC.api.downloadCsv(
                `/api/export/transactions.csv${qs ? "?" + qs : ""}`,
                "ebenezer_transactions.csv"
              );
            });
            showNotice("Exported register CSV.", false);
            return true;
          }

          const clearEndBtn = e.target.closest("#btn-clear-register-end-date");
          if (clearEndBtn) {
            await flushInlineEditsAndPatches();
            S.REGISTER_END_DATE = "";
            const eInp = document.getElementById("register-end-date");
            if (eInp) eInp.value = "";
            A.updateRegisterTableDomOnly();
            await fetchFilteredRegisterTransactions();
            return true;
          }

          const rangeBtn = e.target.closest("[data-register-range]");
          if (rangeBtn) {
            await flushInlineEditsAndPatches();
            const nextRange = rangeBtn.getAttribute("data-register-range") || "1y";
            const { start, end } = computeRangeDates(nextRange);
            S.REGISTER_RANGE = nextRange;
            S.REGISTER_START_DATE = start;
            S.REGISTER_END_DATE = end;
            const sInp = document.getElementById("register-start-date");
            const eInp = document.getElementById("register-end-date");
            if (sInp) sInp.value = start;
            if (eInp) eInp.value = end;
            A.updateRegisterTableDomOnly();
            await fetchFilteredRegisterTransactions();
            return true;
          }
          const loadMoreBtn = e.target.closest("#btn-register-load-more");
          if (loadMoreBtn) {
            await flushInlineEditsAndPatches();
            const [, maxRowLim] = WC.bounds.range("register_row_limit");
            S.REGISTER_ROW_LIMIT = Math.min(
              maxRowLim,
              Number(S.REGISTER_ROW_LIMIT || 50) + 250
            );
            const limInp = document.getElementById("register-row-limit-input");
            if (limInp) limInp.value = String(S.REGISTER_ROW_LIMIT);
            await fetchFilteredRegisterTransactions();
            return true;
          }
          const sortRegBtn = e.target.closest("[data-sort-register]");
          if (sortRegBtn) {
            await flushInlineEditsAndPatches();
            const col = sortRegBtn.getAttribute("data-sort-register") || "date";
            if (S.REGISTER_SORT_BY === col) {
              S.REGISTER_SORT_DIR = S.REGISTER_SORT_DIR === "asc" ? "desc" : "asc";
            } else {
              S.REGISTER_SORT_BY = col;
              S.REGISTER_SORT_DIR = col === "date" || col === "amount" ? "desc" : "asc";
            }
            const colLabels = {
              date: "Date",
              payee: "Description / Security",
              category: "Category",
              amount: "Cash amount",
            };
            S.REGISTER_SORT_ANNOUNCEMENT = `Sorted register by ${colLabels[col] || col}, ${
              S.REGISTER_SORT_DIR === "asc" ? "ascending" : "descending"
            }.`;
            const tbody = document.getElementById("register-tx-tbody");
            const isResultTruncated = Boolean(
              S.REGISTER_QUERY_RESULT?.truncated ||
                Number(S.REGISTER_QUERY_RESULT?.total_count || 0) >
                  (S.REGISTER_QUERY_RESULT?.transactions?.length || 0)
            );
            const canReorderInPlace =
              tbody &&
              S.REGISTER_QUERY_RESULT &&
              !isResultTruncated &&
              S.EXPANDED_SPLIT_TX_IDS.size === 0 &&
              col !== "date" &&
              !document.querySelector("[data-running-cash-for]");
            if (canReorderInPlace) {
              S.REGISTER_QUERY_RESULT.transactions = sortTransactionsClientSide(
                S.REGISTER_QUERY_RESULT.transactions
              );
              const rowMap = new Map();
              tbody.querySelectorAll("tr[data-tx-row-id]").forEach((tr) => {
                rowMap.set(String(tr.getAttribute("data-tx-row-id")), tr);
              });
              S.REGISTER_QUERY_RESULT.transactions.forEach((txRow) => {
                const tr = rowMap.get(String(txRow.id));
                if (tr) {
                  if (typeof tbody.moveBefore === "function") {
                    tbody.moveBefore(tr, null);
                  } else {
                    tbody.appendChild(tr);
                  }
                }
              });
              const table = sortRegBtn.closest("table");
              if (table) {
                table.querySelectorAll("thead th").forEach((th) => {
                  const b = th.querySelector("[data-sort-register]");
                  if (!b) return;
                  const bCol = b.getAttribute("data-sort-register");
                  const ind = b.querySelector(".sort-indicator");
                  if (bCol === S.REGISTER_SORT_BY) {
                    th.setAttribute(
                      "aria-sort",
                      S.REGISTER_SORT_DIR === "asc" ? "ascending" : "descending"
                    );
                    if (ind) ind.textContent = S.REGISTER_SORT_DIR === "asc" ? "▲" : "▼";
                  } else {
                    th.removeAttribute("aria-sort");
                    if (ind) ind.textContent = "↕";
                  }
                });
              }
              const statusEl = document.getElementById("register-sort-status");
              if (statusEl) statusEl.textContent = S.REGISTER_SORT_ANNOUNCEMENT;
              sortRegBtn.focus();
            } else {
              await fetchFilteredRegisterTransactions();
              A.updateRegisterTableDomOnly({ preserveSortBtnCol: col });
            }
            return true;
          }

          const toggleSplitBtn = e.target.closest("[data-toggle-split-tx]");
          if (toggleSplitBtn) {
            const txId = Number(toggleSplitBtn.getAttribute("data-toggle-split-tx"));
            if (txId) {
              if (S.EXPANDED_SPLIT_TX_IDS.has(txId)) {
                S.EXPANDED_SPLIT_TX_IDS.delete(txId);
              } else {
                S.EXPANDED_SPLIT_TX_IDS.add(txId);
              }
              A.updateRegisterTableDomOnly();
            }
            return true;
          }
          const restoreTxBtn = e.target.closest("[data-restore-tx]");
          if (restoreTxBtn) {
            const txId = Number(restoreTxBtn.getAttribute("data-restore-tx"));
            const expVerRaw = restoreTxBtn.getAttribute("data-expected-version");
            if (txId > 0) {
              await withGlobalBusy("Restoring manual register entry…", async () => {
                const reqBody = expVerRaw ? { expected_version: Number(expVerRaw) } : {};
                await WC.api.request(`/api/transactions/${txId}/restore`, {
                  method: "POST",
                  body: JSON.stringify(reqBody),
                });
                S.REGISTER_QUERY_RESULT = null;
                await WC.api.refreshAccountsOrDeferDashboard({ skipRegisterFetch: true });
                await fetchFilteredRegisterTransactions();
                showNotice("Restored manual entry to active register.", false);
              });
            }
            return true;
          }

          const resetRegBtn = e.target.closest("[data-reset-register-filter]");
          if (resetRegBtn) {
            await flushInlineEditsAndPatches();
            resetRegisterFilterCriteriaOnly();
            WC.renderAll();
            await fetchFilteredRegisterTransactions();
            return true;
          }
    return false;
  }

  A.ACCOUNT_TEXT_COLLATOR = ACCOUNT_TEXT_COLLATOR;
  A.INHERITABLE_ACCOUNT_TYPES = INHERITABLE_ACCOUNT_TYPES;
  Object.assign(A, {
    computeRangeDates,
    flushInlineEditsAndPatches,
    scrollRegisterSectionIntoView,
    sortAccountsList,
    doesSplitLineMatchCategoryFilter,
    isBucketFilterActive,
    filterTransactionsClientSide,
    buildRegisterFilterQueryParams,
    fetchFilteredRegisterTransactions,
    isPlainInlineEditableTx,
    sortTransactionsClientSide,
    buildInlineCategoryOptionsHtml,
    buildRegisterCategoryFilterOptionsHtml,
    populatePayeeDatalist,
    findPayeePrefillMatch,
    findTransactionById,
    buildExpectedVersionsMap,
    applyDrillFilter,
    focusUnlinkedLoanAccount,
    resetRegisterFilterCriteriaOnly,
    resetFilters,
    selectAccountInRegister,
    handleRegisterToolbarAndSortClick,
  });
})();
