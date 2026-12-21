/**
 * Ebenezer Money Categories, Domain Labels & Payee Rules (`eb_categories.js`)
 *
 * Provides domain/owner/account labels, hierarchical `Parent: Subcategory` `<select>`
 * filtering helpers, and Spending Categories & Payee Rules CRUD modals.
 *
 * Zero financial math runs in JavaScript; zero raw hex or hardcoded rgba literals.
 */

(function () {
  "use strict";

  const WC = window.WC;
  if (!WC) {
    throw new Error("eb_core.js must load before eb_categories.js");
  }

  const { currency: fmtCurrency, escapeHtml } = WC.fmt;
  const {
    showNotice,
    withGlobalBusy,
    confirmDestructiveAction,
    closeFormDialog,
    runUiAsync,
    createSyntheticDomEvent,
  } = WC.ui;
  const { request: apiRequest, refreshAccountsOrDeferDashboard: refreshDashboardPayload } = WC.api;

  const INVESTMENT_ACCOUNT_TYPES = new Set(["taxable", "traditional", "roth", "hsa"]);
  const INDIVIDUAL_ONLY_ACCOUNT_TYPES = WC.domain.INDIVIDUAL_ONLY_ACCOUNT_TYPES;
  const TAX_SHELTERED_REGISTER_ACCT_TYPES = INDIVIDUAL_ONLY_ACCOUNT_TYPES;
  const SECURITY_TX_TYPES = new Set(["buy", "sell", "reinvest_div", "shares_in", "shares_out", "stock_split"]);
  const RETIREMENT_DISTRIBUTION_SPLIT_CATS = new Set(["rmd", "qcd", "roth_conversion", "sepp_distribution"]);
  const SPENDING_FLOW_GROUPS = new Set(["essential", "discretionary", "non_recurring"]);
  const INCOME_FLOW_GROUPS = new Set(["earned_income", "social_security", "pension_annuity", "yield_income", "other_inflow"]);
  const CASH_REGISTER_ACCT_TYPES = new Set(["checking", "savings", "cash"]);

  // Mechanical structural buckets only; spending & income buckets resolve dynamically from SQLite `category_rules`
  const REGISTER_CATEGORY_BUCKETS = {
    trades: new Set(["investment", "opening", "adjustment"]),
    capex: new Set(["capex"]),
    transfers: new Set(["transfer", "contribution", "nondeductible_ira_contribution", "employer_match", "taxable_withdrawal"]),
    retirement: new Set(["rmd", "qcd", "roth_conversion", "sepp_distribution"]),
  };

  const ACCOUNT_TYPE_LABELS = {
    checking: "Checking", savings: "Savings", cash: "Cash / money market",
    taxable: "Taxable brokerage", traditional: "Traditional IRA / 401(k)",
    roth: "Roth IRA / 401(k)", hsa: "Health savings (HSA)",
    credit_card: "Credit card", loan: "Loan or mortgage", other_asset: "Home or other asset",
  };

  const TX_TYPE_LABELS = {
    cash_out: "Payment", cash_in: "Deposit", transfer: "Transfer",
    opening_cash: "Opening cash", balance_adjustment: "Adjustment",
    buy: "Buy", sell: "Sell", reinvest_div: "DRIP",
    shares_in: "Add shares", shares_out: "Remove shares", stock_split: "Stock split",
  };

  const TX_CATEGORY_LABELS = { capex: "Big Purchases" };

  function getFlowGroupOptions() {
    const opts = WC.defaults?.()?.category_flow_group_options;
    return Array.isArray(opts) ? opts : [];
  }

  function getTaxGroupOptions() {
    const opts = WC.defaults?.()?.category_tax_group_options;
    return Array.isArray(opts) ? opts : [];
  }

  function formatFlowGroupLabel(fg) {
    const clean = String(fg || "").trim().toLowerCase();
    const hit = getFlowGroupOptions().find((o) => String(o.value) === clean);
    return hit ? String(hit.label) : formatHierarchicalKeyLabel(clean);
  }

  function formatTaxGroupLabel(tg) {
    const clean = String(tg || "none").trim().toLowerCase();
    const hit = getTaxGroupOptions().find((o) => String(o.value) === clean);
    return hit ? String(hit.label) : formatHierarchicalKeyLabel(clean);
  }

  function renderOptgroupOptionsHtml(optionSpecs, selectedValue, { includeSystemOnly = false } = {}) {
    const sel = String(selectedValue || "").trim().toLowerCase();
    const groups = new Map();
    optionSpecs.forEach((opt) => {
      if (!includeSystemOnly && opt.system_only && String(opt.value) !== sel) return;
      const gLbl = String(opt.optgroup || "Other");
      if (!groups.has(gLbl)) groups.set(gLbl, []);
      groups.get(gLbl).push(opt);
    });
    const out = [];
    groups.forEach((opts, gLbl) => {
      const inner = opts
        .map(
          (o) =>
            `<option value="${escapeHtml(o.value)}" ${
              String(o.value) === sel ? "selected" : ""
            }>${escapeHtml(o.label)}</option>`
        )
        .join("");
      out.push(`<optgroup label="${escapeHtml(gLbl)}">${inner}</optgroup>`);
    });
    return out.join("");
  }

  function getKnownCategoriesMap() {
    const map = new Map();
    const seeds = WC.defaults?.()?.canonical_seed_categories;
    if (Array.isArray(seeds)) {
      seeds.forEach((s) => {
        const ck = String(s?.category_key || "").trim().toLowerCase();
        if (!ck) return;
        map.set(ck, {
          category_key: ck,
          label: String(s.label || ""),
          flow_group: String(s.flow_group || "essential"),
          tax_group: String(s.tax_group || "none"),
          is_system: Boolean(s.is_system),
        });
      });
    }
    const cats = WC.state.payload?.widgets?.cash_flow_run_rate?.category_summary;
    if (Array.isArray(cats)) {
      cats.forEach((c) => {
        const ck = String(c?.category_key || "").trim().toLowerCase();
        if (!ck) return;
        const prev = map.get(ck);
        map.set(ck, {
          category_key: ck,
          label: String(c.label || c.display_name || prev?.label || ""),
          flow_group: String(c.flow_group || prev?.flow_group || "essential"),
          tax_group: String(c.tax_group || prev?.tax_group || "none"),
          is_system: c.is_system !== undefined ? Boolean(c.is_system) : Boolean(prev?.is_system),
        });
      });
    }
    return map;
  }

  function getCategoryFlowGroupMap() {
    const fgMap = new Map();
    getKnownCategoriesMap().forEach((entry, ck) => {
      fgMap.set(ck, String(entry.flow_group || "essential"));
    });
    return fgMap;
  }

  function inferFallbackFlowGroupForKey(rawCat) {
    const compact = String(rawCat || "").trim().toLowerCase();
    if (!compact) return "essential";
    const probe = compact.replace(/[:_]/g, " ");
    if (/\bsocial\s+security\b|\bssa\b|\bssdi\b/.test(probe)) return "social_security";
    if (/\bpension\b|\bannuit/.test(probe)) return "pension_annuity";
    if (/\bdividend\b|\byield\b/.test(probe)) return "yield_income";
    if (/\b(?:rental|royalt\w*|refund|reimb\w*|windfall)\s+income\b/.test(probe)) return "other_inflow";
    if (
      /\b(?:salary|wages|paycheck|payroll|stipend|commission)\b|\b(?:consulting|freelance|business|self\s*employ\w*|earned)\s+income\b/.test(
        probe
      )
    ) {
      return "earned_income";
    }
    const text = compact.replace(/:/g, " : ").replace(/_/g, " ");
    if (
      /dining|restaurant|coffee|cafe|\bbar\b|takeout|fast\s*food|vacat|travel|airfare|flight|airline|hotel|lodging|entertain|movie|cinema|music|concert|sport|recreat|amusement|fitness|subscrip|stream|membership|newspaper|magazine|software|hobb|\bgift|charit|donat|philanth|tithe|nonprofit|shop|cloth|apparel|electron|furnit|merch|depart|personal\s*care|salon/.test(
        text
      )
    ) {
      return "discretionary";
    }
    return "essential";
  }

  function resolveCategoryFlowGroup(rawCat, fgMap = null) {
    const clean = String(rawCat || "").trim().toLowerCase();
    if (!clean) return "essential";
    const mapRef = fgMap || getCategoryFlowGroupMap();
    if (mapRef.has(clean)) return String(mapRef.get(clean));
    return inferFallbackFlowGroupForKey(clean);
  }

  function getOwnerLabels() {
    const prof = WC.state.payload?.user_profile || {};
    const p1 = String(prof.person_1_name || "Person 1").trim() || "Person 1";
    const hasPartner = Boolean(prof.has_partner);
    const p2 = hasPartner
      ? String(prof.person_2_name || "Person 2").trim() || "Person 2"
      : "Person 2";
    return { p1, p2, hasPartner };
  }

  function computeAgeFromBirthYear(rawYear, tzOverride) {
    const clean = String(rawYear ?? "").trim();
    if (!/^\d{4}$/.test(clean)) return null;
    const yr = Number(clean);
    const nowYr = Number(WC.fmt.todayIsoLocal(tzOverride).slice(0, 4));
    const [minYr, maxYr] = WC.bounds.birthYearRange(nowYr);
    if (!Number.isInteger(yr) || yr < minYr || yr > maxYr) return null;
    return nowYr - yr;
  }

  function apyYieldToPct(rawYield) {
    const raw = Number(rawYield ?? 0);
    if (!Number.isFinite(raw) || raw <= 0) return 0;
    return raw * 100;
  }

  function acctTypeLabel(t) {
    return ACCOUNT_TYPE_LABELS[String(t || "").toLowerCase()] || String(t || "");
  }

  function txTypeLabel(txType) {
    const key = String(txType || "cash_out").toLowerCase();
    return TX_TYPE_LABELS[key] || key.replace(/_/g, " ");
  }

  function txTypePillClass(txType) {
    const key = String(txType || "").toLowerCase();
    if (SECURITY_TX_TYPES.has(key)) return "tx-type-pill is-trade";
    if (key === "transfer") return "tx-type-pill is-transfer";
    return "tx-type-pill";
  }

  function formatHierarchicalKeyLabel(rawKey) {
    const clean = String(rawKey || "").trim();
    if (!clean) return "";
    return clean
      .split(":")
      .map((seg) =>
        seg
          .trim()
          .replace(/_/g, " ")
          .replace(/\b[a-z]/g, (ch) => ch.toUpperCase())
      )
      .filter(Boolean)
      .join(": ");
  }

  const CATEGORY_COLLATOR = new Intl.Collator("en", { sensitivity: "base", numeric: true });

  const NON_PICKER_LEDGER_KEYS = new Set(["split", "reconcile_adjustment"]);

  function categoryOptionLabel(key, explicitLabel = "") {
    const clean = String(key || "").trim().toLowerCase();
    if (explicitLabel && String(explicitLabel).trim()) {
      return String(explicitLabel).trim();
    }
    const hit = getKnownCategoriesMap().get(clean);
    if (hit && hit.label) return String(hit.label);
    return txCategoryLabel(clean);
  }

  function sortCategoryItemsAz(items) {
    return items.slice().sort((a, b) => {
      const lblCmp = CATEGORY_COLLATOR.compare(String(a.label || ""), String(b.label || ""));
      if (lblCmp !== 0) return lblCmp;
      return CATEGORY_COLLATOR.compare(String(a.key || ""), String(b.key || ""));
    });
  }

  function isForm8606AllowedInContext(accountContext) {
    if (!accountContext || typeof accountContext !== "object") return true;
    const acctType = String(accountContext.accountType || "").trim().toLowerCase();
    const isPersonalTrad =
      acctType === "traditional" &&
      !Boolean(accountContext.isInherited) &&
      !Boolean(accountContext.isEmployerPlan);
    if (isPersonalTrad) return true;
    const txType = String(accountContext.txType || "").trim().toLowerCase();
    const xferType = String(accountContext.transferAccountType || "").trim().toLowerCase();
    const isXferToPersonalTrad =
      txType === "transfer" &&
      CASH_REGISTER_ACCT_TYPES.has(acctType) &&
      xferType === "traditional" &&
      !Boolean(accountContext.transferIsInherited) &&
      !Boolean(accountContext.transferIsEmployerPlan);
    return isXferToPersonalTrad;
  }

  function buildGroupedCategorySpec({
    includeSystemCategories = false,
    ensureCategory = "",
    excludedKeys = null,
    accountContext = null,
  } = {}) {
    const excl = excludedKeys instanceof Set ? excludedKeys : new Set(excludedKeys || []);
    const ensureKey = String(ensureCategory || "").trim().toLowerCase();
    const allow8606 = isForm8606AllowedInContext(accountContext);
    const seen = new Set();
    const spending = [];
    const income = [];
    const retirement = [];
    const system = [];

    const knownMap = getKnownCategoriesMap();
    const addEntry = (rawKey, rawLbl = "", rawFg = "") => {
      const k = String(rawKey || "").trim().toLowerCase();
      if (!k || k === "split" || excl.has(k) || seen.has(k)) return;
      if (k === "reconcile_adjustment" && k !== ensureKey) return;
      if (k === "nondeductible_ira_contribution" && !allow8606 && k !== ensureKey) return;

      const known = knownMap.get(k);
      const fg = String(rawFg || known?.flow_group || resolveCategoryFlowGroup(k));
      const lbl = categoryOptionLabel(k, rawLbl || known?.label || "");

      if (fg === "ledger_system" && k !== "capex") {
        if (!includeSystemCategories && k !== ensureKey) return;
        seen.add(k);
        system.push({ key: k, label: lbl });
        return;
      }
      seen.add(k);
      const item = { key: k, label: lbl };
      if (fg === "retirement_contribution" || fg === "retirement_distribution") {
        retirement.push(item);
      } else if (INCOME_FLOW_GROUPS.has(fg)) {
        income.push(item);
      } else {
        spending.push(item);
      }
    };

    knownMap.forEach((entry, ck) => {
      if (NON_PICKER_LEDGER_KEYS.has(ck) && ck !== ensureKey) return;
      addEntry(ck, entry.label, entry.flow_group);
    });
    if (ensureKey) {
      addEntry(ensureKey);
    }

    const groups = [];
    if (spending.length > 0) {
      groups.push({
        id: "spending",
        label: "Spending Categories (A–Z)",
        options: sortCategoryItemsAz(spending),
      });
    }
    if (income.length > 0) {
      groups.push({
        id: "income",
        label: "Income Categories (A–Z)",
        options: sortCategoryItemsAz(income),
      });
    }
    if (retirement.length > 0) {
      groups.push({
        id: "retirement",
        label: "Retirement & Distributions (A–Z)",
        options: sortCategoryItemsAz(retirement),
      });
    }
    if (system.length > 0) {
      groups.push({
        id: "system",
        label: "Transfers & Account Adjustments (A–Z)",
        options: sortCategoryItemsAz(system),
      });
    }
    return groups;
  }

  function renderGroupedCategoryOptionsHtml({
    selectedCategory = "essential",
    includeSystemCategories = false,
    ensureCategory = "",
    excludedKeys = null,
    valuePrefix = "",
    accountContext = null,
  } = {}) {
    const selNorm = String(selectedCategory || "").trim().toLowerCase();
    const ensureKey = ensureCategory || selNorm;
    const groups = buildGroupedCategorySpec({
      includeSystemCategories,
      ensureCategory: ensureKey,
      excludedKeys,
      accountContext,
    });
    return groups
      .map(
        (g) =>
          `<optgroup label="${escapeHtml(g.label)}">${g.options
            .map((opt) => {
              const val = `${valuePrefix}${opt.key}`;
              const isSel = opt.key === selNorm || val.toLowerCase() === selNorm;
              return `<option value="${escapeHtml(val)}" ${isSel ? "selected" : ""}>${escapeHtml(
                opt.label
              )}</option>`;
            })
            .join("")}</optgroup>`
      )
      .join("");
  }

  function snapshotSelectCategoryTree(selectEl) {
    if (!selectEl) return [];
    const tree = [];
    const directOpts = [];
    Array.from(selectEl.children || []).forEach((child) => {
      const tag = String(child.tagName || "").toUpperCase();
      if (tag === "OPTGROUP") {
        if (directOpts.length > 0) {
          tree.push({ groupLabel: "", options: directOpts.splice(0, directOpts.length) });
        }
        const grpOpts = [];
        Array.from(child.children || []).forEach((opt) => {
          if (String(opt.tagName || "").toUpperCase() === "OPTION") {
            const val = opt.hasAttribute("value") ? opt.getAttribute("value") : opt.textContent;
            grpOpts.push({ value: String(val ?? ""), label: String(opt.textContent || "") });
          }
        });
        tree.push({ groupLabel: String(child.getAttribute("label") || ""), options: grpOpts });
      } else if (tag === "OPTION") {
        const val = child.hasAttribute("value") ? child.getAttribute("value") : child.textContent;
        directOpts.push({ value: String(val ?? ""), label: String(child.textContent || "") });
      }
    });
    if (directOpts.length > 0) {
      tree.push({ groupLabel: "", options: directOpts });
    }
    return tree;
  }

  function stripCategoryOptionPrefix(val) {
    return String(val || "").toLowerCase().replace(/^(cat:|xfer:)/, "");
  }

  function filterCategoryTree(tree, rawQuery) {
    const q = String(rawQuery || "").trim().toLowerCase();
    const matchingGroups = [];
    const flatMatches = [];
    (Array.isArray(tree) ? tree : []).forEach((grp) => {
      const matched = grp.options.filter((opt) => {
        if (!q) return true;
        const valClean = stripCategoryOptionPrefix(opt.value);
        return opt.label.toLowerCase().includes(q) || valClean.includes(q);
      });
      if (matched.length > 0) {
        matchingGroups.push({ groupLabel: grp.groupLabel, options: matched });
        matched.forEach((m) => flatMatches.push(m));
      }
    });
    let bestMatch = flatMatches[0] || null;
    if (q && flatMatches.length > 0) {
      const exactMatch = flatMatches.find((o) => {
        const valClean = stripCategoryOptionPrefix(o.value);
        return o.label.toLowerCase() === q || valClean === q;
      });
      const prefixMatch = flatMatches.find((o) => {
        const valClean = stripCategoryOptionPrefix(o.value);
        return o.label.toLowerCase().startsWith(q) || valClean.startsWith(q);
      });
      bestMatch = exactMatch || prefixMatch || flatMatches[0];
    }
    return { q, matchingGroups, flatMatches, bestMatch };
  }

  function applyCategoryFilterToSelect(selectEl, rawQuery, { dispatchChange = false } = {}) {
    if (!selectEl) return;
    if (!Array.isArray(selectEl.__wcFullCategoryTree) || selectEl.__wcFullCategoryTree.length === 0) {
      selectEl.__wcFullCategoryTree = snapshotSelectCategoryTree(selectEl);
    }
    const prevVal = String(selectEl.value || "");
    const tree = selectEl.__wcFullCategoryTree;
    const { q, matchingGroups, flatMatches, bestMatch } = filterCategoryTree(tree, rawQuery);

    if (flatMatches.length === 0) {
      const preserved =
        tree
          .flatMap((g) => g.options)
          .find((o) => o.value === prevVal) ||
        tree.flatMap((g) => g.options)[0] || { value: prevVal || "essential", label: "No matching category" };
      selectEl.innerHTML = `<option value="${escapeHtml(preserved.value)}" selected>${escapeHtml(
        preserved.label
      )}</option>`;
      selectEl.value = preserved.value;
      return;
    }

    let nextSelectedVal = prevVal;
    if (q && bestMatch) {
      nextSelectedVal = bestMatch.value;
    } else if (!flatMatches.some((o) => o.value === prevVal)) {
      nextSelectedVal = flatMatches[0].value;
    }

    selectEl.innerHTML = matchingGroups
      .map((grp) => {
        const optsHtml = grp.options
          .map(
            (opt) =>
              `<option value="${escapeHtml(opt.value)}" ${
                opt.value === nextSelectedVal ? "selected" : ""
              }>${escapeHtml(opt.label)}</option>`
          )
          .join("");
        return grp.groupLabel
          ? `<optgroup label="${escapeHtml(grp.groupLabel)}">${optsHtml}</optgroup>`
          : optsHtml;
      })
      .join("");
    selectEl.value = nextSelectedVal;

    if (dispatchChange && nextSelectedVal !== prevVal) {
      selectEl.dispatchEvent(createSyntheticDomEvent("change"));
    }
  }

  let COMBOBOX_NEXT_SEQ = 1;

  function getSelectedOptionLabelFromTree(selectEl) {
    if (!selectEl) return "";
    const curVal = String(selectEl.value || "");
    const tree = Array.isArray(selectEl.__wcFullCategoryTree) && selectEl.__wcFullCategoryTree.length > 0
      ? selectEl.__wcFullCategoryTree
      : snapshotSelectCategoryTree(selectEl);
    for (const grp of tree) {
      for (const opt of grp.options) {
        if (opt.value === curVal) return opt.label;
      }
    }
    const domOpt = Array.from(selectEl.querySelectorAll?.("option") || []).find(
      (o) => String(o.getAttribute("value") ?? o.textContent) === curVal
    );
    return domOpt ? String(domOpt.textContent || "") : "";
  }

  function syncCategorySelectFilterSnapshot(selectEl, filterInp = null) {
    if (!selectEl) return;
    selectEl.__wcFullCategoryTree = snapshotSelectCategoryTree(selectEl);
    if (!filterInp) return;
    if (filterInp.hasAttribute("data-single-cat-combobox")) {
      filterInp.value = getSelectedOptionLabelFromTree(selectEl);
      if (typeof filterInp.__wcCloseComboboxListbox === "function") {
        filterInp.__wcCloseComboboxListbox();
      }
      return;
    }
    const curQ = String(filterInp.value || "").trim();
    if (curQ) {
      applyCategoryFilterToSelect(selectEl, curQ, { dispatchChange: false });
    }
  }

  function bindSingleCategoryCombobox(filterInp, selectEl) {
    if (!filterInp || !selectEl) return;
    selectEl.__wcPairedFilterInput = filterInp;
    if (!Array.isArray(selectEl.__wcFullCategoryTree) || selectEl.__wcFullCategoryTree.length === 0) {
      selectEl.__wcFullCategoryTree = snapshotSelectCategoryTree(selectEl);
    }
    filterInp.value = getSelectedOptionLabelFromTree(selectEl);
    if (filterInp.__wcCatFilterBoundFor === selectEl) return;
    filterInp.__wcCatFilterBoundFor = selectEl;

    const seqId = COMBOBOX_NEXT_SEQ++;
    const wrapEl = filterInp.parentElement;
    let listboxEl = wrapEl ? wrapEl.querySelector("[data-cat-combobox-listbox]") : null;
    if (!listboxEl && wrapEl && typeof document !== "undefined") {
      listboxEl = document.createElement("div");
      listboxEl.className = "inline-cat-dropdown cat-combobox-listbox";
      listboxEl.setAttribute("role", "listbox");
      listboxEl.setAttribute("data-cat-combobox-listbox", "true");
      listboxEl.hidden = true;
      wrapEl.appendChild(listboxEl);
    }
    if (listboxEl && !listboxEl.id) {
      listboxEl.id = `eb-cat-combobox-listbox-${seqId}`;
    }
    if (listboxEl) {
      filterInp.setAttribute("role", "combobox");
      filterInp.setAttribute("aria-autocomplete", "list");
      filterInp.setAttribute("aria-expanded", "false");
      filterInp.setAttribute("aria-controls", listboxEl.id);
    }

    let flatMatches = [];
    let activeIdx = 0;
    let userNavigatedListbox = false;
    let isInternalComboboxSync = false;

    const closeListbox = () => {
      userNavigatedListbox = false;
      if (!listboxEl) return;
      listboxEl.hidden = true;
      filterInp.setAttribute("aria-expanded", "false");
      filterInp.removeAttribute("aria-activedescendant");
    };
    filterInp.__wcCloseComboboxListbox = closeListbox;

    const positionListbox = () => {
      if (!listboxEl || listboxEl.hidden || typeof filterInp.getBoundingClientRect !== "function") return;
      const rect = filterInp.getBoundingClientRect();
      if (!rect || (rect.width === 0 && rect.height === 0)) return;
      const vw = (typeof window !== "undefined" && window.innerWidth) || 1024;
      const vh = (typeof window !== "undefined" && window.innerHeight) || 768;
      const widthPx = Math.min(Math.max(rect.width, 220), Math.max(180, vw - 16));
      const leftPx = Math.max(8, Math.min(rect.left, vw - widthPx - 8));
      const spaceBelow = vh - rect.bottom - 12;
      const openAbove = spaceBelow < 180 && rect.top > spaceBelow;
      listboxEl.style.inlineSize = `${Math.round(widthPx)}px`;
      listboxEl.style.left = `${Math.round(leftPx)}px`;
      if (openAbove) {
        listboxEl.style.top = "auto";
        listboxEl.style.bottom = `${Math.max(8, Math.round(vh - rect.top + 4))}px`;
        listboxEl.style.maxBlockSize = `${Math.max(120, Math.min(240, Math.round(rect.top - 16)))}px`;
      } else {
        listboxEl.style.bottom = "auto";
        listboxEl.style.top = `${Math.round(rect.bottom + 4)}px`;
        listboxEl.style.maxBlockSize = `${Math.max(120, Math.min(240, Math.round(spaceBelow)))}px`;
      }
    };

    const syncHighlightDom = () => {
      if (!listboxEl) return;
      const optEls = listboxEl.querySelectorAll("[data-cat-combobox-option]");
      let activeEl = null;
      optEls.forEach((el, idx) => {
        const isHi = idx === activeIdx;
        el.classList.toggle("is-highlighted", isHi);
        if (isHi) activeEl = el;
      });
      if (activeEl && activeEl.id) {
        filterInp.setAttribute("aria-activedescendant", activeEl.id);
        if (typeof activeEl.scrollIntoView === "function") {
          activeEl.scrollIntoView({ block: "nearest" });
        }
      } else {
        filterInp.removeAttribute("aria-activedescendant");
      }
    };

    const commitChoice = (val, label, { dispatchChange = true } = {}) => {
      const prevVal = String(selectEl.value || "");
      selectEl.value = val;
      filterInp.value = label || getSelectedOptionLabelFromTree(selectEl);
      closeListbox();
      if (dispatchChange && String(selectEl.value || "") !== prevVal) {
        isInternalComboboxSync = true;
        try {
          selectEl.dispatchEvent(createSyntheticDomEvent("change"));
        } finally {
          isInternalComboboxSync = false;
        }
      }
    };

    const openAndRender = (rawQuery, { autoSelectBest = false } = {}) => {
      if (!listboxEl) return;
      if (!Array.isArray(selectEl.__wcFullCategoryTree) || selectEl.__wcFullCategoryTree.length === 0) {
        selectEl.__wcFullCategoryTree = snapshotSelectCategoryTree(selectEl);
      }
      const prevVal = String(selectEl.value || "");
      const { q, matchingGroups, flatMatches: nextFlat, bestMatch } = filterCategoryTree(
        selectEl.__wcFullCategoryTree,
        rawQuery
      );
      flatMatches = nextFlat;

      if (flatMatches.length === 0) {
        listboxEl.innerHTML = `<div class="field-hint" style="padding:0.35rem 0.5rem;">No matching category</div>`;
        listboxEl.hidden = false;
        filterInp.setAttribute("aria-expanded", "true");
        filterInp.removeAttribute("aria-activedescendant");
        positionListbox();
        return;
      }

      if (autoSelectBest && q && bestMatch) {
        activeIdx = Math.max(0, flatMatches.indexOf(bestMatch));
        if (bestMatch.value !== prevVal) {
          selectEl.value = bestMatch.value;
          isInternalComboboxSync = true;
          try {
            selectEl.dispatchEvent(createSyntheticDomEvent("change"));
          } finally {
            isInternalComboboxSync = false;
          }
        }
      } else {
        const curIdx = flatMatches.findIndex((o) => o.value === prevVal);
        activeIdx = curIdx >= 0 ? curIdx : 0;
      }

      let optCounter = 0;
      const curSelVal = String(selectEl.value || "");
      listboxEl.innerHTML = matchingGroups
        .map((grp) => {
          const itemsHtml = grp.options
            .map((opt) => {
              const idx = optCounter++;
              const optId = `${listboxEl.id}-opt-${idx}`;
              const isCur = opt.value === curSelVal;
              const isHi = idx === activeIdx;
              return `<div role="option" id="${escapeHtml(optId)}" class="inline-cat-option-btn${
                isCur ? " is-current" : ""
              }${isHi ? " is-highlighted" : ""}" aria-selected="${
                isCur ? "true" : "false"
              }" data-cat-combobox-option="${escapeHtml(opt.value)}" data-cat-combobox-label="${escapeHtml(
                opt.label
              )}"><span>${escapeHtml(opt.label)}</span>${isCur ? '<span aria-hidden="true">✓</span>' : ""}</div>`;
            })
            .join("");
          return grp.groupLabel
            ? `<div class="inline-cat-group" role="group" aria-label="${escapeHtml(
                grp.groupLabel
              )}"><div class="inline-cat-group-label" aria-hidden="true">${escapeHtml(
                grp.groupLabel
              )}</div>${itemsHtml}</div>`
            : `<div class="inline-cat-group">${itemsHtml}</div>`;
        })
        .join("");
      listboxEl.hidden = false;
      filterInp.setAttribute("aria-expanded", "true");
      positionListbox();
      syncHighlightDom();
    };

    selectEl.addEventListener("change", () => {
      if (isInternalComboboxSync) return;
      if ((typeof document !== "undefined" && document.activeElement !== filterInp) || !listboxEl || listboxEl.hidden) {
        filterInp.value = getSelectedOptionLabelFromTree(selectEl);
      }
    });

    filterInp.addEventListener("focus", () => {
      if (typeof filterInp.select === "function") filterInp.select();
      openAndRender("", { autoSelectBest: false });
    });

    filterInp.addEventListener("click", () => {
      if (listboxEl && listboxEl.hidden) {
        openAndRender("", { autoSelectBest: false });
      }
    });

    filterInp.addEventListener("input", () => {
      userNavigatedListbox = true;
      openAndRender(filterInp.value, { autoSelectBest: true });
    });

    filterInp.addEventListener("blur", () => {
      if (userNavigatedListbox && listboxEl && !listboxEl.hidden && flatMatches[activeIdx]) {
        commitChoice(flatMatches[activeIdx].value, flatMatches[activeIdx].label);
        return;
      }
      closeListbox();
      filterInp.value = getSelectedOptionLabelFromTree(selectEl);
    });

    filterInp.addEventListener("keydown", (ev) => {
      if (ev.isComposing || ev.keyCode === 229) return;
      if (ev.key === "ArrowDown") {
        ev.preventDefault();
        if (!listboxEl || listboxEl.hidden) {
          openAndRender("", { autoSelectBest: false });
          userNavigatedListbox = true;
        } else if (flatMatches.length > 0) {
          userNavigatedListbox = true;
          activeIdx = Math.min(flatMatches.length - 1, activeIdx + 1);
          syncHighlightDom();
        }
      } else if (ev.key === "ArrowUp") {
        ev.preventDefault();
        if (!listboxEl || listboxEl.hidden) {
          openAndRender("", { autoSelectBest: false });
          userNavigatedListbox = true;
        } else if (flatMatches.length > 0) {
          userNavigatedListbox = true;
          activeIdx = Math.max(0, activeIdx - 1);
          syncHighlightDom();
        }
      } else if (ev.key === "Enter") {
        if (ev.metaKey || ev.ctrlKey) {
          closeListbox();
          filterInp.value = getSelectedOptionLabelFromTree(selectEl);
          return;
        }
        ev.preventDefault();
        ev.stopPropagation();
        if (listboxEl && !listboxEl.hidden && flatMatches[activeIdx]) {
          commitChoice(flatMatches[activeIdx].value, flatMatches[activeIdx].label);
        } else {
          closeListbox();
          filterInp.value = getSelectedOptionLabelFromTree(selectEl);
        }
      } else if (ev.key === "Escape") {
        const curLbl = getSelectedOptionLabelFromTree(selectEl);
        if ((listboxEl && !listboxEl.hidden) || filterInp.value !== curLbl) {
          ev.preventDefault();
          ev.stopPropagation();
          closeListbox();
          filterInp.value = curLbl;
        }
      } else if (ev.key === "Tab") {
        if (userNavigatedListbox && listboxEl && !listboxEl.hidden && flatMatches[activeIdx]) {
          commitChoice(flatMatches[activeIdx].value, flatMatches[activeIdx].label);
        } else {
          closeListbox();
          filterInp.value = getSelectedOptionLabelFromTree(selectEl);
        }
      }
    });

    listboxEl?.addEventListener("mousedown", (ev) => {
      ev.preventDefault();
    });

    listboxEl?.addEventListener("click", (ev) => {
      const optEl = ev.target && typeof ev.target.closest === "function"
        ? ev.target.closest("[data-cat-combobox-option]")
        : null;
      if (!optEl) return;
      ev.stopPropagation();
      commitChoice(
        optEl.getAttribute("data-cat-combobox-option") || "",
        optEl.getAttribute("data-cat-combobox-label") || ""
      );
    });
  }

  function bindCategorySelectFilter(filterInp, selectEl) {
    if (!filterInp || !selectEl) return;
    if (filterInp.hasAttribute("data-single-cat-combobox")) {
      bindSingleCategoryCombobox(filterInp, selectEl);
      return;
    }
    selectEl.__wcPairedFilterInput = filterInp;
    if (!Array.isArray(selectEl.__wcFullCategoryTree) || selectEl.__wcFullCategoryTree.length === 0) {
      selectEl.__wcFullCategoryTree = snapshotSelectCategoryTree(selectEl);
    }
    if (filterInp.__wcCatFilterBoundFor === selectEl) return;
    filterInp.__wcCatFilterBoundFor = selectEl;

    filterInp.addEventListener("input", () => {
      applyCategoryFilterToSelect(selectEl, filterInp.value, { dispatchChange: true });
    });
    filterInp.addEventListener("keydown", (ev) => {
      if (ev.isComposing || ev.keyCode === 229) return;
      if (ev.key === "Escape" && String(filterInp.value || "").length > 0) {
        ev.preventDefault();
        ev.stopPropagation();
        filterInp.value = "";
        applyCategoryFilterToSelect(selectEl, "", { dispatchChange: false });
      } else if (ev.key === "Enter") {
        if (String(filterInp.value || "").trim().length > 0) {
          ev.preventDefault();
          applyCategoryFilterToSelect(selectEl, filterInp.value, { dispatchChange: true });
        }
      } else if (ev.key === "ArrowDown") {
        if (typeof selectEl.focus === "function") {
          ev.preventDefault();
          selectEl.focus();
        }
      }
    });
  }

  function txCategoryLabel(c) {
    const key = String(c || "").trim().toLowerCase();
    if (!key) return "";
    const hit = getKnownCategoriesMap().get(key);
    if (hit && hit.label) return String(hit.label);
    if (TX_CATEGORY_LABELS[key]) return TX_CATEGORY_LABELS[key];
    return formatHierarchicalKeyLabel(key);
  }

  function buildOwnerOptionsHtml(accountType, currentOwner) {
    const owners = getOwnerLabels();
    const { accountType: cleanType, owner: cur } =
      WC.domain.normalizeAccountOwnerAndPlanFlags(accountType, currentOwner, false);
    const disallowJoint = INDIVIDUAL_ONLY_ACCOUNT_TYPES.has(cleanType);
    return [
      `<option value="person_1" ${cur === "person_1" ? "selected" : ""}>${escapeHtml(owners.p1)}</option>`,
      `<option value="person_2" ${cur === "person_2" ? "selected" : ""}>${escapeHtml(owners.p2)}</option>`,
      disallowJoint
        ? ""
        : `<option value="joint" ${cur === "joint" ? "selected" : ""}>Joint</option>`,
    ].join("");
  }

  // -------------------------------------------------------------------------
  // Unified Category & Budget Caps Editor (Shared Across Overview & Settings)
  // -------------------------------------------------------------------------
  function renderUnifiedCategoryRowsHtml(cats, scopePrefix) {
    const editableCats = (Array.isArray(cats) ? cats : []).filter((c) => !Boolean(c?.is_system));
    if (editableCats.length === 0) {
      return `<tr><td colspan="9">No editable categories recorded yet. Add one above or import entries on Accounts.</td></tr>`;
    }
    const fgSpecs = getFlowGroupOptions();
    const tgSpecs = getTaxGroupOptions();
    const isModal = scopePrefix === "dialog";
    const rowAttr = isModal ? "data-cat-rule-row" : "data-settings-cat-row";
    const keyAttr = isModal ? "data-cat-rule-key" : "data-settings-cat-key";
    const dispAttr = isModal ? "data-cat-rule-display" : "data-settings-cat-display";
    const tierAttr = isModal ? "data-cat-rule-tier" : "data-settings-cat-tier";
    const tgAttr = isModal ? "data-cat-rule-tax-group" : "data-settings-cat-tax-group";
    const maxAttr = isModal ? "data-cat-rule-max" : "data-settings-cat-max";

    return editableCats
      .map((c) => {
        const key = String(c.category_key || "");
        const label = String(c.label || txCategoryLabel(key));
        const fg = String(c.flow_group || "essential");
        const tg = String(c.tax_group || "none");
        const isSpend = SPENDING_FLOW_GROUPS.has(fg);
        const maxVal =
          isSpend && c.annual_max_dollars !== null && c.annual_max_dollars !== undefined
            ? String(Number(c.annual_max_dollars))
            : "";
        const txCountTotal = Number(c.tx_count_total ?? c.tx_count_12m ?? 0);
        const ver = Number(c.version || 0);
        const amt12m = isSpend ? fmtCurrency(c.spend_12m || 0) : fmtCurrency(c.inflow_12m || 0);
        const statusHtml = !isSpend
          ? `<span class="freshness-badge">Income</span>`
          : c.is_over_max
          ? `<span class="badge-red">Over by ${fmtCurrency(c.over_max_12m_dollars)}</span>`
          : fg === "non_recurring"
          ? `<span class="badge-muted">Excluded</span>`
          : maxVal !== ""
          ? `<span class="badge-green">Within cap</span>`
          : `<span class="field-hint">No cap</span>`;
        return `
          <tr ${rowAttr}="${escapeHtml(key)}" data-cat-orig-key="${escapeHtml(key)}" data-cat-orig-display="${escapeHtml(
          label
        )}" data-cat-orig-tier="${escapeHtml(fg)}" data-cat-orig-tax-group="${escapeHtml(
          tg
        )}" data-cat-orig-max="${escapeHtml(maxVal)}" data-cat-version="${ver}">
            <td><span class="sr-only">${escapeHtml(key)}</span><input type="text" class="settings-cat-key-input" ${WC.bounds.attrs("category_key")} value="${escapeHtml(key)}" ${keyAttr}="${escapeHtml(key)}" aria-label="Category key for ${escapeHtml(label)}"></td>
            <th scope="row"><span class="sr-only">${escapeHtml(label)}</span><input type="text" class="settings-cat-key-input" ${WC.bounds.attrs("category_display_name")} value="${escapeHtml(label)}" ${dispAttr}="${escapeHtml(key)}" aria-label="Display name for ${escapeHtml(key)}"></th>
            <td class="num-col">${amt12m}</td>
            <td class="num-col">${txCountTotal}</td>
            <td><select class="settings-cat-select" ${tierAttr}="${escapeHtml(key)}" aria-label="Flow group for ${escapeHtml(label)}">${renderOptgroupOptionsHtml(fgSpecs, fg, { includeSystemOnly: false })}</select></td>
            <td><select class="settings-cat-select" ${tgAttr}="${escapeHtml(key)}" aria-label="Tax schedule for ${escapeHtml(label)}">${renderOptgroupOptionsHtml(tgSpecs, tg, { includeSystemOnly: false })}</select></td>
            <td class="num-col"><input type="number" class="settings-cat-cap-input" ${WC.bounds.attrs("category_annual_max_dollars")} placeholder="${isSpend ? "No cap" : "Spending only"}" value="${escapeHtml(maxVal)}" ${maxAttr}="${escapeHtml(key)}" ${isSpend ? "" : "disabled"} aria-label="Annual max dollars for ${escapeHtml(label)}"></td>
            <td>${statusHtml}</td>
            <td class="row-actions">
              <button type="button" class="btn btn-sm" data-save-category="${escapeHtml(key)}">Save</button>
              <button type="button" class="btn btn-sm" data-delete-category="${escapeHtml(key)}" data-cat-label="${escapeHtml(label)}" data-cat-tx-count="${txCountTotal}" data-cat-version="${ver}">Delete</button>
            </td>
          </tr>`;
      })
      .join("");
  }

  function renderSystemCategoryReferenceSection(cats, scopePrefix) {
    const tbody = document.getElementById(`${scopePrefix}-system-categories-tbody`);
    const countBadge = document.getElementById(`${scopePrefix}-system-categories-count`);
    if (!tbody) return;
    const sysCats = (Array.isArray(cats) ? cats : [])
      .filter((c) => Boolean(c?.is_system))
      .slice()
      .sort((a, b) => CATEGORY_COLLATOR.compare(String(a.label || a.category_key), String(b.label || b.category_key)));
    if (countBadge) {
      countBadge.textContent = `${sysCats.length} system ${sysCats.length === 1 ? "category" : "categories"}`;
    }
    if (sysCats.length === 0) {
      tbody.innerHTML = `<tr><td colspan="6">No system categories loaded.</td></tr>`;
      return;
    }
    tbody.innerHTML = sysCats
      .map((c) => {
        const key = String(c.category_key || "");
        const label = String(c.label || txCategoryLabel(key));
        const txCountTotal = Number(c.tx_count_total ?? c.tx_count_12m ?? 0);
        return `<tr data-system-cat-row="${escapeHtml(key)}"><td><code>${escapeHtml(key)}</code></td><th scope="row">${escapeHtml(label)}</th><td class="num-col">${txCountTotal}</td><td>${escapeHtml(formatFlowGroupLabel(c.flow_group))}</td><td>${escapeHtml(formatTaxGroupLabel(c.tax_group))}</td><td><span class="badge-muted">Protected system</span></td></tr>`;
      })
      .join("");
  }

  const PAYEE_RULE_EXCLUDED_CATS = new Set([
    "capex",
    "uncategorized",
    "split",
    "transfer",
    "opening",
    "adjustment",
    "investment",
  ]);

  function buildPayeeRuleCategoryOptionsHtml(selectedCategory = "essential") {
    const selKey = String(selectedCategory || "essential").trim().toLowerCase() || "essential";
    return renderGroupedCategoryOptionsHtml({
      selectedCategory: selKey,
      includeSystemCategories: false,
      ensureCategory: selKey,
      excludedKeys: PAYEE_RULE_EXCLUDED_CATS,
    });
  }

  function getPayeeRulesFromState() {
    if (Array.isArray(WC.state.payload?.payee_rules)) return WC.state.payload.payee_rules;
    const regRules = WC.state.payload?.widgets?.account_registers?.payee_rules;
    return Array.isArray(regRules) ? regRules : [];
  }

  function renderPayeeRulesSection(scopePrefix) {
    const tbody = document.getElementById(`${scopePrefix}-payee-rules-tbody`);
    const countBadge = document.getElementById(`${scopePrefix}-payee-rules-count`);
    const addCatSel = document.getElementById(`${scopePrefix}-payee-rule-category`);
    const addCatFilter = document.getElementById(`${scopePrefix}-payee-rule-category-filter`);
    const applyBtn = document.getElementById(`btn-${scopePrefix}-apply-payee-rules`);
    if (!tbody) return;

    const rules = getPayeeRulesFromState();
    if (countBadge) {
      countBadge.textContent = `${rules.length} ${rules.length === 1 ? "rule" : "rules"}`;
    }
    if (applyBtn) {
      applyBtn.disabled = rules.length === 0;
    }
    if (addCatSel) {
      const prevCat = addCatSel.value || "groceries";
      addCatSel.innerHTML = buildPayeeRuleCategoryOptionsHtml(prevCat);
      if (addCatFilter) {
        addCatFilter.value = "";
        syncCategorySelectFilterSnapshot(addCatSel, addCatFilter);
        bindCategorySelectFilter(addCatFilter, addCatSel);
      }
    }

    if (rules.length === 0) {
      tbody.innerHTML = `<tr><td colspan="4">No payee rules saved yet. Add a rule above or categorize an entry on Accounts to learn payees automatically.</td></tr>`;
      return;
    }

    tbody.innerHTML = rules
      .map((r) => {
        const rid = Number(r.id);
        const ver = Number(r.version || 1);
        const pat = String(r.match_pattern || "");
        const norm = String(r.normalized_payee || "");
        const cat = String(r.category || "essential");
        const srcBadge =
          String(r.source || "manual") === "learned"
            ? `<span class="badge-muted">Auto-learned</span>`
            : `<span class="freshness-badge">Manual</span>`;
        return `
          <tr data-payee-rule-row="${rid}" data-rule-version="${ver}" data-rule-pattern="${escapeHtml(
          pat
        )}" data-rule-mode="${escapeHtml(r.match_mode || "contains")}">
            <th scope="row"><code>${escapeHtml(pat)}</code> ${srcBadge}</th>
            <td>
              <input
                type="text"
                class="settings-cat-key-input"
                ${WC.bounds.attrs("payee_rule")}
                placeholder="Keep imported name"
                value="${escapeHtml(norm)}"
                data-payee-rule-norm="${rid}"
                aria-label="Clean display name for ${escapeHtml(pat)}"
              >
            </td>
            <td>
              <div class="cat-combobox-wrap">
                <input
                  type="text"
                  class="cat-combobox-input"
                  data-single-cat-combobox="true"
                  data-payee-rule-cat-filter="${rid}"
                  placeholder="Search or choose category…"
                  autocorrect="off"
                  autocapitalize="none"
                  spellcheck="false"
                  aria-label="Category for ${escapeHtml(pat)}"
                >
                <span class="cat-combobox-chevron" aria-hidden="true">▾</span>
                <select
                  class="sr-only"
                  tabindex="-1"
                  data-payee-rule-cat="${rid}"
                  aria-label="Selected category for ${escapeHtml(pat)}"
                >${buildPayeeRuleCategoryOptionsHtml(cat)}</select>
                <div
                  id="${escapeHtml(scopePrefix)}-payee-rule-cat-listbox-${rid}"
                  class="inline-cat-dropdown cat-combobox-listbox"
                  role="listbox"
                  data-cat-combobox-listbox="true"
                  hidden
                ></div>
              </div>
            </td>
            <td class="row-actions">
              <button type="button" class="btn btn-sm" data-save-payee-rule="${rid}">Save</button>
              <button type="button" class="btn btn-sm" data-delete-payee-rule="${rid}">Delete</button>
            </td>
          </tr>`;
      })
      .join("");
    tbody.querySelectorAll("tr[data-payee-rule-row]").forEach((rowEl) => {
      const fInp = rowEl.querySelector("input[data-payee-rule-cat-filter]");
      const cSel = rowEl.querySelector("select[data-payee-rule-cat]");
      if (fInp && cSel) {
        syncCategorySelectFilterSnapshot(cSel, fInp);
        bindCategorySelectFilter(fInp, cSel);
      }
    });
  }

  function bindPayeeRulesSectionActions(containerEl, scopePrefix, errBoxId) {
    if (!containerEl || containerEl.__wcPayeeRulesBound) return;
    containerEl.__wcPayeeRulesBound = true;

    const showErrOrNotice = (err) => {
      const msg = (err && (err.userMessage || err.message)) || String(err);
      const errBox = errBoxId ? document.getElementById(errBoxId) : null;
      if (errBox) {
        errBox.textContent = msg;
        errBox.hidden = false;
      } else {
        showNotice(msg, true);
      }
    };

    const clearErr = () => {
      const errBox = errBoxId ? document.getElementById(errBoxId) : null;
      if (errBox) {
        errBox.hidden = true;
        errBox.textContent = "";
      }
    };

    const submitAddPayeeRule = async () => {
      if (WC.state.busyDepth > 0) return;
      clearErr();
      const patInp = document.getElementById(`${scopePrefix}-payee-rule-pattern`);
      const normInp = document.getElementById(`${scopePrefix}-payee-rule-norm`);
      const catSel = document.getElementById(`${scopePrefix}-payee-rule-category`);
      const rawPattern = String(patInp?.value || "").trim();
      const rawNorm = String(normInp?.value || "").trim();
      const rawCat = String(catSel?.value || "essential").trim();
      if (!rawPattern) {
        showErrOrNotice(new Error("Enter merchant text to match before saving a payee rule."));
        if (patInp && typeof patInp.focus === "function") patInp.focus();
        return;
      }
      try {
        await withGlobalBusy("Saving payee rule…", async () => {
          const saved = await apiRequest("/api/payee-rules", {
            method: "POST",
            body: JSON.stringify({
              match_pattern: rawPattern,
              normalized_payee: rawNorm,
              category: rawCat,
              match_mode: "contains",
              source: "manual",
            }),
          });
          if (patInp) patInp.value = "";
          if (normInp) normInp.value = "";
          await refreshDashboardPayload();
          renderCategoryRulesDialogBody();
          showNotice(`Saved payee rule for "${saved.match_pattern}".`, false);
        });
      } catch (err) {
        showErrOrNotice(err);
      }
    };

    containerEl.addEventListener("keydown", (e) => {
      if (e.isComposing || e.keyCode === 229) return;
      if (e.key === "Enter") {
        const tgtId = e.target && e.target.id;
        if (
          tgtId === `${scopePrefix}-payee-rule-pattern` ||
          tgtId === `${scopePrefix}-payee-rule-norm`
        ) {
          e.preventDefault();
          submitAddPayeeRule();
        }
      }
    });

    containerEl.addEventListener(
      "click",
      runUiAsync(async (e) => {
        if (WC.state.busyDepth > 0) return;
        const addBtn = e.target.closest(`#btn-${scopePrefix}-add-payee-rule`);
        if (addBtn) {
          await submitAddPayeeRule();
          return;
        }

        const applyBtn = e.target.closest(`#btn-${scopePrefix}-apply-payee-rules`);
        if (applyBtn) {
          clearErr();
          try {
            const onlyUncat = true;
            await withGlobalBusy("Applying payee rules to register entries…", async () => {
              const res = await apiRequest("/api/payee-rules/apply", {
                method: "POST",
                body: JSON.stringify({ only_uncategorized: onlyUncat }),
              });
              await refreshDashboardPayload();
              const acctTab = WC.getTab("accounts");
              if (WC.state.activeTab === "accounts" && acctTab && typeof acctTab.fetchRegister === "function") {
                await acctTab.fetchRegister();
              }
              renderCategoryRulesDialogBody();
              const cnt = Number(res?.updated_count || 0);
              showNotice(
                cnt > 0
                  ? `Applied payee rules to ${cnt.toLocaleString("en-US")} register ${
                      cnt === 1 ? "entry" : "entries"
                    }.`
                  : "All matching register entries already have specific categories.",
                false
              );
            });
          } catch (err) {
            showErrOrNotice(err);
          }
          return;
        }

        const saveRuleBtn = e.target.closest("[data-save-payee-rule]");
        if (saveRuleBtn) {
          clearErr();
          const ruleId = Number(saveRuleBtn.getAttribute("data-save-payee-rule"));
          const row = saveRuleBtn.closest("tr[data-payee-rule-row]");
          if (!ruleId || !row) return;
          const ver = Number(row.getAttribute("data-rule-version") || 1);
          const normInp = row.querySelector("[data-payee-rule-norm]");
          const catSel = row.querySelector("[data-payee-rule-cat]");
          const body = {
            normalized_payee: String(normInp?.value || "").trim(),
            category: String(catSel?.value || "essential").trim(),
            source: "manual",
            expected_version: ver,
          };
          try {
            await withGlobalBusy("Updating payee rule…", async () => {
              const updated = await apiRequest(`/api/payee-rules/${ruleId}`, {
                method: "PATCH",
                body: JSON.stringify(body),
              });
              await refreshDashboardPayload();
              renderCategoryRulesDialogBody();
              showNotice(`Updated payee rule "${updated.match_pattern}".`, false);
            });
          } catch (err) {
            if (err && err.status === 409) {
              await refreshDashboardPayload();
              renderCategoryRulesDialogBody();
            }
            showErrOrNotice(err);
          }
          return;
        }

        const delRuleBtn = e.target.closest("[data-delete-payee-rule]");
        if (delRuleBtn) {
          clearErr();
          const ruleId = Number(delRuleBtn.getAttribute("data-delete-payee-rule"));
          const row = delRuleBtn.closest("tr[data-payee-rule-row]");
          if (!ruleId || !row) return;
          const pat = row.getAttribute("data-rule-pattern") || String(ruleId);
          const ver = Number(row.getAttribute("data-rule-version") || 1);
          const confirmed = await confirmDestructiveAction({
            title: `Delete payee rule "${pat}"?`,
            message: `Remove auto-categorization rule "${pat}"? Existing categorized register entries will stay unchanged.`,
            confirmLabel: "Delete rule",
          });
          if (!confirmed) return;
          try {
            await withGlobalBusy("Deleting payee rule…", async () => {
              await apiRequest(
                `/api/payee-rules/${ruleId}?expected_version=${encodeURIComponent(ver)}`,
                { method: "DELETE" }
              );
              await refreshDashboardPayload();
              renderCategoryRulesDialogBody();
              showNotice(`Deleted payee rule "${pat}".`, false);
            });
          } catch (err) {
            if (err && err.status === 409) {
              await refreshDashboardPayload();
              renderCategoryRulesDialogBody();
            }
            showErrOrNotice(err);
          }
        }
      })
    );
  }

  function renderCategoryRulesDialogBody() {
    const tbody = document.getElementById("category-rules-tbody");
    if (!tbody || !WC.state.payload) return;
    const cats = WC.state.payload?.widgets?.cash_flow_run_rate?.category_summary || [];
    tbody.innerHTML = renderUnifiedCategoryRowsHtml(cats, "dialog");
    renderSystemCategoryReferenceSection(cats, "dialog");
    renderPayeeRulesSection("dialog");
  }

  function openCategoryRulesDialog() {
    const dialog = document.getElementById("category-rules-dialog");
    const tbody = document.getElementById("category-rules-tbody");
    const errBox = document.getElementById("category-rules-error");
    if (!dialog || !tbody) return;
    if (errBox) {
      errBox.hidden = true;
      errBox.textContent = "";
    }
    renderCategoryRulesDialogBody();
    if (typeof dialog.showModal === "function" && !dialog.open) {
      dialog.showModal();
    }
  }

  function openCategoryDeleteDialog(categoryKey, categoryLabel, txCount, expectedVersion = null) {
    const dialog = document.getElementById("category-delete-dialog");
    const form = document.getElementById("category-delete-form");
    const msgEl = document.getElementById("category-delete-message");
    const selEl = document.getElementById("category-delete-reassign-select");
    const errEl = document.getElementById("category-delete-error");
    if (!dialog || !form || !selEl) return;

    if (errEl) {
      errEl.hidden = true;
      errEl.textContent = "";
    }
    const cats = WC.state.payload?.widgets?.cash_flow_run_rate?.category_summary || [];
    const matchedCat = cats.find((c) => String(c.category_key || "") === String(categoryKey));
    const resolvedVer =
      expectedVersion !== null && expectedVersion !== undefined && Number(expectedVersion) > 0
        ? Number(expectedVersion)
        : Number(matchedCat?.version || 0);
    form.setAttribute("data-delete-cat-key", String(categoryKey));
    form.setAttribute("data-delete-cat-version", resolvedVer > 0 ? String(resolvedVer) : "");
    if (msgEl) {
      msgEl.textContent = `Delete category "${categoryLabel}" (${categoryKey})? ${
        txCount > 0
          ? `All ${txCount} register ${txCount === 1 ? "entry" : "entries"} using this category will be reassigned to:`
          : "Choose a replacement category for any matching entries:"
      }`;
    }

    const isDeletingIncome = INCOME_FLOW_GROUPS.has(String(matchedCat?.flow_group || ""));
    const others = cats.filter(
      (c) =>
        !Boolean(c?.is_system) &&
        String(c.category_key || "") !== String(categoryKey) &&
        (isDeletingIncome
          ? INCOME_FLOW_GROUPS.has(String(c.flow_group || ""))
          : SPENDING_FLOW_GROUPS.has(String(c.flow_group || "essential")))
    );
    const fallbackTargets = (
      isDeletingIncome
        ? [
            { category_key: "salary", label: "Salary & Wages" },
            { category_key: "other_inflow", label: "Refund / Credit" },
          ]
        : [
            { category_key: "essential", label: "General Essential" },
            { category_key: "discretionary", label: "General Discretionary" },
          ]
    ).filter((f) => f.category_key !== categoryKey);
    const optionsList = (others.length > 0 ? others : fallbackTargets).slice().sort((a, b) => {
      const lblA = String(a.label || txCategoryLabel(a.category_key));
      const lblB = String(b.label || txCategoryLabel(b.category_key));
      return (
        CATEGORY_COLLATOR.compare(lblA, lblB) ||
        CATEGORY_COLLATOR.compare(String(a.category_key || ""), String(b.category_key || ""))
      );
    });
    const optgroupLbl = isDeletingIncome ? "Income Categories (A–Z)" : "Spending Categories (A–Z)";
    selEl.innerHTML = `<optgroup label="${optgroupLbl}">${optionsList
      .map(
        (c) =>
          `<option value="${escapeHtml(c.category_key)}">${escapeHtml(
            c.label || txCategoryLabel(c.category_key)
          )} (${escapeHtml(c.category_key)})</option>`
      )
      .join("")}</optgroup>`;
    const filterEl = document.getElementById("category-delete-reassign-filter");
    if (filterEl) {
      filterEl.value = "";
      syncCategorySelectFilterSnapshot(selEl, filterEl);
      bindCategorySelectFilter(filterEl, selEl);
    }

    if (typeof dialog.showModal === "function" && !dialog.open) {
      dialog.showModal();
    }
  }

  function validateCategoryAnnualMax(rawVal) {
    const trimmed = String(rawVal ?? "").trim();
    if (trimmed === "") return { ok: true, value: null };
    const [minCapAllowed, maxCapAllowed] = WC.bounds.range("category_annual_max_dollars");
    const num = Number(trimmed);
    if (!Number.isFinite(num) || num < minCapAllowed) {
      return { ok: false, error: "Annual Max must be $0 or greater." };
    }
    if (num > maxCapAllowed) {
      return {
        ok: false,
        error: `Annual Max must be $${maxCapAllowed.toLocaleString("en-US")} or less.`,
      };
    }
    return { ok: true, value: num };
  }

  function syncAnnualMaxCapInputForFlowGroup(flowGroupValue, capInp) {
    if (!capInp) return;
    const isSpend = SPENDING_FLOW_GROUPS.has(String(flowGroupValue || "essential"));
    capInp.disabled = !isSpend;
    capInp.placeholder = isSpend ? "No cap" : "Spending only";
    if (!isSpend) capInp.value = "";
  }

  async function handleAddCategoryFormSubmit(formEl, errBoxId) {
    const errBox = document.getElementById(errBoxId);
    if (errBox) {
      errBox.hidden = true;
      errBox.textContent = "";
    }
    const nameInp = formEl.querySelector('input[name="category_key"]');
    const fgSel = formEl.querySelector('select[name="flow_group"]');
    const tgSel = formEl.querySelector('select[name="tax_group"]');
    const capInp = formEl.querySelector('input[name="annual_max_dollars"]');
    const rawKey = String(nameInp?.value || "").trim();
    const flowGroup = String(fgSel?.value || "essential");
    const taxGroup = String(tgSel?.value || "none");
    const isSpend = SPENDING_FLOW_GROUPS.has(flowGroup);
    const maxCheck = isSpend ? validateCategoryAnnualMax(capInp?.value) : { ok: true, value: null };
    if (!maxCheck.ok) {
      if (errBox) {
        errBox.textContent = maxCheck.error;
        errBox.hidden = false;
      } else {
        showNotice(maxCheck.error, true);
      }
      return;
    }
    try {
      await withGlobalBusy("Adding category…", async () => {
        const payloadBody = {
          category_key: rawKey,
          display_name: rawKey,
          flow_group: flowGroup,
          annual_max_dollars: maxCheck.value,
        };
        if (taxGroup && taxGroup !== "none") {
          payloadBody.tax_group = taxGroup;
        }
        const created = await apiRequest("/api/categories", {
          method: "POST",
          body: JSON.stringify(payloadBody),
        });
        if (nameInp) nameInp.value = "";
        if (capInp) capInp.value = "";
        if (tgSel) tgSel.value = "none";
        await refreshDashboardPayload();
        renderCategoryRulesDialogBody();
        showNotice(
          `Added category "${created.display_name || created.label || created.category_key}".`,
          false
        );
      });
    } catch (err) {
      const msg = (err && (err.userMessage || err.message)) || String(err);
      if (errBox) {
        errBox.textContent = msg;
        errBox.hidden = false;
      } else {
        showNotice(msg, true);
      }
    }
  }

  function isCategoryRuleRowDirty(row) {
    if (!row) return false;
    const origKey = String(row.getAttribute("data-cat-orig-key") || "").trim();
    if (!origKey) return false;
    const origDisplay = String(row.getAttribute("data-cat-orig-display") ?? "").trim();
    const origFg = String(row.getAttribute("data-cat-orig-tier") || "essential");
    const origTg = String(row.getAttribute("data-cat-orig-tax-group") || "none");
    const origMaxRaw = String(row.getAttribute("data-cat-orig-max") ?? "").trim();
    const keyInp = row.querySelector("[data-settings-cat-key], [data-cat-rule-key]");
    const dispInp = row.querySelector("[data-settings-cat-display], [data-cat-rule-display]");
    const tierSel = row.querySelector("[data-settings-cat-tier], [data-cat-rule-tier]");
    const tgSel = row.querySelector("[data-settings-cat-tax-group], [data-cat-rule-tax-group]");
    const maxInp = row.querySelector("[data-settings-cat-max], [data-cat-rule-max]");
    const nextKey = String(keyInp?.value || origKey).trim();
    const nextDisplay = dispInp ? String(dispInp.value ?? "").trim() : origDisplay;
    const nextFg = String(tierSel?.value || origFg);
    const nextTg = tgSel ? String(tgSel.value || origTg) : origTg;
    const nextMaxRaw = SPENDING_FLOW_GROUPS.has(nextFg) ? String(maxInp?.value ?? "").trim() : "";
    if (!nextKey) return false;
    let maxChanged = origMaxRaw !== nextMaxRaw;
    if (maxChanged && origMaxRaw !== "" && nextMaxRaw !== "") {
      const origNum = Number(origMaxRaw);
      const nextNum = Number(nextMaxRaw);
      if (Number.isFinite(origNum) && Number.isFinite(nextNum) && nextNum >= 0) {
        maxChanged = Math.abs(origNum - nextNum) > 1e-6;
      }
    }
    const displayChanged = Boolean(dispInp && nextDisplay !== origDisplay);
    return (
      nextKey !== origKey ||
      displayChanged ||
      nextFg !== origFg ||
      nextTg !== origTg ||
      maxChanged
    );
  }

  async function saveCategoryRuleRow(row, errBoxId, { quiet = false } = {}) {
    if (!row) return false;
    if (row.__wcSavingPromise) {
      return await row.__wcSavingPromise;
    }
    const errBox = errBoxId ? document.getElementById(errBoxId) : null;
    if (errBox) {
      errBox.hidden = true;
      errBox.textContent = "";
    }
    const origKey = String(row.getAttribute("data-cat-orig-key") || "").trim();
    if (!origKey) return false;
    const origDisplay = String(row.getAttribute("data-cat-orig-display") ?? "").trim();
    const ver = Number(row.getAttribute("data-cat-version") || 0);
    const keyInp = row.querySelector("[data-settings-cat-key], [data-cat-rule-key]");
    const dispInp = row.querySelector("[data-settings-cat-display], [data-cat-rule-display]");
    const tierSel = row.querySelector("[data-settings-cat-tier], [data-cat-rule-tier]");
    const tgSel = row.querySelector("[data-settings-cat-tax-group], [data-cat-rule-tax-group]");
    const maxInp = row.querySelector("[data-settings-cat-max], [data-cat-rule-max]");
    const nextKeyRaw = String(keyInp?.value || origKey).trim();
    const nextDisplayRaw = dispInp ? String(dispInp.value ?? "").trim() : origDisplay;
    const nextFg = String(tierSel?.value || "essential");
    const nextTg = tgSel ? String(tgSel.value || "none") : "none";
    const isSpend = SPENDING_FLOW_GROUPS.has(nextFg);
    const maxCheck = isSpend ? validateCategoryAnnualMax(maxInp?.value) : { ok: true, value: null };
    if (!maxCheck.ok) {
      if (errBox) {
        errBox.textContent = maxCheck.error;
        errBox.hidden = false;
      } else {
        showNotice(maxCheck.error, true);
      }
      return false;
    }
    const body = {
      flow_group: nextFg,
      tax_group: nextTg,
      annual_max_dollars: maxCheck.value,
    };
    if (nextKeyRaw && nextKeyRaw !== origKey) {
      body.new_category_key = nextKeyRaw;
    }
    if (dispInp && nextDisplayRaw && nextDisplayRaw !== origDisplay) {
      body.display_name = nextDisplayRaw;
    }
    if (ver > 0) {
      body.expected_version = ver;
    }
    row.__wcSavingCatRow = true;
    const savingPromise = (async () => {
      try {
        const execSave = async () => {
          const updated = await apiRequest(`/api/categories/${encodeURIComponent(origKey)}`, {
            method: "PATCH",
            body: JSON.stringify(body),
          });
          await refreshDashboardPayload();
          renderCategoryRulesDialogBody();
          if (!quiet) {
            showNotice(
              `Saved category "${updated.display_name || updated.label || updated.category_key}".`,
              false
            );
          }
        };
        if (quiet) {
          await execSave();
        } else {
          await withGlobalBusy("Saving category changes…", execSave);
        }
        return true;
      } catch (err) {
        if (err && err.status === 409) {
          await refreshDashboardPayload();
          renderCategoryRulesDialogBody();
        }
        const msg = (err && (err.userMessage || err.message)) || String(err);
        if (errBox) {
          errBox.textContent = msg;
          errBox.hidden = false;
        } else {
          showNotice(msg, true);
        }
        return false;
      } finally {
        row.__wcSavingCatRow = false;
      }
    })();
    row.__wcSavingPromise = savingPromise;
    try {
      return await savingPromise;
    } finally {
      if (row.__wcSavingPromise === savingPromise) {
        row.__wcSavingPromise = null;
      }
    }
  }

  function hasDirtySettingsCategoryRows() {
    const card = document.getElementById("spending-categories-settings-card");
    if (!card) return false;
    return Array.from(card.querySelectorAll("tr[data-settings-cat-row]")).some(
      (r) => Boolean(r.__wcSavingPromise) || isCategoryRuleRowDirty(r)
    );
  }

  async function flushDirtySettingsCategoryRows(errBoxId = "settings-categories-error") {
    const card = document.getElementById("spending-categories-settings-card");
    if (!card) return true;
    for (const row of Array.from(card.querySelectorAll("tr[data-settings-cat-row]"))) {
      if (row.__wcSavingPromise) {
        const inFlightOk = await row.__wcSavingPromise;
        if (!inFlightOk) return false;
        continue;
      }
      if (isCategoryRuleRowDirty(row)) {
        const ok = await saveCategoryRuleRow(row, errBoxId, { quiet: false });
        if (!ok) return false;
      }
    }
    return true;
  }

  function bindCategoryTableRowActions(containerEl, errBoxId) {
    if (!containerEl || containerEl.__wcCatBound) return;
    containerEl.__wcCatBound = true;
    containerEl.addEventListener(
      "click",
      runUiAsync(async (e) => {
        const saveBtn = e.target.closest("[data-save-category]");
        if (saveBtn) {
          const row = saveBtn.closest("tr[data-cat-orig-key]");
          if (row) {
            await saveCategoryRuleRow(row, errBoxId, { quiet: false });
          }
          return;
        }

        const delBtn = e.target.closest("[data-delete-category]");
        if (delBtn) {
          const key = delBtn.getAttribute("data-delete-category") || "";
          const label = delBtn.getAttribute("data-cat-label") || key;
          const txCount = Number(delBtn.getAttribute("data-cat-tx-count") || 0);
          const rowEl = delBtn.closest("tr[data-cat-version]");
          const ver = Number(
            delBtn.getAttribute("data-cat-version") || rowEl?.getAttribute("data-cat-version") || 0
          );
          if (key) {
            openCategoryDeleteDialog(key, label, txCount, ver);
          }
        }
      })
    );

    containerEl.addEventListener(
      "change",
      runUiAsync(async (e) => {
        const fgSel =
          e.target &&
          (e.target.closest("[data-settings-cat-tier], [data-cat-rule-tier]") ||
            (e.target.name === "flow_group" ? e.target : null));
        if (fgSel) {
          if (fgSel.name === "flow_group") {
            const addForm = fgSel.closest("form");
            syncAnnualMaxCapInputForFlowGroup(
              fgSel.value,
              addForm?.querySelector('input[name="annual_max_dollars"]')
            );
            return;
          }
          const row = fgSel.closest("tr[data-cat-orig-key]");
          syncAnnualMaxCapInputForFlowGroup(
            fgSel.value,
            row?.querySelector("[data-settings-cat-max], [data-cat-rule-max]")
          );
        }
        if (containerEl.id === "spending-categories-settings-card") {
          const rowSel =
            e.target &&
            e.target.closest("[data-settings-cat-tier], [data-settings-cat-tax-group]");
          if (!rowSel) return;
          const row = rowSel.closest("tr[data-settings-cat-row]");
          if (row && isCategoryRuleRowDirty(row)) {
            await saveCategoryRuleRow(row, errBoxId, { quiet: true });
          }
        }
      })
    );

    if (containerEl.id === "spending-categories-settings-card") {
      containerEl.addEventListener(
        "focusout",
        runUiAsync(async (e) => {
          const row = e.target && e.target.closest && e.target.closest("tr[data-settings-cat-row]");
          if (!row) return;
          const rel = e.relatedTarget;
          if (rel && typeof row.contains === "function" && row.contains(rel)) {
            return;
          }
          if (isCategoryRuleRowDirty(row)) {
            await saveCategoryRuleRow(row, errBoxId, { quiet: true });
          }
        })
      );
    }
  }

  async function openCategoryConsolidateDialog() {
    const dialog = document.getElementById("category-consolidate-dialog");
    const tbody = document.getElementById("category-consolidate-tbody");
    const summaryEl = document.getElementById("category-consolidate-summary");
    const errBox = document.getElementById("category-consolidate-error");
    const submitBtn = document.getElementById("btn-confirm-consolidate-categories");
    if (!dialog || !tbody) return;
    if (errBox) {
      errBox.hidden = true;
      errBox.textContent = "";
    }

    const prev = await apiRequest("/api/categories/consolidate-preview");
    const suggestions = Array.isArray(prev?.suggestions) ? prev.suggestions : [];
    const targets = Array.isArray(prev?.standard_targets) ? prev.standard_targets : [];
    const matchedCount = suggestions.filter((s) => Boolean(s.default_selected && s.suggested_target_key)).length;
    const alreadyStd = Number(prev?.already_standard_count || 0);

    if (summaryEl) {
      summaryEl.innerHTML = `
        <strong>${suggestions.length}</strong> custom or hierarchical ${
        suggestions.length === 1 ? "category" : "categories"
      } inspected ·
        <strong>${matchedCount}</strong> pre-matched to standard buckets ·
        <strong>${alreadyStd}</strong> already using standard categories
      `;
    }

    if (suggestions.length === 0) {
      tbody.innerHTML =
        '<tr><td colspan="6">All current spending categories already use Ebenezer Money standard household categories.</td></tr>';
      if (submitBtn) submitBtn.disabled = true;
    } else {
      if (submitBtn) submitBtn.disabled = false;
      tbody.innerHTML = suggestions
        .map((s) => {
          const srcKey = String(s.source_key || "");
          const srcLbl = String(s.source_label || srcKey);
          const curTier = String(s.current_tier || "essential");
          const tierBadge =
            curTier === "non_recurring" || curTier === "ignore"
              ? '<span class="badge-muted">Excluded</span>'
              : curTier === "discretionary"
              ? '<span class="badge-amber">Discretionary</span>'
              : '<span class="badge-green">Essential</span>';
          const sugTarget = String(s.suggested_target_key || "");
          const isChecked = Boolean(s.default_selected && sugTarget);
          const targetOptsHtml = [
            `<option value="" ${!sugTarget ? "selected" : ""}>-- Keep separate / choose target --</option>`,
          ]
            .concat(
              targets.map(
                (t) =>
                  `<option value="${escapeHtml(t.key)}" ${
                    String(t.key) === sugTarget ? "selected" : ""
                  }>${escapeHtml(t.label)} (${escapeHtml(t.default_tier)})</option>`
              )
            )
            .join("");

          return `
            <tr data-consolidate-row="${escapeHtml(srcKey)}">
              <td>
                <input
                  type="checkbox"
                  data-consolidate-select="${escapeHtml(srcKey)}"
                  ${isChecked ? "checked" : ""}
                  aria-label="Merge ${escapeHtml(srcLbl)}"
                >
              </td>
              <th scope="row">
                <div>${escapeHtml(srcLbl)}</div>
                <div class="field-hint">${escapeHtml(srcKey)}</div>
              </th>
              <td>${tierBadge}</td>
              <td class="num-col">${Number(s.tx_count || 0).toLocaleString("en-US")}</td>
              <td class="num-col">${fmtCurrency(s.total_spend || 0)}</td>
              <td>
                <select
                  data-consolidate-target="${escapeHtml(srcKey)}"
                  aria-label="Standard target category for ${escapeHtml(srcLbl)}"
                >${targetOptsHtml}</select>
              </td>
            </tr>`;
        })
        .join("");
    }

    if (typeof dialog.showModal === "function" && !dialog.open) {
      dialog.showModal();
    }
  }

  function initCategoriesAndPayeeListeners() {
    const dialogCatAddForm = document.getElementById("dialog-category-add-form");
    if (dialogCatAddForm) {
      dialogCatAddForm.addEventListener("change", (e) => {
        if (e.target && e.target.name === "flow_group") {
          syncAnnualMaxCapInputForFlowGroup(
            e.target.value,
            dialogCatAddForm.querySelector('input[name="annual_max_dollars"]')
          );
        }
      });
      dialogCatAddForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        if (WC.state.busyDepth > 0) return;
        await handleAddCategoryFormSubmit(dialogCatAddForm, "category-rules-error");
      });
    }

    const catRulesTbody = document.getElementById("category-rules-tbody");
    if (catRulesTbody) {
      bindCategoryTableRowActions(catRulesTbody, "category-rules-error");
    }

    const dialogPayeeAcc = document.getElementById("dialog-payee-rules-accordion");
    if (dialogPayeeAcc) {
      bindPayeeRulesSectionActions(dialogPayeeAcc, "dialog", "category-rules-error");
    }

    const catDeleteForm = document.getElementById("category-delete-form");
    if (catDeleteForm) {
      catDeleteForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        if (WC.state.busyDepth > 0) return;
        const errBox = document.getElementById("category-delete-error");
        if (errBox) {
          errBox.hidden = true;
          errBox.textContent = "";
        }
        const key = catDeleteForm.getAttribute("data-delete-cat-key") || "";
        const ver = Number(catDeleteForm.getAttribute("data-delete-cat-version") || 0);
        const reassignSel = document.getElementById("category-delete-reassign-select");
        const reassignTo = String(reassignSel?.value || "").trim();
        if (!key || !reassignTo) return;
        const verParam =
          Number.isFinite(ver) && ver >= 1
            ? `&expected_version=${encodeURIComponent(ver)}`
            : "";
        try {
          await withGlobalBusy("Deleting category and reassigning entries…", async () => {
            const res = await apiRequest(
              `/api/categories/${encodeURIComponent(key)}?reassign_to=${encodeURIComponent(reassignTo)}${verParam}`,
              { method: "DELETE" }
            );
            closeFormDialog(catDeleteForm);
            await refreshDashboardPayload();
            renderCategoryRulesDialogBody();
            const moved = Number(res?.reassigned_transactions || 0);
            showNotice(
              `Deleted category "${key}" and reassigned ${moved} ${
                moved === 1 ? "entry" : "entries"
              } to "${reassignTo}".`,
              false
            );
          });
        } catch (err) {
          if (err && err.status === 409) {
            await refreshDashboardPayload();
            renderCategoryRulesDialogBody();
            const freshCat = (
              WC.state.payload?.widgets?.cash_flow_run_rate?.category_summary || []
            ).find((c) => String(c.category_key || "") === String(key));
            catDeleteForm.setAttribute(
              "data-delete-cat-version",
              freshCat && Number(freshCat.version) >= 1 ? String(freshCat.version) : ""
            );
          }
          const msg = (err && (err.userMessage || err.message)) || String(err);
          if (errBox) {
            errBox.textContent = msg;
            errBox.hidden = false;
          } else {
            showNotice(msg, true);
          }
        }
      });
    }

    const catRulesForm = document.getElementById("category-rules-form");
    if (catRulesForm) {
      catRulesForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        if (WC.state.busyDepth > 0) return;
        const errBox = document.getElementById("category-rules-error");
        if (errBox) {
          errBox.hidden = true;
          errBox.textContent = "";
        }
        try {
          const rows = Array.from(catRulesForm.querySelectorAll("[data-cat-rule-row]"));
          const updates = [];
          for (const tr of rows) {
            const origKey = tr.getAttribute("data-cat-rule-row") || "";
            if (!origKey) continue;
            const origDisplay = String(tr.getAttribute("data-cat-orig-display") ?? "").trim();
            const origFg = tr.getAttribute("data-cat-orig-tier") || "essential";
            const origTg = tr.getAttribute("data-cat-orig-tax-group") || "none";
            const origMax = tr.getAttribute("data-cat-orig-max") || "";
            const ver = Number(tr.getAttribute("data-cat-version") || 0);
            const keyInp = tr.querySelector("[data-cat-rule-key]");
            const dispInp = tr.querySelector("[data-cat-rule-display]");
            const tierSel = tr.querySelector("[data-cat-rule-tier]");
            const tgSel = tr.querySelector("[data-cat-rule-tax-group]");
            const maxInp = tr.querySelector("[data-cat-rule-max]");
            const nextKeyRaw = String(keyInp?.value || origKey).trim();
            const nextDisplayRaw = dispInp ? String(dispInp.value ?? "").trim() : origDisplay;
            const nextFg = String(tierSel?.value || origFg);
            const nextTg = tgSel ? String(tgSel.value || origTg) : origTg;
            const isSpend = SPENDING_FLOW_GROUPS.has(nextFg);
            const nextMaxRaw = isSpend ? String(maxInp?.value ?? "").trim() : "";
            if (
              nextKeyRaw !== origKey ||
              (dispInp && nextDisplayRaw !== origDisplay) ||
              nextFg !== origFg ||
              nextTg !== origTg ||
              nextMaxRaw !== origMax
            ) {
              const maxCheck = isSpend
                ? validateCategoryAnnualMax(nextMaxRaw)
                : { ok: true, value: null };
              if (!maxCheck.ok) {
                throw new Error(maxCheck.error);
              }
              const body = {
                flow_group: nextFg,
                tax_group: nextTg,
                annual_max_dollars: maxCheck.value,
              };
              if (nextKeyRaw && nextKeyRaw !== origKey) {
                body.new_category_key = nextKeyRaw;
              }
              if (dispInp && nextDisplayRaw && nextDisplayRaw !== origDisplay) {
                body.display_name = nextDisplayRaw;
              }
              if (ver > 0) {
                body.expected_version = ver;
              }
              updates.push({ origKey, body });
            }
          }

          if (updates.length === 0) {
            closeFormDialog(catRulesForm);
            return;
          }

          await withGlobalBusy("Saving category rules & spending caps…", async () => {
            for (const item of updates) {
              await apiRequest(`/api/categories/${encodeURIComponent(item.origKey)}`, {
                method: "PATCH",
                body: JSON.stringify(item.body),
              });
            }
            closeFormDialog(catRulesForm);
            await refreshDashboardPayload();
            showNotice(
              `Saved ${updates.length} category rule${updates.length === 1 ? "" : "s"}.`,
              false
            );
          });
        } catch (err) {
          if (err && err.status === 409) {
            await refreshDashboardPayload();
            renderCategoryRulesDialogBody();
          }
          const msg = (err && (err.userMessage || err.message)) || String(err);
          if (errBox) {
            errBox.textContent = msg;
            errBox.hidden = false;
          } else {
            showNotice(msg, true);
          }
        }
      });
    }

    document
      .getElementById("btn-dialog-consolidate-categories")
      ?.addEventListener("click", runUiAsync(openCategoryConsolidateDialog));

    const catConsolidateTbody = document.getElementById("category-consolidate-tbody");
    if (catConsolidateTbody) {
      catConsolidateTbody.addEventListener("change", (e) => {
        const tgtSel = e.target.closest("select[data-consolidate-target]");
        if (tgtSel) {
          const row = tgtSel.closest("tr[data-consolidate-row]");
          const chk = row ? row.querySelector("input[data-consolidate-select]") : null;
          if (chk) {
            chk.checked = Boolean(String(tgtSel.value || "").trim());
          }
        }
      });
    }

    const catConsolidateForm = document.getElementById("category-consolidate-form");
    if (catConsolidateForm) {
      catConsolidateForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        if (WC.state.busyDepth > 0) return;
        const errBox = document.getElementById("category-consolidate-error");
        if (errBox) {
          errBox.hidden = true;
          errBox.textContent = "";
        }
        const rows = Array.from(catConsolidateForm.querySelectorAll("tr[data-consolidate-row]"));
        const mappings = [];
        for (const tr of rows) {
          const chk = tr.querySelector("input[data-consolidate-select]");
          const sel = tr.querySelector("select[data-consolidate-target]");
          if (!chk || !chk.checked) continue;
          const srcKey = tr.getAttribute("data-consolidate-row") || "";
          const tgtKey = String(sel?.value || "").trim();
          if (!tgtKey) {
            const msg = `Select a target standard category for "${srcKey}" or uncheck its Merge box.`;
            if (errBox) {
              errBox.textContent = msg;
              errBox.hidden = false;
            }
            return;
          }
          if (srcKey && srcKey !== tgtKey) {
            mappings.push({ source_key: srcKey, target_key: tgtKey });
          }
        }
        if (mappings.length === 0) {
          const msg = "Select at least one category with a target bucket to consolidate.";
          if (errBox) {
            errBox.textContent = msg;
            errBox.hidden = false;
          }
          return;
        }
        const duplicateFirst = Boolean(
          document.getElementById("consolidate-backup-checkbox")?.checked
        );
        try {
          await withGlobalBusy("Consolidating spending categories…", async () => {
            const res = await apiRequest("/api/categories/consolidate", {
              method: "POST",
              body: JSON.stringify({
                mappings,
                duplicate_backup_first: duplicateFirst,
              }),
            });
            closeFormDialog(catConsolidateForm);
            await refreshDashboardPayload();
            renderCategoryRulesDialogBody();
            const mergedCnt = Number(res?.consolidated_categories || mappings.length);
            const entryCnt = Number(res?.updated_transactions || 0);
            const splitCnt = Number(res?.updated_splits || 0);
            const txCnt = entryCnt + splitCnt;
            const backupName = res?.backup_datafile?.display_name;
            const backupSuffix = backupName ? ` (backup saved as "${backupName}")` : "";
            const countsLabel =
              splitCnt > 0
                ? `${entryCnt.toLocaleString("en-US")} ${
                    entryCnt === 1 ? "entry" : "entries"
                  } and ${splitCnt.toLocaleString("en-US")} split ${
                    splitCnt === 1 ? "line" : "lines"
                  }`
                : `${entryCnt.toLocaleString("en-US")} ${
                    entryCnt === 1 ? "entry" : "entries"
                  }`;
            showNotice(
              txCnt > 0
                ? `Consolidated ${mergedCnt} ${
                    mergedCnt === 1 ? "category" : "categories"
                  } across ${countsLabel}${backupSuffix}.`
                : `Consolidated ${mergedCnt} ${
                    mergedCnt === 1 ? "category rule" : "category rules"
                  } (0 register entries needed updating)${backupSuffix}.`,
              false
            );
          });
        } catch (err) {
          if (err && err.status === 409) {
            await refreshDashboardPayload();
            renderCategoryRulesDialogBody();
          }
          const msg = (err && (err.userMessage || err.message)) || String(err);
          if (errBox) {
            errBox.textContent = msg;
            errBox.hidden = false;
          } else {
            showNotice(msg, true);
          }
        }
      });
    }

    document.addEventListener(
      "click",
      runUiAsync(async (e) => {
        const catRulesBtn = e.target.closest("[data-open-category-rules]");
        if (catRulesBtn) {
          openCategoryRulesDialog();
        }
      })
    );
  }

  Object.assign(WC.domain, {
    INVESTMENT_ACCOUNT_TYPES,
    INDIVIDUAL_ONLY_ACCOUNT_TYPES,
    TAX_SHELTERED_REGISTER_ACCT_TYPES,
    SECURITY_TX_TYPES,
    RETIREMENT_DISTRIBUTION_SPLIT_CATS,
    REGISTER_CATEGORY_BUCKETS,
    SPENDING_FLOW_GROUPS,
    INCOME_FLOW_GROUPS,
    ACCOUNT_TYPE_LABELS,
    TX_TYPE_LABELS,
    TX_CATEGORY_LABELS,
    CATEGORY_COLLATOR,
    getKnownCategoriesMap,
    getCategoryFlowGroupMap,
    resolveCategoryFlowGroup,
    buildGroupedCategorySpec,
    renderGroupedCategoryOptionsHtml,
    getOwnerLabels,
    computeAgeFromBirthYear,
    apyYieldToPct,
    acctTypeLabel,
    txTypeLabel,
    txTypePillClass,
    txCategoryLabel,
    buildOwnerOptionsHtml,
    getPayeeRulesFromState,
    filterCategoryTree,
    validateCategoryAnnualMax,
  });

  Object.assign(WC.ui, {
    renderUnifiedCategoryRowsHtml,
    renderSystemCategoryReferenceSection,
    bindCategoryTableRowActions,
    hasDirtySettingsCategoryRows,
    flushDirtySettingsCategoryRows,
    handleAddCategoryFormSubmit,
    renderPayeeRulesSection,
    bindPayeeRulesSectionActions,
    openCategoryRulesDialog,
    openCategoryDeleteDialog,
    openCategoryConsolidateDialog,
    syncCategorySelectFilterSnapshot,
    bindCategorySelectFilter,
  });

  WC.registerCoreInit(initCategoriesAndPayeeListeners);
})();
