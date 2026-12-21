/**
 * Ebenezer Money Account, Transaction & Split Editor Dialogs (`accounts/tx_and_split_dialogs.js`)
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
    ACCOUNT_TYPE_LABELS,
    txTypeLabel,
    txTypePillClass,
    txCategoryLabel,
    buildOwnerOptionsHtml,
    computeImpliedEndYearFromLegacyMaxCycles,
    validateCapexScheduleFields,
    normalizeAccountOwnerAndPlanFlags,
  } = WC.domain;
  const S = A.state;
  const INHERITABLE_ACCOUNT_TYPES = A.INHERITABLE_ACCOUNT_TYPES;

  function populateAccountDialogPortfolios(selectedId = "") {
    const sel = document.getElementById("acct-add-portfolio");
    if (!sel) return;
    const list =
      S.PORTFOLIOS_LIST.length > 0
        ? S.PORTFOLIOS_LIST
        : [{ id: "primary", name: "Primary Portfolio", is_primary: true }];
    const targetVal = selectedId || sel.value || list[0].id || "primary";
    sel.innerHTML = list
      .map(
        (p) =>
          `<option value="${escapeHtml(p.id)}" ${String(p.id) === String(targetVal) ? "selected" : ""
          }>${escapeHtml(p.name)}</option>`
      )
      .join("");
    if (list.some((p) => String(p.id) === String(targetVal))) {
      sel.value = String(targetVal);
    } else if (list[0]) {
      sel.value = String(list[0].id);
    }
  }

  function syncAddAccountDialogFields() {
    const typeSel = document.getElementById("acct-add-type");
    const ownerSel = document.getElementById("acct-add-owner");
    const portWrap = document.getElementById("acct-add-portfolio-wrap");
    if (!typeSel || !ownerSel) return;
    const tVal = String(typeSel.value || "checking").toLowerCase();
    const prevVal = ownerSel.value || "person_1";
    ownerSel.innerHTML = buildOwnerOptionsHtml(typeSel.value, prevVal);
    if (portWrap) {
      const isInv = INVESTMENT_ACCOUNT_TYPES.has(tVal);
      portWrap.hidden = !isInv;
    }

    const apyLabel =
      document.getElementById("acct-add-apy-label") ||
      document.querySelector('label[for="acct-add-apy"]');
    const apyHint = document.getElementById("acct-add-apy-hint");
    const apyWrap = document.getElementById("acct-add-apy-wrap");
    const isDebtType = tVal === "credit_card" || tVal === "loan";
    const isBankType = tVal === "checking" || tVal === "savings" || tVal === "cash";
    const showApyField = isDebtType || isBankType;
    if (apyWrap) {
      apyWrap.hidden = !showApyField;
    }
    if (isDebtType) {
      if (apyLabel) apyLabel.textContent = "Interest rate % (APR)";
      if (apyHint) {
        apyHint.textContent =
          "Annual percentage rate used in monthly debt payoff and interest projections (for example, 6.5 or 21.9).";
      }
    } else if (isBankType) {
      if (apyLabel) apyLabel.textContent = "Interest rate % (APY)";
      if (apyHint) {
        apyHint.textContent =
          "Reference cash yield shown as an APY badge on Accounts (for example, 4.5).";
      }
    } else {
      if (apyLabel) apyLabel.textContent = "Interest rate % (optional)";
      if (apyHint) {
        apyHint.textContent = "";
      }
    }

    const empWrap = document.getElementById("acct-add-employer-plan-wrap");
    const empChk = document.getElementById("acct-add-is-employer-plan");
    const mortWrap = document.getElementById("acct-add-deductible-mortgage-wrap");
    const mortChk = document.getElementById("acct-add-is-deductible-mortgage");
    const isLoanType = tVal === "loan";
    if (mortWrap) {
      mortWrap.hidden = !isLoanType;
    }
    if (!isLoanType && mortChk) {
      mortChk.checked = false;
    }
    const inhSection = document.getElementById("acct-inherited-section");
    const inhChk = document.getElementById("acct-add-is-inherited");
    const inhWrap = document.getElementById("acct-inherited-fields-wrap");
    const ruleSel = document.getElementById("acct-add-inherited-rule");
    const ruleHint = document.getElementById("acct-inherited-rule-hint");
    const finalYrWrap = document.getElementById("acct-add-inherited-final-year-wrap");
    const finalYrInp = document.getElementById("acct-add-inherited-final-year");
    const finalYrHint = document.getElementById("acct-inherited-final-year-hint");
    const deathYrWrap = document.getElementById("acct-add-inherited-death-year-wrap");
    const deathYrInp = document.getElementById("acct-add-inherited-death-year");
    const deathYrHint = document.getElementById("acct-inherited-death-year-hint");
    const divWrap = document.getElementById("acct-add-inherited-divisor-wrap");
    const recalcWrap = document.getElementById("acct-add-inherited-recalc-wrap");
    const recalcChk = document.getElementById("acct-add-inherited-recalc-spouse");

    const isInheritable = INHERITABLE_ACCOUNT_TYPES.has(tVal);
    if (inhSection) {
      inhSection.hidden = !isInheritable;
    }
    if (!isInheritable) {
      if (inhChk) {
        inhChk.checked = false;
        inhChk.setAttribute("aria-expanded", "false");
      }
      if (inhWrap) inhWrap.hidden = true;
      if (empWrap) empWrap.hidden = true;
      if (empChk) empChk.checked = false;
      return;
    }

    if (ruleSel) {
      const annualOpt = ruleSel.querySelector('option[value="ten_year_annual_rmd"]');
      const isRoth = tVal === "roth";
      if (annualOpt) {
        annualOpt.hidden = isRoth;
        annualOpt.disabled = isRoth;
      }
      if (isRoth && ruleSel.value === "ten_year_annual_rmd") {
        ruleSel.value = "ten_year_no_annual";
      } else if (
        tVal === "traditional" &&
        !S.INHERITED_RULE_MANUALLY_SET &&
        ruleSel.value === "ten_year_no_annual"
      ) {
        ruleSel.value = "ten_year_annual_rmd";
      }
    }

    const isInherited = Boolean(inhChk && inhChk.checked);
    if (inhChk) {
      inhChk.setAttribute("aria-expanded", isInherited ? "true" : "false");
    }
    const canBeEmployerPlan = (tVal === "traditional" || tVal === "roth") && !isInherited;
    if (empWrap) {
      empWrap.hidden = !canBeEmployerPlan;
    }
    if (!canBeEmployerPlan && empChk) {
      empChk.checked = false;
    }
    if (inhWrap) {
      inhWrap.hidden = !isInherited;
    }
    if (!isInherited) return;

    const fallbackRule = tVal === "roth" ? "ten_year_no_annual" : "ten_year_annual_rmd";
    const rule = String(ruleSel?.value || fallbackRule).toLowerCase();
    const isStretch = rule === "lifetime_stretch";
    const needsAnnualRmd = rule === "ten_year_annual_rmd" || isStretch;
    if (finalYrWrap) finalYrWrap.hidden = isStretch;
    if (deathYrWrap) deathYrWrap.hidden = false;
    if (divWrap) divWrap.hidden = !needsAnnualRmd;
    if (recalcWrap) recalcWrap.hidden = !isStretch;
    if (!isStretch && recalcChk) recalcChk.checked = false;

    if (deathYrHint) {
      deathYrHint.textContent = needsAnnualRmd
        ? isStretch
          ? "Sets annual IRS Table I factor."
          : "Sets 10-year deadline & annual IRS Table I factor."
        : "Optional reference for 10-year deadline ($0 annual RMD in years 1–9).";
    }
    if (ruleHint) {
      if (tVal === "traditional" && rule === "ten_year_no_annual") {
        ruleHint.textContent =
          "No annual RMD in years 1–9 — choose 'annual RMD required' if the original owner had reached RMD age.";
      } else if (rule === "ten_year_annual_rmd") {
        ruleHint.textContent =
          "Annual IRS Table I minimum in years 1–9 + full payout in Year 10 (ⓘ compares all 3 rules).";
      } else {
        ruleHint.textContent = "Click ⓘ above to compare the 3 IRS rules.";
      }
    }

    const [inhMinYr, inhMaxYr] = WC.bounds.range("inherited_year");
    const dyNum = Number(deathYrInp?.value || "");
    if (finalYrHint && !isStretch) {
      if (Number.isInteger(dyNum) && dyNum >= inhMinYr && dyNum <= inhMaxYr) {
        const sugFy = dyNum + 10;
        finalYrHint.textContent = `Calculated 10-yr deadline: ${sugFy} (death + 10; $0 by Dec 31).`;
        if (finalYrInp && !finalYrInp.value) {
          finalYrInp.placeholder = String(sugFy);
          if (!S.INHERITED_FINAL_YEAR_MANUALLY_SET && dyNum <= inhMaxYr - 10) {
            finalYrInp.value = String(sugFy);
          }
        }
      } else {
        finalYrHint.textContent = "Usually death year + 10 ($0 by Dec 31).";
      }
    }
  }

  function populateTransferAccountOptions(
    excludeAccountId,
    selectedCounterpartId = "",
    { isHistoricalEdit } = {}
  ) {
    const effIsEdit =
      isHistoricalEdit !== undefined
        ? Boolean(isHistoricalEdit)
        : Boolean((document.getElementById("tx-edit-id")?.value || "").trim());
    const origXferId = String(S.EDIT_TX_ORIGINAL_TRANSFER_ACCOUNT_ID || "").trim();
    WC.ui.applyDialogAccountSelect("tx-add-transfer-account", "tx-add-transfer-account", {
      excludeAccountId,
      selectedAccountId: selectedCounterpartId ? String(selectedCounterpartId) : "",
      isHistoricalEdit: effIsEdit,
      preservedAccountIds: effIsEdit && origXferId ? [origXferId] : undefined,
    });
  }

  function resolveTxDialogAccountContext() {
    const accounts = WC.state.payload?.widgets?.account_registers?.accounts || [];
    const acctId = Number(document.getElementById("tx-add-account")?.value || 0);
    const xferId = Number(document.getElementById("tx-add-transfer-account")?.value || 0);
    const txType = String(document.getElementById("tx-add-type")?.value || "cash_out");
    const acct = accounts.find((a) => Number(a.id) === acctId);
    if (!acct) return null;
    const xferAcct = xferId ? accounts.find((a) => Number(a.id) === xferId) : null;
    return {
      accountType: acct.account_type,
      isInherited: Boolean(acct.is_inherited),
      isEmployerPlan: Boolean(acct.is_employer_plan),
      txType,
      transferAccountType: xferAcct?.account_type || "",
      transferIsInherited: Boolean(xferAcct?.is_inherited),
      transferIsEmployerPlan: Boolean(xferAcct?.is_employer_plan),
    };
  }

  function syncTxDialogCategoryOptions(ensureCategory = "") {
    const sel = document.getElementById("tx-add-category");
    if (!sel) return;
    const prevVal = String(sel.value || "essential").trim().toLowerCase() || "essential";
    const ensureRaw = String(ensureCategory || "").trim().toLowerCase();
    const targetVal = ensureRaw || prevVal;
    const accountContext = resolveTxDialogAccountContext();
    sel.innerHTML = WC.domain.renderGroupedCategoryOptionsHtml({
      selectedCategory: targetVal,
      includeSystemCategories: true,
      ensureCategory: ensureRaw,
      accountContext,
    });
    const hasOpt = (v) => Array.from(sel.querySelectorAll("option")).some((o) => o.value === v);
    if (ensureRaw && hasOpt(ensureRaw)) {
      sel.value = ensureRaw;
    } else if (prevVal && hasOpt(prevVal)) {
      sel.value = prevVal;
    }
    const filterEl = document.getElementById("tx-add-category-filter");
    if (filterEl) {
      WC.ui.syncCategorySelectFilterSnapshot(sel, filterEl);
      WC.ui.bindCategorySelectFilter(filterEl, sel);
    }
  }

  function syncAllDialogAccountSelects() {
    WC.ui.syncDialogAccountSelects();
    syncAddAccountDialogFields();
    syncTxDialogCategoryOptions();
    A.populatePayeeDatalist();
  }

  function syncTxTypeOptionsForAccount(accountId, { preserveSecurityIfEditing = false } = {}) {
        const typeSel = document.getElementById("tx-add-type");
        const invGroup = document.getElementById("tx-type-investment-group");
        if (!typeSel) return;

        const accounts = WC.state.payload?.widgets?.account_registers?.accounts || [];
        const acct = accounts.find((a) => Number(a.id) === Number(accountId));
        const acctType = String(acct?.account_type || "").toLowerCase();
        const isInvAcct = acct ? INVESTMENT_ACCOUNT_TYPES.has(acctType) : true;
        const isEditing = Boolean((document.getElementById("tx-edit-id")?.value || "").trim());
        const curType = String(typeSel.value || "cash_out");
        const isSameOrigEditAcct =
          isEditing &&
          Boolean(S.EDIT_TX_ORIGINAL_ACCOUNT_ID) &&
          Number(accountId) === Number(S.EDIT_TX_ORIGINAL_ACCOUNT_ID);
        const allowSec =
          isInvAcct ||
          (preserveSecurityIfEditing && isSameOrigEditAcct && SECURITY_TX_TYPES.has(curType));

        if (invGroup) {
          invGroup.hidden = !allowSec;
          invGroup.disabled = !allowSec;
          invGroup.querySelectorAll("option").forEach((opt) => {
            opt.hidden = !allowSec;
            opt.disabled = !allowSec;
          });
        } else {
          typeSel.querySelectorAll("option").forEach((opt) => {
            if (SECURITY_TX_TYPES.has(opt.value)) {
              opt.hidden = !allowSec;
              opt.disabled = !allowSec;
            }
          });
        }

        if (!allowSec && SECURITY_TX_TYPES.has(curType)) {
          S.STASHED_SECURITY_TX_TYPE = curType;
          typeSel.value = "cash_out";
        } else if (
          allowSec &&
          S.STASHED_SECURITY_TX_TYPE &&
          SECURITY_TX_TYPES.has(S.STASHED_SECURITY_TX_TYPE) &&
          !SECURITY_TX_TYPES.has(curType)
        ) {
          typeSel.value = S.STASHED_SECURITY_TX_TYPE;
          S.STASHED_SECURITY_TX_TYPE = "";
        }
      }

  // -------------------------------------------------------------------------
  // Split Transactions Editor
  // -------------------------------------------------------------------------
  function buildSplitTargetOptionsHtml(
    excludeAccountId,
    selectedTarget = "cat:essential",
    { isHistoricalEdit } = {}
  ) {
        const selStr = String(selectedTarget || "cat:essential");
        const isCatTarget = selStr.toLowerCase().startsWith("cat:");
        const rawCatKey = isCatTarget ? selStr.slice(4).trim().toLowerCase() : "";
        const accounts = WC.state.payload?.widgets?.account_registers?.accounts || [];
        const acct = accounts.find((a) => Number(a.id) === Number(excludeAccountId));
        const catGroupHtml = WC.domain.renderGroupedCategoryOptionsHtml({
          selectedCategory: isCatTarget ? selStr.toLowerCase() : "",
          includeSystemCategories: false,
          ensureCategory: rawCatKey,
          valuePrefix: "cat:",
          accountContext: acct
            ? {
                accountType: acct.account_type,
                isInherited: Boolean(acct.is_inherited),
                isEmployerPlan: Boolean(acct.is_employer_plan),
              }
            : null,
        });

        const effIsEdit =
          isHistoricalEdit !== undefined
            ? Boolean(isHistoricalEdit)
            : Boolean((document.getElementById("tx-edit-id")?.value || "").trim());
        const xferResolved = WC.ui.resolveDialogAccountSelect("tx-split-transfer-target", {
          excludeAccountId,
          selectedAccountId: !isCatTarget && selStr.startsWith("xfer:") ? selStr : "",
          isHistoricalEdit: effIsEdit,
        });
        return catGroupHtml + xferResolved.html;
      }

  function computeTxDialogEffectiveParentCents() {
        const txType = String(document.getElementById("tx-add-type")?.value || "cash_out");
        const rawStr = String(document.getElementById("tx-add-amount")?.value ?? "").trim();
        const rawNum = rawStr === "" ? 0 : Number(rawStr);
        const rawCents = Number.isFinite(rawNum) ? Math.round(rawNum * 100) : 0;
        if (txType === "cash_out") {
          return rawCents !== 0 ? -Math.abs(rawCents) : 0;
        }
        if (txType === "cash_in") {
          return Math.abs(rawCents);
        }
        return rawCents;
      }

  function formatSignedCentsExact(cents) {
        const absDollars = (Math.abs(cents) / 100).toLocaleString("en-US", {
          minimumFractionDigits: 2,
          maximumFractionDigits: 2,
        });
        if (cents === 0) return "$0.00";
        return (cents < 0 ? "-$" : "$") + absDollars;
      }

  function syncTxFormSaveButtonState(splitStatus = null) {
        const submitBtn = document.getElementById("btn-submit-tx-dialog");
        if (!submitBtn) return;
        const typeSel = document.getElementById("tx-add-type");
        const txType = String(typeSel?.value || "cash_out");
        const isSecurity = SECURITY_TX_TYPES.has(txType);
        const dateRaw = String(document.getElementById("tx-add-date")?.value ?? "").trim();
        const dateOk = /^\d{4}-\d{2}-\d{2}$/.test(dateRaw);
        const purchaseYear = dateOk ? Number(dateRaw.slice(0, 4)) : NaN;

        const capexPanel = document.getElementById("tx-capex-fields-panel");
        const isCapexActive = Boolean(capexPanel && !capexPanel.hidden);
        const endYearInp = document.getElementById("tx-capex-end-year");
        const [minCapexYr] = WC.bounds.range("capex_year");
        if (endYearInp && Number.isFinite(purchaseYear)) {
          endYearInp.setAttribute("min", String(Math.max(minCapexYr, purchaseYear)));
        }

        let primaryFieldsOk = true;
        if (isSecurity) {
          const tickerVal = String(document.getElementById("tx-add-ticker")?.value || "").trim();
          const sharesRaw = String(document.getElementById("tx-add-shares")?.value ?? "").trim();
          const sharesNum = Number(sharesRaw);
          const priceWrap = document.getElementById("tx-price-field-wrap");
          const priceRaw = String(document.getElementById("tx-add-price")?.value ?? "0").trim();
          const priceNum = Number(priceRaw);
          const sharesOk =
            sharesRaw !== "" &&
            Number.isFinite(sharesNum) &&
            (txType === "stock_split" ? sharesNum !== 0 : sharesNum > 0);
          const priceOk =
            Boolean(priceWrap?.hidden) ||
            (priceRaw !== "" && Number.isFinite(priceNum) && priceNum >= 0);
          primaryFieldsOk = tickerVal.length > 0 && sharesOk && priceOk;
        } else {
          const amtRaw = String(document.getElementById("tx-add-amount")?.value ?? "").trim();
          const amtNum = Number(amtRaw);
          const allowsZeroCash =
            !isCapexActive && (txType === "opening_cash" || txType === "balance_adjustment");
          primaryFieldsOk =
            amtRaw !== "" &&
            Number.isFinite(amtNum) &&
            (allowsZeroCash || Math.abs(amtNum) >= 0.005);
        }

        let capexOk = true;
        if (isCapexActive) {
          const recRaw = String(document.getElementById("tx-add-recurrence")?.value ?? "0").trim();
          const endWrap = document.getElementById("tx-capex-end-year-wrap");
          const endVisible = Boolean(endWrap && !endWrap.hidden);
          const endRaw = endVisible ? String(endYearInp?.value ?? "").trim() : "";
          const capChkRes = validateCapexScheduleFields({
            recurrenceRaw: recRaw,
            endYearRaw: endRaw,
            purchaseYear: Number.isFinite(purchaseYear) ? purchaseYear : 0,
          });
          capexOk = recRaw !== "" && Boolean(capChkRes.ok);
        }

        const splitOk = splitStatus
          ? !splitStatus.isSplitActive || Boolean(splitStatus.isBalanced)
          : true;

        submitBtn.disabled = !(dateOk && primaryFieldsOk && capexOk && splitOk);
      }

  function updateTxSplitEditorStatus() {
        const typeSel = document.getElementById("tx-add-type");
        const txType = String(typeSel?.value || "cash_out");
        const canSplit =
          !SECURITY_TX_TYPES.has(txType) && (txType === "cash_out" || txType === "cash_in");
        const splitChk = document.getElementById("tx-is-split-toggle");
        const isSplitActive = canSplit && Boolean(splitChk?.checked);
        const badgeEl = document.getElementById("tx-splits-remaining-badge");

        if (!isSplitActive) {
          const res = {
            isSplitActive: false,
            isBalanced: true,
            remainingCents: 0,
            effectiveParentCents: 0,
          };
          syncTxFormSaveButtonState(res);
          return res;
        }

        const effectiveParentCents = computeTxDialogEffectiveParentCents();
        let allocatedCents = 0;
        let allLinesValidNonZero = S.DRAFT_TX_SPLITS.length >= 2;
        let hasExplicitZeroRow = false;
        S.DRAFT_TX_SPLITS.forEach((s) => {
          const sStr = String(s.amount ?? "").trim();
          const sNum = Number(sStr);
          if (sStr === "" || !Number.isFinite(sNum)) {
            allLinesValidNonZero = false;
            return;
          }
          const sCents = Math.round(sNum * 100);
          if (sCents === 0) {
            allLinesValidNonZero = false;
            hasExplicitZeroRow = true;
          }
          allocatedCents += sCents;
        });

        const remainingCents = effectiveParentCents - allocatedCents;
        const isBalanced =
          S.DRAFT_TX_SPLITS.length >= 2 && allLinesValidNonZero && remainingCents === 0;

        const txFormEl = document.querySelector("#transaction-add-dialog form");
        if (txFormEl) {
          if (hasExplicitZeroRow && S.DRAFT_TX_SPLITS.length >= 2) {
            showFormError(
              txFormEl,
              "Every split line must have a non-zero dollar amount — enter an amount or remove the $0.00 row."
            );
            txFormEl.setAttribute("data-auto-split-zero-err", "1");
          } else if (txFormEl.getAttribute("data-auto-split-zero-err") === "1") {
            showFormError(txFormEl, "");
            txFormEl.removeAttribute("data-auto-split-zero-err");
          }
        }

        if (badgeEl) {
          if (S.DRAFT_TX_SPLITS.length < 2) {
            badgeEl.textContent = `Remaining unallocated: ${formatSignedCentsExact(
              remainingCents
            )} (add at least 2 lines)`;
            badgeEl.className = "badge-amber";
          } else if (!allLinesValidNonZero && remainingCents === 0) {
            badgeEl.textContent = "Remaining unallocated: $0.00 (every line needs a non-zero $)";
            badgeEl.className = "badge-amber";
          } else {
            badgeEl.textContent = `Remaining unallocated: ${formatSignedCentsExact(remainingCents)}`;
            badgeEl.className = remainingCents === 0 ? "badge-green" : "badge-amber";
          }
        }
        const res = {
          isSplitActive: true,
          isBalanced,
          hasExplicitZeroRow,
          remainingCents,
          effectiveParentCents,
        };
        syncTxFormSaveButtonState(res);
        return res;
      }

  function renderTxSplitEditorRows() {
        const container = document.getElementById("tx-splits-rows");
        if (!container) return;
        const currentAcctId = Number(document.getElementById("tx-add-account")?.value || 0);
        container.innerHTML = S.DRAFT_TX_SPLITS.map(
          (s, idx) => `
      <div class="tx-split-row" data-tx-split-row="${idx}">
        <div class="tx-split-target-cell cat-combobox-wrap">
          <input
            type="text"
            class="cat-combobox-input"
            data-single-cat-combobox="true"
            data-split-field="target_filter"
            data-split-idx="${idx}"
            placeholder="Search category or transfer…"
            autocorrect="off"
            autocapitalize="none"
            spellcheck="false"
            aria-label="Split line ${idx + 1} category or transfer"
          >
          <span class="cat-combobox-chevron" aria-hidden="true">▾</span>
          <select
            class="sr-only"
            tabindex="-1"
            data-split-field="target"
            data-split-idx="${idx}"
            aria-label="Selected split line ${idx + 1} category or transfer"
          >${buildSplitTargetOptionsHtml(currentAcctId, s.target || "cat:essential")}</select>
        </div>
        <input
          type="text"
          ${WC.bounds.attrs("tx_memo")}
          data-split-field="memo"
          data-split-idx="${idx}"
          value="${escapeHtml(s.memo || "")}"
          placeholder="Split memo (optional)"
          aria-label="Split line ${idx + 1} memo"
        >
        <input
          type="number"
          ${WC.bounds.attrs("model_monetary_signed")}
          data-split-field="amount"
          data-split-idx="${idx}"
          value="${escapeHtml(s.amount ?? "")}"
          placeholder="-50.00"
          aria-label="Split line ${idx + 1} amount"
        >
        <button
          type="button"
          class="btn btn-sm"
          data-remove-tx-split="${idx}"
          aria-label="Remove split line ${idx + 1}"
        >✕</button>
      </div>`
        ).join("");
        container.querySelectorAll(".tx-split-row").forEach((rowEl) => {
          const fInp = rowEl.querySelector('input[data-split-field="target_filter"]');
          const tSel = rowEl.querySelector('select[data-split-field="target"]');
          if (fInp && tSel) {
            WC.ui.syncCategorySelectFilterSnapshot(tSel, fInp);
            WC.ui.bindCategorySelectFilter(fInp, tSel);
          }
        });
        updateTxSplitEditorStatus();
      }

  function setTxCashDirection(nextDir) {
        if (nextDir !== "cash_out" && nextDir !== "cash_in") return;
        const typeSel = document.getElementById("tx-add-type");
        if (typeSel) {
          typeSel.value = nextDir;
        }
        const isEditing = Boolean((document.getElementById("tx-edit-id")?.value || "").trim());
        const catSel = document.getElementById("tx-add-category");
        if (catSel && !isEditing && !S.TX_DIALOG_CATEGORY_MANUALLY_SET) {
          const curCat = String(catSel.value || "").toLowerCase();
          if (nextDir === "cash_in" && curCat === "essential") {
            catSel.value = "other_inflow";
            WC.ui.syncCategorySelectFilterSnapshot(
              catSel,
              document.getElementById("tx-add-category-filter")
            );
          } else if (nextDir === "cash_out" && curCat === "other_inflow") {
            catSel.value = "essential";
            WC.ui.syncCategorySelectFilterSnapshot(
              catSel,
              document.getElementById("tx-add-category-filter")
            );
          }
        }
        const amtInp = document.getElementById("tx-add-amount");
        if (amtInp) {
          const rawAmt = String(amtInp.value ?? "").trim();
          if (/^[+-]/.test(rawAmt)) {
            amtInp.value = rawAmt.replace(/^[+-]+\s*/, "");
          }
        }
        syncTxDialogDynamicFields();
      }

  function syncTxDialogDynamicFields() {
        const typeSel = document.getElementById("tx-add-type");
        if (!typeSel) return;
        const txType = String(typeSel.value || "cash_out");
        const isSecurity = SECURITY_TX_TYPES.has(txType);
        const isTransfer = txType === "transfer";
        const canSplit = !isSecurity && (txType === "cash_out" || txType === "cash_in");
        const isEditing = Boolean((document.getElementById("tx-edit-id")?.value || "").trim());

        const descAmountRow = document.getElementById("tx-desc-amount-row");
        const cashWrap = document.getElementById("tx-cash-fields");
        const dirToggle = document.getElementById("tx-cash-direction-toggle");
        const dirOutBtn = document.getElementById("btn-tx-dir-out");
        const dirInBtn = document.getElementById("btn-tx-dir-in");
        const transferWrap = document.getElementById("tx-transfer-fields");
        const secWrap = document.getElementById("tx-security-fields");
        const priceWrap = document.getElementById("tx-price-field-wrap");
        const feeWrap = document.getElementById("tx-fee-field-wrap");
        const basisWrap = document.getElementById("tx-basis-field-wrap");
        const catWrap = document.getElementById("tx-category-field-wrap");
        const splitToggleWrap = document.getElementById("tx-split-toggle-wrap");
        const splitChk = document.getElementById("tx-is-split-toggle");
        const splitEditor = document.getElementById("tx-splits-editor");
        const capexToggleWrap = document.getElementById("tx-capex-toggle-wrap");
        const capexChk = document.getElementById("tx-is-capex-toggle");
        const capexPanel = document.getElementById("tx-capex-fields-panel");
        const amtHint = document.getElementById("tx-add-amount-hint");
        const acctSel = document.getElementById("tx-add-account");

        if (!canSplit && splitChk) {
          splitChk.checked = false;
        }
        const isSplitActive = canSplit && Boolean(splitChk?.checked);

        if (acctSel) acctSel.disabled = Boolean(isEditing && S.EDIT_TX_IS_SPLIT_MIRROR);
        if (cashWrap) cashWrap.hidden = isSecurity;
        const showDirToggle = txType === "cash_out" || txType === "cash_in";
        if (dirToggle) dirToggle.hidden = !showDirToggle;
        if (dirOutBtn) {
          const outActive = txType === "cash_out";
          dirOutBtn.classList.toggle("is-active", outActive);
          dirOutBtn.setAttribute("aria-pressed", outActive ? "true" : "false");
        }
        if (dirInBtn) {
          const inActive = txType === "cash_in";
          dirInBtn.classList.toggle("is-active", inActive);
          dirInBtn.setAttribute("aria-pressed", inActive ? "true" : "false");
        }
        if (descAmountRow) descAmountRow.classList.toggle("is-description-only", isSecurity);
        if (transferWrap) transferWrap.hidden = !isTransfer;
        if (secWrap) secWrap.hidden = !isSecurity;
        if (splitToggleWrap) splitToggleWrap.hidden = !canSplit;
        if (splitChk) splitChk.setAttribute("aria-expanded", isSplitActive ? "true" : "false");
        if (splitEditor) splitEditor.hidden = !isSplitActive;
        if (catWrap) catWrap.hidden = isSplitActive;

        const canTrackCapex = !isSplitActive && (txType === "cash_out" || txType === "cash_in");
        if (!canTrackCapex && capexChk) {
          capexChk.checked = false;
        }
        const isCapexActive = canTrackCapex && Boolean(capexChk?.checked);
        if (capexToggleWrap) capexToggleWrap.hidden = !canTrackCapex;
        if (capexChk) capexChk.setAttribute("aria-expanded", isCapexActive ? "true" : "false");
        if (capexPanel) capexPanel.hidden = !isCapexActive;
        const txCapexFundWrap = document.getElementById("tx-capex-funding-account-wrap");
        const txCapexEndYearWrap = document.getElementById("tx-capex-end-year-wrap");
        const recYrsVal = Number(document.getElementById("tx-add-recurrence")?.value || 0);
        const isRepeatingCapex = isCapexActive && Number.isFinite(recYrsVal) && recYrsVal >= 1;
        if (txCapexFundWrap) {
          txCapexFundWrap.hidden = !isRepeatingCapex;
        }
        if (txCapexEndYearWrap) {
          txCapexEndYearWrap.hidden = !isRepeatingCapex;
        }

        if (priceWrap) {
          priceWrap.hidden = !isSecurity || txType === "stock_split" || txType === "shares_out";
        }
        if (feeWrap) {
          feeWrap.hidden =
            !isSecurity || txType === "stock_split" || txType === "shares_in" || txType === "shares_out";
        }
        if (basisWrap) {
          basisWrap.hidden = txType !== "shares_in";
        }
        if (amtHint) {
          if (txType === "cash_out") {
            amtHint.textContent =
              "Reduces cash (charge or payment). Press + or click + Credit for money in.";
          } else if (txType === "cash_in") {
            amtHint.textContent =
              "Adds cash (credit, refund, or deposit). Press - or click − Charge for money out.";
          } else if (txType === "transfer") {
            const xferAcctVal = String(
              document.getElementById("tx-add-transfer-account")?.value || ""
            ).trim();
            amtHint.textContent =
              xferAcctVal === ""
                ? "External transfer: enter a negative amount for money sent outside Ebenezer Money or positive for money received."
                : "Use negative (-500) for money leaving this account, or positive (500) for money arriving.";
          } else {
            amtHint.textContent = "Enter the cash amount for this balance entry.";
          }
        }
        updateTxSplitEditorStatus();
      }

    function openEditTransactionModalById(txId) {
        const tx = A.findTransactionById(txId);
        if (!tx) return;
        const absSh = Math.abs(Number(tx.shares_delta || 0));
        const txType = tx.tx_type || "cash_out";
        const isSplit = Boolean(tx.is_split) && Array.isArray(tx.splits) && tx.splits.length >= 2;
        const capexItems = WC.state.payload?.widgets?.capex_register?.items || [];
        const linkedCapex =
          capexItems.find((it) => Number(it?.linked_transaction_id) === Number(tx.id)) || null;
        const isLegacyCapexCat =
          !isSplit && String(tx.category || "").trim().toLowerCase() === "capex";
        openAppDialog("transaction-add-dialog", {
          edit_tx_id: String(tx.id),
          expected_version: String(tx.version || 1),
          edit_was_split: isSplit ? "true" : "",
          edit_had_capex_link: linkedCapex ? "true" : "",
          edit_is_split_mirror: tx.is_split_mirror_leg ? "true" : "",
          is_split: isSplit,
          splits: isSplit ? tx.splits : [],
          account_id: String(tx.account_id),
          tx_type: txType,
          posted_date: tx.posted_date,
          payee: tx.payee || "",
          amount: String(
            txType === "cash_out" || txType === "cash_in"
              ? Math.abs(Number(tx.amount ?? 0))
              : SECURITY_TX_TYPES.has(txType)
                ? (Math.abs(Number(tx.amount ?? 0)) > 0 ? Math.abs(Number(tx.amount ?? 0)) : "")
                : (tx.amount ?? 0)
          ),
          transfer_account_id: tx.transfer_account_id ? String(tx.transfer_account_id) : "",
          ticker: tx.ticker || "",
          asset_class: tx.asset_class && tx.asset_class !== "cash" ? tx.asset_class : "",
          shares_delta: absSh > 0 ? String(txType === "stock_split" ? tx.shares_delta : absSh) : "",
          price_per_share: String(tx.price_per_share ?? 0),
          fee: String(tx.fee ?? 0),
          cost_basis_delta: tx.cost_basis_delta ? String(tx.cost_basis_delta) : "",
          category: isSplit ? "essential" : tx.category || "essential",
          memo: tx.memo || "",
          is_capex_linked: Boolean(linkedCapex || isLegacyCapexCat),
          capex_name: linkedCapex ? String(linkedCapex.name || "") : "",
          recurrence_years: linkedCapex ? String(linkedCapex.recurrence_years ?? 0) : "0",
          capex_ongoing_delta: linkedCapex ? String(linkedCapex.ongoing_annual_spend_delta ?? 0) : "0",
          capex_end_year: (() => {
            if (!linkedCapex) return "";
            if (
              linkedCapex.end_year !== null &&
              linkedCapex.end_year !== undefined &&
              String(linkedCapex.end_year).trim() !== ""
            ) {
              return String(linkedCapex.end_year);
            }
            if (
              linkedCapex.max_cycles !== null &&
              linkedCapex.max_cycles !== undefined &&
              Number(linkedCapex.recurrence_years || 0) >= 1
            ) {
              const pYr =
                Number(String(tx.posted_date || linkedCapex.target_date || "").slice(0, 4)) ||
                Number(linkedCapex.start_year || 0);
              return computeImpliedEndYearFromLegacyMaxCycles(
                linkedCapex.origin_type || "register_linked",
                pYr,
                linkedCapex.recurrence_years,
                linkedCapex.max_cycles
              );
            }
            return "";
          })(),
          capex_funding_account_id:
            linkedCapex &&
            linkedCapex.funding_account_id !== null &&
            linkedCapex.funding_account_id !== undefined
              ? String(linkedCapex.funding_account_id)
              : "",
          capex_notes: linkedCapex ? String(linkedCapex.notes || "") : "",
          reconciled: Boolean(tx.reconciled),
        });
      }

  function registerTxAndAccountDialogs() {
        WC.registerDialogDefaults("account-add-dialog", {
          edit_account_id: "",
          expected_version: "",
          name: "",
          account_type: "checking",
          owner: "person_1",
          portfolio_id: "primary",
          institution: "",
          apy_percent: "0",
          notes: "",
          is_closed: false,
          is_employer_plan: false,
          is_deductible_mortgage: false,
          is_inherited: false,
          inherited_rule: "ten_year_annual_rmd",
          inherited_final_year: "",
          inherited_death_year: "",
          inherited_recalc_spouse: false,
          inherited_initial_divisor: "",
        });

        WC.registerDialogDefaults("transaction-add-dialog", {
          edit_tx_id: "",
          expected_version: "",
          edit_was_split: "",
          is_split: false,
          is_capex_linked: false,
          tx_type: "cash_out",
          posted_date: () => todayIsoLocal(),
          payee: "",
          amount: "",
          transfer_account_id: "",
          ticker: "",
          asset_class: "",
          shares_delta: "",
          price_per_share: "0",
          fee: "0",
          cost_basis_delta: "",
          category: "essential",
          capex_name: "",
          recurrence_years: "0",
          capex_ongoing_delta: "0",
          capex_end_year: "",
          capex_funding_account_id: "",
          capex_notes: "",
          memo: "",
          reconciled: false,
        });

        WC.registerDialogHook("account-add-dialog", {
          beforeOverrides() {
            S.INHERITED_RULE_MANUALLY_SET = false;
            S.INHERITED_FINAL_YEAR_MANUALLY_SET = false;
            A.syncPortfoliosFromPayload(WC.state.payload);
            populateAccountDialogPortfolios();
          },
          afterOverrides(dialog, overrides) {
            const inhChk = document.getElementById("acct-add-is-inherited");
            const empChk = document.getElementById("acct-add-is-employer-plan");
            const mortChk = document.getElementById("acct-add-is-deductible-mortgage");
            const ruleSel = document.getElementById("acct-add-inherited-rule");
            const typeEl = dialog.querySelector('[name="account_type"]');
            const tVal = String(typeEl?.value || overrides.account_type || "checking").toLowerCase();
            if (inhChk && overrides.is_inherited !== undefined) {
              inhChk.checked = Boolean(overrides.is_inherited);
            }
            if (empChk) {
              empChk.checked = Boolean(overrides.is_employer_plan);
            }
            if (mortChk) {
              mortChk.checked = tVal === "loan" && Boolean(overrides.is_deductible_mortgage);
            }
            const ovRule = String(overrides.inherited_rule || "").toLowerCase();
            const hasSavedRule = Boolean(
              overrides.is_inherited && ovRule && ovRule !== "none"
            );
            S.INHERITED_RULE_MANUALLY_SET = hasSavedRule;
            S.INHERITED_FINAL_YEAR_MANUALLY_SET = Boolean(
              String(overrides.inherited_final_year ?? "").trim()
            );
            if (ruleSel) {
              const defaultRuleForType =
                tVal === "roth" ? "ten_year_no_annual" : "ten_year_annual_rmd";
              ruleSel.value = hasSavedRule ? ovRule : defaultRuleForType;
            }
            syncAddAccountDialogFields();
            const ownerEl = dialog.querySelector('[name="owner"]');
            if (overrides.owner && ownerEl) {
              ownerEl.value =
                INDIVIDUAL_ONLY_ACCOUNT_TYPES.has(tVal) && overrides.owner === "joint"
                  ? "person_1"
                  : String(overrides.owner);
            }
            const portWrap = document.getElementById("acct-add-portfolio-wrap");
            const portSel = document.getElementById("acct-add-portfolio");
            const isInv = INVESTMENT_ACCOUNT_TYPES.has(tVal);
            if (portWrap) portWrap.hidden = !isInv;
            if (portSel && isInv) {
              populateAccountDialogPortfolios(overrides.portfolio_id || "primary");
            }
            const editingAcct = Boolean(overrides.edit_account_id);
            const acctTitleEl = document.getElementById("account-add-dialog-title");
            const acctSubmitEl = document.getElementById("btn-submit-account-dialog");
            const delBtn = document.getElementById("btn-delete-account-from-dialog");
            const openSetupBtn = document.getElementById("btn-open-opening-setup-from-acct");
            if (acctTitleEl) acctTitleEl.textContent = editingAcct ? "Edit account" : "Add an account";
            if (acctSubmitEl) acctSubmitEl.textContent = editingAcct ? "Save changes" : "Add account";
            if (delBtn) delBtn.hidden = !editingAcct;
            if (openSetupBtn) openSetupBtn.hidden = !editingAcct;
          },
        });

        WC.registerDialogHook("transaction-add-dialog", {
          beforeOverrides(dialog, overrides) {
            const editing = Boolean(overrides && overrides.edit_tx_id);
            S.TX_DIALOG_CATEGORY_MANUALLY_SET = Boolean(overrides && (overrides.edit_tx_id || overrides.category));
            S.TX_DIALOG_RECONCILED_MANUALLY_SET = false;
            S.STASHED_SECURITY_TX_TYPE = "";
            S.EDIT_TX_HAD_CAPEX_LINK = Boolean(overrides && overrides.edit_had_capex_link === "true");
            S.EDIT_TX_IS_SPLIT_MIRROR = Boolean(
              editing && (overrides.edit_is_split_mirror === "true" || overrides.edit_is_split_mirror === true)
            );
            S.EDIT_TX_ORIGINAL_ACCOUNT_ID = editing && overrides.account_id ? String(overrides.account_id) : "";
            S.EDIT_TX_ORIGINAL_TRANSFER_ACCOUNT_ID =
              editing && overrides.transfer_account_id ? String(overrides.transfer_account_id) : "";
            S.EDIT_TX_ORIGINAL_RECONCILED = Boolean(editing && overrides.reconciled);
            A.populatePayeeDatalist();
            syncTxDialogCategoryOptions(overrides.category || "");
            const acctSelInDlg = dialog.querySelector('select[name="account_id"]');
            const activeAcctVal =
              acctSelInDlg?.value ||
              overrides.account_id ||
              String(S.ACTIVE_TARGET_ACCOUNT_ID || "");
            populateTransferAccountOptions(
              Number(activeAcctVal || 0),
              overrides.transfer_account_id || "",
              { isHistoricalEdit: editing }
            );
            const txCapexFundSel = document.getElementById("tx-capex-funding-account");
            if (txCapexFundSel) {
              WC.ui.applyDialogAccountSelect(txCapexFundSel, "tx-capex-funding-account", {
                selectedAccountId: String(overrides.capex_funding_account_id || ""),
              });
            }
            const titleEl = document.getElementById("transaction-add-dialog-title");
            const submitEl = document.getElementById("btn-submit-tx-dialog");
            const delBtn = document.getElementById("btn-delete-tx-from-dialog");
            if (titleEl) titleEl.textContent = editing ? "Edit register entry" : "Add register entry";
            if (submitEl) submitEl.textContent = editing ? "Save changes" : "Save entry";
            if (delBtn) delBtn.hidden = !editing;
          },
          afterOverrides(dialog, overrides) {
            const acctVal =
              dialog.querySelector('select[name="account_id"]')?.value ||
              String(S.ACTIVE_TARGET_ACCOUNT_ID || "");
            syncTxTypeOptionsForAccount(Number(acctVal || 0), {
              preserveSecurityIfEditing: Boolean(overrides.edit_tx_id),
            });
            syncTxDialogCategoryOptions(overrides.category || "");

            const catSel = document.getElementById("tx-add-category");
            const catFilter = document.getElementById("tx-add-category-filter");
            if (catSel && catFilter) {
              WC.ui.syncCategorySelectFilterSnapshot(catSel, catFilter);
            }
            if (
              catSel &&
              String(catSel.value || "").toLowerCase() === "capex" &&
              overrides.is_capex_linked === undefined
            ) {
              const capChk = document.getElementById("tx-is-capex-toggle");
              if (capChk) capChk.checked = true;
            }

            const splitChk = document.getElementById("tx-is-split-toggle");
            if (overrides.is_split && Array.isArray(overrides.splits) && overrides.splits.length >= 2) {
              S.DRAFT_TX_SPLITS = overrides.splits.map((s) => {
                const rawCat = String(s.category || "essential").toLowerCase();
                const hasXfer = s.transfer_account_id !== null && s.transfer_account_id !== undefined;
                return {
                  target: hasXfer ? "xfer:" + s.transfer_account_id : "cat:" + rawCat,
                  preserved_category:
                    hasXfer && RETIREMENT_DISTRIBUTION_SPLIT_CATS.has(rawCat) ? rawCat : "",
                  memo: String(s.memo || ""),
                  amount: String(s.amount ?? ""),
                };
              });
              if (splitChk) splitChk.checked = true;
            } else {
              S.DRAFT_TX_SPLITS = [];
              if (splitChk) splitChk.checked = false;
            }
            renderTxSplitEditorRows();
            syncTxDialogDynamicFields();
          },
        });
      }

  function bindTxAndAccountDialogListeners() {
        // Account dialog listeners
        document.getElementById("btn-open-opening-setup-from-acct")?.addEventListener(
          "click",
          runUiAsync(async () => {
            const editAcctId = String(document.getElementById("acct-edit-id")?.value || "").trim();
            const acctDlg = document.getElementById("account-add-dialog");
            if (acctDlg && typeof acctDlg.close === "function") {
              acctDlg.returnValue = "";
              acctDlg.close();
            }
            if (editAcctId) {
              S.ACTIVE_TARGET_ACCOUNT_ID = Number(editAcctId);
              await openAppDialog("opening-setup-dialog", { account_id: editAcctId });
            }
          })
        );
        document.getElementById("acct-add-type")?.addEventListener("change", () => {
          syncAddAccountDialogFields();
        });
        document.getElementById("acct-add-is-inherited")?.addEventListener("change", () => {
          syncAddAccountDialogFields();
        });
        document.getElementById("acct-add-inherited-rule")?.addEventListener("change", () => {
          S.INHERITED_RULE_MANUALLY_SET = true;
          syncAddAccountDialogFields();
        });
        document.getElementById("acct-add-inherited-final-year")?.addEventListener("input", () => {
          S.INHERITED_FINAL_YEAR_MANUALLY_SET = true;
        });
        document.getElementById("acct-add-inherited-death-year")?.addEventListener("input", (ev) => {
          const dyNum = Number(ev.target?.value || "");
          const ruleVal = String(
            document.getElementById("acct-add-inherited-rule")?.value || "ten_year_annual_rmd"
          ).toLowerCase();
          const finalYrInp = document.getElementById("acct-add-inherited-final-year");
          if (
            finalYrInp &&
            !S.INHERITED_FINAL_YEAR_MANUALLY_SET &&
            ruleVal !== "lifetime_stretch" &&
            Number.isInteger(dyNum) &&
            dyNum >= 1950 &&
            dyNum <= 2140
          ) {
            finalYrInp.value = String(dyNum + 10);
          }
          syncAddAccountDialogFields();
        });

        document.getElementById("btn-delete-account-from-dialog")?.addEventListener(
          "click",
          runUiAsync(async () => {
            const acctId = String(document.getElementById("acct-edit-id")?.value || "").trim();
            if (!acctId) return;
            const accounts = WC.state.payload?.widgets?.account_registers?.accounts || [];
            const acct = accounts.find((a) => String(a.id) === acctId);
            const acctName = acct?.name || document.getElementById("acct-add-name")?.value || "this account";
            const txCnt = Number(acct?.transaction_count || 0);
            const confirmed = await confirmDestructiveAction({
              title: `Delete "${acctName}"?`,
              message: `Permanently delete "${acctName}" and all ${txCnt.toLocaleString(
                "en-US"
              )} register entries inside it? Tip: check "Hide" above instead if you want to preserve its transfer history.`,
              confirmLabel: "Delete account",
            });
            if (!confirmed) return;
            const expVerRaw = String(
              document.getElementById("acct-expected-version")?.value || ""
            ).trim();
            const expVer = expVerRaw ? Number(expVerRaw) : acct?.version;
            const delUrl =
              expVer !== undefined && expVer !== null && Number.isFinite(Number(expVer))
                ? `/api/accounts/${acctId}?expected_version=${encodeURIComponent(Number(expVer))}`
                : `/api/accounts/${acctId}`;
            await withGlobalBusy(`Deleting "${acctName}"…`, async () => {
              try {
                await WC.api.request(delUrl, { method: "DELETE" });
                const dlg = document.getElementById("account-add-dialog");
                if (dlg && typeof dlg.close === "function") dlg.close();
                if (String(S.SELECTED_REGISTER_ACCOUNT_ID) === acctId) {
                  S.SELECTED_REGISTER_ACCOUNT_ID = "all";
                }
                S.REGISTER_QUERY_RESULT = null;
                await WC.api.refreshAccountsOrDeferDashboard({ skipRegisterFetch: true });
                if (WC.state.activeTab === "accounts") {
                  await A.fetchFilteredRegisterTransactions();
                }
                showNotice(`Deleted account "${acctName}".`, false);
              } catch (err) {
                const msg = (err && (err.userMessage || err.message)) || String(err);
                const dlgForm = document.querySelector("#account-add-dialog form");
                if (dlgForm) showFormError(dlgForm, msg);
                if (err && err.status === 409) {
                  S.REGISTER_QUERY_RESULT = null;
                  await WC.api.refreshAccountsOrDeferDashboard({ resetDirtyForms: false, skipRegisterFetch: true });
                  if (WC.state.activeTab === "accounts") {
                    await A.fetchFilteredRegisterTransactions();
                  }
                  const accts = WC.state.payload?.widgets?.account_registers?.accounts || [];
                  const freshAcct = accts.find((a) => String(a.id) === acctId);
                  const verInp = document.getElementById("acct-expected-version");
                  if (freshAcct && verInp) {
                    verInp.value = String(freshAcct.version ?? 1);
                  }
                }
                showNotice(msg, true);
              }
            });
          })
        );

        // Transaction dialog listeners
        document.getElementById("tx-add-type")?.addEventListener("change", () => {
          S.STASHED_SECURITY_TX_TYPE = "";
          const t = document.getElementById("tx-add-type").value;
          const catSel = document.getElementById("tx-add-category");
          syncTxDialogCategoryOptions();
          if (catSel && !(document.getElementById("tx-edit-id")?.value || "").trim()) {
            if (t === "buy" || t === "sell") catSel.value = "investment";
            else if (t === "reinvest_div") catSel.value = "dividend";
            else if (t === "transfer") catSel.value = "transfer";
            else if (t === "cash_in" && !S.TX_DIALOG_CATEGORY_MANUALLY_SET) catSel.value = "other_inflow";
            else if (
              t === "cash_out" &&
              !S.TX_DIALOG_CATEGORY_MANUALLY_SET &&
              String(catSel.value || "").toLowerCase() === "other_inflow"
            ) {
              catSel.value = "essential";
            } else if (t === "opening_cash") catSel.value = "opening";
            else if (t === "shares_in") catSel.value = "transfer";
            else if (t === "balance_adjustment" || t === "stock_split") catSel.value = "adjustment";
            WC.ui.syncCategorySelectFilterSnapshot(
              catSel,
              document.getElementById("tx-add-category-filter")
            );
          }
          if (t === "cash_in") {
            const amtEl = document.getElementById("tx-add-amount");
            const rawAmt = String(amtEl?.value ?? "").trim();
            if (amtEl && rawAmt.startsWith("-")) {
              amtEl.value = rawAmt.replace(/^-+\s*/, "");
            }
          }
          syncTxDialogDynamicFields();
        });

        document.getElementById("btn-tx-dir-out")?.addEventListener("click", () => {
          setTxCashDirection("cash_out");
          document.getElementById("tx-add-amount")?.focus();
        });
        document.getElementById("btn-tx-dir-in")?.addEventListener("click", () => {
          setTxCashDirection("cash_in");
          document.getElementById("tx-add-amount")?.focus();
        });

        document.getElementById("tx-add-account")?.addEventListener("change", (e) => {
          const newAcctId = Number(e.target.value);
          if (newAcctId) {
            const editTxId = String(document.getElementById("tx-edit-id")?.value || "").trim();
            if (editTxId && !S.TX_DIALOG_RECONCILED_MANUALLY_SET) {
              const recChk = document.getElementById("tx-add-reconciled");
              if (recChk) {
                recChk.checked =
                  String(newAcctId) === String(S.EDIT_TX_ORIGINAL_ACCOUNT_ID)
                    ? Boolean(S.EDIT_TX_ORIGINAL_RECONCILED)
                    : false;
              }
            }
            const prevXferVal = document.getElementById("tx-add-transfer-account")?.value || "";
            populateTransferAccountOptions(newAcctId, prevXferVal);
            syncTxTypeOptionsForAccount(newAcctId, {
              preserveSecurityIfEditing: Boolean(editTxId),
            });
            syncTxDialogCategoryOptions();
            syncTxDialogDynamicFields();
            if (S.DRAFT_TX_SPLITS.length > 0) {
              S.DRAFT_TX_SPLITS.forEach((s) => {
                if (s.target === "xfer:" + newAcctId) {
                  s.target = "cat:essential";
                  s.preserved_category = "";
                }
              });
              renderTxSplitEditorRows();
            }
          }
        });

        document.getElementById("tx-add-reconciled")?.addEventListener("change", () => {
          S.TX_DIALOG_RECONCILED_MANUALLY_SET = true;
        });

        document.getElementById("tx-add-transfer-account")?.addEventListener("change", () => {
          syncTxDialogCategoryOptions();
          syncTxDialogDynamicFields();
        });

        document.getElementById("btn-delete-tx-from-dialog")?.addEventListener(
          "click",
          runUiAsync(async () => {
            const txId = String(document.getElementById("tx-edit-id")?.value || "").trim();
            if (!txId) return;
            const payee =
              String(document.getElementById("tx-add-payee")?.value || "").trim() ||
              String(document.getElementById("tx-add-ticker")?.value || "").trim() ||
              "this register entry";
            const confirmed = await confirmDestructiveAction({
              title: "Delete register entry?",
              message: `Delete "${payee}" from the register? Paired transfer entries are updated automatically.`,
              confirmLabel: "Delete entry",
            });
            if (!confirmed) return;
            const expVerRaw = String(
              document.getElementById("tx-expected-version")?.value || ""
            ).trim();
            const txObj = A.findTransactionById(Number(txId));
            const expVer = expVerRaw ? Number(expVerRaw) : txObj?.version;
            const delUrl =
              expVer !== undefined && expVer !== null && Number.isFinite(Number(expVer))
                ? `/api/transactions/${txId}?expected_version=${encodeURIComponent(Number(expVer))}`
                : `/api/transactions/${txId}`;
            await withGlobalBusy("Deleting register entry…", async () => {
              try {
                await WC.api.request(delUrl, { method: "DELETE" });
                const dlg = document.getElementById("transaction-add-dialog");
                if (dlg && typeof dlg.close === "function") dlg.close();
                S.REGISTER_QUERY_RESULT = null;
                await WC.api.refreshAccountsOrDeferDashboard({ skipRegisterFetch: true });
                if (WC.state.activeTab === "accounts") {
                  await A.fetchFilteredRegisterTransactions();
                }
                showNotice("Deleted register entry.", false);
              } catch (err) {
                const msg = (err && (err.userMessage || err.message)) || String(err);
                const dlgForm = document.querySelector("#transaction-add-dialog form");
                if (dlgForm) showFormError(dlgForm, msg);
                if (err && err.status === 409) {
                  S.REGISTER_QUERY_RESULT = null;
                  await WC.api.refreshAccountsOrDeferDashboard({ resetDirtyForms: false, skipRegisterFetch: true });
                  if (WC.state.activeTab === "accounts") {
                    await A.fetchFilteredRegisterTransactions();
                  }
                  const freshTx = A.findTransactionById(Number(txId));
                  const verInp = document.getElementById("tx-expected-version");
                  if (freshTx && verInp) {
                    verInp.value = String(freshTx.version ?? 1);
                  }
                }
                showNotice(msg, true);
              }
            });
          })
        );

        const txAddFormEl = document.querySelector("form.inline-add-tx-form");
        if (txAddFormEl) {
          txAddFormEl.addEventListener("input", () => {
            updateTxSplitEditorStatus();
          });
          txAddFormEl.addEventListener("change", () => {
            updateTxSplitEditorStatus();
          });
        }

        const txAmtInpEl = document.getElementById("tx-add-amount");
        if (txAmtInpEl) {
          const isCashInOutMode = () => {
            const cur = String(document.getElementById("tx-add-type")?.value || "cash_out");
            return cur === "cash_out" || cur === "cash_in";
          };
          const isAfterExponentChar = () => {
            const val = String(txAmtInpEl.value || "");
            const pos =
              typeof txAmtInpEl.selectionStart === "number" ? txAmtInpEl.selectionStart : val.length;
            return pos > 0 && /[eE]$/.test(val.slice(0, pos));
          };

          txAmtInpEl.addEventListener("keydown", (e) => {
            if (!isCashInOutMode() || e.ctrlKey || e.metaKey || e.altKey) return;
            if ((e.key === "+" || e.key === "-") && !isAfterExponentChar()) {
              e.preventDefault();
              setTxCashDirection(e.key === "+" ? "cash_in" : "cash_out");
            }
          });

          txAmtInpEl.addEventListener("beforeinput", (e) => {
            if (!isCashInOutMode() || isAfterExponentChar()) return;
            const rawData = String(e.data ?? "").trim();
            if (!/^[+-]/.test(rawData)) return;
            const nextDir = rawData.startsWith("+") ? "cash_in" : "cash_out";
            const remainder = rawData.replace(/^[+-]+\s*\$?\s*/, "").replace(/,/g, "");
            if (remainder === "" || /^\d*\.?\d*$/.test(remainder)) {
              e.preventDefault();
              if (remainder !== "") {
                txAmtInpEl.value = remainder;
              }
              setTxCashDirection(nextDir);
            }
          });

          txAmtInpEl.addEventListener("paste", (e) => {
            if (!isCashInOutMode()) return;
            const pasted = String(e.clipboardData?.getData("text") ?? "").trim();
            if (!/^[+-]\s*\$?\s*\d/.test(pasted)) return;
            const nextDir = pasted.startsWith("+") ? "cash_in" : "cash_out";
            const cleaned = pasted.replace(/^[+-]+\s*\$?\s*/, "").replace(/,/g, "").trim();
            if (cleaned !== "" && Number.isFinite(Number(cleaned))) {
              e.preventDefault();
              txAmtInpEl.value = cleaned;
              setTxCashDirection(nextDir);
            }
          });

          txAmtInpEl.addEventListener("input", () => {
            if (isCashInOutMode()) {
              const rawVal = String(txAmtInpEl.value ?? "").trim();
              if (rawVal.startsWith("+")) {
                txAmtInpEl.value = rawVal.replace(/^\++\s*/, "");
                setTxCashDirection("cash_in");
                return;
              }
              const curType = String(document.getElementById("tx-add-type")?.value || "cash_out");
              if (rawVal.startsWith("-") && curType === "cash_in") {
                txAmtInpEl.value = rawVal.replace(/^-+\s*/, "");
                setTxCashDirection("cash_out");
                return;
              }
            }
            updateTxSplitEditorStatus();
          });
        }

        document.getElementById("tx-add-category")?.addEventListener("change", () => {
          S.TX_DIALOG_CATEGORY_MANUALLY_SET = true;
          const catSel = document.getElementById("tx-add-category");
          if (catSel && String(catSel.value || "").toLowerCase() === "capex") {
            const capChk = document.getElementById("tx-is-capex-toggle");
            if (capChk) capChk.checked = true;
          }
          syncTxDialogDynamicFields();
        });

        document.getElementById("tx-is-capex-toggle")?.addEventListener("change", (e) => {
          if (!e.target.checked) {
            const catSel = document.getElementById("tx-add-category");
            if (catSel && String(catSel.value || "").toLowerCase() === "capex") {
              catSel.value = "essential";
              WC.ui.syncCategorySelectFilterSnapshot(
                catSel,
                document.getElementById("tx-add-category-filter")
              );
            }
          }
          syncTxDialogDynamicFields();
        });
        document.getElementById("tx-add-recurrence")?.addEventListener("input", () => {
          syncTxDialogDynamicFields();
        });
        document.getElementById("tx-add-recurrence")?.addEventListener("change", () => {
          syncTxDialogDynamicFields();
        });

        const applyPayeeAutocompletePrefill = (normalizeInputName = false) => {
          const editId = String(document.getElementById("tx-edit-id")?.value || "").trim();
          if (editId) return;
          const txType = String(document.getElementById("tx-add-type")?.value || "cash_out");
          if (txType !== "cash_out" && txType !== "cash_in") return;
          if (Boolean(document.getElementById("tx-is-split-toggle")?.checked)) return;
          const payeeInp = document.getElementById("tx-add-payee");
          if (!payeeInp) return;
          const match = A.findPayeePrefillMatch(payeeInp.value);
          if (!match) return;
          if (!S.TX_DIALOG_CATEGORY_MANUALLY_SET && match.category) {
            syncTxDialogCategoryOptions(match.category);
            const catSel = document.getElementById("tx-add-category");
            if (catSel) {
              const targetLower = match.category.toLowerCase();
              const optMatch = Array.from(catSel.querySelectorAll("option")).find(
                (o) => String(o.value || "").toLowerCase() === targetLower
              );
              catSel.value = optMatch ? optMatch.value : match.category;
              WC.ui.syncCategorySelectFilterSnapshot(
                catSel,
                document.getElementById("tx-add-category-filter")
              );
              if (String(catSel.value || "").toLowerCase() === "capex") {
                const capChk = document.getElementById("tx-is-capex-toggle");
                if (capChk) capChk.checked = true;
              }
              syncTxDialogDynamicFields();
            }
          }
          if (normalizeInputName && match.isExactPatternMatch && match.normalizedPayee) {
            payeeInp.value = match.normalizedPayee;
          }
        };

        document.getElementById("tx-add-payee")?.addEventListener("input", () => {
          applyPayeeAutocompletePrefill(false);
        });
        document.getElementById("tx-add-payee")?.addEventListener("change", () => {
          applyPayeeAutocompletePrefill(true);
        });

        document.getElementById("tx-is-split-toggle")?.addEventListener("change", (e) => {
          if (e.target.checked && S.DRAFT_TX_SPLITS.length < 2) {
            const txType = String(document.getElementById("tx-add-type")?.value || "cash_out");
            const curCat = String(document.getElementById("tx-add-category")?.value || "essential");
            const effCents = computeTxDialogEffectiveParentCents();
            const firstTarget =
              txType === "cash_in"
                ? "cat:salary"
                : curCat && curCat !== "split" && curCat !== "transfer"
                  ? "cat:" + curCat
                  : "cat:essential";
            const secondTarget = txType === "cash_in" ? "cat:taxes" : "cat:discretionary";
            S.DRAFT_TX_SPLITS = [
              {
                target: firstTarget,
                memo: "",
                amount: effCents !== 0 ? (effCents / 100).toFixed(2) : "",
              },
              {
                target: secondTarget,
                memo: "",
                amount: "",
              },
            ];
            renderTxSplitEditorRows();
          } else if (e.target.checked) {
            renderTxSplitEditorRows();
          }
          syncTxDialogDynamicFields();
        });

        document.getElementById("btn-add-tx-split-row")?.addEventListener("click", () => {
          S.DRAFT_TX_SPLITS.push({ target: "cat:essential", memo: "", amount: "" });
          renderTxSplitEditorRows();
        });

        const txSplitsRowsEl = document.getElementById("tx-splits-rows");
        if (txSplitsRowsEl) {
          txSplitsRowsEl.addEventListener("change", (e) => {
            const field = e.target.getAttribute("data-split-field");
            if (field === "target") {
              const idx = Number(e.target.getAttribute("data-split-idx"));
              if (S.DRAFT_TX_SPLITS[idx]) {
                const nextTarget = String(e.target.value || "cat:essential");
                if (S.DRAFT_TX_SPLITS[idx].target !== nextTarget) {
                  S.DRAFT_TX_SPLITS[idx].preserved_category = "";
                }
                S.DRAFT_TX_SPLITS[idx].target = nextTarget;
              }
            }
          });

          txSplitsRowsEl.addEventListener("input", (e) => {
            const field = e.target.getAttribute("data-split-field");
            const idx = Number(e.target.getAttribute("data-split-idx"));
            if (!S.DRAFT_TX_SPLITS[idx]) return;
            if (field === "memo") {
              S.DRAFT_TX_SPLITS[idx].memo = String(e.target.value || "");
            } else if (field === "amount") {
              S.DRAFT_TX_SPLITS[idx].amount = String(e.target.value ?? "");
              updateTxSplitEditorStatus();
            }
          });

          txSplitsRowsEl.addEventListener("click", (e) => {
            const remBtn = e.target.closest("[data-remove-tx-split]");
            if (!remBtn) return;
            const idx = Number(remBtn.getAttribute("data-remove-tx-split"));
            if (idx >= 0 && idx < S.DRAFT_TX_SPLITS.length) {
              S.DRAFT_TX_SPLITS.splice(idx, 1);
              renderTxSplitEditorRows();
            }
          });
        }
      }

  async function submitAccountForm(form) {
        const fd = new FormData(form);
        const editAcctId = String(document.getElementById("acct-edit-id")?.value || "").trim();
        const expVerRaw = String(
          document.getElementById("acct-expected-version")?.value || ""
        ).trim();
        const isClosed = Boolean(document.getElementById("acct-add-closed")?.checked);
        const acctType = String(fd.get("account_type") || "checking").toLowerCase();
        const isInv = INVESTMENT_ACCOUNT_TYPES.has(acctType);
        const selectedPortId = isInv
          ? String(fd.get("portfolio_id") || "primary").trim() || "primary"
          : null;
        const isInheritable = INHERITABLE_ACCOUNT_TYPES.has(acctType);
        const isInherited =
          isInheritable && Boolean(document.getElementById("acct-add-is-inherited")?.checked);
        let inheritedRule = "none";
        let inheritedFinalYear = null;
        let inheritedDeathYear = null;
        let inheritedRecalcSpouse = false;
        let inheritedInitialDivisor = null;
        if (isInherited) {
          const fallbackRule =
            acctType === "roth" ? "ten_year_no_annual" : "ten_year_annual_rmd";
          inheritedRule = String(
            document.getElementById("acct-add-inherited-rule")?.value || fallbackRule
          ).toLowerCase();
          const fyRaw = String(
            document.getElementById("acct-add-inherited-final-year")?.value ?? ""
          ).trim();
          const dyRaw = String(
            document.getElementById("acct-add-inherited-death-year")?.value ?? ""
          ).trim();
          const divRaw = String(
            document.getElementById("acct-add-inherited-initial-divisor")?.value ?? ""
          ).trim();
          inheritedFinalYear = fyRaw !== "" ? Number(fyRaw) : null;
          inheritedDeathYear = dyRaw !== "" ? Number(dyRaw) : null;
          inheritedInitialDivisor = divRaw !== "" ? Number(divRaw) : null;
          inheritedRecalcSpouse =
            inheritedRule === "lifetime_stretch" &&
            Boolean(document.getElementById("acct-add-inherited-recalc-spouse")?.checked);
          if (
            (inheritedRule === "ten_year_no_annual" || inheritedRule === "ten_year_annual_rmd") &&
            (inheritedFinalYear === null || !Number.isInteger(inheritedFinalYear))
          ) {
            showFormError(
              form,
              "Enter the 10-year final distribution year (for example, year of death plus 10)."
            );
            return;
          }
          if (
            (inheritedRule === "ten_year_annual_rmd" || inheritedRule === "lifetime_stretch") &&
            (inheritedDeathYear === null || !Number.isInteger(inheritedDeathYear))
          ) {
            showFormError(
              form,
              "Enter the year of the original owner's death so annual IRS Table I withdrawals can be calculated."
            );
            return;
          }
          if (inheritedRule === "lifetime_stretch") {
            inheritedFinalYear = null;
          }
        }
        const isEmployerPlan =
          (acctType === "traditional" || acctType === "roth") &&
          !isInherited &&
          Boolean(document.getElementById("acct-add-is-employer-plan")?.checked);
        const supportsRate =
          acctType === "checking" ||
          acctType === "savings" ||
          acctType === "cash" ||
          acctType === "credit_card" ||
          acctType === "loan";
        const [minApyPct, maxApyPct] = WC.bounds.range("apy_percent");
        const rawApyStr = supportsRate ? String(fd.get("apy_percent") ?? "").trim() : "0";
        const apyPct = rawApyStr === "" ? 0 : Number(rawApyStr);
        if (!Number.isFinite(apyPct) || apyPct < minApyPct || apyPct > maxApyPct) {
          showFormError(
            form,
            `Interest rate % must be between ${minApyPct} and ${maxApyPct} (for example, 4.5 for 4.5%).`
          );
          return;
        }
        const normAcctFlags = normalizeAccountOwnerAndPlanFlags(
          acctType,
          fd.get("owner") || "person_1",
          !isInherited && Boolean(document.getElementById("acct-add-is-employer-plan")?.checked)
        );
        const isDeductibleMortgage =
          acctType === "loan" &&
          Boolean(document.getElementById("acct-add-is-deductible-mortgage")?.checked);
        const acctPayload = {
          name: String(fd.get("name") || "").trim(),
          account_type: normAcctFlags.accountType,
          owner: normAcctFlags.owner,
          is_closed: isClosed,
          is_employer_plan: normAcctFlags.isEmployerPlan,
          is_deductible_mortgage: isDeductibleMortgage,
          portfolio_id: selectedPortId,
          institution: String(fd.get("institution") || "").trim(),
          apy_yield: Number((apyPct / 100).toFixed(8)),
          notes: String(fd.get("notes") || "").trim(),
          is_inherited: isInherited,
          inherited_rule: inheritedRule,
          inherited_final_year: inheritedFinalYear,
          inherited_death_year: inheritedDeathYear,
          inherited_recalc_spouse: inheritedRecalcSpouse,
          inherited_initial_divisor: inheritedInitialDivisor,
        };
        if (editAcctId) {
          if (expVerRaw) {
            acctPayload.expected_version = Number(expVerRaw);
          }
          await withGlobalBusy("Saving account changes…", async () => {
            const updated = await WC.api.request(`/api/accounts/${editAcctId}`, {
              method: "PATCH",
              body: JSON.stringify(acctPayload),
            });
            if (
              isClosed &&
              !S.SHOW_CLOSED_ACCOUNTS &&
              String(S.SELECTED_REGISTER_ACCOUNT_ID) === String(editAcctId)
            ) {
              S.SELECTED_REGISTER_ACCOUNT_ID = "all";
            }
            closeFormDialog(form);
            await WC.api.refreshAccountsOrDeferDashboard({ skipRegisterFetch: true });
            if (WC.state.activeTab === "accounts") {
              await A.fetchFilteredRegisterTransactions();
            }
            showNotice(`Updated account "${updated?.name || acctPayload.name}".`, false);
          });
        } else {
          await withGlobalBusy("Adding account…", async () => {
            const created = await WC.api.request("/api/accounts", {
              method: "POST",
              body: JSON.stringify(acctPayload),
            });
            if (created && created.id && !isClosed) {
              S.SELECTED_REGISTER_ACCOUNT_ID = String(created.id);
              S.ACTIVE_TARGET_ACCOUNT_ID = Number(created.id);
              S.SELECTED_REGISTER_CATEGORY = "all";
              S.SELECTED_EXACT_CATEGORY_KEY = "";
              S.REGISTER_SEARCH_QUERY = "";
              S.REGISTER_QUERY_RESULT = null;
            }
            closeFormDialog(form);
            await WC.api.refreshAccountsOrDeferDashboard({ skipRegisterFetch: true });
            if (WC.state.activeTab === "accounts") {
              await A.fetchFilteredRegisterTransactions();
            }
            showNotice(`Added account "${created?.name || acctPayload.name}".`, false);
          });
        }
      }

  async function submitTxForm(form) {
        const acctSelEl = document.getElementById("tx-add-account");
        const acctId = Number(
          acctSelEl ? acctSelEl.value : form.querySelector('select[name="account_id"]')?.value
        );
        const editTxId = String(document.getElementById("tx-edit-id")?.value || "").trim();
        const editWasSplit =
          String(document.getElementById("tx-edit-was-split")?.value || "").trim() === "true";
        const expectedVerRaw = String(
          document.getElementById("tx-expected-version")?.value || ""
        ).trim();
        const txType = String(document.getElementById("tx-add-type")?.value || "cash_out");
        const isSec = SECURITY_TX_TYPES.has(txType);
        const canSplit = !isSec && (txType === "cash_out" || txType === "cash_in");
        const isSplitActive =
          canSplit && Boolean(document.getElementById("tx-is-split-toggle")?.checked);

        const body = {
          posted_date: document.getElementById("tx-add-date")?.value,
          tx_type: txType,
          payee: String(document.getElementById("tx-add-payee")?.value || "").trim(),
          category: document.getElementById("tx-add-category")?.value || "essential",
          memo: String(document.getElementById("tx-add-memo")?.value || "").trim(),
          reconciled: Boolean(document.getElementById("tx-add-reconciled")?.checked),
        };

        if (isSec) {
          body.ticker = String(document.getElementById("tx-add-ticker")?.value || "")
            .trim()
            .toUpperCase();
          const clsVal = String(document.getElementById("tx-add-asset-class")?.value || "").trim();
          if (clsVal) body.asset_class = clsVal;
          body.shares_delta = Number(document.getElementById("tx-add-shares")?.value || 0);
          body.price_per_share = Number(document.getElementById("tx-add-price")?.value || 0);
          body.fee = Number(document.getElementById("tx-add-fee")?.value || 0);
          const basisStr = String(document.getElementById("tx-add-basis")?.value || "").trim();
          if (basisStr !== "") {
            body.cost_basis_delta = Number(basisStr);
          }
          if (editTxId && editWasSplit) {
            body.splits = null;
          }
        } else if (isSplitActive) {
          const splitStatus = updateTxSplitEditorStatus();
          if (!splitStatus.isBalanced) {
            const splitErrMsg = splitStatus.hasExplicitZeroRow
              ? "Every split line must have a non-zero dollar amount — enter an amount or remove the $0.00 row."
              : `Split lines must have at least 2 non-zero rows and 0 unallocated cents (currently ${formatSignedCentsExact(
                  splitStatus.remainingCents
                )} unallocated).`;
            showFormError(form, splitErrMsg);
            form.querySelector("[data-dialog-error]")?.scrollIntoView?.({ block: "nearest" });
            return;
          }
          body.amount = Number((splitStatus.effectiveParentCents / 100).toFixed(2));
          body.tx_type = splitStatus.effectiveParentCents >= 0 ? "cash_in" : "cash_out";
          body.category = "split";
          body.splits = S.DRAFT_TX_SPLITS.map((s) => {
            const tgt = String(s.target || "cat:essential");
            const amtVal = Number((Math.round(Number(s.amount) * 100) / 100).toFixed(2));
            if (tgt.startsWith("xfer:")) {
              const presCat = String(s.preserved_category || "").toLowerCase();
              return {
                amount: amtVal,
                category: RETIREMENT_DISTRIBUTION_SPLIT_CATS.has(presCat) ? presCat : "transfer",
                memo: String(s.memo || "").trim(),
                transfer_account_id: Number(tgt.slice(5)),
              };
            }
            const catKey = tgt.startsWith("cat:") ? tgt.slice(4) : tgt;
            return {
              amount: amtVal,
              category: catKey || "essential",
              memo: String(s.memo || "").trim(),
              transfer_account_id: null,
            };
          });
        } else {
          body.amount = Number(document.getElementById("tx-add-amount")?.value || 0);
          if (txType === "transfer") {
            const xferAcct = String(
              document.getElementById("tx-add-transfer-account")?.value || ""
            ).trim();
            if (xferAcct) {
              body.transfer_account_id = Number(xferAcct);
            } else {
              body.tx_type = body.amount >= 0 ? "cash_in" : "cash_out";
              body.category = "transfer";
              body.transfer_account_id = null;
            }
          }
          if (editTxId && editWasSplit) {
            body.splits = null;
          }
        }

        const capexToggleWrap = document.getElementById("tx-capex-toggle-wrap");
        const isCapexActive = Boolean(
          !capexToggleWrap?.hidden && document.getElementById("tx-is-capex-toggle")?.checked
        );
        let parsedRecurrenceYrs = 0;
        if (isCapexActive) {
          const recRaw = String(document.getElementById("tx-add-recurrence")?.value ?? "0").trim();
          const ongRaw = String(document.getElementById("tx-capex-ongoing-delta")?.value ?? "0").trim();
          const ongNum = ongRaw === "" ? 0 : Number(ongRaw);
          if (!Number.isFinite(ongNum)) {
            showFormError(form, "Ongoing yearly spending change must be a valid dollar number.");
            return;
          }
          const endRaw = String(document.getElementById("tx-capex-end-year")?.value ?? "").trim();
          const entryYr = Number(String(body.posted_date || "").slice(0, 4));
          const capVal = validateCapexScheduleFields({
            recurrenceRaw: recRaw,
            endYearRaw: endRaw,
            purchaseYear: entryYr,
            recurrenceLabel: "Repeat every (years)",
          });
          if (!capVal.ok) {
            showFormError(form, capVal.error);
            return;
          }
          const recNum = capVal.recurrenceYears;
          const endNum = capVal.endYear;
          parsedRecurrenceYrs = recNum;
          const txFundAcctRaw = String(
            document.getElementById("tx-capex-funding-account")?.value || ""
          ).trim();
          body.capex_link = {
            enabled: true,
            name: String(document.getElementById("tx-capex-name")?.value || "").trim(),
            recurrence_years: recNum,
            ongoing_annual_spend_delta: ongNum,
            end_year: endNum,
            max_cycles: null,
            funding_account_id: recNum > 0 && txFundAcctRaw !== "" ? Number(txFundAcctRaw) : null,
            notes: String(document.getElementById("tx-capex-notes")?.value || "").trim(),
          };
        } else if (editTxId && S.EDIT_TX_HAD_CAPEX_LINK) {
          body.capex_link = { enabled: false };
        }

        await withGlobalBusy("Saving register entry…", async () => {
          if (editTxId) {
            if (!S.EDIT_TX_IS_SPLIT_MIRROR) {
              if (!acctId || acctId <= 0) {
                throw new Error("Select a valid account before saving this entry.");
              }
              body.account_id = acctId;
            }
            if (expectedVerRaw) body.expected_version = Number(expectedVerRaw);
            await WC.api.request(`/api/transactions/${editTxId}`, {
              method: "PATCH",
              body: JSON.stringify(body),
            });
            const movedAccount =
              !S.EDIT_TX_IS_SPLIT_MIRROR &&
              Boolean(S.EDIT_TX_ORIGINAL_ACCOUNT_ID) &&
              String(acctId) !== String(S.EDIT_TX_ORIGINAL_ACCOUNT_ID);
            const accounts = WC.state.payload?.widgets?.account_registers?.accounts || [];
            const destAcct = movedAccount
              ? accounts.find((a) => Number(a.id) === Number(acctId))
              : null;
            S.REGISTER_QUERY_RESULT = null;
            closeFormDialog(form);
            await WC.api.refreshAccountsOrDeferDashboard({ skipRegisterFetch: true });
            if (WC.state.activeTab === "accounts") {
              await A.fetchFilteredRegisterTransactions();
            }
            showNotice(
              destAcct?.name
                ? `Moved register entry to "${destAcct.name}".`
                : "Updated register entry.",
              false
            );
          } else {
            if (!acctId || acctId <= 0) {
              throw new Error("Add an account first before saving this entry.");
            }
            body.account_id = acctId;
            body.recurrence_years = parsedRecurrenceYrs;
            const savedTx = await WC.api.request("/api/transactions", {
              method: "POST",
              body: JSON.stringify(body),
            });
            S.SELECTED_REGISTER_ACCOUNT_ID = String(acctId);
            S.ACTIVE_TARGET_ACCOUNT_ID = acctId;
            S.SELECTED_REGISTER_CATEGORY = "all";
            S.SELECTED_EXACT_CATEGORY_KEY = "";
            S.REGISTER_SEARCH_QUERY = "";
            S.REGISTER_QUERY_RESULT = null;
            closeFormDialog(form);
            await WC.api.refreshAccountsOrDeferDashboard({ skipRegisterFetch: true });
            if (WC.state.activeTab === "accounts") {
              await A.fetchFilteredRegisterTransactions();
            }
            showNotice(`Saved entry "${savedTx?.payee || body.payee || body.ticker}".`, false);
          }
        });
      }

  Object.assign(A, {
        populateAccountDialogPortfolios,
        syncAddAccountDialogFields,
        populateTransferAccountOptions,
        syncTxDialogCategoryOptions,
        syncAllDialogAccountSelects,
        syncTxTypeOptionsForAccount,
        buildSplitTargetOptionsHtml,
        computeTxDialogEffectiveParentCents,
        formatSignedCentsExact,
        updateTxSplitEditorStatus,
        renderTxSplitEditorRows,
        setTxCashDirection,
        syncTxDialogDynamicFields,
        openEditTransactionModalById,
        registerTxAndAccountDialogs,
        bindTxAndAccountDialogListeners,
        submitAccountForm,
        submitTxForm,
      });
  }) ();
