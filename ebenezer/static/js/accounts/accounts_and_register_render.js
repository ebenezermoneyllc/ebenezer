/**
 * Ebenezer Money Accounts & Register DOM Renderers (`accounts/accounts_and_register_render.js`)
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
    acctTypeLabel,
    txTypeLabel,
    txTypePillClass,
    txCategoryLabel,
    buildOwnerOptionsHtml,
  } = WC.domain;
  const S = A.state;
  const ACCOUNT_TEXT_COLLATOR = A.ACCOUNT_TEXT_COLLATOR;

  function formatInheritedAccountTag(acct) {
    if (!acct || !acct.is_inherited) return "";
    const rule = String(acct.inherited_rule || "none").toLowerCase();
    const fy = acct.inherited_final_year ? String(acct.inherited_final_year) : "";
    if (rule === "ten_year_annual_rmd") {
      return fy ? `Inherited · 10-Yr + RMD (${fy})` : "Inherited · 10-Yr + RMD";
    }
    if (rule === "lifetime_stretch") {
      return acct.inherited_recalc_spouse ? "Inherited · Spouse Stretch" : "Inherited · Stretch";
    }
    if (rule === "ten_year_no_annual") {
      return fy ? `Inherited · 10-Yr (${fy})` : "Inherited · 10-Yr";
    }
    return "Inherited";
  }

  function formatRegisterPayeeAndExtras(tx) {
    const counterpart = String(tx?.counterpart_account_name || "").trim();
    const rawPayee = String(tx?.payee || "").trim();
    const cashAmt = Number(tx?.amount || 0);
    const isSupersededRow = String(tx?.reconcile_status || "active") === "superseded";
    let displayPayee = rawPayee;
    let counterpartExtraHtml = "";
    if (counterpart) {
      let dirWord = "↔";
      let dirArrow = "↔";
      if (cashAmt < -0.005) {
        dirWord = "to";
        dirArrow = "→";
      } else if (cashAmt > 0.005) {
        dirWord = "from";
        dirArrow = "←";
      }
      const isGenericOrDirTransfer =
        !rawPayee ||
        /^(?:account\s+)?transfer(?:\s*(?:—|–|-|->|<-|→|←|:)\s*.+|\s+(?:to|from)\s+.+)?$/i.test(
          rawPayee
        );
      if (isGenericOrDirTransfer) {
        displayPayee =
          dirWord === "↔" ? `Transfer ↔ ${counterpart}` : `Transfer ${dirWord} ${counterpart}`;
      } else {
        const cleanedPayee = rawPayee
          .replace(/\s*\btransfer\s+(?:to|from)\s+\S.*$/i, (m) =>
            m.replace(/\s+(?:to|from)\s+\S.*$/i, "")
          )
          .replace(/\s*(?:->|<-|→|←)\s*\S.*$/i, "")
          .trim();
        if (
          !cleanedPayee ||
          /^(?:account\s+)?transfer$/i.test(cleanedPayee) ||
          cleanedPayee.toLowerCase() === counterpart.toLowerCase()
        ) {
          displayPayee =
            dirWord === "↔" ? `Transfer ↔ ${counterpart}` : `Transfer ${dirWord} ${counterpart}`;
        } else if (cleanedPayee.toLowerCase().includes(counterpart.toLowerCase())) {
          displayPayee = cleanedPayee;
        } else {
          displayPayee = cleanedPayee;
          counterpartExtraHtml = `${dirArrow} ${escapeHtml(counterpart)}`;
        }
      }
    }
    const descExtra = [
      tx?.ticker ? `<strong>${escapeHtml(tx.ticker)}</strong>` : "",
      counterpartExtraHtml,
      isSupersededRow
        ? `<span class="badge-muted">Superseded</span>`
        : tx?.reconciled
          ? `<span class="freshness-badge" aria-label="Reconciled">✓</span>`
          : "",
    ]
      .filter(Boolean)
      .join(" ");
    return { displayPayee, descExtra, isSupersededRow };
  }
  A.formatRegisterPayeeAndExtras = formatRegisterPayeeAndExtras;

  function hasAccountUpcomingDelta(acct) {
    if (!acct) return false;
    return (
      Number(acct.upcoming_transaction_count || 0) > 0 &&
      Math.abs(Number(acct.ending_total_balance || 0) - Number(acct.total_balance || 0)) >= 0.005
    );
  }

  function formatAccountCapexSublineHtml(acct) {
    if (!acct || acct.is_closed || Number(acct.capex_item_count || 0) <= 0) return "";
    const afterBal = Number(acct.balance_after_capex ?? acct.total_balance ?? 0);
    const reserved = Number(acct.capex_reserved_dollars || 0);
    const dailyPace = Number(acct.capex_daily_pace_dollars || 0);
    const monthlyPace = Number(acct.capex_monthly_pace_dollars || 0);
    const nearestDays =
      acct.capex_nearest_days_until_due !== null && acct.capex_nearest_days_until_due !== undefined
        ? Number(acct.capex_nearest_days_until_due)
        : null;
    const dueCount = Number(acct.due_capex_count || 0);
    let pacePart = "";
    if (nearestDays !== null && nearestDays > 0 && nearestDays < 30 && dailyPace > 0) {
      pacePart = `${fmtCurrency(dailyPace)}/day pace`;
    } else if (monthlyPace > 0) {
      pacePart = `${fmtCurrency(monthlyPace)}/mo pace`;
    } else if (dueCount > 0) {
      pacePart = "due now";
    }
    const metaText = `(${fmtCurrency(reserved)} reserved${pacePart ? " · " + pacePart : ""})`;
    return `<div class="field-hint" data-acct-after-capex-for="${acct.id}">After big purchases: <strong class="${
      afterBal < -0.005 ? "text-red" : ""
    }">${fmtCurrency(afterBal)}</strong> ${escapeHtml(metaText)}</div>`;
  }

  function renderAccountTotalCellInnerHtml(acct) {
    if (!acct) return "";
    return `<strong>${fmtCurrency(acct.total_balance)}</strong>${
      hasAccountUpcomingDelta(acct)
        ? `<div class="field-hint">After upcoming: ${fmtCurrency(acct.ending_total_balance)}</div>`
        : ""
    }${formatAccountCapexSublineHtml(acct)}`;
  }

  function formatRegisterDetailTitle(model) {
    const acct = model.selectedAcctObj;
    if (!acct) {
      return `All open accounts (${model.visibleAccounts.length} accounts)`;
    }
    const base = `${acct.name} · ${acctTypeLabel(acct.account_type)} · Total ${fmtCurrency(
      acct.total_balance
    )} (Cash ${fmtCurrency(acct.cash_balance)}${Number(acct.invested_value || 0) > 0
        ? " + Investments " + fmtCurrency(acct.invested_value)
        : ""
      })`;
    const withUpcoming = hasAccountUpcomingDelta(acct)
      ? `${base} · After upcoming ${fmtCurrency(acct.ending_total_balance)}`
      : base;
    return !acct.is_closed && Number(acct.capex_item_count || 0) > 0
      ? `${withUpcoming} · After big purchases ${fmtCurrency(
          acct.balance_after_capex ?? acct.total_balance
        )}`
      : withUpcoming;
  }

  function syncPortfoliosFromPayload(state) {
    const comp = state?.portfolios_comparison || [];
    const byPort = state?.widgets?.net_worth_buckets?.by_portfolio || {};
    const entries = [];
    if (Array.isArray(comp) && comp.length > 0) {
      comp.forEach((p) => {
        if (p && p.id) {
          entries.push({
            id: String(p.id),
            name: String(p.name || p.id),
            is_primary: Boolean(p.is_primary),
          });
        }
      });
    } else if (byPort && typeof byPort === "object") {
      Object.values(byPort).forEach((p) => {
        if (p && p.id) {
          entries.push({
            id: String(p.id),
            name: String(p.name || p.id),
            is_primary: Boolean(p.is_primary),
          });
        }
      });
    }
    if (entries.length > 0) {
      S.PORTFOLIOS_FETCH_SEQ += 1;
      S.PORTFOLIOS_LIST = entries;
      A.populateAccountDialogPortfolios();
    }
  }

  async function refreshPortfoliosList() {
    const seq = ++S.PORTFOLIOS_FETCH_SEQ;
    try {
      const res = await WC.api.request("/api/portfolios");
      if (seq !== S.PORTFOLIOS_FETCH_SEQ) return;
      if (res && Array.isArray(res.portfolios) && res.portfolios.length > 0) {
        S.PORTFOLIOS_LIST = res.portfolios;
        S.PORTFOLIOS_LOADED = true;
        A.populateAccountDialogPortfolios();
        if (WC.state.activeTab === "accounts") {
          updateAccountTableBadgesOnly();
        }
      }
    } catch (_) {
      // Retain dashboard payload fallback
    }
  }

  function resolvePortfolioName(portfolioId) {
    const clean = String(portfolioId || "primary");
    const found = S.PORTFOLIOS_LIST.find((p) => String(p.id) === clean);
    return found ? String(found.name) : clean === "primary" ? "Primary Portfolio" : clean;
  }

  function updateAccountTableBadgesOnly() {
    document.querySelectorAll("[data-acct-portfolio-badge]").forEach((el) => {
      const pid = el.getAttribute("data-acct-portfolio-badge");
      if (pid) {
        el.textContent = resolvePortfolioName(pid);
      }
    });
  }

  function renderSortableRegisterTh(colKey, label, isNumeric = false) {
    const isActive = S.REGISTER_SORT_BY === colKey;
    const ariaSortAttr = isActive
      ? ` aria-sort="${S.REGISTER_SORT_DIR === "asc" ? "ascending" : "descending"}"`
      : "";
    const arrow = isActive ? (S.REGISTER_SORT_DIR === "asc" ? "▲" : "▼") : "↕";
    return `
      <th scope="col"${isNumeric ? ' class="num-col"' : ""}${ariaSortAttr}>
        <button type="button" class="table-sort-btn" data-sort-register="${colKey}">
          <span>${escapeHtml(label)}</span>
          <span class="sort-indicator" aria-hidden="true">${arrow}</span>
        </button>
      </th>`;
  }

  function renderAccountingPromptsHtml(state, selectedAcctObj) {
    const ds = state?.widgets?.cash_flow_run_rate?.debt_service_12m || {};
    const banners = [];

    if (
      selectedAcctObj &&
      !selectedAcctObj.is_closed &&
      String(selectedAcctObj.account_type || "").toLowerCase() === "loan" &&
      Number(selectedAcctObj.cash_balance || 0) < -0.005
    ) {
      const unlinkedList = Array.isArray(ds.unlinked_loan_accounts)
        ? ds.unlinked_loan_accounts
        : [];
      const matchUnlinked = unlinkedList.find(
        (u) => Number(u.account_id) === Number(selectedAcctObj.id)
      );
      if (matchUnlinked) {
        const candHint = String(matchUnlinked.candidate_payee_hint || "").trim();
        const candDollars = Number(matchUnlinked.candidate_annual_dollars || 0);
        const msg = candHint
          ? `Found recurring "${candHint}" payments (${fmtCurrency(
            candDollars
          )}/yr) — record loan payments as Checking → ${selectedAcctObj.name
          } transfers so payoff is projected accurately.`
          : `No Checking → ${selectedAcctObj.name} transfers recorded in the last 12 months. Record loan payments as transfers between accounts so payoff can be projected.`;
        banners.push(`
          <div class="accounting-prompt-banner" role="status" data-accounting-prompt="unlinked-loan">
            <span>${escapeHtml(msg)}</span>
            <div class="button-row">
              ${candHint
            ? `<button type="button" class="btn btn-sm" data-review-loan-payments="${escapeHtml(
              candHint
            )}">Review matching payments</button>`
            : ""
          }
              <button type="button" class="btn btn-primary btn-sm" data-open-loan-transfer-entry="${selectedAcctObj.id
          }">+ Record transfer payment</button>
            </div>
          </div>`);
      }
    }

    const missingLoan = ds.missing_loan_account_prompt;
    if (!S.DISMISSED_MISSING_LOAN_PROMPT && missingLoan && typeof missingLoan === "object") {
      const msg = String(
        missingLoan.message ||
        "Recurring loan or mortgage payments appear in expenses without an open Loan account. Add a Loan account and link payments as transfers to track principal paydown."
      );
      banners.push(`
        <div class="accounting-prompt-banner" role="status" data-accounting-prompt="missing-loan-account">
          <span>${escapeHtml(msg)}</span>
          <div class="button-row">
            <button type="button" class="btn btn-primary btn-sm" id="btn-prompt-add-loan-account">+ Add Loan Account</button>
            <button type="button" class="btn btn-sm" id="btn-dismiss-missing-loan-prompt">Dismiss</button>
          </div>
        </div>`);
    }

    const missingWorkplace =
      state?.widgets?.cash_flow_run_rate?.missing_retirement_contrib_prompt;
    if (
      missingWorkplace &&
      typeof missingWorkplace === "object" &&
      Array.isArray(missingWorkplace.accounts) &&
      missingWorkplace.accounts.length > 0
    ) {
      const targetList = selectedAcctObj
        ? missingWorkplace.accounts.filter(
          (a) => Number(a.account_id) === Number(selectedAcctObj.id)
        )
        : missingWorkplace.accounts;
      if (targetList.length > 0) {
        const firstId = targetList[0].account_id;
        banners.push(`
          <div class="accounting-prompt-banner" role="status" data-accounting-prompt="missing-workplace-contributions">
            <span>${escapeHtml(missingWorkplace.message)}</span>
            <div class="button-row">
              <button type="button" class="btn btn-primary btn-sm" data-open-workplace-contrib="${firstId}">+ Record contribution</button>
            </div>
          </div>`);
      }
    }

    const allAcctsForPrompt = state?.widgets?.account_registers?.accounts || [];
    const benCandidateAccts = (selectedAcctObj ? [selectedAcctObj] : allAcctsForPrompt).filter(
      (a) =>
        a &&
        !a.is_closed &&
        Boolean(a.is_inherited) &&
        String(a.account_type || "").toLowerCase() === "traditional" &&
        String(a.inherited_rule || "").toLowerCase() === "ten_year_no_annual"
    );
    if (benCandidateAccts.length > 0) {
      const benSchedById = new Map(
        (state?.widgets?.decumulation_tax_projection?.beneficiary_account_schedules || []).map(
          (s) => [Number(s.account_id), s]
        )
      );
      const visTxs =
        S.REGISTER_QUERY_RESULT?.transactions ||
        state?.widgets?.account_registers?.transactions ||
        [];
      benCandidateAccts.forEach((ba) => {
        const bSched = benSchedById.get(Number(ba.id));
        const hasRmdTx =
          Number(bSched?.ytd_rmd_withdrawn || 0) > 0.005 ||
          visTxs.some(
            (tx) =>
              Number(tx.account_id) === Number(ba.id) &&
              !tx.superseded_by_tx_id &&
              (String(tx.category || "").toLowerCase() === "rmd" ||
                (Array.isArray(tx.splits) &&
                  tx.splits.some((sp) => String(sp.category || "").toLowerCase() === "rmd")))
          );
        if (hasRmdTx) {
          banners.push(`
          <div class="accounting-prompt-banner" role="status" data-accounting-prompt="beneficiary-rmd-rule-mismatch">
            <span>"${escapeHtml(
              ba.name
            )}" is set to 10-Year Rule (no annual RMD) ($0 modeled annual minimum), while your register records RMD withdrawals. Edit the account if the original owner had already reached RMD age.</span>
            <div class="button-row">
              <button type="button" class="btn btn-primary btn-sm" data-edit-account="${
                ba.id
              }">Edit withdrawal rule…</button>
            </div>
          </div>`);
        }
      });
    }

    const dueCapexAll =
      state?.widgets?.account_registers?.due_capex_items ||
      state?.widgets?.capex_register?.due_capex_items ||
      [];
    if (Array.isArray(dueCapexAll) && dueCapexAll.length > 0) {
      const relevantDue = selectedAcctObj
        ? dueCapexAll.filter(
            (dc) =>
              dc.funding_account_id !== null &&
              dc.funding_account_id !== undefined &&
              Number(dc.funding_account_id) === Number(selectedAcctObj.id)
          )
        : dueCapexAll;
      if (relevantDue.length > 0) {
        const linkedTxIds = new Set(
          (state?.widgets?.capex_register?.items || [])
            .map((it) => Number(it?.linked_transaction_id || 0))
            .filter((id) => id > 0)
        );
        const allAccountsForDue = state?.widgets?.account_registers?.accounts || [];
        const openAcctIds = new Set(
          allAccountsForDue
            .filter((a) => a && !a.is_closed)
            .map((a) => Number(a.id))
            .filter((id) => id > 0)
        );
        const acctNameById = new Map(
          allAccountsForDue.map((a) => [Number(a.id), String(a.name || `Account #${a.id}`)])
        );
        const poolTxs = [
          ...(Array.isArray(S.REGISTER_QUERY_RESULT?.transactions)
            ? S.REGISTER_QUERY_RESULT.transactions
            : []),
          ...(state?.widgets?.account_registers?.transactions || []),
        ];
        const seenPoolIds = new Set();
        const activeCandidateTxs = [];
        poolTxs.forEach((tx) => {
          const tid = Number(tx?.id || 0);
          const aid = Number(tx?.account_id || 0);
          const txTicker = String(tx?.ticker || "").trim().toUpperCase();
          if (
            tid <= 0 ||
            seenPoolIds.has(tid) ||
            linkedTxIds.has(tid) ||
            !openAcctIds.has(aid) ||
            Boolean(tx.is_split) ||
            (txTicker !== "" && txTicker !== "CASH") ||
            Math.abs(Number(tx.shares_delta || 0)) > 1e-9 ||
            tx.transfer_account_id != null ||
            tx.transfer_tx_id != null ||
            String(tx.reconcile_status || "active") === "superseded"
          ) {
            return;
          }
          seenPoolIds.add(tid);
          activeCandidateTxs.push(tx);
        });

        relevantDue.forEach((dc) => {
          const dcCost = Number(dc.cost || 0);
          const dcAmtAbs = Math.abs(dcCost);
          const isInflowItem = dcCost > 0;
          const fundingAid = dc.funding_account_id ? Number(dc.funding_account_id) : 0;
          const candidates = activeCandidateTxs
            .filter((tx) => {
              const txType = String(tx.tx_type || "").toLowerCase();
              const txAmt = Number(tx.amount || 0);
              return isInflowItem
                ? txType === "cash_in" && txAmt > 0.005
                : txType === "cash_out" && txAmt < -0.005;
            })
            .sort((x, y) => {
              const matchX = fundingAid > 0 && Number(x.account_id) === fundingAid ? 0 : 1;
              const matchY = fundingAid > 0 && Number(y.account_id) === fundingAid ? 0 : 1;
              if (matchX !== matchY) return matchX - matchY;
              const diffX = Math.abs(Math.abs(Number(x.amount || 0)) - dcAmtAbs);
              const diffY = Math.abs(Math.abs(Number(y.amount || 0)) - dcAmtAbs);
              if (Math.abs(diffX - diffY) > 1e-6) return diffX - diffY;
              return String(y.posted_date || "").localeCompare(String(x.posted_date || ""));
            })
            .slice(0, 12);
          const linkControlsHtml =
            candidates.length > 0
              ? `<select class="inline-control" data-due-capex-tx-select="${dc.id}" aria-label="Select register entry to link to ${escapeHtml(
                  dc.name
                )}">${candidates
                  .map((tx, idx) => {
                    const txAid = Number(tx.account_id || 0);
                    const txAcctName =
                      tx.account_name || acctNameById.get(txAid) || `Account #${txAid}`;
                    const acctPrefix =
                      !fundingAid || txAid !== fundingAid ? `${txAcctName} · ` : "";
                    return `<option value="${tx.id}" ${idx === 0 ? "selected" : ""}>${escapeHtml(
                      acctPrefix
                    )}${escapeHtml(tx.posted_date)} · ${escapeHtml(
                      tx.payee || "Entry"
                    )} (${fmtCurrency(tx.amount)})</option>`;
                  })
                  .join("")}</select>
                 <button type="button" class="btn btn-primary btn-sm" data-link-due-capex="${
                   dc.id
                 }" data-expected-version="${dc.version || 1}">Link to register entry</button>`
              : "";
          const acctSuffix = dc.funding_account_name ? ` in ${dc.funding_account_name}` : "";
          const dueDateLabel = String(dc.next_due_date || dc.target_date || "");
          banners.push(`
            <div class="accounting-prompt-banner" role="status" data-accounting-prompt="due-big-purchase">
              <span>Big purchase (due ${escapeHtml(dueDateLabel)}): <strong>${escapeHtml(
            dc.name
          )}</strong> (${fmtCurrency(dcAmtAbs)} reserved${escapeHtml(
            acctSuffix
          )}) — link the paid register entry or mark completed so it isn't counted twice.</span>
              <div class="button-row">
                ${linkControlsHtml}
                <button type="button" class="btn btn-sm" data-complete-capex="${
                  dc.id
                }" data-expected-version="${dc.version || 1}">Mark completed</button>
              </div>
            </div>`);
        });
      }
    }

    return banners.join("");
  }

  function buildRegisterDisplayModel(state) {
    const wData = state?.widgets?.account_registers || {};
    const allAccounts = wData.accounts || [];
    const stateTxs = wData.transactions || [];

    if (
      S.SELECTED_REGISTER_ACCOUNT_ID !== "all" &&
      !allAccounts.some((a) => String(a.id) === String(S.SELECTED_REGISTER_ACCOUNT_ID))
    ) {
      S.SELECTED_REGISTER_ACCOUNT_ID = "all";
    }

    const closedCount = allAccounts.filter((a) => Boolean(a.is_closed)).length;
    const filteredVisibleAccounts = allAccounts.filter(
      (a) =>
        S.SHOW_CLOSED_ACCOUNTS ||
        !a.is_closed ||
        String(a.id) === String(S.SELECTED_REGISTER_ACCOUNT_ID)
    );
    const visibleAccounts = A.sortAccountsList(filteredVisibleAccounts);

    const defaultOpenAcct = allAccounts.find((a) => !a.is_closed) || allAccounts[0];
    let targetAcctId = defaultOpenAcct ? Number(defaultOpenAcct.id) : 0;
    if (S.SELECTED_REGISTER_ACCOUNT_ID !== "all") {
      targetAcctId = Number(S.SELECTED_REGISTER_ACCOUNT_ID);
    } else if (
      S.ACTIVE_TARGET_ACCOUNT_ID &&
      allAccounts.some((a) => Number(a.id) === Number(S.ACTIVE_TARGET_ACCOUNT_ID))
    ) {
      targetAcctId = Number(S.ACTIVE_TARGET_ACCOUNT_ID);
    }
    S.ACTIVE_TARGET_ACCOUNT_ID = targetAcctId || null;

    const selectedAcctObj =
      S.SELECTED_REGISTER_ACCOUNT_ID !== "all"
        ? allAccounts.find((a) => String(a.id) === String(S.SELECTED_REGISTER_ACCOUNT_ID))
        : null;

    const showAccountCol = S.SELECTED_REGISTER_ACCOUNT_ID === "all";
    const showSharesCol = selectedAcctObj
      ? INVESTMENT_ACCOUNT_TYPES.has(String(selectedAcctObj.account_type || "").toLowerCase())
      : visibleAccounts.some((a) =>
        INVESTMENT_ACCOUNT_TYPES.has(String(a.account_type || "").toLowerCase())
      );

    const supersededCount = (
      selectedAcctObj
        ? [selectedAcctObj]
        : allAccounts.filter((a) => S.SHOW_CLOSED_ACCOUNTS || !a.is_closed)
    ).reduce((acc, a) => acc + Number(a.superseded_transaction_count || 0), 0);

    const clampedLimit = Math.min(5000, Math.max(25, Number(S.REGISTER_ROW_LIMIT || 50)));
    let filteredTxs = [];
    let isTruncated = false;
    let totalMatching = 0;
    let hiddenAfterEndCount = 0;

    if (S.REGISTER_QUERY_RESULT && Array.isArray(S.REGISTER_QUERY_RESULT.transactions)) {
      filteredTxs = S.REGISTER_QUERY_RESULT.transactions;
      isTruncated =
        Boolean(S.REGISTER_QUERY_RESULT.truncated) ||
        Number(S.REGISTER_QUERY_RESULT.total_count || 0) > filteredTxs.length ||
        filteredTxs.length > clampedLimit;
      totalMatching = Math.max(Number(S.REGISTER_QUERY_RESULT.total_count || 0), filteredTxs.length);
      hiddenAfterEndCount = S.REGISTER_END_DATE
        ? Number(S.REGISTER_QUERY_RESULT.hidden_after_end_count || 0)
        : 0;
    } else {
      filteredTxs = A.sortTransactionsClientSide(
        A.filterTransactionsClientSide(stateTxs, allAccounts, state, {
          skipDateFilter: false,
        })
      );
      const scopedAccounts = selectedAcctObj
        ? [selectedAcctObj]
        : allAccounts.filter((a) => S.SHOW_CLOSED_ACCOUNTS || !a.is_closed);
      const hasPreviewCapAccount = scopedAccounts.some(
        (a) =>
          Number(a.transaction_count || 0) > 500 ||
          (S.SHOW_SUPERSEDED_ENTRIES &&
            Number(a.transaction_count || 0) + Number(a.superseded_transaction_count || 0) > 500)
      );
      const totalScopedRows = scopedAccounts.reduce(
        (acc, a) =>
          acc +
          Number(a.transaction_count || 0) +
          (S.SHOW_SUPERSEDED_ENTRIES ? Number(a.superseded_transaction_count || 0) : 0),
        0
      );
      const hasNonDateNarrowingFilter =
        S.SELECTED_REGISTER_CATEGORY !== "all" ||
        Boolean(S.SELECTED_EXACT_CATEGORY_KEY) ||
        Boolean(S.REGISTER_SEARCH_QUERY.trim());
      const previewCappedAt500 =
        hasPreviewCapAccount &&
        (!hasNonDateNarrowingFilter && S.REGISTER_RANGE === "all"
          ? totalScopedRows > filteredTxs.length
          : filteredTxs.length >= 500 && totalScopedRows > filteredTxs.length);
      isTruncated = filteredTxs.length > clampedLimit || previewCappedAt500;
      totalMatching = previewCappedAt500
        ? Math.max(totalScopedRows, filteredTxs.length)
        : filteredTxs.length;
      if (S.REGISTER_END_DATE) {
        const matchesWithoutEnd = A.filterTransactionsClientSide(stateTxs, allAccounts, state, {
          skipDateFilter: true,
        });
        hiddenAfterEndCount = matchesWithoutEnd.filter(
          (t) => String(t.posted_date || "").slice(0, 10) > S.REGISTER_END_DATE
        ).length;
      }
    }
    const visibleTxs = filteredTxs.slice(0, clampedLimit);
    const showRunningCashCol = S.REGISTER_SORT_BY === "date" && S.REGISTER_SORT_DIR === "desc";
    const selectableIds = visibleTxs
      .filter((t) => String(t.reconcile_status || "active") !== "superseded")
      .map((t) => Number(t.id));
    const selectableSet = new Set(selectableIds);
    Array.from(S.SELECTED_TX_IDS).forEach((id) => {
      if (!selectableSet.has(Number(id))) {
        S.SELECTED_TX_IDS.delete(id);
      }
    });
    const allVisibleSelected =
      selectableIds.length > 0 && selectableIds.every((id) => S.SELECTED_TX_IDS.has(id));
    const todayStr =
      String(state?.widgets?.account_registers?.as_of_date || "").slice(0, 10) || todayIsoLocal();

    const acctTypeById = new Map(
      allAccounts.map((a) => [String(a.id), String(a.account_type || "").toLowerCase()])
    );
    const tierByCat = WC.domain.getCategoryFlowGroupMap();
    const hasCategoryFilter =
      Boolean(S.SELECTED_EXACT_CATEGORY_KEY) || S.SELECTED_REGISTER_CATEGORY !== "all";
    const colCount =
      7 +
      (showAccountCol ? 1 : 0) +
      (showSharesCol ? 1 : 0) +
      (showRunningCashCol ? 1 : 0);

    const txRowsHtml =
      visibleTxs.length > 0
        ? visibleTxs
          .map((t) => {
            const txIdNum = Number(t.id);
            const shDelta = Number(t.shares_delta || 0);
            const price = Number(t.price_per_share || 0);
            const cashAmt = Number(t.amount || 0);
            const isSplitRow =
              Boolean(t.is_split) && Array.isArray(t.splits) && t.splits.length > 0;
            const isExpanded = isSplitRow && S.EXPANDED_SPLIT_TX_IDS.has(txIdNum);
            const rowAcctType = acctTypeById.get(String(t.account_id)) || "";
            const sharesCell =
              t.ticker && Math.abs(shDelta) > 0
                ? `${shDelta > 0 ? "+" : ""}${fmtShares(shDelta)} ${escapeHtml(t.ticker)}${price > 0 ? " @ $" + price.toFixed(2) : ""
                }`
                : "—";
            const cashCell =
              Math.abs(cashAmt) >= 0.005 || isSplitRow
                ? `<span class="${cashAmt > 0 ? "text-green" : cashAmt < 0 ? "text-red" : ""
                }">${fmtSignedCurrency(cashAmt)}</span>`
                : "—";
            const { displayPayee, descExtra, isSupersededRow } = formatRegisterPayeeAndExtras(t);
            const isPlainEditable = A.isPlainInlineEditableTx(t);
            const canOpenModalFromCell = !isSupersededRow && !isPlainEditable;
            const isRowSelected = !isSupersededRow && S.SELECTED_TX_IDS.has(txIdNum);
            const isUpcomingRow =
              !isSupersededRow &&
              (typeof t.is_upcoming === "boolean"
                ? t.is_upcoming
                : String(t.posted_date || "").slice(0, 10) > todayStr);

            let categoryCellHtml = escapeHtml(txCategoryLabel(t.category));
            let breakdownRowHtml = "";
            if (isSplitRow) {
              const formatSplitLineLabel = (sp) => {
                const spCatKey = String(sp.category || "").toLowerCase();
                if (sp.transfer_account_id !== null && sp.transfer_account_id !== undefined) {
                  const spAmtNum = Number(sp.amount || 0);
                  const counterpartName =
                    sp.counterpart_account_name || "Account #" + sp.transfer_account_id;
                  const xferBase =
                    spAmtNum < -0.004
                      ? `Transfer to ${counterpartName}`
                      : spAmtNum > 0.004
                      ? `Transfer from ${counterpartName}`
                      : `Transfer ↔ ${counterpartName}`;
                  return RETIREMENT_DISTRIBUTION_SPLIT_CATS.has(spCatKey)
                    ? `${txCategoryLabel(spCatKey)} · ${xferBase}`
                    : xferBase;
                }
                return txCategoryLabel(sp.category);
              };
              let matchedNoteHtml = "";
              if (hasCategoryFilter) {
                const matchedSplits = t.splits.filter((sp) =>
                  A.doesSplitLineMatchCategoryFilter(sp, rowAcctType, tierByCat)
                );
                if (matchedSplits.length > 0) {
                  const matchedLabels = matchedSplits.map(
                    (sp) => `${formatSplitLineLabel(sp)} (${fmtSignedCurrency(sp.amount)})`
                  );
                  matchedNoteHtml = `<div class="split-match-note">Matched split: ${escapeHtml(
                    matchedLabels.join(", ")
                  )}</div>`;
                }
              }
              categoryCellHtml = `
                  <button
                    type="button"
                    class="split-toggle-btn"
                    data-toggle-split-tx="${t.id}"
                    aria-expanded="${isExpanded ? "true" : "false"}"
                  >${isExpanded ? "▾" : "▸"} Split (${t.splits.length})</button>${matchedNoteHtml}`;

              if (isExpanded) {
                const splitItemsHtml = t.splits
                  .map((sp) => {
                    const spAmt = Number(sp.amount || 0);
                    const spTargetLbl = formatSplitLineLabel(sp);
                    const spMemoHtml = sp.memo
                      ? ` <span class="split-breakdown-memo">· ${escapeHtml(sp.memo)}</span>`
                      : "";
                    return `
                        <div class="split-breakdown-item">
                          <div>
                            <span class="split-breakdown-label">${escapeHtml(spTargetLbl)}</span>${spMemoHtml}
                          </div>
                          <span class="${spAmt > 0 ? "text-green" : "text-red"}">${fmtSignedCurrency(
                      spAmt
                    )}</span>
                        </div>`;
                  })
                  .join("");
                breakdownRowHtml = `
        <tr class="split-breakdown-row" data-split-breakdown-for="${t.id}">
          <td colspan="${colCount}">
            <div class="split-breakdown-list">${splitItemsHtml}</div>
          </td>
        </tr>`;
              }
            }

            const isCoSupersededSplit =
              isSupersededRow && (Boolean(t.is_split) || Boolean(t.parent_split_tx_id));
            const isCoSupersededTransfer =
              isSupersededRow &&
              !isCoSupersededSplit &&
              (Boolean(t.transfer_tx_id) ||
                (t.transfer_account_id !== null && t.transfer_account_id !== undefined));
            const restoreBtnLabel = isCoSupersededSplit
              ? "Restore split"
              : isCoSupersededTransfer
              ? "Restore transfer"
              : "Restore";
            const restoreAriaLabel = isCoSupersededSplit
              ? "Restore all legs of this superseded split"
              : isCoSupersededTransfer
              ? "Restore both sides of this superseded transfer"
              : "Restore this superseded manual entry back to active";
            const rowActionButtonsHtml = isSupersededRow
              ? `<button type="button" class="btn btn-sm" data-restore-tx="${t.id}" data-expected-version="${Number(
                t.version || 1
              )}" aria-label="${restoreAriaLabel}">${restoreBtnLabel}</button>`
              : `<button type="button" class="btn btn-sm" data-edit-tx="${t.id}">Edit</button>`;

            const trCls = [
              isSupersededRow ? "superseded-tx-row" : "",
              isUpcomingRow ? "upcoming-tx-row" : "",
            ]
              .filter(Boolean)
              .join(" ");

            const cellCls = isPlainEditable
              ? "register-editable-cell"
              : canOpenModalFromCell
                ? "register-modal-cell"
                : "";
            const cellAttr = (fieldName) =>
              isPlainEditable
                ? `data-inline-cell="${fieldName}" data-tx-id="${t.id}"`
                : canOpenModalFromCell
                  ? `data-open-tx-modal="${t.id}"`
                  : "";

            const selectCellHtml = isSupersededRow
              ? `<td class="register-select-col"></td>`
              : `<td class="register-select-col"><input type="checkbox" data-select-tx-id="${t.id
              }" aria-label="Select entry ${escapeHtml(
                displayPayee || t.ticker || t.posted_date
              )}" ${isRowSelected ? "checked" : ""}></td>`;

            return `
        <tr class="${trCls}" data-tx-row-id="${t.id}">
          ${selectCellHtml}
          <th scope="row" class="register-date-cell ${cellCls}" ${cellAttr("date")}>${escapeHtml(
              t.posted_date
            )}</th>
          ${showAccountCol ? `<td>${escapeHtml(t.account_name)}</td>` : ""}
          <td><span class="${txTypePillClass(t.tx_type)}">${escapeHtml(txTypeLabel(t.tx_type))}</span>${isUpcomingRow ? ' <span class="tx-upcoming-badge">Upcoming</span>' : ""
              }</td>
          <td class="${cellCls}" ${cellAttr("payee")}><span class="${isSupersededRow ? "tx-superseded-payee" : ""
              }">${escapeHtml(displayPayee)}</span> ${descExtra ? "· " + descExtra : ""}</td>
          <td class="${isSplitRow ? "" : cellCls}" ${isSplitRow ? "" : cellAttr("category")
              }>${categoryCellHtml}</td>
          ${showSharesCol ? `<td class="num-col">${sharesCell}</td>` : ""}
          <td class="num-col ${cellCls}" ${cellAttr("amount")}>${cashCell}</td>
          ${showRunningCashCol
                ? `<td class="num-col" data-running-cash-for="${t.id}">${fmtCurrencyExact(
                  t.running_cash
                )}</td>`
                : ""
              }
          <td class="row-actions">${rowActionButtonsHtml}</td>
        </tr>${breakdownRowHtml}`;
          })
          .join("")
        : `<tr><td colspan="${colCount}">No transactions recorded${selectedAcctObj ? " for " + escapeHtml(selectedAcctObj.name) : ""
        }${S.SELECTED_REGISTER_CATEGORY !== "all" ||
          S.SELECTED_EXACT_CATEGORY_KEY ||
          S.REGISTER_SEARCH_QUERY.trim() ||
          S.REGISTER_RANGE !== "all"
          ? " matching your filter"
          : ""
        }. Use “Set opening balances…”, “Import bank / brokerage statement”, or “+ Add entry”.</td></tr>`;

    return {
      allAccounts,
      visibleAccounts,
      closedCount,
      supersededCount,
      targetAcctId,
      selectedAcctObj,
      showAccountCol,
      showSharesCol,
      showRunningCashCol,
      allVisibleSelected,
      selectableCount: selectableIds.length,
      visibleTxs,
      isTruncated,
      totalMatching,
      hiddenAfterEndCount,
      txRowsHtml,
    };
  }

  function renderRegisterTableHtml(model) {
    const runningCashHeader = model.showAccountCol ? "Account cash" : "Running cash";
    return `
      <table class="data-table">
        <thead>
          <tr>
            <th scope="col" class="register-select-col">
              <input
                type="checkbox"
                id="register-select-all-checkbox"
                aria-label="Select all visible register entries"
                ${model.allVisibleSelected ? "checked" : ""}
                ${model.selectableCount === 0 ? "disabled" : ""}
              >
            </th>
            ${renderSortableRegisterTh("date", "Date", false)}
            ${model.showAccountCol ? '<th scope="col">Account</th>' : ""}
            <th scope="col">Type</th>
            ${renderSortableRegisterTh("payee", "Description / Security", false)}
            ${renderSortableRegisterTh("category", "Category", false)}
            ${model.showSharesCol ? '<th scope="col" class="num-col">Shares</th>' : ""}
            ${renderSortableRegisterTh("amount", "Cash ±", true)}
            ${model.showRunningCashCol ? `<th scope="col" class="num-col">${runningCashHeader}</th>` : ""}
            <th scope="col"></th>
          </tr>
        </thead>
        <tbody id="register-tx-tbody">${model.txRowsHtml}</tbody>
      </table>`;
  }

  function syncRegisterBulkActionBarDom() {
    const bulkBar = document.getElementById("register-bulk-action-bar");
    if (!bulkBar) return;
    const count = S.SELECTED_TX_IDS.size;
    bulkBar.hidden = count === 0;
    const cntEl = document.getElementById("register-bulk-selected-count");
    if (cntEl) {
      cntEl.innerHTML = `<strong>${count}</strong> ${count === 1 ? "entry" : "entries"} selected`;
    }
    const catSel = document.getElementById("register-bulk-category-select");
    const catFilter = document.getElementById("register-bulk-category-filter");
    if (catSel) {
      const prev = catSel.value || "groceries";
      catSel.innerHTML = A.buildInlineCategoryOptionsHtml(prev);
      catSel.value = prev;
      if (catFilter) {
        if (count === 0) catFilter.value = "";
        WC.ui.syncCategorySelectFilterSnapshot(catSel, catFilter);
        WC.ui.bindCategorySelectFilter(catFilter, catSel);
      }
    }
  }

  function updateRegisterTableDomOnly({ preserveSortBtnCol = "" } = {}) {
    A.cancelInlineCellEdit?.();
    S.ACTIVE_INLINE_EDIT = null;
    const state = WC.state.payload;
    if (!state) return;
    const model = buildRegisterDisplayModel(state);

    const promptsHost = document.getElementById("register-accounting-prompts-host");
    if (promptsHost) {
      promptsHost.innerHTML = renderAccountingPromptsHtml(state, model.selectedAcctObj);
    }

    const wrapper = document.getElementById("register-tx-table-wrapper");
    if (wrapper) {
      wrapper.innerHTML = renderRegisterTableHtml(model);
    }

    const sortStatusEl = document.getElementById("register-sort-status");
    if (sortStatusEl) {
      sortStatusEl.textContent = S.REGISTER_SORT_ANNOUNCEMENT;
    }

    syncRegisterBulkActionBarDom();

    const hiddenFutureBar = document.getElementById("register-hidden-future-bar");
    if (hiddenFutureBar) {
      const showHiddenFuture = Boolean(S.REGISTER_END_DATE) && model.hiddenAfterEndCount > 0;
      if (showHiddenFuture) {
        hiddenFutureBar.hidden = false;
        hiddenFutureBar.innerHTML = `<span>${model.hiddenAfterEndCount} ${model.hiddenAfterEndCount === 1 ? "entry" : "entries"
          } after ${escapeHtml(
            S.REGISTER_END_DATE
          )} not shown.</span> <button type="button" class="btn-link" id="btn-clear-register-end-date">Clear end date</button>`;
      } else {
        hiddenFutureBar.hidden = true;
        hiddenFutureBar.innerHTML = "";
      }
    }

    const truncNote = document.getElementById("register-truncated-hint");
    if (truncNote) {
      if (model.isTruncated) {
        truncNote.hidden = false;
        truncNote.innerHTML = `<span>Showing newest ${model.visibleTxs.length.toLocaleString(
          "en-US"
        )} of ${model.totalMatching.toLocaleString(
          "en-US"
        )} matching entries — narrow filters or raise Max rows.</span> <button type="button" class="btn btn-sm" id="btn-register-load-more">Load older entries</button>`;
      } else {
        truncNote.hidden = true;
        truncNote.innerHTML = "";
      }
    }

    const titleEl = document.getElementById("register-detail-title");
    if (titleEl) {
      titleEl.textContent = formatRegisterDetailTitle(model);
    }
    const sinkInfoBtn = document.getElementById("btn-account-sinking-fund-info");
    if (sinkInfoBtn) {
      sinkInfoBtn.hidden = !(
        model.selectedAcctObj &&
        !model.selectedAcctObj.is_closed &&
        Number(model.selectedAcctObj.capex_item_count || 0) > 0
      );
    }

    const clearBtn = document.getElementById("btn-reset-register-filter");
    if (clearBtn) {
      const hasFilter =
        S.SELECTED_REGISTER_ACCOUNT_ID !== "all" ||
        S.SELECTED_REGISTER_CATEGORY !== "all" ||
        Boolean(S.SELECTED_EXACT_CATEGORY_KEY) ||
        Boolean(S.REGISTER_SEARCH_QUERY.trim());
      clearBtn.hidden = !hasFilter;
    }

    document.querySelectorAll("[data-register-range]").forEach((btn) => {
      const active = btn.getAttribute("data-register-range") === S.REGISTER_RANGE;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-pressed", active ? "true" : "false");
    });

    if (preserveSortBtnCol && wrapper) {
      const sortBtn = wrapper.querySelector(
        `button[data-sort-register="${preserveSortBtnCol}"]`
      );
      if (sortBtn && typeof sortBtn.focus === "function") {
        sortBtn.focus();
      }
    }
  }

  function renderSortableAccountTh(colKey, label, isNumeric = false) {
    const isActive = S.ACCOUNT_SORT_COL === colKey;
    const ariaSortAttr = isActive
      ? ` aria-sort="${S.ACCOUNT_SORT_DIR === "asc" ? "ascending" : "descending"}"`
      : "";
    const arrow = isActive ? (S.ACCOUNT_SORT_DIR === "asc" ? "▲" : "▼") : "↕";
    return `
      <th scope="col"${isNumeric ? ' class="num-col"' : ""}${ariaSortAttr}>
        <button type="button" class="table-sort-btn" data-sort-accounts="${colKey}">
          <span>${escapeHtml(label)}</span>
          <span class="sort-indicator" aria-hidden="true">${arrow}</span>
        </button>
      </th>`;
  }

  function renderAccountRegistersHtml(state) {
    syncPortfoliosFromPayload(state);
    const model = buildRegisterDisplayModel(state);

    const acctRowsHtml =
      model.visibleAccounts.length > 0
        ? model.visibleAccounts
          .map((a) => {
            const isSelected = String(a.id) === String(S.SELECTED_REGISTER_ACCOUNT_ID);
            const isClosed = Boolean(a.is_closed);
            const invVal = Number(a.invested_value || 0);
            const curType = String(a.account_type || "").toLowerCase();
            const isInv = INVESTMENT_ACCOUNT_TYPES.has(curType);
            const portId = a.portfolio_id || "primary";
            const portBadgeHtml = isInv
              ? `<span class="badge-muted" data-acct-portfolio-badge="${escapeHtml(
                portId
              )}">${escapeHtml(resolvePortfolioName(portId))}</span>`
              : "";
            const rowClasses = [
              isSelected ? "active-acct-row" : "",
              isClosed ? "closed-acct-row" : "",
            ]
              .filter(Boolean)
              .join(" ");

            const inheritedTag = formatInheritedAccountTag(a);
            const isCashBearing =
              curType === "checking" || curType === "savings" || curType === "cash";
            const isDebtBearing = curType === "credit_card" || curType === "loan";
            const apyPct = WC.domain.apyYieldToPct(a.apy_yield);
            const rateBadgeHtml =
              isCashBearing && Number.isFinite(apyPct) && apyPct > 0
                ? ` <span class="badge-green">${escapeHtml(apyPct.toFixed(2))}% APY</span>`
                : isDebtBearing && Number.isFinite(apyPct) && apyPct > 0
                  ? ` <span class="badge-crimson">${escapeHtml(apyPct.toFixed(2))}% APR</span>`
                  : "";
            const employerPlanTag =
              !a.is_inherited &&
                Boolean(a.is_employer_plan) &&
                (curType === "traditional" || curType === "roth")
                ? "Current employer plan"
                : "";
            return `
        <tr class="${rowClasses}" data-acct-row-id="${a.id}">
          <th scope="row">
            <button type="button" class="acct-name-link-btn" data-select-register-account="${a.id}">${escapeHtml(
              a.name
            )}</button>
            ${isClosed ? ' <span class="badge-muted">Hidden</span>' : ""}
            ${portBadgeHtml ? `<div>${portBadgeHtml}</div>` : ""}
          </th>
          <td>${escapeHtml(acctTypeLabel(a.account_type))}${rateBadgeHtml}${inheritedTag
                ? `<span class="acct-inherited-meta">${escapeHtml(inheritedTag)}</span>`
                : employerPlanTag
                  ? `<span class="acct-inherited-meta">${escapeHtml(employerPlanTag)}</span>`
                  : ""
              }</td>
          <td class="num-col" data-acct-cash-for="${a.id}">${fmtCurrency(a.cash_balance)}</td>
          <td class="num-col">${invVal > 0 ? fmtCurrency(invVal) : "—"}</td>
          <td class="num-col" data-acct-total-for="${a.id}">${renderAccountTotalCellInnerHtml(a)}</td>
          <td class="row-actions">
            ${a.csv_column_mapping && Object.keys(a.csv_column_mapping).length > 0
                ? `<span class="freshness-badge">CSV saved</span>`
                : ""
              }
            <button type="button" class="btn btn-sm" data-edit-account="${a.id}">Edit</button>
            <button type="button" class="btn btn-sm" data-reconcile-account="${a.id}">${Number(a.unreconciled_download_count || 0) > 0
                ? `Reconcile (${Number(a.unreconciled_download_count)})`
                : "Reconcile"
              }</button>
          </td>
        </tr>`;
          })
          .join("")
        : model.allAccounts.length > 0
          ? `<tr><td colspan="6">All ${model.allAccounts.length} accounts are hidden. Check “Show hidden accounts (${model.closedCount})” above to view or unhide them.</td></tr>`
          : `<tr><td colspan="6">No accounts registered yet. Follow the 3-minute setup above, choose “Add account”, or load demo data.</td></tr>`;

    const singlePos = model.selectedAcctObj ? model.selectedAcctObj.positions || [] : [];
    const singlePosTotalVal = singlePos.reduce((s, p) => s + Number(p.market_value || 0), 0);
    const singleAccountPositionsSummaryHtml =
      model.selectedAcctObj && singlePos.length > 0
        ? `
      <details class="positions-details">
        <summary>${singlePos.length} security position${singlePos.length === 1 ? "" : "s"
        } in ${escapeHtml(model.selectedAcctObj.name)} (${fmtCurrency(
          singlePosTotalVal
        )}) — full positions table on Portfolios tab</summary>
        <div tabindex="0" role="region" aria-label="Share holdings in selected account" class="table-wrapper">
          <table class="data-table">
            <thead>
              <tr>
                <th>Ticker</th>
                <th class="num-col">Shares</th>
                <th class="num-col">Cost basis</th>
                <th class="num-col">Price</th>
                <th class="num-col">Market value</th>
              </tr>
            </thead>
            <tbody>
              ${singlePos
          .map(
            (p) => `
                <tr>
                  <th scope="row">${escapeHtml(p.ticker)}</th>
                  <td class="num-col">${fmtShares(p.shares)}</td>
                  <td class="num-col">${fmtCurrency(p.cost_basis_total)}</td>
                  <td class="num-col">${fmtCurrencyExact(p.live_price)}</td>
                  <td class="num-col"><strong>${fmtCurrency(p.market_value)}</strong></td>
                </tr>`
          )
          .join("")}
            </tbody>
          </table>
        </div>
      </details>`
        : "";

    const filterAcctOpts = [
      `<option value="all" ${S.SELECTED_REGISTER_ACCOUNT_ID === "all" ? "selected" : ""
      }>All accounts</option>`,
    ]
      .concat(
        model.visibleAccounts.map(
          (a) =>
            `<option value="${a.id}" ${String(a.id) === String(S.SELECTED_REGISTER_ACCOUNT_ID) ? "selected" : ""
            }>${escapeHtml(a.name)} (${escapeHtml(acctTypeLabel(a.account_type))})</option>`
        )
      )
      .join("");

    const rangePill = (key, label) => {
      const active = S.REGISTER_RANGE === key;
      return `<button type="button" class="pill-btn ${active ? "is-active" : ""}" data-register-range="${key}" aria-pressed="${active ? "true" : "false"
        }">${label}</button>`;
    };

    const defRangeDates = A.computeRangeDates("1y");
    const hasCustomDateFilter =
      S.REGISTER_RANGE !== "1y" ||
      S.REGISTER_START_DATE !== defRangeDates.start ||
      Boolean(S.REGISTER_END_DATE);
    const hasActiveFilter =
      S.SELECTED_REGISTER_ACCOUNT_ID !== "all" ||
      S.SELECTED_REGISTER_CATEGORY !== "all" ||
      Boolean(S.SELECTED_EXACT_CATEGORY_KEY) ||
      Boolean(S.REGISTER_SEARCH_QUERY.trim()) ||
      hasCustomDateFilter;

    const detailTitle = formatRegisterDetailTitle(model);
    const showHiddenFutureBar = Boolean(S.REGISTER_END_DATE) && model.hiddenAfterEndCount > 0;

    return `
      ${renderThreeMinuteQuickStartHtml()}

      <div class="accounts-top-bar">
        <div class="button-row">
          <button type="button" class="btn btn-primary btn-sm" data-open-dialog="account-add-dialog">Add account</button>
          <button type="button" class="btn btn-sm" data-open-dialog="opening-setup-dialog">Set opening balances…</button>
          <button type="button" class="btn btn-sm" data-open-dialog="import-dialog">Import bank / brokerage statement</button>
          <button type="button" class="btn btn-sm" data-open-dialog="reconcile-dialog">Reconcile</button>
          <button type="button" class="btn btn-sm" id="btn-accounts-add-capex">Add big purchase…</button>
          <button type="button" class="btn btn-sm" id="btn-accounts-file-ops">Data files &amp; app imports →</button>
        </div>
        <div class="button-row">
          <label class="checkbox-inline" for="show-closed-accounts-toggle">
            <input
              type="checkbox"
              id="show-closed-accounts-toggle"
              data-action="toggle-show-closed"
              ${S.SHOW_CLOSED_ACCOUNTS ? "checked" : ""}
            >
            <span>Show hidden accounts (${model.closedCount})</span>
          </label>
        </div>
      </div>

      <div class="sr-only" role="status" aria-live="polite" id="accounts-sort-status">${escapeHtml(
      S.ACCOUNT_SORT_ANNOUNCEMENT
    )}</div>

      <div tabindex="0" role="region" aria-label="Unified Accounts List" class="table-wrapper">
        <table class="data-table">
          <thead>
            <tr>
              ${renderSortableAccountTh("name", "Account", false)}
              ${renderSortableAccountTh("type", "Type", false)}
              ${renderSortableAccountTh("cash", "Cash", true)}
              ${renderSortableAccountTh("investments", "Investments", true)}
              ${renderSortableAccountTh("total", "Total balance", true)}
              <th scope="col">Actions</th>
            </tr>
          </thead>
          <tbody id="register-accounts-tbody">${acctRowsHtml}</tbody>
        </table>
      </div>

      <section id="account-detail-section" class="account-detail" aria-label="Account register">
        <div class="account-detail-head">
          <div class="field-label-row">
            <h3 id="register-detail-title">${escapeHtml(detailTitle)}</h3>
            <button
              type="button"
              class="info-popover-btn"
              id="btn-account-sinking-fund-info"
              popovertarget="account-sinking-fund-popover"
              aria-label="How After big purchases is calculated"
              ${
                model.selectedAcctObj &&
                !model.selectedAcctObj.is_closed &&
                Number(model.selectedAcctObj.capex_item_count || 0) > 0
                  ? ""
                  : "hidden"
              }
            >ⓘ</button>
          </div>
          <div class="button-row">
            <button type="button" class="btn btn-sm" id="btn-register-export-csv">Export CSV</button>
            <button type="button" class="btn btn-primary btn-sm" id="btn-add-register-entry" data-open-dialog="transaction-add-dialog">+ Add entry</button>
          </div>
        </div>

        <div id="register-accounting-prompts-host">${renderAccountingPromptsHtml(
      state,
      model.selectedAcctObj
    )}</div>

        ${singleAccountPositionsSummaryHtml}

        <search class="register-toolbar" aria-label="Filter register entries">
          <span class="register-filter-label" aria-hidden="true">Filter</span>
          <select id="register-account-filter" data-action="filter-register-account" aria-label="Account filter">${filterAcctOpts}</select>
          <div class="pill-group" role="group" aria-label="Register date range">
            ${rangePill("1y", "1Y")}
            ${rangePill("ytd", "YTD")}
            ${rangePill("all", "All")}
          </div>
          <label class="inline-control">
            From
            <input type="date" id="register-start-date" value="${escapeHtml(S.REGISTER_START_DATE)}" aria-label="Register from date">
          </label>
          <label class="inline-control">
            To
            <input type="date" id="register-end-date" value="${escapeHtml(S.REGISTER_END_DATE)}" aria-label="Register to date">
          </label>
          <select id="register-category-filter" data-action="filter-register-category" aria-label="Category filter">
            ${A.buildRegisterCategoryFilterOptionsHtml()}
          </select>
          <input
            type="search"
            id="register-search-input"
            data-action="search-register"
            value="${escapeHtml(S.REGISTER_SEARCH_QUERY)}"
            placeholder="Search payee, ticker, memo…"
            autocorrect="off"
            autocapitalize="none"
            spellcheck="false"
            aria-label="Search register"
          >
          <label class="inline-control">
            Max rows
            <input
              type="number"
              id="register-row-limit-input"
              data-action="change-register-row-limit"
              ${WC.bounds.attrs("register_row_limit")}
              value="${S.REGISTER_ROW_LIMIT}"
              aria-label="Maximum register rows"
            >
          </label>
          <label class="checkbox-inline" for="register-show-superseded">
            <input
              type="checkbox"
              id="register-show-superseded"
              data-action="toggle-show-superseded"
              ${S.SHOW_SUPERSEDED_ENTRIES ? "checked" : ""}
            >
            <span>Show superseded (${model.supersededCount})</span>
          </label>
          <button
            type="button"
            class="btn btn-sm btn-filter-clear"
            id="btn-reset-register-filter"
            data-reset-register-filter="true"
            ${hasActiveFilter ? "" : "hidden"}
          >Clear filter ✕</button>
        </search>

        <div id="register-hidden-future-bar" class="register-hidden-future-bar" ${showHiddenFutureBar ? "" : "hidden"
      }>${showHiddenFutureBar
        ? `<span>${model.hiddenAfterEndCount} ${model.hiddenAfterEndCount === 1 ? "entry" : "entries"
        } after ${escapeHtml(
          S.REGISTER_END_DATE
        )} not shown.</span> <button type="button" class="btn-link" id="btn-clear-register-end-date">Clear end date</button>`
        : ""
      }</div>

        <div id="register-truncated-hint" class="field-hint register-load-more-bar" ${model.isTruncated ? "" : "hidden"
      }>${model.isTruncated
        ? `<span>Showing newest ${model.visibleTxs.length.toLocaleString(
          "en-US"
        )} of ${model.totalMatching.toLocaleString(
          "en-US"
        )} matching entries — narrow filters or raise Max rows.</span> <button type="button" class="btn btn-sm" id="btn-register-load-more">Load older entries</button>`
        : ""
      }</div>

        <div id="register-bulk-action-bar" class="register-bulk-bar" ${S.SELECTED_TX_IDS.size > 0 ? "" : "hidden"
      }>
          <span id="register-bulk-selected-count"><strong>${S.SELECTED_TX_IDS.size
      }</strong> ${S.SELECTED_TX_IDS.size === 1 ? "entry" : "entries"} selected</span>
          <div class="register-bulk-bar-actions">
            <div class="cat-combobox-wrap">
              <input
                type="text"
                id="register-bulk-category-filter"
                class="cat-combobox-input"
                data-single-cat-combobox="true"
                role="combobox"
                aria-autocomplete="list"
                aria-expanded="false"
                aria-controls="register-bulk-category-listbox"
                placeholder="Search or choose category…"
                autocorrect="off"
                autocapitalize="none"
                spellcheck="false"
                aria-label="Filter bulk category assignment"
              >
              <span class="cat-combobox-chevron" aria-hidden="true">▾</span>
              <label for="register-bulk-category-select" class="sr-only">Assign category to selected entries</label>
              <select id="register-bulk-category-select" class="sr-only" tabindex="-1" aria-label="Assign category to selected entries">${A.buildInlineCategoryOptionsHtml(
        "groceries"
      )}</select>
              <div id="register-bulk-category-listbox" class="inline-cat-dropdown cat-combobox-listbox" role="listbox" data-cat-combobox-listbox="true" hidden></div>
            </div>
            <button type="button" class="btn btn-primary btn-sm" id="btn-register-bulk-categorize">Apply category</button>
            <button type="button" class="btn btn-danger btn-sm" id="btn-register-bulk-delete">Delete selected…</button>
            <button type="button" class="btn btn-sm" id="btn-register-bulk-clear">Clear selection</button>
          </div>
        </div>

        <div class="sr-only" role="status" aria-live="polite" id="register-sort-status">${escapeHtml(
        S.REGISTER_SORT_ANNOUNCEMENT
      )}</div>

        <div id="register-tx-table-wrapper" tabindex="0" role="region" aria-label="Unified Account Transaction Register" class="table-wrapper">
          ${renderRegisterTableHtml(model)}
        </div>
      </section>
    `;
  }

  // -------------------------------------------------------------------------

  function syncAccountsDeferredRefreshNoteDom() {
    const noteEl = document.getElementById("accounts-deferred-refresh-note");
    if (noteEl) {
      noteEl.hidden = !(WC.state.accountsDirtyForFullPayload || S.PENDING_ACCOUNTS_RECALC);
    }
  }

  function renderGrid(gridEl, state) {
    A.cancelInlineCellEdit?.();
    S.ACTIVE_INLINE_EDIT = null;
    const isDeferredDirty = Boolean(
      WC.state.accountsDirtyForFullPayload || S.PENDING_ACCOUNTS_RECALC
    );
    gridEl.innerHTML = renderWidgetCard({
      widgetId: "account_registers",
      title: "Accounts & Register",
      headerHtml: `<span id="accounts-deferred-refresh-note" class="badge-muted" ${
        isDeferredDirty ? "" : "hidden"
      }>Register saved · Overview &amp; Projections refresh when you switch tabs.</span>`,
      isWide: true,
      bodyHtml: renderAccountRegistersHtml(state),
    });
    syncRegisterBulkActionBarDom();

    if (S.REGISTER_QUERY_RESULT === null) {
      A.fetchFilteredRegisterTransactions();
    }
    if (!S.PORTFOLIOS_LOADED) {
      refreshPortfoliosList();
    }
  }

  function openEditAccountDialog(acct) {
    if (!acct) return;
    const isRothAcct = String(acct.account_type || "").toLowerCase() === "roth";
    const defaultInhRule = isRothAcct ? "ten_year_no_annual" : "ten_year_annual_rmd";
    openAppDialog("account-add-dialog", {
      edit_account_id: String(acct.id),
      expected_version: String(acct.version || 1),
      name: acct.name || "",
      account_type: acct.account_type || "checking",
      owner: acct.owner || "person_1",
      portfolio_id: acct.portfolio_id || "primary",
      institution: acct.institution || "",
      apy_percent: String(
        Number(WC.domain.apyYieldToPct(acct.apy_yield).toFixed(4))
      ),
      notes: acct.notes || "",
      is_closed: Boolean(acct.is_closed),
      is_employer_plan: Boolean(acct.is_employer_plan),
      is_deductible_mortgage: Boolean(acct.is_deductible_mortgage),
      is_inherited: Boolean(acct.is_inherited),
      inherited_rule:
        acct.is_inherited && acct.inherited_rule && acct.inherited_rule !== "none"
          ? String(acct.inherited_rule)
          : defaultInhRule,
      inherited_final_year:
        acct.inherited_final_year !== null && acct.inherited_final_year !== undefined
          ? String(acct.inherited_final_year)
          : "",
      inherited_death_year:
        acct.inherited_death_year !== null && acct.inherited_death_year !== undefined
          ? String(acct.inherited_death_year)
          : "",
      inherited_recalc_spouse: Boolean(acct.inherited_recalc_spouse),
      inherited_initial_divisor:
        acct.inherited_initial_divisor !== null &&
          acct.inherited_initial_divisor !== undefined
          ? String(acct.inherited_initial_divisor)
          : "",
    });
    if (!S.PORTFOLIOS_LOADED) {
      refreshPortfoliosList();
    }
  }

  async function handleAccountsGridClick(e) {
    const addCapexBtn = e.target.closest("#btn-accounts-add-capex");
    if (addCapexBtn) {
      const prefId =
        S.SELECTED_REGISTER_ACCOUNT_ID !== "all"
          ? String(S.SELECTED_REGISTER_ACCOUNT_ID)
          : S.ACTIVE_TARGET_ACCOUNT_ID
          ? String(S.ACTIVE_TARGET_ACCOUNT_ID)
          : "";
      if (typeof WC.projections?.openAddCapexDialog === "function") {
        await WC.projections.openAddCapexDialog({
          preferredAccountId: prefId,
          preferCashAccount: true,
        });
      }
      return true;
    }
    const linkDueCapexBtn = e.target.closest("[data-link-due-capex]");
    if (linkDueCapexBtn) {
      const itemId = Number(linkDueCapexBtn.getAttribute("data-link-due-capex"));
      const expVer = Number(linkDueCapexBtn.getAttribute("data-expected-version") || 0);
      const txSel = document.querySelector(`select[data-due-capex-tx-select="${itemId}"]`);
      const txId = Number(txSel?.value || 0);
      if (itemId > 0 && txId > 0 && typeof WC.projections?.completeCapexItemById === "function") {
        await WC.projections.completeCapexItemById(itemId, {
          linkedTransactionId: txId,
          expectedVersion: expVer > 0 ? expVer : null,
        });
      }
      return true;
    }
    const completeCapexBtn = e.target.closest("[data-complete-capex]");
    if (completeCapexBtn) {
      const itemId = Number(completeCapexBtn.getAttribute("data-complete-capex"));
      const expVer = Number(completeCapexBtn.getAttribute("data-expected-version") || 0);
      if (itemId > 0 && typeof WC.projections?.completeCapexItemById === "function") {
        await WC.projections.completeCapexItemById(itemId, {
          expectedVersion: expVer > 0 ? expVer : null,
        });
      }
      return true;
    }
    const fileOpsBtn = e.target.closest("#btn-accounts-file-ops");
    if (fileOpsBtn) {
      await WC.selectAppTab("settings");
      if (WC.getActiveTab() !== "settings") return true;
      const importCard = document.getElementById("import-backup-settings-card");
      if (importCard && typeof importCard.scrollIntoView === "function") {
        importCard.scrollIntoView({ behavior: "smooth", block: "start" });
      }
      return true;
    }
    const sortAcctBtn = e.target.closest("[data-sort-accounts]");
    if (sortAcctBtn) {
      const col = sortAcctBtn.getAttribute("data-sort-accounts") || "name";
      if (S.ACCOUNT_SORT_COL === col) {
        S.ACCOUNT_SORT_DIR = S.ACCOUNT_SORT_DIR === "asc" ? "desc" : "asc";
      } else {
        S.ACCOUNT_SORT_COL = col;
        S.ACCOUNT_SORT_DIR = col === "name" || col === "type" ? "asc" : "desc";
      }
      const colLabels = {
        name: "Account",
        type: "Type",
        cash: "Cash",
        investments: "Investments",
        total: "Total balance",
      };
      const tbody = document.getElementById("register-accounts-tbody");
      const table = sortAcctBtn.closest("table");
      const allAccts = WC.state.payload?.widgets?.account_registers?.accounts || [];
      const visibleSorted = A.sortAccountsList(
        allAccts.filter(
          (a) =>
            S.SHOW_CLOSED_ACCOUNTS ||
            !a.is_closed ||
            String(a.id) === String(S.SELECTED_REGISTER_ACCOUNT_ID)
        )
      );
      S.ACCOUNT_SORT_ANNOUNCEMENT = `Sorted by ${colLabels[col] || col}, ${S.ACCOUNT_SORT_DIR === "asc" ? "ascending" : "descending"
        }, ${visibleSorted.length} rows.`;
      if (tbody && table) {
        const rowMap = new Map();
        tbody.querySelectorAll("tr[data-acct-row-id]").forEach((tr) => {
          rowMap.set(String(tr.getAttribute("data-acct-row-id")), tr);
        });
        visibleSorted.forEach((a) => {
          const tr = rowMap.get(String(a.id));
          if (tr) tbody.appendChild(tr);
        });
        table.querySelectorAll("thead th").forEach((th) => {
          const btn = th.querySelector("[data-sort-accounts]");
          if (!btn) return;
          const thCol = btn.getAttribute("data-sort-accounts");
          const ind = btn.querySelector(".sort-indicator");
          if (thCol === S.ACCOUNT_SORT_COL) {
            th.setAttribute(
              "aria-sort",
              S.ACCOUNT_SORT_DIR === "asc" ? "ascending" : "descending"
            );
            if (ind) ind.textContent = S.ACCOUNT_SORT_DIR === "asc" ? "▲" : "▼";
          } else {
            th.removeAttribute("aria-sort");
            if (ind) ind.textContent = "↕";
          }
        });
        const statusEl = document.getElementById("accounts-sort-status");
        if (statusEl) statusEl.textContent = S.ACCOUNT_SORT_ANNOUNCEMENT;
        sortAcctBtn.focus();
      }
      return true;
    }

    const selRegBtn = e.target.closest("[data-select-register-account]");
    if (selRegBtn) {
      const acctId = selRegBtn.getAttribute("data-select-register-account");
      S.SELECTED_REGISTER_ACCOUNT_ID = String(acctId);
      S.ACTIVE_TARGET_ACCOUNT_ID = Number(acctId);
      WC.renderAll();
      A.scrollRegisterSectionIntoView();
      await A.fetchFilteredRegisterTransactions();
      return true;
    }

    const editAcctBtn = e.target.closest("[data-edit-account]");
    if (editAcctBtn) {
      const acctId = Number(editAcctBtn.getAttribute("data-edit-account"));
      const accounts = WC.state.payload?.widgets?.account_registers?.accounts || [];
      const acct = accounts.find((a) => Number(a.id) === acctId);
      if (acct) {
        openEditAccountDialog(acct);
      }
      return true;
    }

    const recAcctBtn = e.target.closest("[data-reconcile-account]");
    if (recAcctBtn) {
      const acctId = Number(recAcctBtn.getAttribute("data-reconcile-account"));
      if (acctId) {
        S.ACTIVE_TARGET_ACCOUNT_ID = acctId;
        await openAppDialog("reconcile-dialog", { account_id: String(acctId) });
      }
      return true;
    }
    const promptAddLoanBtn = e.target.closest("#btn-prompt-add-loan-account");
    if (promptAddLoanBtn) {
      await openAppDialog("account-add-dialog", { account_type: "loan" });
      return true;
    }

    const dismissLoanPromptBtn = e.target.closest("#btn-dismiss-missing-loan-prompt");
    if (dismissLoanPromptBtn) {
      S.DISMISSED_MISSING_LOAN_PROMPT = true;
      updateRegisterTableDomOnly();
      return true;
    }

    const reviewLoanPayBtn = e.target.closest("[data-review-loan-payments]");
    if (reviewLoanPayBtn) {
      const hint = String(reviewLoanPayBtn.getAttribute("data-review-loan-payments") || "").trim();
      S.SELECTED_REGISTER_ACCOUNT_ID = "all";
      S.SELECTED_REGISTER_CATEGORY = "all";
      S.SELECTED_EXACT_CATEGORY_KEY = "";
      S.REGISTER_SEARCH_QUERY = hint;
      WC.renderAll();
      await A.fetchFilteredRegisterTransactions();
      return true;
    }

    const openLoanXferBtn = e.target.closest("[data-open-loan-transfer-entry]");
    if (openLoanXferBtn) {
      const loanAcctId = Number(openLoanXferBtn.getAttribute("data-open-loan-transfer-entry"));
      const accounts = WC.state.payload?.widgets?.account_registers?.accounts || [];
      const checkingAcct =
        accounts.find(
          (a) =>
            !a.is_closed &&
            Number(a.id) !== loanAcctId &&
            String(a.account_type || "").toLowerCase() === "checking"
        ) ||
        accounts.find((a) => !a.is_closed && Number(a.id) !== loanAcctId);
      await openAppDialog("transaction-add-dialog", {
        account_id: checkingAcct ? String(checkingAcct.id) : String(loanAcctId),
        tx_type: "transfer",
        transfer_account_id: checkingAcct ? String(loanAcctId) : "",
        category: "transfer",
      });
      return true;
    }
    return false;
  }

  Object.assign(A, {
    formatInheritedAccountTag,
    hasAccountUpcomingDelta,
    formatAccountCapexSublineHtml,
    renderAccountTotalCellInnerHtml,
    formatRegisterDetailTitle,
    syncPortfoliosFromPayload,
    refreshPortfoliosList,
    resolvePortfolioName,
    updateAccountTableBadgesOnly,
    renderSortableRegisterTh,
    renderAccountingPromptsHtml,
    buildRegisterDisplayModel,
    renderRegisterTableHtml,
    syncRegisterBulkActionBarDom,
    updateRegisterTableDomOnly,
    renderSortableAccountTh,
    renderAccountRegistersHtml,
    renderGrid,
    syncAccountsDeferredRefreshNoteDom,
    openEditAccountDialog,
    handleAccountsGridClick,
  });
})();
