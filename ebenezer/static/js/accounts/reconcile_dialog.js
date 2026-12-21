/**
 * Ebenezer Money Opening Setup & Statement Reconciliation Dialogs (`accounts/reconcile_dialog.js`)
 *
 * Zero raw hex or hardcoded rgba literals.
 */

(function () {
  "use strict";

  const WC = window.WC;
  if (!WC) {
    throw new Error("eb_core.js must load before accounts modules");
  }

  const A = (WC.accounts = WC.accounts || {});
  const {
    currencyExact: fmtCurrencyExact,
    signedCurrencyExact: fmtSignedCurrency,
    shares: fmtShares,
    escapeHtml,
    todayIsoLocal,
  } = WC.fmt;
  const {
    withGlobalBusy,
    closeFormDialog,
    showFormError,
    showNotice,
    runUiAsync,
  } = WC.ui;
  const {
    INVESTMENT_ACCOUNT_TYPES,
    txCategoryLabel,
  } = WC.domain;
  const S = A.state;

  let reconcileDebounceTimer = null;
  let openingRowSeq = 0;

  function findAccountById(accountId) {
    const accounts = WC.state.payload?.widgets?.account_registers?.accounts || [];
    return accounts.find((a) => Number(a.id) === Number(accountId)) || accounts[0] || null;
  }

  // ---------------------------------------------------------------------------
  // Day-0 Opening Balances & Holdings Setup (`#opening-setup-dialog`)
  // ---------------------------------------------------------------------------
  function buildOpeningSetupRowHtml(pos = null, isTaxable = true) {
    const idx = ++openingRowSeq;
    const sym = pos ? String(pos.ticker || "") : "";
    const shVal = pos && pos.shares !== undefined ? String(Number(pos.shares)) : "";
    const basisVal =
      isTaxable && pos && pos.cost_basis_total !== undefined
        ? String(Number(pos.cost_basis_total))
        : "";
    const cls = pos ? String(pos.asset_class || "") : "";
    const basisHiddenAttr = isTaxable ? "" : " hidden";
    return `
      <tr data-opening-pos-row="${idx}">
        <td>
          <input type="text" data-opening-pos-field="ticker" ${WC.bounds.attrs(
            "register_ticker"
          )} value="${escapeHtml(
      sym
    )}" placeholder="Ticker (VTI, BND…)" autocorrect="off" autocapitalize="characters" spellcheck="false" aria-label="Opening ticker symbol">
        </td>
        <td class="num-col">
          <input type="number" data-opening-pos-field="shares" ${WC.bounds.attrs(
            "model_monetary_nonneg"
          )} value="${escapeHtml(
      shVal
    )}" placeholder="0" aria-label="Opening shares">
        </td>
        <td class="num-col" data-opening-basis-cell="true"${basisHiddenAttr}>
          <input type="number" data-opening-pos-field="cost_basis_total" ${WC.bounds.attrs(
            "model_monetary_nonneg"
          )} value="${escapeHtml(
      basisVal
    )}" placeholder="Optional" aria-label="Opening total cost basis">
        </td>
        <td>
          <select data-opening-pos-field="asset_class" aria-label="Opening asset type">
            <option value="" ${!cls ? "selected" : ""}>Auto-detect</option>
            <option value="stock" ${cls === "stock" ? "selected" : ""}>Stock</option>
            <option value="bond" ${cls === "bond" ? "selected" : ""}>Bond</option>
            <option value="cash" ${cls === "cash" ? "selected" : ""}>Cash ETF</option>
          </select>
        </td>
        <td>
          <button type="button" class="btn btn-sm" data-remove-opening-pos="${idx}" aria-label="Remove ticker row">✕</button>
        </td>
      </tr>`;
  }

  function syncOpeningSetupDialogForAccount(accountId) {
    const acct = findAccountById(accountId);
    const acctType = String(acct?.account_type || "checking").toLowerCase();
    const isInv = INVESTMENT_ACCOUNT_TYPES.has(acctType);
    const isTaxable = acctType === "taxable";
    const isDebt = acctType === "credit_card" || acctType === "loan";

    const verInp = document.getElementById("opening-setup-expected-version");
    if (verInp) {
      verInp.value = acct && acct.version !== undefined ? String(acct.version) : "";
    }

    const cashLbl = document.getElementById("opening-setup-cash-label");
    const cashInp = document.getElementById("opening-setup-cash");
    const cashHint = document.getElementById("opening-setup-cash-hint");
    if (cashLbl) {
      cashLbl.textContent = isDebt
        ? "Opening balance ($, negative if owed)"
        : acctType === "other_asset"
          ? "Opening asset value ($, optional)"
          : isInv
            ? "Opening cash / sweep balance ($, optional)"
            : "Opening cash balance ($, optional)";
    }
    if (cashInp) {
      cashInp.placeholder = isDebt ? "e.g. -2500.00" : "e.g. 5000.00";
    }
    if (cashHint) {
      cashHint.textContent = isDebt
        ? "Enter a negative number for an amount owed (for example, -2500.00 for a $2,500 card or loan balance)."
        : acctType === "other_asset"
          ? "Anchors your starting asset value without marking later entries reconciled."
          : "Anchors starting cash 1 day before your earliest register entry (or on the setup date when empty).";
    }

    const posBlock = document.getElementById("opening-setup-positions-block");
    const basisTh = document.getElementById("opening-setup-basis-th");
    const posHint = document.getElementById("opening-setup-positions-hint");
    const tbody = document.getElementById("opening-setup-positions-tbody");
    if (posBlock) posBlock.hidden = !isInv;
    if (basisTh) basisTh.hidden = !isTaxable;
    if (posHint) {
      posHint.textContent = isTaxable
        ? "Adds $0.00-cash Opening Shares rows. Leave cost basis blank to estimate from closing market price."
        : "Adds $0.00-cash Opening Shares rows (tax cost basis is not tracked on tax-sheltered retirement or HSA accounts).";
    }
    if (tbody) {
      if (!isInv) {
        tbody.innerHTML = "";
      } else {
        openingRowSeq = 0;
        tbody.innerHTML = buildOpeningSetupRowHtml(null, isTaxable);
      }
    }
  }

  async function submitOpeningSetupForm(form) {
    const acctId = Number(document.getElementById("opening-setup-account")?.value || 0);
    if (!acctId || acctId <= 0) {
      throw new Error("Select an account first before saving opening balances.");
    }
    const acct = findAccountById(acctId);
    const acctType = String(acct?.account_type || "checking").toLowerCase();
    const isInv = INVESTMENT_ACCOUNT_TYPES.has(acctType);
    const isTaxable = acctType === "taxable";

    const asOfDate = document.getElementById("opening-setup-date")?.value || todayIsoLocal();
    const cashRaw = String(document.getElementById("opening-setup-cash")?.value || "").trim();
    const verRaw = String(document.getElementById("opening-setup-expected-version")?.value || "").trim();

    const openingPositions = [];
    if (isInv) {
      form.querySelectorAll("[data-opening-pos-row]").forEach((tr) => {
        const sym = String(tr.querySelector('[data-opening-pos-field="ticker"]')?.value || "")
          .trim()
          .toUpperCase();
        const shRaw = String(tr.querySelector('[data-opening-pos-field="shares"]')?.value || "").trim();
        if (!sym || shRaw === "") return;
        const item = {
          ticker: sym,
          shares: Number(shRaw),
        };
        if (isTaxable) {
          const bRaw = String(
            tr.querySelector('[data-opening-pos-field="cost_basis_total"]')?.value || ""
          ).trim();
          if (bRaw !== "") {
            item.cost_basis_total = Number(bRaw);
          }
        }
        const clsRaw = String(
          tr.querySelector('[data-opening-pos-field="asset_class"]')?.value || ""
        ).trim();
        if (clsRaw) {
          item.asset_class = clsRaw;
        }
        openingPositions.push(item);
      });
    }

    if (cashRaw === "" && openingPositions.length === 0) {
      throw new Error("Enter an opening cash balance or at least one opening share row.");
    }

    const reqBody = {
      as_of_date: asOfDate,
    };
    if (cashRaw !== "") {
      reqBody.opening_cash_balance = Number(cashRaw);
    }
    if (isInv && openingPositions.length > 0) {
      reqBody.opening_positions = openingPositions;
    }
    if (verRaw !== "" && Number.isFinite(Number(verRaw))) {
      reqBody.expected_version = Number(verRaw);
    }

    await withGlobalBusy("Saving opening balances…", async () => {
      const res = await WC.api.request(`/api/accounts/${acctId}/opening-setup`, {
        method: "POST",
        body: JSON.stringify(reqBody),
      });
      S.SELECTED_REGISTER_ACCOUNT_ID = String(acctId);
      S.ACTIVE_TARGET_ACCOUNT_ID = acctId;
      S.REGISTER_QUERY_RESULT = null;
      closeFormDialog(form);
      await WC.api.refreshAccountsOrDeferDashboard({ skipRegisterFetch: true });
      if (WC.state.activeTab === "accounts") {
        await A.fetchFilteredRegisterTransactions();
      }
      showNotice(`Saved opening setup (anchored on ${res?.anchor_date || asOfDate}).`, false);
    });
  }

  // ---------------------------------------------------------------------------
  // Statement-as-Truth & Manual Account Reconciliation (`#reconcile-dialog`)
  // ---------------------------------------------------------------------------
  function resetReconcileInteractiveState() {
    if (reconcileDebounceTimer) {
      clearTimeout(reconcileDebounceTimer);
      reconcileDebounceTimer = null;
    }
    S.ACTIVE_RECONCILE_PREVIEW = null;
    S.RECONCILE_PAIR_OVERRIDES = [];
    S.RECONCILE_UNPAIR_IDS = new Set();
    S.RECONCILE_UE_ACTIONS = new Map();
    S.RECONCILE_DL_CATEGORIES = new Map();
    S.RECONCILE_DL_ORIG_CATEGORIES = new Map();
    S.RECONCILE_POSITIONS_DIRTY = false;
    S.LAST_RECONCILE_POSITIONS_CONTEXT = "";
    S.OPENING_ACCORDION_USER_TOGGLED = false;
    S.SHARES_ACCORDION_USER_TOGGLED = false;
    const openInp = document.getElementById("reconcile-opening-balance");
    if (openInp) openInp.value = "";
    const openAcc = document.getElementById("reconcile-opening-check-accordion");
    if (openAcc) openAcc.open = false;
    const sharesAcc = document.getElementById("reconcile-shares-accordion");
    if (sharesAcc) sharesAcc.open = false;
    const insAdjChk = document.getElementById("reconcile-insert-adjustment");
    if (insAdjChk) insAdjChk.checked = false;
    const driftBanner = document.getElementById("reconcile-watermark-drift-banner");
    if (driftBanner) {
      driftBanner.hidden = true;
      driftBanner.textContent = "";
    }
  }

  function resolveReconcileAccountType(accountId, preview = null) {
    if (preview && preview.account_type) {
      return String(preview.account_type).toLowerCase();
    }
    const acct = findAccountById(accountId);
    return String(acct?.account_type || "checking").toLowerCase();
  }

  function syncReconcileAccountTypeUi(accountId, preview = null) {
    const acctType = resolveReconcileAccountType(accountId, preview);
    const isInv = INVESTMENT_ACCOUNT_TYPES.has(acctType);
    const isTaxable = acctType === "taxable";
    const isDebt = acctType === "credit_card" || acctType === "loan";

    const cashLbl = document.getElementById("reconcile-cash-label");
    const cashInp = document.getElementById("reconcile-cash");
    const cashHint = document.getElementById("reconcile-current-cash-hint");
    const invSection = document.getElementById("reconcile-investment-section");
    const basisTh = document.getElementById("reconcile-basis-th");
    const posHint = document.getElementById("reconcile-positions-hint");

    if (cashLbl) {
      cashLbl.textContent = isDebt
        ? "Statement ending balance ($, negative if owed)"
        : acctType === "other_asset"
          ? "Current or statement value ($, optional)"
          : isInv
            ? "Statement ending cash / sweep balance ($, optional)"
            : "Statement ending balance ($, optional)";
    }
    if (cashInp) {
      cashInp.placeholder = isDebt
        ? "Negative if owed (e.g. -1450.00)"
        : "Auto-filled from OFX when available";
    }
    if (invSection) {
      invSection.hidden = !isInv;
    }
    if (basisTh) {
      basisTh.hidden = !isTaxable;
    }
    if (posHint) {
      posHint.textContent = isTaxable
        ? "Shown as of the statement date above. Leave cost basis untouched unless updating statement cost basis."
        : "Shown as of the statement date above (tax cost basis is hidden for tax-sheltered accounts).";
    }
    document.querySelectorAll("#reconcile-positions-tbody [data-reconcile-basis-cell]").forEach((td) => {
      td.hidden = !isTaxable;
    });

    if (cashHint && preview) {
      const debtNote = isDebt
        ? " Enter a negative number for an amount owed (for example, -1450.00)."
        : "";
      cashHint.textContent = preview.has_downloaded_batch
        ? `Derived cleared balance: ${fmtCurrencyExact(
          preview.derived_ending_balance
        )}.${debtNote || " Leave blank if your CSV/SimpleFIN export has no statement balance."}`
        : `Current register balance: ${fmtCurrencyExact(
          preview.derived_ending_balance ?? preview.projected_register_cash
        )}.${debtNote || " Leave blank if your register already matches."}`;
    }
  }

  function collectTargetPositionsFromForm(form, acctType) {
    if (!form || !INVESTMENT_ACCOUNT_TYPES.has(String(acctType || "").toLowerCase())) {
      return [];
    }
    const isTaxable = String(acctType || "").toLowerCase() === "taxable";
    const out = [];
    form.querySelectorAll("[data-reconcile-row]").forEach((tr) => {
      const sym = String(tr.querySelector('[data-reconcile-field="ticker"]')?.value || "")
        .trim()
        .toUpperCase();
      const shRaw = String(tr.querySelector('[data-reconcile-field="target_shares"]')?.value || "").trim();
      if (!sym || shRaw === "") return;
      const shNum = Number(shRaw);
      const initShAttr = tr.getAttribute("data-initial-shares");
      const shChangedFromInitial =
        initShAttr !== null &&
        initShAttr !== "" &&
        Number.isFinite(shNum) &&
        Math.abs(shNum - Number(initShAttr)) > 1e-6;
      const sharesDirty = tr.getAttribute("data-shares-dirty") === "true" || shChangedFromInitial;
      const manualRow = tr.getAttribute("data-manual-row") === "true";
      const stmtMismatch = tr.getAttribute("data-stmt-mismatch") === "true";
      const basisInp = isTaxable ? tr.querySelector('[data-reconcile-field="cost_basis_total"]') : null;
      const basisRaw = isTaxable ? String(basisInp?.value || "").trim() : "";
      const initBasis = String(tr.getAttribute("data-initial-basis") ?? "");
      const basisDirty =
        isTaxable && (tr.getAttribute("data-basis-dirty") === "true" || basisRaw !== initBasis);
      if (!sharesDirty && !basisDirty && !manualRow && !stmtMismatch) return;
      const posItem = {
        ticker: sym,
        target_shares: shNum,
      };
      if (isTaxable && basisDirty && basisRaw !== "") {
        posItem.cost_basis_total = Number(basisRaw);
      }
      const clsRaw = String(tr.querySelector('[data-reconcile-field="asset_class"]')?.value || "").trim();
      if (clsRaw) {
        posItem.asset_class = clsRaw;
      }
      out.push(posItem);
    });
    return out;
  }

  function canEditReconcileDownloadedCategory(d) {
    if (!d) return false;
    const txType = String(d.tx_type || "").toLowerCase();
    if (txType !== "cash_out" && txType !== "cash_in") return false;
    if (Boolean(d.is_split)) return false;
    if (d.transfer_account_id !== null && d.transfer_account_id !== undefined) return false;
    if (d.transfer_tx_id !== null && d.transfer_tx_id !== undefined) return false;
    return true;
  }

  function buildReconcileOverridesPayload() {
    const keepPendingIds = [];
    const supersedeIds = [];
    S.RECONCILE_UE_ACTIONS.forEach((act, txId) => {
      if (act === "keep_pending") keepPendingIds.push(Number(txId));
      else if (act === "supersede") supersedeIds.push(Number(txId));
    });
    const categoryOverrides = [];
    S.RECONCILE_DL_CATEGORIES.forEach((catVal, dlId) => {
      const cleanCat = String(catVal || "").trim();
      if (Number(dlId) > 0 && cleanCat) {
        categoryOverrides.push({
          downloaded_tx_id: Number(dlId),
          category: cleanCat,
        });
      }
    });
    return {
      pair_overrides: S.RECONCILE_PAIR_OVERRIDES.map((o) => ({
        user_tx_id: Number(o.user_tx_id),
        downloaded_tx_id: Number(o.downloaded_tx_id),
      })),
      category_overrides: categoryOverrides,
      unpair_tx_ids: Array.from(S.RECONCILE_UNPAIR_IDS).map(Number),
      keep_pending_tx_ids: keepPendingIds,
      supersede_tx_ids: supersedeIds,
    };
  }

  function renderPlannedOutcomeSummaryDom(preview) {
    const host = document.getElementById("reconcile-planned-summary");
    if (!host) return;
    if (!preview) {
      host.innerHTML = "";
      host.hidden = true;
      return;
    }
    host.hidden = false;

    const bullets = [];
    const matchedCnt = (preview.matched || []).length;
    const catEditCnt = (preview.downloaded_only || []).filter((d) => {
      const dlId = Number(d.id);
      const overrideCat = S.RECONCILE_DL_CATEGORIES.get(dlId);
      if (!overrideCat) return false;
      const origCat = S.RECONCILE_DL_ORIG_CATEGORIES.get(dlId) || d.category || "essential";
      return String(overrideCat).toLowerCase() !== String(origCat).toLowerCase();
    }).length;
    const ueSupCnt = (preview.user_entered_only || []).filter((u) => {
      const act = S.RECONCILE_UE_ACTIONS.get(Number(u.id)) || u.action || u.default_action;
      return act === "supersede";
    }).length;
    const healedCnt = (preview.healed_bridge_adjustments || []).length;
    const markCnt = Number(preview.unreconciled_to_mark_count || 0);
    const plannedAdjs = Array.isArray(preview.planned_adjustments) ? preview.planned_adjustments : [];

    if (matchedCnt > 0) {
      bullets.push(
        `Match ${matchedCnt} manual entr${matchedCnt === 1 ? "y" : "ies"} to downloaded statement rows (porting categories & splits).`
      );
    }
    if (catEditCnt > 0) {
      bullets.push(
        `Categorize ${catEditCnt} new statement entr${catEditCnt === 1 ? "y" : "ies"}.`
      );
    }
    if (ueSupCnt > 0) {
      bullets.push(
        `Remove ${ueSupCnt} unmatched manual entr${ueSupCnt === 1 ? "y" : "ies"} replaced by statement (restorable anytime under Show superseded).`
      );
    }
    if (healedCnt > 0) {
      bullets.push(
        `Auto-supersede ${healedCnt} temporary skipped-period bridge adjustment${healedCnt === 1 ? "" : "s"}.`
      );
    }
    if (markCnt > 0) {
      bullets.push(
        `Mark ${markCnt} register entr${markCnt === 1 ? "y" : "ies"} reconciled through ${escapeHtml(
          preview.window_end || preview.effective_as_of || ""
        )}.`
      );
    }
    plannedAdjs.forEach((adj) => {
      if (adj.kind === "cash") {
        const regBal = fmtCurrencyExact(
          adj.pre_adjustment_balance ??
            preview.derived_ending_balance ??
            preview.projected_register_cash ??
            0
        );
        const hasStmtBal =
          preview.target_cash_balance !== null && preview.target_cash_balance !== undefined;
        const stmtBal = hasStmtBal ? fmtCurrencyExact(preview.target_cash_balance) : "";
        if (adj.bridge_window) {
          bullets.push(
            `Account does not balance across skipped period ${escapeHtml(
              adj.bridge_window
            )} (difference ${fmtSignedCurrency(adj.amount)}) — insert ${escapeHtml(
              adj.payee
            )} (${fmtSignedCurrency(adj.amount)}) on ${escapeHtml(adj.posted_date)}.`
          );
        } else if (adj.tx_type === "opening_cash") {
          const lead = hasStmtBal
            ? `Account does not balance as-is (register ${regBal} vs. statement ${stmtBal}, difference ${fmtSignedCurrency(
                adj.amount
              )}) — insert starting `
            : "Insert starting ";
          bullets.push(
            `${lead}${escapeHtml(adj.payee)} (${fmtSignedCurrency(
              adj.amount
            )}) on ${escapeHtml(adj.posted_date)} so the account balances.`
          );
        } else {
          const lead = hasStmtBal
            ? `Account does not balance as-is (register ${regBal} vs. statement ${stmtBal}, difference ${fmtSignedCurrency(
                adj.amount
              )}) — insert `
            : "Insert ";
          bullets.push(
            `${lead}${escapeHtml(adj.payee)} (${fmtSignedCurrency(
              adj.amount
            )}) on ${escapeHtml(adj.posted_date)}.`
          );
        }
      } else if (adj.kind === "shares") {
        const shDelta = Number(adj.shares_delta || 0);
        if (Math.abs(shDelta) > 1e-6) {
          const sign = shDelta > 0 ? "+" : "";
          const tickerSym = escapeHtml(
            adj.ticker ||
              String(adj.payee || "")
                .replace(/^(?:Share Adjustment|Opening Shares|Remove Shares)\s*[—-]\s*/i, "")
                .trim() ||
              "security"
          );
          bullets.push(
            `Adjust ${tickerSym} by ${sign}${fmtShares(
              shDelta
            )} sh to match statement holdings as of ${escapeHtml(
              adj.posted_date
            )} ($0.00 cash change) — if ${tickerSym} was bought or sold on an earlier date, record or keep that trade entry instead.`
          );
        } else {
          bullets.push(
            `Insert ${escapeHtml(adj.payee)} (${fmtSignedCurrency(adj.cost_basis_delta)} basis delta) on ${escapeHtml(
              adj.posted_date
            )}.`
          );
        }
      }
    });

    if (
      preview.has_downloaded_batch &&
      (preview.discrepancy_detected || preview.bridge_needed) &&
      plannedAdjs.filter((a) => a.kind === "cash").length === 0
    ) {
      const rawDiff = preview.bridge_needed
        ? preview.suggested_bridge_amount
        : preview.ending_balance_diff;
      const vsDetail =
        !preview.bridge_needed &&
        preview.target_cash_balance !== null &&
        preview.target_cash_balance !== undefined
          ? ` (register ${fmtCurrencyExact(
              preview.derived_ending_balance
            )} vs. statement ${fmtCurrencyExact(preview.target_cash_balance)})`
          : "";
      bullets.push(
        `Account is out of balance by ${fmtSignedCurrency(
          rawDiff
        )}${vsDetail} — will remain unadjusted unless you check “Insert balance adjustment entry” above.`
      );
    }

    if (bullets.length === 0) {
      host.innerHTML =
        "<strong>What will happen:</strong> No cash or share adjustments needed — register already matches your statement.";
      return;
    }

    host.innerHTML = `
      <strong>What will happen:</strong>
      <ul class="reconcile-planned-list">
        ${bullets.map((b) => `<li>${b}</li>`).join("")}
      </ul>`;
  }

  function renderInvestmentSharesSection(preview) {
    const acctType = resolveReconcileAccountType(preview?.account_id, preview);
    if (!INVESTMENT_ACCOUNT_TYPES.has(acctType)) return;

    const statusEl = document.getElementById("reconcile-shares-status-text");
    const sharesAcc = document.getElementById("reconcile-shares-accordion");
    const summaryLbl = document.getElementById("reconcile-shares-summary-label");
    const spc = preview?.statement_positions_check;
    const regPositions = Array.isArray(preview?.positions) ? preview.positions : [];
    const hasPlannedShareAdj =
      Array.isArray(preview?.planned_adjustments) &&
      preview.planned_adjustments.some((a) => a && a.kind === "shares");
    const hasAnyEditedRow = Boolean(
      document.querySelector(
        '#reconcile-positions-tbody [data-shares-dirty="true"], #reconcile-positions-tbody [data-basis-dirty="true"], #reconcile-positions-tbody [data-manual-row="true"]'
      )
    );

    if (spc && spc.has_statement_positions) {
      if (spc.all_match && Number(spc.checked_ticker_count || 0) > 0) {
        const n = Number(spc.checked_ticker_count);
        if (statusEl) {
          if (hasPlannedShareAdj) {
            statusEl.innerHTML = `<span class="badge-amber">Manual share override active for statement (${escapeHtml(
              spc.as_of_date
            )}) — review planned share adjustment below</span>`;
          } else {
            const matchLabel =
              n === 1
                ? `✓ 1 security share count matches downloaded statement (${escapeHtml(spc.as_of_date)})`
                : `✓ All ${n} security share counts match downloaded statement (${escapeHtml(
                    spc.as_of_date
                  )})`;
            statusEl.innerHTML = `<span class="badge-green">${matchLabel}</span>`;
          }
        }
        if (summaryLbl) {
          summaryLbl.textContent = "Need a manual share override? Adjust share counts…";
        }
        if (sharesAcc && !hasAnyEditedRow && !hasPlannedShareAdj && !S.SHARES_ACCORDION_USER_TOGGLED) {
          sharesAcc.open = false;
        }
        syncReconcilePositionRowsFromPreview(preview, null);
        return;
      }
      if (Array.isArray(spc.mismatches) && spc.mismatches.length > 0) {
        const mCnt = spc.mismatches.length;
        if (statusEl) {
          statusEl.innerHTML = `<span class="badge-amber">${mCnt} share count difference${mCnt === 1 ? "" : "s"
            } found on statement (${escapeHtml(spc.as_of_date)}) — review pre-filled shares below</span>`;
        }
        if (summaryLbl) {
          summaryLbl.textContent = `Review statement share count differences (${mCnt})…`;
        }
        if (sharesAcc && !S.SHARES_ACCORDION_USER_TOGGLED) {
          sharesAcc.open = true;
        }
        syncReconcilePositionRowsFromPreview(preview, spc.statement_positions || []);
        return;
      }
    }

    if (statusEl) {
      if (regPositions.length === 0) {
        statusEl.textContent = `Register holdings as of ${preview?.effective_as_of || "statement date"
          }: 0 open security positions.`;
      } else {
        const summaryChips = regPositions
          .slice(0, 6)
          .map((p) => `${p.ticker} ${fmtShares(p.shares)} sh`)
          .join(" · ");
        const more = regPositions.length > 6 ? ` (+${regPositions.length - 6} more)` : "";
        statusEl.textContent = `Register holdings as of ${preview?.effective_as_of || "statement date"
          }: ${summaryChips}${more}`;
      }
    }
    if (summaryLbl) {
      summaryLbl.textContent = "Shares don't match statement? Adjust share counts…";
    }
    if (sharesAcc && !hasAnyEditedRow && !S.SHARES_ACCORDION_USER_TOGGLED) {
      sharesAcc.open = false;
    }
    syncReconcilePositionRowsFromPreview(preview, null);
  }

  function renderReconcilePreviewDom(preview) {
    const container = document.getElementById("reconcile-preview-container");
    const driftBanner = document.getElementById("reconcile-watermark-drift-banner");
    const warnBanner = document.getElementById("reconcile-gap-warning-banner");
    const adjConfirmWrap = document.getElementById("reconcile-adjustment-confirm-wrap");
    const openAcc = document.getElementById("reconcile-opening-check-accordion");
    const openInp = document.getElementById("reconcile-opening-balance");
    const submitBtn = document.getElementById("btn-submit-reconcile");
    if (!container) return;

    if (!preview) {
      container.innerHTML = "";
      if (driftBanner) {
        driftBanner.hidden = true;
        driftBanner.textContent = "";
      }
      if (warnBanner) {
        warnBanner.hidden = true;
        warnBanner.textContent = "";
      }
      if (adjConfirmWrap) adjConfirmWrap.hidden = true;
      renderPlannedOutcomeSummaryDom(null);
      return;
    }

    syncReconcileAccountTypeUi(preview.account_id, preview);

    if (
      openAcc &&
      !S.OPENING_ACCORDION_USER_TOGGLED &&
      String(openInp?.value || "").trim() === ""
    ) {
      openAcc.open = Boolean(preview.gap_detected);
    }

    if (driftBanner) {
      const hasDrift = Boolean(
        preview.prior_reconcile_drift_detected && preview.prior_reconcile_drift_warning
      );
      driftBanner.hidden = !hasDrift;
      driftBanner.textContent = hasDrift ? preview.prior_reconcile_drift_warning : "";
    }

    const warnText = preview.gap_warning || preview.discrepancy_warning || "";
    if (warnBanner) {
      warnBanner.hidden = !warnText;
      warnBanner.textContent = warnText;
    }
    if (adjConfirmWrap) {
      adjConfirmWrap.hidden = !(
        preview.has_downloaded_batch &&
        (preview.bridge_needed || preview.discrepancy_detected || preview.gap_detected)
      );
    }
    if (submitBtn) {
      submitBtn.textContent = preview.has_downloaded_batch
        ? "Accept Downloaded & Reconcile"
        : "Save statement adjustments";
    }

    renderInvestmentSharesSection(preview);

    if (!preview.has_downloaded_batch) {
      const asOfCash = Number(preview.derived_ending_balance ?? preview.projected_register_cash ?? 0);
      const fullCash = Number(preview.projected_register_cash ?? asOfCash);
      const upcomingNoteHtml =
        Math.abs(fullCash - asOfCash) >= 0.01
          ? ` <span class="field-hint">(after upcoming: ${fmtCurrencyExact(fullCash)})</span>`
          : "";
      const lastRecHtml = preview.last_reconciled_date
        ? `<span>Last reconciled: <strong>${escapeHtml(preview.last_reconciled_date)}</strong></span>`
        : "";
      container.innerHTML = `
        <div class="reconcile-summary-strip">
          <span><strong>Manual-only register:</strong> 0 unreconciled downloaded entries.</span>
          <span>Register balance: <strong>${fmtCurrencyExact(asOfCash)}</strong>${upcomingNoteHtml}</span>
          ${lastRecHtml}
        </div>`;
      renderPlannedOutcomeSummaryDom(preview);
      return;
    }

    const matched = preview.matched || [];
    const dlOnly = preview.downloaded_only || [];
    const ueOnly = preview.user_entered_only || [];
    const healed = preview.healed_bridge_adjustments || [];

    const summaryStripHtml = `
      <div class="reconcile-summary-strip">
        <span><strong>Statement window:</strong> ${escapeHtml(preview.window_start || "—")} to ${escapeHtml(
      preview.window_end || "—"
    )}</span>
        <span><strong>Register starting balance:</strong> ${fmtCurrencyExact(
          preview.register_starting_balance
        )}</span>
        <span><strong>Derived statement balance:</strong> ${fmtCurrencyExact(
          preview.derived_ending_balance
        )}</span>
        ${
          healed.length > 0
            ? `<span class="badge-green">Auto-healing ${healed.length} prior skipped-period adjustment${
                healed.length === 1 ? "" : "s"
              }</span>`
            : ""
        }
      </div>`;

    const matchedRowsHtml =
      matched.length > 0
        ? matched
            .map((m) => {
              const u = m.user_tx;
              const d = m.downloaded_tx;
              const deltaVal = Number(m.amount_delta || 0);
              const badgeHtml =
                m.match_type === "exact"
                  ? `<span class="badge-green">Exact match</span>`
                  : m.match_type === "manual_override"
                  ? `<span class="badge-amber">Paired${
                      Math.abs(deltaVal) >= 0.005 ? ` (Δ ${fmtSignedCurrency(deltaVal)})` : ""
                    }</span>`
                  : `<span class="badge-amber">Near amount (Δ ${fmtSignedCurrency(deltaVal)})</span>`;
              const splitNote =
                u.is_split && Math.abs(Number(m.split_reconcile_adjustment || 0)) >= 0.01
                  ? `<div class="field-hint">Ports ${u.splits.length} split lines + ${fmtSignedCurrency(
                      m.split_reconcile_adjustment
                    )} reconcile adjustment</div>`
                  : u.is_split
                  ? `<div class="field-hint">Ports ${u.splits.length} split lines</div>`
                  : "";
              const altDlOpts = dlOnly
                .map(
                  (cand) =>
                    `<option value="dl:${cand.id}">Pair with ${escapeHtml(cand.posted_date)} · ${escapeHtml(
                      cand.payee
                    )} (${fmtSignedCurrency(cand.amount)})</option>`
                )
                .join("");
              return `
                <tr>
                  <td>
                    <div><strong>${escapeHtml(u.payee)}</strong> (${escapeHtml(u.posted_date)})</div>
                    <div class="field-hint">${fmtSignedCurrency(u.amount)} · ${escapeHtml(
                txCategoryLabel(u.category)
              )}${u.memo ? ` · ${escapeHtml(u.memo)}` : ""}</div>
                    ${splitNote}
                  </td>
                  <td>
                    <div><strong>${escapeHtml(d.payee)}</strong> (${escapeHtml(d.posted_date)})</div>
                    <div class="field-hint">${fmtSignedCurrency(d.amount)}</div>
                  </td>
                  <td>${badgeHtml}</td>
                  <td>
                    <select data-reconcile-pair-for="${u.id}" data-current-dl-id="${d.id}" aria-label="Statement match for ${escapeHtml(
                u.payee
              )}">
                      <option value="dl:${d.id}" selected>Keep paired</option>
                      <option value="unpair">Do not pair</option>
                      ${altDlOpts}
                    </select>
                  </td>
                </tr>`;
            })
            .join("")
        : '<tr><td colspan="4">No manual entries matched downloaded statement items in this window.</td></tr>';

    const dlOnlyRowsHtml =
      dlOnly.length > 0
        ? dlOnly
            .map((d) => {
              const dlId = Number(d.id);
              if (!S.RECONCILE_DL_ORIG_CATEGORIES.has(dlId)) {
                S.RECONCILE_DL_ORIG_CATEGORIES.set(dlId, String(d.category || "essential"));
              }
              const chosenCat = String(
                S.RECONCILE_DL_CATEGORIES.get(dlId) || d.category || "essential"
              );
              const catCellHtml = canEditReconcileDownloadedCategory(d)
                ? `<select data-reconcile-dl-category="${dlId}" aria-label="Category for ${escapeHtml(
                    d.payee || d.posted_date
                  )}">${A.buildInlineCategoryOptionsHtml(chosenCat)}</select>`
                : escapeHtml(txCategoryLabel(chosenCat));
              return `
              <tr>
                <th scope="row" class="register-date-cell">${escapeHtml(d.posted_date)}</th>
                <td>${escapeHtml(d.payee)}</td>
                <td>${catCellHtml}</td>
                <td class="num-col">${fmtSignedCurrency(d.amount)}</td>
              </tr>`;
            })
            .join("")
        : '<tr><td colspan="4">All downloaded entries matched existing manual register items.</td></tr>';

    const ueOnlyRowsHtml =
      ueOnly.length > 0
        ? ueOnly
            .map((u) => {
              const chosenAction = S.RECONCILE_UE_ACTIONS.get(Number(u.id)) || u.action || u.default_action;
              const pairOpts = dlOnly
                .map(
                  (cand) =>
                    `<option value="pair:${cand.id}">Pair with ${escapeHtml(cand.posted_date)} · ${escapeHtml(
                      cand.payee
                    )} (${fmtSignedCurrency(cand.amount)})</option>`
                )
                .join("");
              return `
                <tr>
                  <th scope="row" class="register-date-cell">${escapeHtml(u.posted_date)}</th>
                  <td>
                    <div>${escapeHtml(u.payee)}</div>
                    ${
                      u.default_action === "keep_pending"
                        ? '<div class="field-hint">Near statement cutoff — kept pending by default</div>'
                        : ""
                    }
                  </td>
                  <td class="num-col">${fmtSignedCurrency(u.amount)}</td>
                  <td>
                    <select data-reconcile-ue-action="${u.id}" aria-label="Reconcile action for ${escapeHtml(
                u.payee
              )}">
                      <option value="keep_pending" ${
                        chosenAction === "keep_pending" ? "selected" : ""
                      }>Keep pending</option>
                      <option value="supersede" ${
                        chosenAction === "supersede" ? "selected" : ""
                      }>Remove from register</option>
                      ${pairOpts}
                    </select>
                  </td>
                </tr>`;
            })
            .join("")
        : '<tr><td colspan="4">No unmatched manual entries in this statement window.</td></tr>';

    container.innerHTML = `
      ${summaryStripHtml}
      <div class="reconcile-diff-section">
        <h3>Matched Entries (${matched.length}) — Manual Enrichments Ported</h3>
        <div tabindex="0" role="region" aria-label="Matched manual and downloaded entries" class="table-wrapper">
          <table class="data-table">
            <thead>
              <tr>
                <th>Manual Entry</th>
                <th>Downloaded Statement Entry</th>
                <th>Match</th>
                <th>Pairing</th>
              </tr>
            </thead>
            <tbody>${matchedRowsHtml}</tbody>
          </table>
        </div>
      </div>
      <div class="reconcile-diff-section">
        <h3>New on Statement (${dlOnly.length}) — Downloaded Only</h3>
        <div tabindex="0" role="region" aria-label="Downloaded only statement entries" class="table-wrapper">
          <table class="data-table">
            <thead>
              <tr>
                <th>Date</th>
                <th>Payee</th>
                <th>Category</th>
                <th class="num-col">Amount</th>
              </tr>
            </thead>
            <tbody>${dlOnlyRowsHtml}</tbody>
          </table>
        </div>
      </div>
      <div class="reconcile-diff-section">
        <h3>Not in Download (${ueOnly.length}) — Manual Entries Only</h3>
        <div tabindex="0" role="region" aria-label="Unmatched manual register entries" class="table-wrapper">
          <table class="data-table">
            <thead>
              <tr>
                <th>Date</th>
                <th>Payee</th>
                <th class="num-col">Amount</th>
                <th>Action</th>
              </tr>
            </thead>
            <tbody>${ueOnlyRowsHtml}</tbody>
          </table>
        </div>
      </div>`;
    renderPlannedOutcomeSummaryDom(preview);
  }

  async function refreshReconcilePreviewForDialog({ applySuggestedDefaults = false } = {}) {
    const acctId = Number(document.getElementById("reconcile-account")?.value || 0);
    if (!acctId || acctId <= 0) return;

    const mySeq = ++S.RECONCILE_PREVIEW_SEQ;
    const form = document.querySelector(".inline-reconcile-form");
    const dateInp = document.getElementById("reconcile-date");
    const openInp = document.getElementById("reconcile-opening-balance");
    const cashInp = document.getElementById("reconcile-cash");
    const insAdjChk = document.getElementById("reconcile-insert-adjustment");
    const acctType = resolveReconcileAccountType(acctId);

    const reqBody = {
      ...buildReconcileOverridesPayload(),
    };
    if (!applySuggestedDefaults && dateInp && dateInp.value) {
      reqBody.as_of_date = dateInp.value;
    }
    const openRaw = String(openInp?.value || "").trim();
    if (openRaw !== "" && Number.isFinite(Number(openRaw))) {
      reqBody.statement_opening_balance = Number(openRaw);
    }
    const cashRaw = String(cashInp?.value || "").trim();
    if (!applySuggestedDefaults && cashRaw !== "" && Number.isFinite(Number(cashRaw))) {
      reqBody.target_cash_balance = Number(cashRaw);
    }
    if (insAdjChk?.checked) {
      reqBody.insert_balance_adjustment = true;
    }
    if (!applySuggestedDefaults && form && INVESTMENT_ACCOUNT_TYPES.has(acctType)) {
      const targetPos = collectTargetPositionsFromForm(form, acctType);
      if (targetPos.length > 0) {
        reqBody.target_positions = targetPos;
      }
    }

    try {
      const preview = await WC.api.request(`/api/accounts/${acctId}/reconcile/preview`, {
        method: "POST",
        body: JSON.stringify(reqBody),
      });
      if (mySeq !== S.RECONCILE_PREVIEW_SEQ) return;

      if (applySuggestedDefaults) {
        if (dateInp && preview.suggested_as_of_date) {
          dateInp.value = preview.suggested_as_of_date;
        }
        if (cashInp) {
          if (
            preview.suggested_statement_ending_balance !== null &&
            preview.suggested_statement_ending_balance !== undefined
          ) {
            cashInp.value = String(Number(preview.suggested_statement_ending_balance));
          } else if (preview.has_downloaded_batch) {
            cashInp.value = "";
          }
        }
        const spcInit = preview.statement_positions_check;
        const hasStmtMismatches = Boolean(
          spcInit?.has_statement_positions &&
            Array.isArray(spcInit.mismatches) &&
            spcInit.mismatches.length > 0
        );
        renderInvestmentSharesSection(preview);
        const cashValNow = String(cashInp?.value || "").trim();
        const needsFollowupPreview =
          (cashValNow !== "" && preview.target_cash_balance === null) || hasStmtMismatches;
        if (needsFollowupPreview) {
          const followupBody = {
            ...reqBody,
            as_of_date: dateInp?.value || undefined,
          };
          if (cashValNow !== "" && Number.isFinite(Number(cashValNow))) {
            followupBody.target_cash_balance = Number(cashValNow);
          }
          if (form && INVESTMENT_ACCOUNT_TYPES.has(acctType)) {
            const prefilledTargets = collectTargetPositionsFromForm(form, acctType);
            if (prefilledTargets.length > 0) {
              followupBody.target_positions = prefilledTargets;
            }
          }
          const secondPreview = await WC.api.request(`/api/accounts/${acctId}/reconcile/preview`, {
            method: "POST",
            body: JSON.stringify(followupBody),
          });
          if (mySeq !== S.RECONCILE_PREVIEW_SEQ) return;
          S.ACTIVE_RECONCILE_PREVIEW = secondPreview;
          renderReconcilePreviewDom(secondPreview);
          return;
        }
      }

      S.ACTIVE_RECONCILE_PREVIEW = preview;
      renderReconcilePreviewDom(preview);
    } catch (err) {
      if (mySeq === S.RECONCILE_PREVIEW_SEQ) {
        if (form) showFormError(form, `Preview error: ${err.message}`);
      }
    }
  }

  function scheduleDebouncedReconcilePreview() {
    if (reconcileDebounceTimer) {
      clearTimeout(reconcileDebounceTimer);
    }
    reconcileDebounceTimer = setTimeout(() => {
      reconcileDebounceTimer = null;
      void refreshReconcilePreviewForDialog({ applySuggestedDefaults: false });
    }, 150);
  }

  function buildBlankReconcileRowHtml(isTaxable = true) {
    const acctId = Number(document.getElementById("reconcile-account")?.value || 0);
    const effTaxable =
      typeof isTaxable === "boolean"
        ? isTaxable
        : resolveReconcileAccountType(acctId) === "taxable";
    const basisHiddenAttr = effTaxable ? "" : " hidden";
    return `
      <tr data-reconcile-row="true" data-manual-row="true" data-shares-dirty="false" data-stmt-mismatch="false" data-initial-shares="" data-initial-basis="" data-basis-dirty="false">
        <td>
          <input type="text" data-reconcile-field="ticker" ${WC.bounds.attrs(
            "register_ticker"
          )} placeholder="Ticker (VTI, BND…)" autocorrect="off" autocapitalize="characters" spellcheck="false" aria-label="Ticker symbol">
        </td>
        <td class="num-col">0</td>
        <td class="num-col">
          <input type="number" data-reconcile-field="target_shares" ${WC.bounds.attrs(
            "model_monetary_nonneg"
          )} placeholder="0" aria-label="Statement shares">
        </td>
        <td class="num-col" data-reconcile-basis-cell="true"${basisHiddenAttr}>
          <input type="number" data-reconcile-field="cost_basis_total" ${WC.bounds.attrs(
            "model_monetary_nonneg"
          )} placeholder="Optional" aria-label="Statement cost basis">
        </td>
        <td>
          <select data-reconcile-field="asset_class" aria-label="Asset type">
            <option value="">Auto-detect</option>
            <option value="stock">Stock</option>
            <option value="bond">Bond</option>
            <option value="cash">Cash ETF</option>
          </select>
        </td>
      </tr>`;
  }

  function renderReconcilePositionRowsOnly(
    positions,
    statementPositions = null,
    mismatchTickersSet = null
  ) {
    const tbody = document.getElementById("reconcile-positions-tbody");
    if (!tbody) return;
    const acctId = Number(document.getElementById("reconcile-account")?.value || 0);
    const acctType = resolveReconcileAccountType(acctId, S.ACTIVE_RECONCILE_PREVIEW);
    if (!INVESTMENT_ACCOUNT_TYPES.has(acctType)) {
      tbody.innerHTML = "";
      return;
    }
    const isTaxable = acctType === "taxable";
    const basisHiddenAttr = isTaxable ? "" : " hidden";
    const regList = Array.isArray(positions) ? positions : [];
    const regBySym = new Map();
    regList.forEach((p) => {
      const s = String(p.ticker || "").toUpperCase();
      if (s) regBySym.set(s, p);
    });

    const stmtBySym = new Map();
    if (Array.isArray(statementPositions)) {
      statementPositions.forEach((sp) => {
        const s = String(sp.ticker || "").toUpperCase();
        if (s) stmtBySym.set(s, Number(sp.shares || 0));
      });
    }

    const mergedTickers = Array.from(
      new Set([...Array.from(regBySym.keys()), ...Array.from(stmtBySym.keys())])
    ).sort();

    if (mergedTickers.length === 0) {
      tbody.innerHTML = buildBlankReconcileRowHtml(isTaxable);
      return;
    }

    tbody.innerHTML = mergedTickers
      .map((sym) => {
        const reg = regBySym.get(sym);
        const regShares = reg ? Number(reg.shares || 0) : 0;
        const rawTargetSh = Array.isArray(statementPositions)
          ? (stmtBySym.get(sym) ?? 0)
          : regShares;
        const targetSh = Math.max(0, Number(rawTargetSh || 0));
        const isStmtMismatch = Boolean(mismatchTickersSet && mismatchTickersSet.has(sym));
        const initBasis =
          isTaxable && reg && reg.cost_basis_total !== undefined
            ? String(Number(reg.cost_basis_total))
            : "";
        const cls = reg ? String(reg.asset_class || "stock") : "";
        return `
      <tr data-reconcile-row="true" data-manual-row="false" data-shares-dirty="false" data-stmt-mismatch="${
        isStmtMismatch ? "true" : "false"
      }" data-initial-shares="${Number(targetSh)}" data-initial-basis="${escapeHtml(
        initBasis
      )}" data-basis-dirty="false">
        <td>
          <input type="text" data-reconcile-field="ticker" ${WC.bounds.attrs(
            "register_ticker"
          )} value="${escapeHtml(
            sym
          )}" readonly aria-label="Ticker symbol">
        </td>
        <td class="num-col" data-reconcile-reg-shares="true">${fmtShares(regShares)}</td>
        <td class="num-col">
          <input type="number" data-reconcile-field="target_shares" ${WC.bounds.attrs(
            "model_monetary_nonneg"
          )} value="${Number(
            targetSh
          )}" aria-label="Statement shares">
        </td>
        <td class="num-col" data-reconcile-basis-cell="true"${basisHiddenAttr}>
          <input type="number" data-reconcile-field="cost_basis_total" ${WC.bounds.attrs(
            "model_monetary_nonneg"
          )} value="${escapeHtml(
            initBasis
          )}" placeholder="Optional" aria-label="Statement cost basis">
        </td>
        <td>
          <select data-reconcile-field="asset_class" aria-label="Asset type">
            ${!cls ? '<option value="" selected>Auto-detect</option>' : ""}
            <option value="stock" ${cls === "stock" ? "selected" : ""}>Stock</option>
            <option value="bond" ${cls === "bond" ? "selected" : ""}>Bond</option>
            <option value="cash" ${cls === "cash" ? "selected" : ""}>Cash ETF</option>
          </select>
        </td>
      </tr>`;
      })
      .join("");
  }

  function syncReconcilePositionRowsFromPreview(preview, statementPositions = null) {
    if (!preview || !Array.isArray(preview.positions)) return;
    const spc = preview.statement_positions_check;
    const mismatchSet = new Set(
      Array.isArray(spc?.mismatches)
        ? spc.mismatches.map((m) => String(m?.ticker || "").trim().toUpperCase()).filter(Boolean)
        : []
    );
    const stmtTag = Array.isArray(statementPositions) ? "stmt" : "reg";
    const nextCtx = `${preview.account_id || ""}|${preview.effective_as_of || ""}|${stmtTag}`;
    const ctxChangedAfterLoad =
      Boolean(S.LAST_RECONCILE_POSITIONS_CONTEXT) && nextCtx !== S.LAST_RECONCILE_POSITIONS_CONTEXT;
    const tbody = document.getElementById("reconcile-positions-tbody");
    const existingRows = tbody ? Array.from(tbody.querySelectorAll("[data-reconcile-row]")) : [];
    const hasEditedRows = existingRows.some(
      (tr) =>
        tr.getAttribute("data-shares-dirty") === "true" ||
        tr.getAttribute("data-basis-dirty") === "true" ||
        tr.getAttribute("data-manual-row") === "true"
    );

    if (!hasEditedRows || ctxChangedAfterLoad) {
      renderReconcilePositionRowsOnly(preview.positions, statementPositions, mismatchSet);
      S.RECONCILE_POSITIONS_DIRTY = false;
      S.LAST_RECONCILE_POSITIONS_CONTEXT = nextCtx;
      return;
    }

    const regBySym = new Map();
    preview.positions.forEach((p) => {
      const s = String(p.ticker || "").toUpperCase();
      if (s) regBySym.set(s, p);
    });
    const stmtBySym = new Map();
    if (Array.isArray(statementPositions)) {
      statementPositions.forEach((sp) => {
        const s = String(sp.ticker || "").toUpperCase();
        if (s) stmtBySym.set(s, Number(sp.shares || 0));
      });
    }
    existingRows.forEach((tr) => {
      if (tr.getAttribute("data-manual-row") === "true") return;
      const sym = String(tr.querySelector('[data-reconcile-field="ticker"]')?.value || "")
        .trim()
        .toUpperCase();
      if (!sym) return;
      const reg = regBySym.get(sym);
      const regShares = reg ? Number(reg.shares || 0) : 0;
      const regCell = tr.querySelector("[data-reconcile-reg-shares]") || tr.children[1];
      if (regCell) regCell.textContent = fmtShares(regShares);
      const rowDirty =
        tr.getAttribute("data-shares-dirty") === "true" ||
        tr.getAttribute("data-basis-dirty") === "true";
      if (!rowDirty) {
        const rawTargetSh = Array.isArray(statementPositions)
          ? (stmtBySym.get(sym) ?? 0)
          : regShares;
        const targetSh = Math.max(0, Number(rawTargetSh || 0));
        const shInp = tr.querySelector('[data-reconcile-field="target_shares"]');
        if (shInp) shInp.value = String(Number(targetSh));
        tr.setAttribute("data-initial-shares", String(Number(targetSh)));
        tr.setAttribute("data-stmt-mismatch", mismatchSet.has(sym) ? "true" : "false");
      }
    });
    if (!S.LAST_RECONCILE_POSITIONS_CONTEXT && nextCtx) {
      S.LAST_RECONCILE_POSITIONS_CONTEXT = nextCtx;
    }
  }

  function renderReconcilePositionRowsForAccount(accountId, positionsOverride = null) {
    const cashInp = document.getElementById("reconcile-cash");
    const acct = findAccountById(accountId);
    syncReconcileAccountTypeUi(accountId, null);

    if (positionsOverride === null && cashInp && acct) {
      if (acct.last_download_ledger_bal !== null && acct.last_download_ledger_bal !== undefined) {
        cashInp.value = String(Number(acct.last_download_ledger_bal));
      } else {
        const hasUnrecDl = Number(acct.unreconciled_download_count || 0) > 0;
        cashInp.value = hasUnrecDl ? "" : String(Number(acct.cash_balance || 0));
      }
    }

    const positions = Array.isArray(positionsOverride)
      ? positionsOverride
      : (acct && acct.positions) || [];
    renderReconcilePositionRowsOnly(positions, null);
  }

  function registerReconcileDialog() {
    WC.registerDialogDefaults("opening-setup-dialog", {
      as_of_date: () => todayIsoLocal(),
      opening_cash_balance: "",
      expected_version: "",
    });

    WC.registerDialogHook("opening-setup-dialog", {
      afterOverrides(dialog) {
        const activeAcctVal =
          dialog.querySelector('select[name="account_id"]')?.value ||
          String(S.ACTIVE_TARGET_ACCOUNT_ID || "");
        syncOpeningSetupDialogForAccount(Number(activeAcctVal || 0));
      },
    });

    WC.registerDialogDefaults("reconcile-dialog", {
      as_of_date: () => todayIsoLocal(),
      statement_opening_balance: "",
      target_cash_balance: "",
      insert_balance_adjustment: false,
    });

    WC.registerDialogHook("reconcile-dialog", {
      afterOverrides(dialog, overrides) {
        const activeAcctVal =
          dialog.querySelector('select[name="account_id"]')?.value ||
          String(S.ACTIVE_TARGET_ACCOUNT_ID || "");
        resetReconcileInteractiveState();
        renderReconcilePositionRowsForAccount(Number(activeAcctVal || 0));
        return refreshReconcilePreviewForDialog({
          applySuggestedDefaults: !overrides.target_cash_balance && !overrides.as_of_date,
        });
      },
    });
  }

  function bindReconcileDialogListeners() {
    // Opening-setup dialog listeners
    document.getElementById("opening-setup-account")?.addEventListener("change", (e) => {
      syncOpeningSetupDialogForAccount(Number(e.target.value));
    });

    document.getElementById("btn-opening-setup-add-ticker")?.addEventListener("click", () => {
      const tbody = document.getElementById("opening-setup-positions-tbody");
      if (!tbody) return;
      const acctId = Number(document.getElementById("opening-setup-account")?.value || 0);
      const acct = findAccountById(acctId);
      const isTaxable = String(acct?.account_type || "").toLowerCase() === "taxable";
      tbody.insertAdjacentHTML("beforeend", buildOpeningSetupRowHtml(null, isTaxable));
    });

    document.getElementById("opening-setup-positions-tbody")?.addEventListener("click", (e) => {
      const rmBtn = e.target.closest("[data-remove-opening-pos]");
      if (!rmBtn) return;
      const tr = rmBtn.closest("[data-opening-pos-row]");
      if (tr) tr.remove();
    });

    // Reconcile dialog listeners
    document.getElementById("reconcile-account")?.addEventListener(
      "change",
      runUiAsync(async (e) => {
        resetReconcileInteractiveState();
        renderReconcilePositionRowsForAccount(Number(e.target.value));
        await refreshReconcilePreviewForDialog({ applySuggestedDefaults: true });
      })
    );

    document.getElementById("reconcile-opening-check-accordion")?.addEventListener("toggle", () => {
      S.OPENING_ACCORDION_USER_TOGGLED = true;
    });

    document.getElementById("reconcile-shares-accordion")?.addEventListener("toggle", () => {
      S.SHARES_ACCORDION_USER_TOGGLED = true;
    });

    ["reconcile-date", "reconcile-opening-balance", "reconcile-cash", "reconcile-insert-adjustment"].forEach(
      (inpId) => {
        const el = document.getElementById(inpId);
        if (!el) return;
        el.addEventListener(
          "change",
          runUiAsync(async () => {
            if (inpId === "reconcile-date") {
              S.RECONCILE_POSITIONS_DIRTY = false;
            }
            if (reconcileDebounceTimer) {
              clearTimeout(reconcileDebounceTimer);
              reconcileDebounceTimer = null;
            }
            await refreshReconcilePreviewForDialog({ applySuggestedDefaults: false });
          })
        );
        if (inpId === "reconcile-opening-balance" || inpId === "reconcile-cash") {
          el.addEventListener("input", () => {
            scheduleDebouncedReconcilePreview();
          });
        }
      }
    );

    document.getElementById("reconcile-preview-container")?.addEventListener(
      "change",
      runUiAsync(async (e) => {
        const pairSel = e.target.closest("select[data-reconcile-pair-for]");
        if (pairSel) {
          const uId = Number(pairSel.getAttribute("data-reconcile-pair-for"));
          const curDlId = Number(pairSel.getAttribute("data-current-dl-id") || 0);
          const val = String(pairSel.value || "");
          S.RECONCILE_PAIR_OVERRIDES = S.RECONCILE_PAIR_OVERRIDES.filter(
            (o) => Number(o.user_tx_id) !== uId
          );
          if (val === "unpair") {
            S.RECONCILE_UNPAIR_IDS.add(uId);
            if (curDlId > 0) S.RECONCILE_UNPAIR_IDS.add(curDlId);
          } else if (val.startsWith("dl:")) {
            const nextDlId = Number(val.slice(3));
            S.RECONCILE_UNPAIR_IDS.delete(uId);
            S.RECONCILE_UNPAIR_IDS.delete(nextDlId);
            S.RECONCILE_PAIR_OVERRIDES.push({ user_tx_id: uId, downloaded_tx_id: nextDlId });
          }
          await refreshReconcilePreviewForDialog({ applySuggestedDefaults: false });
          return;
        }

        const dlCatSel = e.target.closest("select[data-reconcile-dl-category]");
        if (dlCatSel) {
          const dlId = Number(dlCatSel.getAttribute("data-reconcile-dl-category"));
          const val = String(dlCatSel.value || "").trim();
          if (dlId > 0 && val) {
            const origCat = S.RECONCILE_DL_ORIG_CATEGORIES.get(dlId);
            if (origCat && origCat.toLowerCase() === val.toLowerCase()) {
              S.RECONCILE_DL_CATEGORIES.delete(dlId);
            } else {
              S.RECONCILE_DL_CATEGORIES.set(dlId, val);
            }
            if (S.ACTIVE_RECONCILE_PREVIEW) {
              const targetRow = (S.ACTIVE_RECONCILE_PREVIEW.downloaded_only || []).find(
                (r) => Number(r.id) === dlId
              );
              if (targetRow) targetRow.category = val;
              renderPlannedOutcomeSummaryDom(S.ACTIVE_RECONCILE_PREVIEW);
            }
          }
          return;
        }

        const ueActSel = e.target.closest("select[data-reconcile-ue-action]");
        if (ueActSel) {
          const uId = Number(ueActSel.getAttribute("data-reconcile-ue-action"));
          const val = String(ueActSel.value || "keep_pending");
          if (val.startsWith("pair:")) {
            const nextDlId = Number(val.slice(5));
            S.RECONCILE_UE_ACTIONS.delete(uId);
            S.RECONCILE_UNPAIR_IDS.delete(uId);
            S.RECONCILE_UNPAIR_IDS.delete(nextDlId);
            S.RECONCILE_PAIR_OVERRIDES = S.RECONCILE_PAIR_OVERRIDES.filter(
              (o) => Number(o.user_tx_id) !== uId && Number(o.downloaded_tx_id) !== nextDlId
            );
            S.RECONCILE_PAIR_OVERRIDES.push({ user_tx_id: uId, downloaded_tx_id: nextDlId });
            await refreshReconcilePreviewForDialog({ applySuggestedDefaults: false });
          } else {
            S.RECONCILE_UE_ACTIONS.set(uId, val);
            await refreshReconcilePreviewForDialog({ applySuggestedDefaults: false });
          }
        }
      })
    );

    document.getElementById("btn-reconcile-add-ticker")?.addEventListener("click", () => {
      const tbody = document.getElementById("reconcile-positions-tbody");
      if (!tbody) return;
      const sharesAcc = document.getElementById("reconcile-shares-accordion");
      if (sharesAcc) sharesAcc.open = true;
      tbody.insertAdjacentHTML("beforeend", buildBlankReconcileRowHtml());
    });

    const recTbody = document.getElementById("reconcile-positions-tbody");
    if (recTbody) {
      const markReconcileRowFieldDirty = (targetEl) => {
        if (!targetEl || typeof targetEl.getAttribute !== "function") return;
        const field = targetEl.getAttribute("data-reconcile-field");
        const tr = targetEl.closest ? targetEl.closest("[data-reconcile-row]") : null;
        if (!tr) return;
        if (field === "cost_basis_total") {
          tr.setAttribute("data-basis-dirty", "true");
        } else if (field === "target_shares" || field === "ticker" || field === "asset_class") {
          tr.setAttribute("data-shares-dirty", "true");
        }
      };
      recTbody.addEventListener("input", (e) => {
        markReconcileRowFieldDirty(e.target);
        scheduleDebouncedReconcilePreview();
      });
      recTbody.addEventListener(
        "change",
        runUiAsync(async (e) => {
          markReconcileRowFieldDirty(e.target);
          await refreshReconcilePreviewForDialog({ applySuggestedDefaults: false });
        })
      );
    }
  }

  async function submitReconcileForm(form) {
    if (reconcileDebounceTimer) {
      clearTimeout(reconcileDebounceTimer);
      reconcileDebounceTimer = null;
    }
    const acctId = Number(document.getElementById("reconcile-account")?.value || 0);
    if (!acctId || acctId <= 0) {
      throw new Error("Add an account first before reconciling a statement.");
    }
    const acctType = resolveReconcileAccountType(acctId, S.ACTIVE_RECONCILE_PREVIEW);
    const asOfDate = document.getElementById("reconcile-date")?.value || todayIsoLocal();
    const openBalRaw = String(
      document.getElementById("reconcile-opening-balance")?.value || ""
    ).trim();
    const cashRaw = String(document.getElementById("reconcile-cash")?.value || "").trim();
    const insertAdjChecked = Boolean(
      document.getElementById("reconcile-insert-adjustment")?.checked
    );

    const targetPositions = collectTargetPositionsFromForm(form, acctType);
    const overridesPayload = buildReconcileOverridesPayload();
    const recBody = {
      as_of_date: asOfDate,
      use_opening_date: true,
      mark_existing_reconciled: true,
      ...overridesPayload,
    };
    if (INVESTMENT_ACCOUNT_TYPES.has(acctType)) {
      recBody.target_positions = targetPositions;
    }
    if (openBalRaw !== "") recBody.statement_opening_balance = Number(openBalRaw);
    if (cashRaw !== "") recBody.target_cash_balance = Number(cashRaw);
    if (insertAdjChecked) recBody.insert_balance_adjustment = true;
    if (S.ACTIVE_RECONCILE_PREVIEW && Number(S.ACTIVE_RECONCILE_PREVIEW.account_id) === acctId) {
      if (S.ACTIVE_RECONCILE_PREVIEW.window_start) {
        recBody.window_start = S.ACTIVE_RECONCILE_PREVIEW.window_start;
      }
      if (S.ACTIVE_RECONCILE_PREVIEW.window_end) {
        recBody.window_end = S.ACTIVE_RECONCILE_PREVIEW.window_end;
      }
      if (S.ACTIVE_RECONCILE_PREVIEW.account_version) {
        recBody.expected_version = Number(S.ACTIVE_RECONCILE_PREVIEW.account_version);
      }
    }

    await withGlobalBusy("Reconciling statement & register…", async () => {
      const recRes = await WC.api.request(`/api/accounts/${acctId}/reconcile`, {
        method: "POST",
        body: JSON.stringify(recBody),
      });
      S.SELECTED_REGISTER_ACCOUNT_ID = String(acctId);
      S.ACTIVE_TARGET_ACCOUNT_ID = acctId;
      S.REGISTER_QUERY_RESULT = null;
      closeFormDialog(form);
      await WC.api.refreshAccountsOrDeferDashboard({ skipRegisterFetch: true });
      if (WC.state.activeTab === "accounts") {
        await A.fetchFilteredRegisterTransactions();
      }
      const adjCount = (recRes?.adjustments_created || []).length;
      const matchedCnt = Number(recRes?.matched_count || 0);
      const catCnt = Number(recRes?.categorized_count || 0);
      const supCnt = (recRes?.superseded_tx_ids || []).length;
      const healedBridgeCnt = (recRes?.healed_bridge_tx_ids || []).length;
      const unmatchedRemovedCnt = Math.max(0, supCnt - matchedCnt - healedBridgeCnt);
      const summaryParts = [];
      if (matchedCnt > 0) summaryParts.push(`${matchedCnt} matched`);
      if (catCnt > 0) summaryParts.push(`${catCnt} categorized`);
      if (unmatchedRemovedCnt > 0) summaryParts.push(`${unmatchedRemovedCnt} removed`);
      if (adjCount > 0) {
        summaryParts.push(`${adjCount} adjustment${adjCount === 1 ? "" : "s"} recorded`);
      }
      const warnSuffix =
        recRes?.discrepancy_detected && recRes?.discrepancy_warning
          ? ` Note: ${recRes.discrepancy_warning}`
          : "";
      showNotice(
        (summaryParts.length > 0
          ? `Reconciled account (${summaryParts.join(", ")}).`
          : "Account already matches your statement.") + warnSuffix,
        Boolean(recRes?.discrepancy_detected)
      );
    });
  }

  Object.assign(A, {
    buildOpeningSetupRowHtml,
    syncOpeningSetupDialogForAccount,
    submitOpeningSetupForm,
    resetReconcileInteractiveState,
    buildReconcileOverridesPayload,
    collectTargetPositionsFromForm,
    renderPlannedOutcomeSummaryDom,
    renderReconcilePreviewDom,
    refreshReconcilePreviewForDialog,
    buildBlankReconcileRowHtml,
    renderReconcilePositionRowsOnly,
    syncReconcilePositionRowsFromPreview,
    renderReconcilePositionRowsForAccount,
    registerReconcileDialog,
    bindReconcileDialogListeners,
    submitReconcileForm,
  });
})();
