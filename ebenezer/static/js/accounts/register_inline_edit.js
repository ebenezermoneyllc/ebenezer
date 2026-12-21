/**
 * Ebenezer Money Register Inline Cell Editor & Bulk Actions (`accounts/register_inline_edit.js`)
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

    function cancelInlineCellEdit() {
      if (!S.ACTIVE_INLINE_EDIT) return;
      const { cellEl, origHtml, cleanup } = S.ACTIVE_INLINE_EDIT;
      S.ACTIVE_INLINE_EDIT = null;
      if (typeof cleanup === "function") {
        cleanup();
      }
      if (cellEl && cellEl.isConnected !== false) {
        cellEl.innerHTML = origHtml;
      }
    }

    function applyInlinePatchResponseToStateAndDom(updatedTx) {
      if (!updatedTx || !updatedTx.id) return;
      const txId = Number(updatedTx.id);
      const ctx = updatedTx.register_context || {};
      if (ctx.state_revision) {
        WC.state.revision = Number(ctx.state_revision);
        const revEl = document.getElementById("freshness-revision");
        if (revEl) {
          revEl.textContent = `Rev #${Number(ctx.state_revision).toLocaleString("en-US")}`;
        }
      }

      const patchTxArray = (arr) => {
        if (!Array.isArray(arr)) return;
        const idx = arr.findIndex((item) => Number(item.id) === txId);
        if (idx >= 0) {
          arr[idx] = { ...arr[idx], ...updatedTx };
        }
        const rcMap = ctx.running_cash_by_tx_id || {};
        arr.forEach((item) => {
          const rcVal = rcMap[String(item.id)] ?? rcMap[item.id];
          if (rcVal !== undefined && rcVal !== null) {
            item.running_cash = Number(rcVal);
          }
        });
      };

      if (S.REGISTER_QUERY_RESULT && Array.isArray(S.REGISTER_QUERY_RESULT.transactions)) {
        patchTxArray(S.REGISTER_QUERY_RESULT.transactions);
      }
      if (WC.state.payload?.widgets?.account_registers?.transactions) {
        patchTxArray(WC.state.payload.widgets.account_registers.transactions);
      }

      const acctBals = ctx.account_balances || {};
      const accounts = WC.state.payload?.widgets?.account_registers?.accounts || [];
      accounts.forEach((acct) => {
        const b = Array.isArray(acctBals)
          ? acctBals.find((x) => Number(x.id) === Number(acct.id))
          : acctBals[String(acct.id)] || acctBals[acct.id];
        if (!b) return;
        if (b.cash_balance !== undefined) acct.cash_balance = Number(b.cash_balance);
        if (b.total_balance !== undefined) acct.total_balance = Number(b.total_balance);
        if (b.ending_cash_balance !== undefined) {
          acct.ending_cash_balance = Number(b.ending_cash_balance);
        }
        if (b.ending_total_balance !== undefined) {
          acct.ending_total_balance = Number(b.ending_total_balance);
        }
        if (b.capex_item_count !== undefined) {
          acct.capex_item_count = Number(b.capex_item_count);
        }
        if (b.capex_reserved_dollars !== undefined) {
          acct.capex_reserved_dollars = Number(b.capex_reserved_dollars);
        }
        if (b.capex_daily_pace_dollars !== undefined) {
          acct.capex_daily_pace_dollars = Number(b.capex_daily_pace_dollars);
        }
        if (b.capex_monthly_pace_dollars !== undefined) {
          acct.capex_monthly_pace_dollars = Number(b.capex_monthly_pace_dollars);
        }
        if ("capex_nearest_days_until_due" in b) {
          acct.capex_nearest_days_until_due = b.capex_nearest_days_until_due;
        }
        if (b.due_capex_count !== undefined) {
          acct.due_capex_count = Number(b.due_capex_count);
        }
        if (b.balance_after_capex !== undefined) {
          acct.balance_after_capex = Number(b.balance_after_capex);
        }
        if (b.ending_balance_after_capex !== undefined) {
          acct.ending_balance_after_capex = Number(b.ending_balance_after_capex);
        }
        const cashCell = document.querySelector(`[data-acct-cash-for="${acct.id}"]`);
        if (cashCell) cashCell.textContent = fmtCurrency(acct.cash_balance);
        const totCell = document.querySelector(`[data-acct-total-for="${acct.id}"]`);
        if (totCell) {
          totCell.innerHTML = A.renderAccountTotalCellInnerHtml(acct);
        }
      });

      const rcMap = ctx.running_cash_by_tx_id || {};
      Object.entries(rcMap).forEach(([idKey, rcVal]) => {
        const rcCell = document.querySelector(`[data-running-cash-for="${idKey}"]`);
        if (rcCell && rcVal !== null && rcVal !== undefined) {
          rcCell.textContent = fmtCurrencyExact(Number(rcVal));
        }
      });

      const titleEl = document.getElementById("register-detail-title");
      if (titleEl && WC.state.payload) {
        const selectedAcctObj =
          S.SELECTED_REGISTER_ACCOUNT_ID !== "all"
            ? accounts.find((a) => String(a.id) === String(S.SELECTED_REGISTER_ACCOUNT_ID))
            : null;
        const visibleAccounts = accounts.filter(
          (a) =>
            S.SHOW_CLOSED_ACCOUNTS ||
            !a.is_closed ||
            String(a.id) === String(S.SELECTED_REGISTER_ACCOUNT_ID)
        );
        titleEl.textContent = A.formatRegisterDetailTitle({
          selectedAcctObj,
          visibleAccounts,
        });
      }
    }

    function renderSinglePatchedCellHtml(tx, field) {
      if (field === "date") {
        return escapeHtml(tx.posted_date);
      }
      if (field === "payee") {
        const { displayPayee, descExtra, isSupersededRow } = A.formatRegisterPayeeAndExtras(tx);
        return `<span class="${isSupersededRow ? "tx-superseded-payee" : ""}">${escapeHtml(
          displayPayee
        )}</span> ${descExtra ? "· " + descExtra : ""}`;
      }
      if (field === "category") {
        return escapeHtml(txCategoryLabel(tx.category));
      }
      const cashAmt = Number(tx.amount || 0);
      return Math.abs(cashAmt) >= 0.005
        ? `<span class="${
            cashAmt > 0 ? "text-green" : cashAmt < 0 ? "text-red" : ""
          }">${fmtSignedCurrency(cashAmt)}</span>`
        : "—";
    }

    async function commitInlineCellEdit() {
      if (!S.ACTIVE_INLINE_EDIT || S.ACTIVE_INLINE_EDIT.committing) return;
      const editCtx = S.ACTIVE_INLINE_EDIT;
      if (typeof editCtx.syncHighlightedChoice === "function") {
        editCtx.syncHighlightedChoice();
      }
      editCtx.committing = true;
      const { txId, field, cellEl, editorEl, origHtml, origValue } = editCtx;
      const tx = A.findTransactionById(txId);
      if (!tx || !editorEl) {
        cancelInlineCellEdit();
        return;
      }

      const rawVal = String(editorEl.value ?? "").trim();
      let patchBody = null;
      if (field === "date") {
        if (!/^\d{4}-\d{2}-\d{2}$/.test(rawVal) || rawVal === origValue) {
          cancelInlineCellEdit();
          return;
        }
        patchBody = { posted_date: rawVal };
      } else if (field === "payee") {
        if (!rawVal || rawVal === origValue) {
          cancelInlineCellEdit();
          return;
        }
        patchBody = { payee: rawVal };
      } else if (field === "category") {
        if (!rawVal || rawVal.toLowerCase() === String(origValue || "").toLowerCase()) {
          cancelInlineCellEdit();
          return;
        }
        patchBody = { category: rawVal };
      } else if (field === "amount") {
        const parsed = Number(rawVal);
        if (rawVal === "" || !Number.isFinite(parsed) || Math.abs(parsed - Number(origValue)) < 1e-6) {
          cancelInlineCellEdit();
          return;
        }
        patchBody = {
          amount: parsed,
          tx_type: parsed >= 0 ? "cash_in" : "cash_out",
        };
      }

      if (!patchBody) {
        cancelInlineCellEdit();
        return;
      }
      patchBody.expected_version = Number(tx.version || 1);
      if (typeof editCtx.cleanup === "function") {
        editCtx.cleanup();
      }
      S.ACTIVE_INLINE_EDIT = null;

      const runPatch = async () => {
        S.IN_FLIGHT_INLINE_PATCH_COUNT += 1;
        try {
          const updated = await WC.api.request(`/api/transactions/${txId}?inline=1`, {
            method: "PATCH",
            body: JSON.stringify(patchBody),
          });
          S.PENDING_ACCOUNTS_RECALC = true;
          WC.state.accountsDirtyForFullPayload = true;
          A.syncAccountsDeferredRefreshNoteDom?.();
          applyInlinePatchResponseToStateAndDom(updated);
          if (field === "date") {
            await A.fetchFilteredRegisterTransactions({ skipInlinePatchWait: true });
          } else if (cellEl && cellEl.isConnected !== false) {
            cellEl.innerHTML = renderSinglePatchedCellHtml(updated, field);
            if (field === "amount") {
              const row = cellEl.closest("tr");
              const pill = row ? row.querySelector(".tx-type-pill") : null;
              if (pill && updated.tx_type) {
                pill.className = txTypePillClass(updated.tx_type);
                pill.textContent = txTypeLabel(updated.tx_type);
              }
            }
          }
          WC.api.scheduleIdleDashboardPrewarm?.();
        } catch (err) {
          if (cellEl && cellEl.isConnected !== false) {
            cellEl.innerHTML = origHtml;
          }
          if (err && err.status === 409) {
            showNotice("Entry was updated elsewhere — refreshed register.", true);
            S.PENDING_ACCOUNTS_RECALC = false;
            S.REGISTER_QUERY_RESULT = null;
            await WC.api.refreshAccountsOrDeferDashboard({ resetDirtyForms: false, skipRegisterFetch: true });
            if (WC.state.activeTab === "accounts") {
              await A.fetchFilteredRegisterTransactions({ skipInlinePatchWait: true });
            }
          } else {
            showNotice((err && (err.userMessage || err.message)) || String(err), true);
          }
        } finally {
          S.IN_FLIGHT_INLINE_PATCH_COUNT = Math.max(0, S.IN_FLIGHT_INLINE_PATCH_COUNT - 1);
        }
      };

      S.INLINE_PATCH_CHAIN = S.INLINE_PATCH_CHAIN.then(runPatch, runPatch);
      await S.INLINE_PATCH_CHAIN;
    }

    async function startInlineCellEdit(cellEl) {
      if (!cellEl) return;
      const txId = Number(cellEl.getAttribute("data-tx-id"));
      const field = String(cellEl.getAttribute("data-inline-cell") || "");
      if (!txId || !field) return;
      if (
        S.ACTIVE_INLINE_EDIT &&
        S.ACTIVE_INLINE_EDIT.txId === txId &&
        S.ACTIVE_INLINE_EDIT.field === field
      ) {
        return;
      }
      if (S.ACTIVE_INLINE_EDIT) {
        await commitInlineCellEdit();
      }
      const tx = A.findTransactionById(txId);
      if (!tx || !A.isPlainInlineEditableTx(tx)) return;

      const origHtml = cellEl.innerHTML;
      let origValue = "";
      let editorHtml = "";
      const labelTarget = escapeHtml(tx.payee || tx.posted_date || `entry ${txId}`);
      if (field === "date") {
        origValue = String(tx.posted_date || "").slice(0, 10);
        editorHtml = `<input type="date" class="register-inline-editor" data-inline-editor="date" value="${escapeHtml(
          origValue
        )}" aria-label="Edit date for ${labelTarget}">`;
      } else if (field === "payee") {
        A.populatePayeeDatalist();
        origValue = String(tx.payee || "");
        editorHtml = `<input type="text" class="register-inline-editor" data-inline-editor="payee" list="tx-payee-datalist" ${WC.bounds.attrs(
          "payee"
        )} value="${escapeHtml(
          origValue
        )}" aria-label="Edit description for ${labelTarget}">`;
      } else if (field === "category") {
        origValue = String(tx.category || "essential");
        editorHtml = `
          <div class="inline-cat-picker" data-inline-cat-picker="true">
            <input
              type="search"
              class="register-inline-cat-filter"
              data-inline-cat-filter="true"
              placeholder="Type to filter categories…"
              autocorrect="off"
              autocapitalize="none"
              spellcheck="false"
              aria-label="Filter categories for ${labelTarget}"
            >
            <select
              class="register-inline-editor sr-only"
              data-inline-editor="category"
              tabindex="-1"
              aria-label="Edit category for ${labelTarget}"
            >${A.buildInlineCategoryOptionsHtml(origValue)}</select>
            <div
              class="inline-cat-dropdown"
              data-inline-cat-dropdown="true"
              role="group"
              aria-label="Matching categories"
            ></div>
          </div>`;
      } else if (field === "amount") {
        origValue = String(Number(tx.amount || 0));
        editorHtml = `<input type="number" ${WC.bounds.attrs(
          "model_monetary_signed"
        )} class="register-inline-editor" data-inline-editor="amount" value="${escapeHtml(
          origValue
        )}" aria-label="Edit cash amount for ${labelTarget}">`;
      } else {
        return;
      }

      cellEl.innerHTML = editorHtml;
      const editorEl = cellEl.querySelector(".register-inline-editor");
      if (!editorEl) {
        cellEl.innerHTML = origHtml;
        return;
      }

      if (field === "category") {
        const pickerEl = cellEl.querySelector("[data-inline-cat-picker]");
        const filterInp = cellEl.querySelector("[data-inline-cat-filter]");
        const dropdownEl = cellEl.querySelector("[data-inline-cat-dropdown]");
        let activeIdx = 0;
        let interactiveItems = [];
        let userInteracted = false;

        const positionInlineDropdown = () => {
          if (
            !dropdownEl ||
            !filterInp ||
            typeof filterInp.getBoundingClientRect !== "function" ||
            typeof window === "undefined"
          ) {
            return;
          }
          const rect = filterInp.getBoundingClientRect();
          const winW = Number(window.innerWidth || 1280);
          const winH = Number(window.innerHeight || 800);
          const maxWidth = Math.max(180, Math.min(300, winW - 16));
          const desiredW = Math.min(maxWidth, Math.max(220, Math.round(rect.width || 220)));
          const clampedLeft = Math.max(8, Math.min(Math.round(rect.left), winW - desiredW - 8));
          const spaceBelow = winH - rect.bottom - 12;
          const openAbove = spaceBelow < 180 && rect.top > 200;
          dropdownEl.style.inlineSize = `${desiredW}px`;
          dropdownEl.style.left = `${clampedLeft}px`;
          if (openAbove) {
            dropdownEl.style.top = "auto";
            dropdownEl.style.bottom = `${Math.max(8, Math.round(winH - rect.top + 4))}px`;
            dropdownEl.style.maxBlockSize = `${Math.min(240, Math.max(120, Math.round(rect.top - 16)))}px`;
          } else {
            dropdownEl.style.bottom = "auto";
            dropdownEl.style.top = `${Math.max(8, Math.round(rect.bottom + 4))}px`;
            dropdownEl.style.maxBlockSize = `${Math.min(240, Math.max(120, Math.round(spaceBelow)))}px`;
          }
        };

        const renderDropdownList = () => {
          if (!dropdownEl) return;
          const rawQ = String(filterInp?.value || "");
          const qTrim = rawQ.trim();
          const qLower = qTrim.toLowerCase();
          const accts = WC.state.payload?.widgets?.account_registers?.accounts || [];
          const rowAcct = accts.find((a) => Number(a.id) === Number(tx?.account_id));
          const xferAcct = tx?.transfer_account_id
            ? accts.find((a) => Number(a.id) === Number(tx.transfer_account_id))
            : null;
          const groups = WC.domain.buildGroupedCategorySpec({
            includeSystemCategories: false,
            ensureCategory: origValue,
            accountContext: rowAcct
              ? {
                  accountType: rowAcct.account_type,
                  isInherited: Boolean(rowAcct.is_inherited),
                  isEmployerPlan: Boolean(rowAcct.is_employer_plan),
                  txType: tx?.tx_type,
                  transferAccountType: xferAcct?.account_type || "",
                  transferIsInherited: Boolean(xferAcct?.is_inherited),
                  transferIsEmployerPlan: Boolean(xferAcct?.is_employer_plan),
                }
              : null,
          });
          const allFlat = groups.flatMap((g) => g.options);
          const hasExactMatch =
            qLower.length === 0 ||
            allFlat.some(
              (o) => o.key.toLowerCase() === qLower || o.label.toLowerCase() === qLower
            );

          interactiveItems = [];
          const sectionsHtml = [];
          groups.forEach((grp) => {
            const matched = grp.options.filter(
              (o) =>
                !qLower ||
                o.label.toLowerCase().includes(qLower) ||
                o.key.toLowerCase().includes(qLower)
            );
            if (matched.length === 0) return;
            const btnsHtml = matched
              .map((opt) => {
                const itemIdx = interactiveItems.length;
                interactiveItems.push({ kind: "select", key: opt.key, label: opt.label });
                const isCur = opt.key.toLowerCase() === String(origValue || "").toLowerCase();
                return `<button
                  type="button"
                  class="inline-cat-option-btn${isCur ? " is-current" : ""}"
                  data-inline-cat-option="${escapeHtml(opt.key)}"
                  data-inline-cat-idx="${itemIdx}"
                  aria-label="Select category ${escapeHtml(opt.label)}"
                >${escapeHtml(opt.label)}</button>`;
              })
              .join("");
            sectionsHtml.push(
              `<div class="inline-cat-group"><div class="inline-cat-group-label">${escapeHtml(
                grp.label
              )}</div>${btnsHtml}</div>`
            );
          });

          if (qTrim.length > 0 && !hasExactMatch) {
            const createEssIdx = interactiveItems.length;
            interactiveItems.push({ kind: "create", name: qTrim, tier: "essential" });
            const createDiscIdx = interactiveItems.length;
            interactiveItems.push({ kind: "create", name: qTrim, tier: "discretionary" });
            const isPositiveRow = Number(tx?.amount || 0) > 0 || String(tx?.tx_type || "") === "cash_in";
            let createIncomeBtnHtml = "";
            if (isPositiveRow) {
              const createIncIdx = interactiveItems.length;
              interactiveItems.push({ kind: "create", name: qTrim, tier: "earned_income" });
              createIncomeBtnHtml = `<button
                  type="button"
                  class="inline-cat-create-btn"
                  data-inline-cat-create="earned_income"
                  data-inline-cat-idx="${createIncIdx}"
                  aria-label="Create Earned Income category ${escapeHtml(qTrim)}"
                >+ Create "${escapeHtml(qTrim)}" (Earned Income)</button>`;
            }
            sectionsHtml.push(
              `<div class="inline-cat-create-section">
                <button
                  type="button"
                  class="inline-cat-create-btn"
                  data-inline-cat-create="essential"
                  data-inline-cat-idx="${createEssIdx}"
                  aria-label="Create Essential category ${escapeHtml(qTrim)}"
                >+ Create "${escapeHtml(qTrim)}" (Essential)</button>
                <button
                  type="button"
                  class="inline-cat-create-btn"
                  data-inline-cat-create="discretionary"
                  data-inline-cat-idx="${createDiscIdx}"
                  aria-label="Create Discretionary category ${escapeHtml(qTrim)}"
                >+ Create "${escapeHtml(qTrim)}" (Discretionary)</button>${createIncomeBtnHtml}
              </div>`
            );
          }

          if (interactiveItems.length === 0) {
            dropdownEl.innerHTML = `<div class="inline-cat-empty">No matching categories.</div>`;
            activeIdx = -1;
            positionInlineDropdown();
            return;
          }

          if (!qLower && !userInteracted) {
            const curMatchIdx = interactiveItems.findIndex(
              (it) =>
                it.kind === "select" &&
                it.key.toLowerCase() === String(origValue || "").toLowerCase()
            );
            if (curMatchIdx >= 0 && activeIdx === 0) {
              activeIdx = curMatchIdx;
            }
          }
          if (activeIdx < 0 || activeIdx >= interactiveItems.length) {
            activeIdx = 0;
          }
          dropdownEl.innerHTML = sectionsHtml.join("");
          syncHighlightDom();
          positionInlineDropdown();
        };

        const syncHighlightDom = () => {
          if (!dropdownEl) return;
          dropdownEl.querySelectorAll("[data-inline-cat-idx]").forEach((btn) => {
            const idx = Number(btn.getAttribute("data-inline-cat-idx"));
            const hi = idx === activeIdx;
            btn.classList.toggle("is-highlighted", hi);
            if (hi && typeof btn.scrollIntoView === "function") {
              btn.scrollIntoView({ block: "nearest" });
            }
          });
        };

        const selectCategoryAndCommit = async (catKey) => {
          const cleanKey = String(catKey || "").trim();
          if (!cleanKey) return;
          if (!Array.from(editorEl.querySelectorAll("option")).some((o) => o.value === cleanKey)) {
            editorEl.insertAdjacentHTML(
              "beforeend",
              `<option value="${escapeHtml(cleanKey)}" selected>${escapeHtml(
                txCategoryLabel(cleanKey)
              )}</option>`
            );
          }
          editorEl.value = cleanKey;
          await commitInlineCellEdit();
        };

        const createCategoryAndCommit = async (rawName, flowGroup) => {
          const cleanName = String(rawName || "").trim();
          const effFg = flowGroup || "essential";
          if (!cleanName || !S.ACTIVE_INLINE_EDIT || S.ACTIVE_INLINE_EDIT.committing) return;
          try {
            const created = await WC.api.request("/api/categories", {
              method: "POST",
              body: JSON.stringify({
                category_key: cleanName,
                display_name: cleanName,
                flow_group: effFg,
              }),
            });
            const newKey = String(created?.category_key || cleanName).trim().toLowerCase();
            const newLbl = String(created?.display_name || cleanName).trim();
            if (WC.state.payload?.widgets?.cash_flow_run_rate) {
              const arr = WC.state.payload.widgets.cash_flow_run_rate.category_summary;
              if (Array.isArray(arr) && !arr.some((c) => c.category_key === newKey)) {
                arr.push({
                  category_key: newKey,
                  label: newLbl,
                  flow_group: String(created?.flow_group || effFg),
                  tax_group: String(created?.tax_group || "none"),
                  is_system: false,
                  annual_max_dollars: null,
                  spend_12m: 0,
                  inflow_12m: 0,
                  tx_count_total: 1,
                });
              }
            }
            S.PENDING_ACCOUNTS_RECALC = true;
            await selectCategoryAndCommit(newKey);
          } catch (err) {
            showNotice((err && (err.userMessage || err.message)) || String(err), true);
          }
        };

        const onOutsideMouseDown = (ev) => {
          if (!pickerEl || !ev.target) return;
          if (pickerEl === ev.target || (typeof pickerEl.contains === "function" && pickerEl.contains(ev.target))) {
            return;
          }
          let cur = ev.target;
          while (cur) {
            if (cur === pickerEl) return;
            cur = cur.parentNode;
          }
          if (userInteracted && S.ACTIVE_INLINE_EDIT && !S.ACTIVE_INLINE_EDIT.committing) {
            let candKey = "";
            const chosen = interactiveItems[activeIdx];
            if (chosen && chosen.kind === "select" && chosen.key) {
              candKey = String(chosen.key).trim();
            } else {
              const qTyped = String(filterInp?.value || "").trim().toLowerCase();
              if (qTyped) {
                const exactOpt = interactiveItems.find(
                  (it) =>
                    it.kind === "select" &&
                    (it.key.toLowerCase() === qTyped || it.label.toLowerCase() === qTyped)
                );
                if (exactOpt) candKey = String(exactOpt.key).trim();
              }
            }
            if (candKey && candKey.toLowerCase() !== String(origValue || "").toLowerCase()) {
              void selectCategoryAndCommit(candKey);
              return;
            }
          }
          cancelInlineCellEdit();
        };
        const onAncestorScroll = (ev) => {
          if (
            dropdownEl &&
            ev &&
            (ev.target === dropdownEl ||
              (typeof dropdownEl.contains === "function" && dropdownEl.contains(ev.target)))
          ) {
            return;
          }
          const wrapEl = document.getElementById("register-tx-table-wrapper");
          if (
            wrapEl &&
            filterInp &&
            typeof wrapEl.getBoundingClientRect === "function" &&
            typeof filterInp.getBoundingClientRect === "function"
          ) {
            const wRect = wrapEl.getBoundingClientRect();
            const fRect = filterInp.getBoundingClientRect();
            if (wRect.height > 0 && (fRect.bottom < wRect.top || fRect.top > wRect.bottom)) {
              cancelInlineCellEdit();
              return;
            }
          }
          positionInlineDropdown();
        };
        document.addEventListener("mousedown", onOutsideMouseDown, true);
        document.addEventListener("scroll", onAncestorScroll, true);

        S.ACTIVE_INLINE_EDIT = {
          txId,
          field,
          cellEl,
          editorEl,
          filterEl: filterInp,
          origHtml,
          origValue,
          committing: false,
          syncHighlightedChoice() {
            if (!userInteracted || !editorEl) return;
            const chosen = interactiveItems[activeIdx];
            if (chosen && chosen.kind === "select" && chosen.key) {
              editorEl.value = String(chosen.key).trim();
              return;
            }
            const qTyped = String(filterInp?.value || "").trim().toLowerCase();
            if (qTyped) {
              const exactOpt = interactiveItems.find(
                (it) =>
                  it.kind === "select" &&
                  (it.key.toLowerCase() === qTyped || it.label.toLowerCase() === qTyped)
              );
              if (exactOpt) {
                editorEl.value = String(exactOpt.key).trim();
              }
            }
          },
          cleanup() {
            document.removeEventListener("mousedown", onOutsideMouseDown, true);
            document.removeEventListener("scroll", onAncestorScroll, true);
          },
        };

        renderDropdownList();

        filterInp?.addEventListener("input", () => {
          userInteracted = true;
          activeIdx = 0;
          renderDropdownList();
        });

        filterInp?.addEventListener(
          "keydown",
          runUiAsync(async (ev) => {
            if (ev.key === "Escape") {
              ev.preventDefault();
              ev.stopPropagation();
              cancelInlineCellEdit();
              return;
            }
            if (ev.isComposing || ev.keyCode === 229) return;
            if (ev.key === "ArrowDown") {
              ev.preventDefault();
              userInteracted = true;
              if (interactiveItems.length > 0) {
                activeIdx = Math.min(interactiveItems.length - 1, activeIdx + 1);
                syncHighlightDom();
              }
              return;
            }
            if (ev.key === "ArrowUp") {
              ev.preventDefault();
              userInteracted = true;
              if (interactiveItems.length > 0) {
                activeIdx = Math.max(0, activeIdx - 1);
                syncHighlightDom();
              }
              return;
            }
            if (ev.key === "Enter" || ev.key === "Tab") {
              if (ev.key === "Enter") {
                ev.preventDefault();
                ev.stopPropagation();
              }
              const chosen = interactiveItems[activeIdx] || interactiveItems[0];
              if (!chosen) {
                cancelInlineCellEdit();
                return;
              }
              if (chosen.kind === "create") {
                await createCategoryAndCommit(chosen.name, chosen.tier);
              } else {
                await selectCategoryAndCommit(chosen.key);
              }
            }
          })
        );

        dropdownEl?.addEventListener("mousedown", (ev) => {
          ev.preventDefault();
        });

        dropdownEl?.addEventListener(
          "click",
          runUiAsync(async (ev) => {
            ev.stopPropagation();
            const optBtn = ev.target.closest("[data-inline-cat-option]");
            if (optBtn) {
              await selectCategoryAndCommit(optBtn.getAttribute("data-inline-cat-option"));
              return;
            }
            const createBtn = ev.target.closest("[data-inline-cat-create]");
            if (createBtn) {
              const tier = createBtn.getAttribute("data-inline-cat-create") || "essential";
              const rawQ = String(filterInp?.value || "").trim();
              await createCategoryAndCommit(rawQ, tier);
            }
          })
        );

        filterInp?.addEventListener(
          "blur",
          runUiAsync(async () => {
            if (!S.ACTIVE_INLINE_EDIT || S.ACTIVE_INLINE_EDIT.committing) return;
            if (userInteracted && activeIdx >= 0) {
              const chosen = interactiveItems[activeIdx];
              if (chosen && chosen.kind === "create") {
                await createCategoryAndCommit(chosen.name, chosen.tier);
                return;
              }
              if (chosen && chosen.kind === "select" && chosen.key) {
                await selectCategoryAndCommit(chosen.key);
                return;
              }
            }
            cancelInlineCellEdit();
          })
        );

        editorEl.addEventListener(
          "change",
          runUiAsync(async () => {
            await commitInlineCellEdit();
          })
        );

        if (filterInp && typeof filterInp.focus === "function") {
          filterInp.focus();
        }
        return;
      }

      S.ACTIVE_INLINE_EDIT = {
        txId,
        field,
        cellEl,
        editorEl,
        origHtml,
        origValue,
        committing: false,
      };

      editorEl.addEventListener(
        "keydown",
        runUiAsync(async (ev) => {
          if (ev.key === "Escape") {
            ev.preventDefault();
            ev.stopPropagation();
            cancelInlineCellEdit();
            return;
          }
          if (ev.isComposing || ev.keyCode === 229) return;
          if (ev.key === "Enter" || ev.key === "Tab") {
            if (ev.key === "Enter") {
              ev.preventDefault();
            }
            await commitInlineCellEdit();
          }
        })
      );
      editorEl.addEventListener(
        "blur",
        runUiAsync(async () => {
          await commitInlineCellEdit();
        })
      );

      if (typeof editorEl.focus === "function") {
        editorEl.focus();
      }
      if (typeof editorEl.select === "function" && field !== "date") {
        editorEl.select();
      }
    }

  function hasActiveInlineEdit() {
    return Boolean(S.ACTIVE_INLINE_EDIT || S.IN_FLIGHT_INLINE_PATCH_COUNT > 0);
  }

  function shouldDeferBackgroundRefresh() {
    return hasActiveInlineEdit();
  }

  function needsExitFlush() {
    return Boolean(
      S.ACTIVE_INLINE_EDIT || S.IN_FLIGHT_INLINE_PATCH_COUNT > 0 || S.PENDING_ACCOUNTS_RECALC
    );
  }

  async function flushPendingSaveOnly() {
    if (S.ACTIVE_INLINE_EDIT) {
      if (S.ACTIVE_INLINE_EDIT.field === "category") {
        S.ACTIVE_INLINE_EDIT.syncHighlightedChoice?.();
        if (S.ACTIVE_INLINE_EDIT.editorEl?.value !== S.ACTIVE_INLINE_EDIT.origValue) {
          await commitInlineCellEdit();
        } else {
          cancelInlineCellEdit();
        }
      } else {
        await commitInlineCellEdit();
      }
    }
    await S.INLINE_PATCH_CHAIN;
  }

  async function flushPendingAndRecalculate(nextTabId = "") {
    await flushPendingSaveOnly();
    if (S.PENDING_ACCOUNTS_RECALC) {
      S.PENDING_ACCOUNTS_RECALC = false;
      await withGlobalBusy("Updating cash flow and projections…", async () => {
        await WC.api.refreshDashboard({
          resetDirtyForms: false,
          includeProjections: nextTabId === "projections",
        });
      });
    }
  }

  async function handleRegisterBulkActionClick(e) {
          const bulkClearBtn = e.target.closest("#btn-register-bulk-clear");
          if (bulkClearBtn) {
            S.SELECTED_TX_IDS.clear();
            A.updateRegisterTableDomOnly();
            return true;
          }

          const bulkCatBtn = e.target.closest("#btn-register-bulk-categorize");
          if (bulkCatBtn) {
            await flushPendingSaveOnly();
            const ids = Array.from(S.SELECTED_TX_IDS);
            const catVal = String(
              document.getElementById("register-bulk-category-select")?.value || ""
            ).trim();
            if (ids.length === 0 || !catVal) return true;
            const expectedVersions = A.buildExpectedVersionsMap(ids);
            const bulkUpdBody = { transaction_ids: ids, category: catVal };
            if (Object.keys(expectedVersions).length > 0) {
              bulkUpdBody.expected_versions = expectedVersions;
            }
            await withGlobalBusy("Updating selected entries…", async () => {
              try {
                const res = await WC.api.request("/api/transactions/bulk-update", {
                  method: "POST",
                  body: JSON.stringify(bulkUpdBody),
                });
                S.SELECTED_TX_IDS.clear();
                S.REGISTER_QUERY_RESULT = null;
                await WC.api.refreshAccountsOrDeferDashboard({ skipRegisterFetch: true });
                if (WC.state.activeTab === "accounts") {
                  await A.fetchFilteredRegisterTransactions();
                }
                const updCnt = Number(res?.updated_count || 0);
                const skipCnt = Number(res?.skipped_count || 0);
                showNotice(
                  `Updated category on ${updCnt} ${updCnt === 1 ? "entry" : "entries"}${
                    skipCnt > 0 ? ` (${skipCnt} split/transfer/trade skipped)` : ""
                  }.`,
                  false
                );
              } catch (err) {
                const msg = (err && (err.userMessage || err.message)) || String(err);
                if (err && err.status === 409) {
                  S.SELECTED_TX_IDS.clear();
                  S.REGISTER_QUERY_RESULT = null;
                  await WC.api.refreshAccountsOrDeferDashboard({ resetDirtyForms: false, skipRegisterFetch: true });
                  if (WC.state.activeTab === "accounts") {
                    await A.fetchFilteredRegisterTransactions();
                  }
                }
                showNotice(msg, true);
              }
            });
            return true;
          }

          const bulkDelBtn = e.target.closest("#btn-register-bulk-delete");
          if (bulkDelBtn) {
            await flushPendingSaveOnly();
            const ids = Array.from(S.SELECTED_TX_IDS);
            if (ids.length === 0) return true;
            const confirmed = await confirmDestructiveAction({
              title: `Delete ${ids.length} selected ${ids.length === 1 ? "entry" : "entries"}?`,
              message: `Permanently delete ${ids.length} selected register ${
                ids.length === 1 ? "entry" : "entries"
              }? Paired transfer legs are updated automatically.`,
              confirmLabel: `Delete ${ids.length === 1 ? "entry" : "entries"}`,
            });
            if (!confirmed) return true;
            await flushPendingSaveOnly();
            const expectedVersions = A.buildExpectedVersionsMap(ids);
            const bulkDelBody = { transaction_ids: ids };
            if (Object.keys(expectedVersions).length > 0) {
              bulkDelBody.expected_versions = expectedVersions;
            }
            await withGlobalBusy("Deleting selected entries…", async () => {
              try {
                const res = await WC.api.request("/api/transactions/bulk-delete", {
                  method: "POST",
                  body: JSON.stringify(bulkDelBody),
                });
                S.SELECTED_TX_IDS.clear();
                S.REGISTER_QUERY_RESULT = null;
                await WC.api.refreshAccountsOrDeferDashboard({ skipRegisterFetch: true });
                if (WC.state.activeTab === "accounts") {
                  await A.fetchFilteredRegisterTransactions();
                }
                const delCnt = Number(res?.deleted_count || 0);
                showNotice(
                  `Deleted ${delCnt} register ${delCnt === 1 ? "entry" : "entries"}.`,
                  false
                );
              } catch (err) {
                const msg = (err && (err.userMessage || err.message)) || String(err);
                if (err && err.status === 409) {
                  S.SELECTED_TX_IDS.clear();
                  S.REGISTER_QUERY_RESULT = null;
                  await WC.api.refreshAccountsOrDeferDashboard({ resetDirtyForms: false, skipRegisterFetch: true });
                  if (WC.state.activeTab === "accounts") {
                    await A.fetchFilteredRegisterTransactions();
                  }
                }
                showNotice(msg, true);
              }
            });
            return true;
          }
    return false;
  }

  Object.assign(A, {
    cancelInlineCellEdit,
    applyInlinePatchResponseToStateAndDom,
    renderSinglePatchedCellHtml,
    commitInlineCellEdit,
    startInlineCellEdit,
    hasActiveInlineEdit,
    shouldDeferBackgroundRefresh,
    needsExitFlush,
    flushPendingSaveOnly,
    flushPendingAndRecalculate,
    handleRegisterBulkActionClick,
  });
})();
